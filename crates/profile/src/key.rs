//! Checks a key: whether every row has one, and whether any comes twice. Exact for any number
//! of rows, with only the key columns in the data.
//!
//! Several threads turn keys into fingerprints of 8 or 16 bytes, in groups by their bits. Past a
//! memory budget those go to temporary files. Each group is then sorted, and equal neighbours
//! are repeats. Keys that come in order are kept as [`Ordered`], which takes next to nothing.
//!
//! A key of one column of whole numbers, dates or times is its own fingerprint. Any other is
//! known by a hash of 128 bits: among a billion keys, the chance that two different ones share
//! it is less than 1 in 10^20.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::mpsc::{Receiver, sync_channel};
use std::sync::{Mutex, PoisonError};

use arrow::array::{Array, ArrayRef, AsArray, RecordBatch, RecordBatchReader};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use arrow::error::ArrowError;
use foldhash::quality::FixedState;
use std::hash::BuildHasher;

use crate::column::{for_each_text, plain_number};
use crate::ordered::{Ordered, Place, are_apart, place_of_text};
use crate::pipeline::ROWS;

const GROUPS: usize = 256;
/// Fingerprints in a full block.
const BLOCK: usize = 1024;
pub(crate) const MAX_THREADS: usize = 8;
/// Batches that may wait for each thread.
const AHEAD: usize = 4;

/// What can go wrong while checking a key.
#[derive(Debug, thiserror::Error)]
pub enum KeyError {
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error("temporary file for keys: {0}")]
    TemporaryFile(#[from] io::Error),
}

/// What came of checking a key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyCheck {
    pub rows: u64,
    /// Different complete keys.
    pub keys: u64,
    /// Rows whose key another row before them has.
    pub duplicates: u64,
    /// Rows where any part of the key is null, empty, NaN or infinite.
    pub empty: u64,
}

impl KeyCheck {
    /// Whether these columns are a key: there are rows, all have one, and none comes twice.
    pub fn is_key(&self) -> bool {
        self.rows > 0 && self.duplicates == 0 && self.empty == 0
    }
}

/// Checks all the columns of `reader` together as one key, with at most about `budget` bytes
/// of fingerprints in memory.
pub fn check_key(reader: impl RecordBatchReader, budget: usize) -> Result<KeyCheck, KeyError> {
    let schema = reader.schema();
    match schema.fields().iter().as_slice() {
        [only] if is_whole(only.data_type()) => check::<u64>(reader, budget),
        _ => check::<u128>(reader, budget),
    }
}

/// Whether each value fits in a number of 64 bits of its own.
fn is_whole(data_type: &DataType) -> bool {
    use DataType::*;
    matches!(
        data_type,
        Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | Date32 | Date64 | Timestamp(..)
    )
}

/// What a key is known by.
pub(crate) trait Print: Copy + Ord + Send + Sync + 'static {
    const BYTES: usize;
    fn of(value: [u64; 2]) -> Self;
    /// Spreads all fingerprints over the groups.
    fn group(self) -> usize;
    fn write(self, to: &mut Vec<u8>);
    fn read(bytes: &[u8]) -> Self;
}

impl Print for u64 {
    const BYTES: usize = 8;
    fn of(value: [u64; 2]) -> u64 {
        value[0]
    }
    fn group(self) -> usize {
        // The top bits of a product depend on all the bits of the number.
        (self.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize
    }
    fn write(self, to: &mut Vec<u8>) {
        to.extend_from_slice(&self.to_le_bytes());
    }
    fn read(bytes: &[u8]) -> u64 {
        u64::from_le_bytes(bytes.try_into().expect("8 bytes"))
    }
}

impl Print for u128 {
    const BYTES: usize = 16;
    fn of(value: [u64; 2]) -> u128 {
        u128::from(value[0]) << 64 | u128::from(value[1])
    }
    fn group(self) -> usize {
        (self >> 120) as usize
    }
    fn write(self, to: &mut Vec<u8>) {
        to.extend_from_slice(&self.to_le_bytes());
    }
    fn read(bytes: &[u8]) -> u128 {
        u128::from_le_bytes(bytes.try_into().expect("16 bytes"))
    }
}

/// The keys one thread has seen.
pub(crate) struct Seen<P> {
    groups: Vec<Group<P>>,
    pub ordered: Vec<Ordered>,
    /// Fingerprints in a full block.
    block: usize,
    /// Whether to take out repeats before anything goes to the file.
    compact: bool,
    /// Fingerprints in full blocks in memory, and how many there may be.
    held: usize,
    most: usize,
    file: Option<Mutex<File>>,
    written: u64,
    empty: u64,
}

struct Group<P> {
    /// All full but the last.
    blocks: Vec<Vec<P>>,
    /// Where its fingerprints are in the file, and how many.
    spilled: Vec<(u64, usize)>,
}

impl<P: Print> Seen<P> {
    pub fn new(budget: usize, block: usize, compact: bool) -> Self {
        let group = || Group {
            blocks: Vec::new(),
            spilled: Vec::new(),
        };
        Seen {
            groups: (0..GROUPS).map(|_| group()).collect(),
            ordered: Vec::new(),
            block,
            compact,
            held: 0,
            most: budget / P::BYTES,
            file: None,
            written: 0,
            empty: 0,
        }
    }

    pub fn add(&mut self, print: P) -> io::Result<()> {
        let size = self.block;
        let group = &mut self.groups[print.group()];
        match group.blocks.last_mut() {
            Some(block) if block.len() < size => block.push(print),
            last => {
                if last.is_some() {
                    self.held += size;
                }
                let mut block = Vec::with_capacity(size);
                block.push(print);
                group.blocks.push(block);
                if self.held > self.most {
                    if self.compact {
                        self.take_out_repeats();
                    }
                    if self.held > self.most / 2 {
                        self.spill()?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Keeps each fingerprint in memory only once. Stops doing so if that hardly helps.
    fn take_out_repeats(&mut self) {
        let before = self.held;
        self.held = 0;
        let mut all = Vec::new();
        for group in &mut self.groups {
            all.clear();
            all.extend(group.blocks.drain(..).flatten());
            all.sort_unstable();
            all.dedup();
            group.blocks.extend(all.chunks(self.block).map(|some| {
                let mut block = Vec::with_capacity(self.block);
                block.extend_from_slice(some);
                block
            }));
            self.held += group.blocks.len().saturating_sub(1) * self.block;
        }
        self.compact = self.held < before / 4 * 3;
    }

    /// Moves every full block to the temporary file, which the system deletes at the end.
    fn spill(&mut self) -> io::Result<()> {
        let file = match &mut self.file {
            Some(file) => file,
            none => none.insert(Mutex::new(tempfile::tempfile()?)),
        };
        let file = file.get_mut().unwrap_or_else(PoisonError::into_inner);
        let mut bytes = Vec::with_capacity(2 << 20);
        for group in &mut self.groups {
            let full = group.blocks.len().saturating_sub(1);
            if full > 0 {
                let start = self.written + bytes.len() as u64;
                group.spilled.push((start, full * self.block));
            }
            for block in group.blocks.drain(..full) {
                block.iter().for_each(|print| print.write(&mut bytes));
                if bytes.len() >= 1 << 20 {
                    file.write_all(&bytes)?;
                    self.written += bytes.len() as u64;
                    bytes.clear();
                }
            }
        }
        file.write_all(&bytes)?;
        self.written += bytes.len() as u64;
        self.held = 0;
        Ok(())
    }

    /// Adds all the fingerprints of one group to `all`.
    fn load(&self, group: usize, all: &mut Vec<P>) -> io::Result<()> {
        let group = &self.groups[group];
        all.extend(group.blocks.iter().flatten());
        if let Some(file) = &self.file {
            let mut bytes = Vec::new();
            for &(start, count) in &group.spilled {
                bytes.resize(count * P::BYTES, 0);
                {
                    let mut file = file.lock().unwrap_or_else(PoisonError::into_inner);
                    file.seek(SeekFrom::Start(start))?;
                    file.read_exact(&mut bytes)?;
                }
                all.extend(bytes.chunks_exact(P::BYTES).map(P::read));
            }
        }
        Ok(())
    }
}

fn check<P: Print>(reader: impl RecordBatchReader, budget: usize) -> Result<KeyCheck, KeyError> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = cores.min(MAX_THREADS);
    let (sender, batches) = sync_channel::<RecordBatch>(threads * AHEAD);
    let batches = Mutex::new(batches);
    let mut rows = 0;
    let mut seen = std::thread::scope(|scope| {
        let batches = &batches;
        let work = || scope.spawn(move || read::<P>(batches, budget / threads));
        let threads: Vec<_> = (0..threads).map(|_| work()).collect();
        let mut result = Ok(());
        for batch in reader {
            match batch {
                Ok(batch) => {
                    rows += batch.num_rows() as u64;
                    let starts = (0..batch.num_rows()).step_by(ROWS);
                    let mut parts =
                        starts.map(|start| batch.slice(start, ROWS.min(batch.num_rows() - start)));
                    if parts.any(|part| sender.send(part).is_err()) {
                        break;
                    }
                }
                Err(error) => {
                    result = Err(KeyError::from(error));
                    break;
                }
            }
        }
        drop(sender);
        let seen = threads
            .into_iter()
            .map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect::<Result<Vec<_>, KeyError>>();
        result.and(seen)
    })?;

    let empty = seen.iter().map(|s| s.empty).sum::<u64>();
    let mut ordered: Vec<_> = seen.iter_mut().flat_map(|s| s.ordered.drain(..)).collect();
    let keys = if are_all_apart(&seen, &mut ordered) {
        rows - empty
    } else {
        expand(ordered, &mut seen, |place, text| {
            P::of(if P::BYTES == 8 {
                [place.number, 0]
            } else {
                place.write(text);
                hash(text.as_bytes())
            })
        })?;
        count_distinct(&seen, threads)?
    };
    Ok(KeyCheck {
        rows,
        keys,
        duplicates: rows - empty - keys,
        empty,
    })
}

/// Takes batches until there are no more.
fn read<P: Print>(
    batches: &Mutex<Receiver<RecordBatch>>,
    budget: usize,
) -> Result<Seen<P>, KeyError> {
    let mut seen = Seen::new(budget, BLOCK, false);
    let mut keys = Vec::new();
    let result = loop {
        let batch = batches
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .recv();
        let Ok(batch) = batch else {
            break Ok(());
        };
        if let Err(error) = add_batch(&mut seen, &batch, &mut keys) {
            break Err(error);
        }
    };
    if result.is_err() {
        // Lets the reader go on, so that it does not wait for a place in the queue.
        while let Ok(Ok(_)) = batches.lock().map(|b| b.recv()) {}
    }
    result.map(|()| seen)
}

/// What stands for the values of these columns together on each row, the same for the same values: 128 bits.
/// None if one of them is null, empty, NaN or infinite. `keys` is where they go, in place of what it has.
pub fn prints(
    columns: &[ArrayRef],
    rows: usize,
    keys: &mut Vec<Option<[u64; 2]>>,
) -> Result<(), ArrowError> {
    keys.clear();
    keys.resize(rows, Some([0; 2]));
    if let [only] = columns {
        return add_column(only, keys, |_, value| value);
    }
    for column in columns {
        // The order matters: each step mixes what came before with the next part.
        add_column(column, keys, |so_far, value| hash(&(so_far, value)))?;
    }
    Ok(())
}

/// `keys` is room to work in.
fn add_batch<P: Print>(
    seen: &mut Seen<P>,
    batch: &RecordBatch,
    keys: &mut Vec<Option<[u64; 2]>>,
) -> Result<(), KeyError> {
    if let [only] = batch.columns()
        && let Some(ordered) = in_order(only)
    {
        seen.ordered.push(ordered);
        return Ok(());
    }
    prints(batch.columns(), batch.num_rows(), keys)?;
    for key in keys {
        match key {
            Some(key) => seen.add(P::of(*key))?,
            None => seen.empty += 1,
        }
    }
    Ok(())
}

/// The keys of one column, if none is missing and they are in order.
fn in_order(array: &ArrayRef) -> Option<Ordered> {
    if array.null_count() > 0 {
        return None;
    }
    if is_whole(array.data_type()) {
        let numbers = whole(array).ok()?;
        return Ordered::new(
            numbers
                .as_primitive::<Int64Type>()
                .values()
                .iter()
                .map(|&n| {
                    Some(Place {
                        before: "",
                        number: number_of(n),
                        digits: 0,
                    })
                }),
        );
    }
    fn text(text: Option<&str>) -> Option<Place<'_>> {
        place_of_text(text?)
    }
    match array.data_type() {
        DataType::Utf8 => Ordered::new(array.as_string::<i32>().iter().map(text)),
        DataType::LargeUtf8 => Ordered::new(array.as_string::<i64>().iter().map(text)),
        DataType::Utf8View => Ordered::new(array.as_string_view().iter().map(text)),
        _ => None,
    }
}

/// Whether there are only values that are in order, and none of those comes twice.
pub(crate) fn are_all_apart<P>(seen: &[Seen<P>], ordered: &mut [Ordered]) -> bool {
    let mut groups = seen.iter().flat_map(|s| &s.groups);
    groups.all(|g| g.blocks.is_empty()) && are_apart(ordered)
}

/// Puts the fingerprints of values that turned out not to be apart with the others.
pub(crate) fn expand<P: Print>(
    ordered: Vec<Ordered>,
    seen: &mut [Seen<P>],
    print_at: impl Fn(Place, &mut String) -> P + Sync,
) -> io::Result<()> {
    let print_at = &print_at;
    let share = ordered.len().div_ceil(seen.len()).max(1);
    let mut ordered = ordered.into_iter();
    std::thread::scope(|scope| {
        let threads: Vec<_> = seen
            .iter_mut()
            .map(|seen| {
                let share: Vec<_> = ordered.by_ref().take(share).collect();
                scope.spawn(move || {
                    let mut text = String::new();
                    for values in share {
                        let mut result = Ok(());
                        values.each(|place| {
                            if result.is_ok() {
                                result = seen.add(print_at(place, &mut text));
                            }
                        });
                        result?;
                    }
                    Ok(())
                })
            })
            .collect();
        threads
            .into_iter()
            .try_for_each(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
    })
}

/// How many different fingerprints there are.
pub(crate) fn count_distinct<P: Print>(seen: &[Seen<P>], threads: usize) -> io::Result<u64> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || -> io::Result<u64> {
        let mut all = Vec::new();
        let mut distinct = 0;
        loop {
            let group = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if group >= GROUPS {
                return Ok(distinct);
            }
            all.clear();
            seen.iter().try_for_each(|s| s.load(group, &mut all))?;
            all.sort_unstable();
            distinct += all.chunk_by(|a, b| a == b).count() as u64;
        }
    };
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        threads
            .into_iter()
            .map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .sum()
    })
}

/// A number as one without a sign, in the same order.
fn number_of(value: i64) -> u64 {
    value as u64 ^ (1 << 63)
}

fn whole(array: &ArrayRef) -> Result<ArrayRef, ArrowError> {
    // Dates and times are given as the number they are stored as.
    match array.data_type() {
        DataType::Date32 => cast(&cast(array, &DataType::Int32)?, &DataType::Int64),
        _ => cast(array, &DataType::Int64),
    }
}

/// The same bytes always have the same hash, and others hardly ever.
pub(crate) fn hash<T: std::hash::Hash + ?Sized>(value: &T) -> [u64; 2] {
    [0, 1].map(|seed| FixedState::with_seed(seed).hash_one(value))
}

/// Works one column into the keys so far. A null or empty value makes the key `None`.
fn add_column(
    array: &ArrayRef,
    keys: &mut [Option<[u64; 2]>],
    mix: impl Fn([u64; 2], [u64; 2]) -> [u64; 2],
) -> Result<(), ArrowError> {
    if let Some(plain) = plain_number(array.data_type()) {
        return add_column(&cast(array, &plain)?, keys, mix);
    }
    if let DataType::RunEndEncoded(_, values) = array.data_type() {
        return add_column(&cast(array, values.data_type())?, keys, mix);
    }
    let add = |key: &mut Option<[u64; 2]>, value: Option<[u64; 2]>| {
        *key = key.zip(value).map(|(key, value)| mix(key, value));
    };
    let bytes = |bytes: Option<&[u8]>| bytes.filter(|b| !b.is_empty()).map(hash::<[u8]>);
    let text = |text: Option<&str>| bytes(text.map(str::as_bytes));
    macro_rules! each {
        ($values:expr, $value:expr) => {
            keys.iter_mut()
                .zip($values)
                .for_each(|(key, value)| add(key, $value(value)))
        };
    }
    match array.data_type() {
        t if is_whole(t) => {
            let numbers = whole(array)?;
            let numbers = numbers.as_primitive::<Int64Type>();
            each!(numbers, |n: Option<i64>| n.map(|n| [number_of(n), 0]));
        }
        DataType::Float16 | DataType::Float32 | DataType::Float64 => {
            let numbers = cast(array, &DataType::Float64)?;
            each!(numbers.as_primitive::<Float64Type>(), |n: Option<f64>| {
                // NaN is what some tools have for a number that is missing. There is one zero.
                n.filter(|n| n.is_finite())
                    .map(|n| hash(&(n + 0.0).to_bits()))
            });
        }
        DataType::Utf8 => each!(array.as_string::<i32>(), text),
        DataType::LargeUtf8 => each!(array.as_string::<i64>(), text),
        DataType::Utf8View => each!(array.as_string_view(), text),
        DataType::Binary => each!(array.as_binary::<i32>(), bytes),
        DataType::LargeBinary => each!(array.as_binary::<i64>(), bytes),
        DataType::BinaryView => each!(array.as_binary_view(), bytes),
        _ => {
            // Anything else as text, which leaves the nulls out.
            let nulls = array.logical_nulls();
            let valid = |i: usize| nulls.as_ref().is_none_or(|nulls| nulls.is_valid(i));
            let mut texts = Vec::new();
            for_each_text(array.as_ref(), |value| texts.push(text(Some(value))))?;
            let mut texts = texts.into_iter();
            for (i, key) in keys.iter_mut().enumerate() {
                add(
                    key,
                    if valid(i) {
                        texts.next().flatten()
                    } else {
                        None
                    },
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        BinaryArray, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int64Array,
        RecordBatchIterator, StringArray,
    };

    use super::*;

    const PLENTY: usize = 1 << 30;

    fn check(columns: Vec<ArrayRef>, size: usize, budget: usize) -> KeyCheck {
        let names = ["a", "b", "c"];
        let batch = RecordBatch::try_from_iter(names.into_iter().zip(columns)).unwrap();
        let parts: Vec<_> = (0..batch.num_rows())
            .step_by(size)
            .map(|at| Ok(batch.slice(at, size.min(batch.num_rows() - at))))
            .collect();
        check_key(RecordBatchIterator::new(parts, batch.schema()), budget).unwrap()
    }

    fn ints(values: impl IntoIterator<Item = i64>) -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(values))
    }

    fn texts(values: impl IntoIterator<Item = String>) -> ArrayRef {
        Arc::new(StringArray::from_iter_values(values))
    }

    #[test]
    fn counts_repeats_in_any_order_and_with_no_memory() {
        let n = 100_000i64;
        for step in [1, 48_271, -1] {
            for again in [0, 1, 700] {
                let values = || {
                    (0..n)
                        .chain(0..again)
                        .map(move |i| (i * step).rem_euclid(n))
                };
                let columns: [Vec<ArrayRef>; 4] = [
                    vec![ints(values())],
                    vec![texts(values().map(|i| format!("ORD-{i:07}")))],
                    vec![texts(values().map(|i| format!("{i}@x")))],
                    vec![
                        ints(values().map(|i| i % 300)),
                        ints(values().map(|i| i / 300)),
                    ],
                ];
                for columns in columns {
                    for budget in [PLENTY, 0] {
                        let expected = KeyCheck {
                            rows: (n + again) as u64,
                            keys: n as u64,
                            duplicates: again as u64,
                            empty: 0,
                        };
                        assert_eq!(check(columns.clone(), 1_000, budget), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn a_missing_part_makes_a_key_empty() {
        let a: ArrayRef = Arc::new(StringArray::from(vec![
            Some("x"),
            Some(""),
            None,
            Some("x"),
        ]));
        let b: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), Some(1), Some(1), None]));
        let both = check(vec![a.clone(), b.clone()], 9, PLENTY);
        assert_eq!((both.keys, both.duplicates, both.empty), (1, 0, 3));
        assert!(!both.is_key());
        assert_eq!(check(vec![a], 9, PLENTY).duplicates, 1);
        assert_eq!(check(vec![b], 9, PLENTY).empty, 1);
    }

    #[test]
    fn parts_do_not_run_together() {
        let text = |values: [&str; 2]| texts(values.map(str::to_string));
        let apart = check(vec![text(["ab", "a"]), text(["c", "bc"])], 9, PLENTY);
        assert!(apart.is_key());
        let swapped = check(vec![ints([1, 2]), ints([2, 1])], 9, PLENTY);
        assert!(swapped.is_key());
    }

    #[test]
    fn every_type_can_be_a_key() {
        let decimals = Decimal128Array::from(vec![150, 150, 151]);
        let decimals = decimals.with_precision_and_scale(10, 2).unwrap();
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Float64Array::from(vec![0.0, -0.0, 1.0])),
            Arc::new(Date32Array::from(vec![1, 1, 2])),
            Arc::new(BooleanArray::from(vec![true, true, false])),
            Arc::new(BinaryArray::from(vec![
                b"\xff".as_slice(),
                b"\xff",
                b"\xfe",
            ])),
            Arc::new(decimals),
        ];
        for column in columns {
            let found = check(vec![column.clone()], 9, PLENTY);
            assert_eq!((found.keys, found.duplicates), (2, 1), "{column:?}");
        }
    }

    #[test]
    fn no_rows_is_no_key_and_an_error_ends_it() {
        assert!(!check(vec![ints([])], 9, PLENTY).is_key());
        let batch = RecordBatch::try_from_iter([("a", ints([1]))]).unwrap();
        let schema = batch.schema();
        let broken = ArrowError::ParseError("bad row".into());
        let parts = vec![Ok(batch), Err(broken)];
        let error = check_key(RecordBatchIterator::new(parts, schema), PLENTY).unwrap_err();
        assert!(error.to_string().contains("bad row"));
    }
}
