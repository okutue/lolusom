//! Whether the other columns stay the same for each key: has a customer one city on all rows?
//!
//! For each key and column, only a hash of the first value is kept, and whether another came. That is the
//! same in any order of the rows. If it does not fit in memory, it is put in a temporary file, and what is
//! known of the same key is put together in the end.

use std::hash::BuildHasher;
use std::io;
use std::sync::Mutex;

use arrow::array::{ArrayRef, RecordBatch, RecordBatchReader};
use arrow::error::ArrowError;
use foldhash::quality::FixedState;
use hashbrown::HashMap;
use lolusom_profile::key::prints;

use crate::groups::{self, GROUPS, Texts, for_groups};
use crate::names::Names;
use crate::spill::{Piece, Spill};
use crate::{CheckError, places, plural};

/// How many keys to show for a column.
const EXAMPLES: usize = 5;

/// What was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Details {
    pub rows: u64,
    /// Rows where a part of the key is null, empty, NaN or infinite. They are left out of all else.
    pub empty: u64,
    pub keys: u64,
    /// Keys on more than one row.
    pub repeated: u64,
    pub columns: Vec<Detail>,
    /// The columns were named, so each has to be checked.
    pub are_named: bool,
}

/// One column. All counts are of keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Detail {
    pub name: String,
    /// Keys with a value on two rows or more. Of the others, nothing can be said.
    pub compared: u64,
    /// Keys with more than one value.
    pub varying: u64,
    /// Keys with a value on one row and none on another.
    pub partly_empty: u64,
    /// Some keys with more than one value, each as the text of its parts.
    pub examples: Vec<Vec<String>>,
}

/// What may be before it is a problem.
#[derive(Debug, Clone, Copy, Default)]
pub struct Limits {
    /// Keys, for each column.
    pub varying: u64,
    /// Keys, for each column. None if it does not matter.
    pub partly_empty: Option<u64>,
    /// Rows.
    pub empty: u64,
}

impl Details {
    /// What is past the limits, in words.
    pub fn problems(&self, limits: &Limits) -> Vec<String> {
        let mut problems = Vec::new();
        if self.rows == 0 {
            problems.push("there are no rows, so nothing was checked".to_string());
        } else if self.keys == 0 {
            problems.push("no row has a complete key, so nothing was checked".to_string());
        } else if self.columns.iter().all(|column| column.compared == 0) {
            problems.push(
                "no key has two values to compare, so nothing was checked: is the key unique?"
                    .to_string(),
            );
        }
        // If nothing was, that is said once.
        let was_checked = problems.is_empty();
        for column in &self.columns {
            if self.are_named && column.compared == 0 && was_checked {
                let name = &column.name;
                problems.push(format!(
                    "{name}: no key has two values to compare, so it was not checked"
                ));
            }
            if column.varying > limits.varying {
                let keys = plural(column.varying, "key has", "keys have");
                let examples = column.examples.iter().take(3).map(|key| key.join(" + "));
                let examples = examples.collect::<Vec<_>>().join(", ");
                let more = match column.varying {
                    0..=3 => String::new(),
                    n => format!(" and {} more", n - 3),
                };
                let name = &column.name;
                problems.push(format!(
                    "{name}: {keys} more than one value: {examples}{more}"
                ));
            }
            if limits
                .partly_empty
                .is_some_and(|most| column.partly_empty > most)
            {
                let keys = plural(column.partly_empty, "key has", "keys have");
                problems.push(format!("{}: {keys} a value on some rows only", column.name));
            }
        }
        if self.empty > limits.empty {
            let rows = plural(self.empty, "row has", "rows have");
            problems.push(format!("{rows} no complete key"));
        }
        problems
    }

    pub fn summary(&self) -> String {
        let mut lines = vec![format!(
            "{}, {}, {} on more than one row",
            plural(self.rows, "row", "rows"),
            plural(self.keys, "key", "keys"),
            self.repeated
        )];
        if self.empty > 0 {
            let rows = plural(self.empty, "row has", "rows have");
            let are = if self.empty == 1 { "is" } else { "are" };
            lines.push(format!("{rows} no complete key, and {are} left out"));
        }
        let names = |is: &dyn Fn(&Detail) -> bool| {
            let names = self.columns.iter().filter(|column| is(column));
            names
                .map(|column| column.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        for column in self.columns.iter().filter(|column| column.varying > 0) {
            let share = 100.0 * column.varying as f64 / column.compared as f64;
            let mut line = format!(
                "{}: {} of {} {} more than one value ({share:.1}%)",
                column.name,
                column.varying,
                plural(column.compared, "key", "keys"),
                if column.varying == 1 { "has" } else { "have" },
            );
            if column.partly_empty > 0 {
                line += &format!(", {} a value on some rows only", column.partly_empty);
            }
            lines.push(line);
        }
        let same = names(&|column| column.varying == 0 && column.compared > 0);
        if !same.is_empty() {
            lines.push(format!("the same for each key: {same}"));
        }
        let unknown = names(&|column| column.compared == 0);
        if !unknown.is_empty() {
            lines.push(format!("not checked, as no key has two values: {unknown}"));
        }
        lines.join("\n")
    }
}

/// A second value came.
const AGAIN: u8 = 1;
/// And it was another.
const VARIES: u8 = 2;
/// There was a row without a value.
const EMPTY: u8 = 4;

/// The keys of one group.
#[derive(Default)]
struct Group {
    /// Where each key is in the lists below.
    index: HashMap<u128, u32, FixedState>,
    /// On more than one row.
    repeated: Vec<bool>,
    /// For each key and column, the hash of the first value. Zero is for none.
    first: Vec<u64>,
    flags: Vec<u8>,
    names: Names,
    spilled: Vec<Piece>,
}

impl groups::Group for Group {
    fn size(&self) -> usize {
        self.index.len() * 40 + self.first.len() * 9 + self.names.size()
    }

    fn spill(&mut self, spill: &mut Spill) -> io::Result<()> {
        if self.index.is_empty() {
            return Ok(());
        }
        let columns = self.first.len() / self.index.len();
        let mut bytes = Vec::with_capacity(self.index.len() * (17 + 9 * columns));
        for (key, &at) in &self.index {
            let at = at as usize;
            let places = at * columns..(at + 1) * columns;
            bytes.extend(key.to_le_bytes());
            bytes.push(self.repeated[at].into());
            let hashes = self.first[places.clone()].iter();
            bytes.extend(hashes.flat_map(|hash| hash.to_le_bytes()));
            bytes.extend(&self.flags[places]);
        }
        self.spilled.push(spill.write(&bytes)?);
        self.names.spill(spill)?;
        self.forget();
        Ok(())
    }
}

impl Group {
    /// All but the names.
    fn forget(&mut self) {
        self.index = HashMap::default();
        (self.repeated, self.first, self.flags) = Default::default();
    }

    /// Takes in a row, or what is known of a key. True if the key is new here.
    fn add(
        &mut self,
        key: u128,
        repeated: bool,
        first: &[u64],
        flags: impl Fn(usize) -> u8,
    ) -> bool {
        let next = self.repeated.len() as u32;
        let at = *self.index.entry(key).or_insert(next) as usize;
        let columns = first.len();
        if at == next as usize {
            self.repeated.push(repeated);
            self.first.extend(first);
            self.flags.extend((0..columns).map(flags));
            return true;
        }
        self.repeated[at] = true;
        let places = at * columns..(at + 1) * columns;
        let known = self.first[places.clone()]
            .iter_mut()
            .zip(&mut self.flags[places]);
        for (column, ((known, known_flags), &first)) in known.zip(first).enumerate() {
            *known_flags |= flags(column);
            if *known == 0 {
                *known = first;
            } else if first != 0 {
                *known_flags |= if *known == first {
                    AGAIN
                } else {
                    AGAIN | VARIES
                };
            }
        }
        false
    }

    /// Takes in what is in the file.
    fn load(&mut self, columns: usize, spill: &Spill) -> io::Result<()> {
        let mut first = vec![0; columns];
        for piece in std::mem::take(&mut self.spilled) {
            let bytes = spill.read(piece)?;
            for record in bytes.chunks_exact(17 + 9 * columns) {
                let (key, rest) = record.split_first_chunk::<16>().expect("a whole record");
                let (hashes, flags) = rest[1..].split_at(8 * columns);
                for (hash, bytes) in first.iter_mut().zip(hashes.as_chunks::<8>().0) {
                    *hash = u64::from_le_bytes(*bytes);
                }
                self.add(u128::from_le_bytes(*key), rest[0] == 1, &first, |i| {
                    flags[i]
                });
            }
        }
        Ok(())
    }
}

/// Rows with their keys, and a hash of each value.
struct Ready {
    /// The key of each row, and its group.
    keys: Vec<Option<(u128, usize)>>,
    /// Row by row. Zero is for none.
    values: Vec<u64>,
    columns: usize,
    texts: Texts,
}

impl Ready {
    fn new(batch: RecordBatch, key: &[usize], columns: &[usize]) -> Result<Self, ArrowError> {
        let rows = batch.num_rows();
        let mut found = Vec::new();
        let parts: Vec<ArrayRef> = key.iter().map(|&at| batch.column(at).clone()).collect();
        prints(&parts, rows, &mut found)?;
        let keys = found
            .iter()
            .map(|key| key.map(|key| (joined(key), group_of(joined(key)))));
        let keys = keys.collect();
        let mut values = vec![0; rows * columns.len()];
        let hasher = FixedState::with_seed(3);
        for (place, &at) in columns.iter().enumerate() {
            prints(std::slice::from_ref(batch.column(at)), rows, &mut found)?;
            for (row, value) in found.iter().enumerate() {
                if let Some(value) = value {
                    values[row * columns.len() + place] = hasher.hash_one(value).max(1);
                }
            }
        }
        Ok(Ready {
            keys,
            values,
            columns: columns.len(),
            texts: Texts::new(batch, key),
        })
    }
}

impl groups::Ready for Ready {
    type Group = Group;

    fn group(&self, row: usize) -> Option<usize> {
        self.keys[row].map(|(_, group)| group)
    }

    fn add(&self, row: usize, group: &mut Group) -> Result<(), String> {
        let Some((key, _)) = self.keys[row] else {
            return Ok(());
        };
        let values = &self.values[row * self.columns..(row + 1) * self.columns];
        let is_new = group.add(
            key,
            false,
            values,
            |i| if values[i] == 0 { EMPTY } else { 0 },
        );
        if is_new {
            group.names.add(key, self.texts.get()?, row);
        }
        Ok(())
    }
}

/// The group of a key.
fn group_of(key: u128) -> usize {
    // It can be a plain number.
    let hash = FixedState::with_seed(7).hash_one(key);
    (hash >> 40) as usize % GROUPS
}

fn joined([a, b]: [u64; 2]) -> u128 {
    u128::from(a) << 64 | u128::from(b)
}

/// Looks through all rows. `columns` are those to check, or all but the key and what is to be ignored.
/// About `budget` bytes are kept in memory.
pub fn check(
    mut reader: impl RecordBatchReader,
    key: &[String],
    columns: Option<&[String]>,
    ignore: &[String],
    budget: usize,
) -> Result<Details, CheckError> {
    let schema = reader.schema();
    let key = places(&schema, key, "key")?;
    if key.is_empty() {
        return Err(CheckError::Other(
            "key must name at least one column".into(),
        ));
    }
    let ignored = places(&schema, ignore, "ignore")?;
    let are_named = columns.is_some();
    let columns = match columns {
        Some(columns) => places(&schema, columns, "columns")?,
        None => (0..schema.fields().len()).collect(),
    };
    let columns: Vec<usize> = columns
        .into_iter()
        .filter(|at| !key.contains(at) && !ignored.contains(at))
        .collect();
    if columns.is_empty() {
        return Err(CheckError::Other(
            "there is no column to check but the key".into(),
        ));
    }
    let wide = columns.len();
    let make = |batch| Ok(Ready::new(batch, &key, &columns)?);
    let mut all = groups::read(&mut reader, wide, budget, make)?;
    let found = {
        let groups: Vec<_> = all.groups.iter_mut().map(Mutex::new).collect();
        for_groups(|at| {
            let mut group = groups[at].lock().expect("no thread panicked");
            group.load(wide, &all.spill)?;
            let counts = count(&group, wide);
            // Only the names are needed from here on.
            group.forget();
            Ok(counts)
        })?
    };
    let mut total = Counts::new(wide);
    found.into_iter().for_each(|counts| total.add(counts));
    let mut details = Vec::with_capacity(wide);
    for (place, &at) in columns.iter().enumerate() {
        let mut examples = Vec::new();
        for &key in &total.examples[place] {
            examples.extend(all.groups[group_of(key)].names.find(&all.spill, key)?);
        }
        let [compared, varying, partly_empty] = total.columns[place];
        details.push(Detail {
            name: schema.field(at).name().clone(),
            compared,
            varying,
            partly_empty,
            examples,
        });
    }
    Ok(Details {
        rows: all.rows,
        empty: all.empty,
        keys: total.keys,
        repeated: total.repeated,
        columns: details,
        are_named,
    })
}

struct Counts {
    keys: u64,
    repeated: u64,
    /// `compared`, `varying` and `partly_empty`, for each column.
    columns: Vec<[u64; 3]>,
    /// The varying keys with the lowest numbers: some of them, but always the same.
    examples: Vec<Vec<u128>>,
}

impl Counts {
    fn new(columns: usize) -> Self {
        Counts {
            keys: 0,
            repeated: 0,
            columns: vec![[0; 3]; columns],
            examples: vec![Vec::new(); columns],
        }
    }

    fn add(&mut self, other: Counts) {
        self.keys += other.keys;
        self.repeated += other.repeated;
        for (all, more) in self.columns.iter_mut().zip(other.columns) {
            (0..3).for_each(|i| all[i] += more[i]);
        }
        for (all, more) in self.examples.iter_mut().zip(other.examples) {
            all.extend(more);
            all.sort_unstable();
            all.truncate(EXAMPLES);
        }
    }
}

fn count(group: &Group, columns: usize) -> Counts {
    let mut counts = Counts::new(columns);
    counts.keys = group.index.len() as u64;
    counts.repeated = group.repeated.iter().filter(|&&repeated| repeated).count() as u64;
    for (&key, &at) in &group.index {
        let places = at as usize * columns..(at as usize + 1) * columns;
        let known = group.first[places.clone()].iter().zip(&group.flags[places]);
        for (column, (&first, &flags)) in known.enumerate() {
            let found = &mut counts.columns[column];
            found[0] += u64::from(flags & AGAIN != 0);
            found[2] += u64::from(first != 0 && flags & EMPTY != 0);
            if flags & VARIES != 0 {
                found[1] += 1;
                let examples = &mut counts.examples[column];
                if examples.len() < EXAMPLES || key < examples[EXAMPLES - 1] {
                    let place = examples.partition_point(|&other| other < key);
                    examples.insert(place, key);
                    examples.truncate(EXAMPLES);
                }
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Int64Array, RecordBatchIterator, StringArray};

    use super::*;

    fn reader(rows: &[(Option<i64>, Option<&str>)], size: usize) -> impl RecordBatchReader + use<> {
        let ids: Int64Array = rows.iter().map(|row| row.0).collect();
        let values: StringArray = rows.iter().map(|row| row.1).collect();
        let columns: [(&str, ArrayRef, bool); 2] = [
            ("id", Arc::new(ids), true),
            ("city", Arc::new(values), true),
        ];
        let batch = RecordBatch::try_from_iter_with_nullable(columns).unwrap();
        let starts = (0..batch.num_rows()).step_by(size);
        let parts: Vec<_> = starts
            .map(|at| Ok(batch.slice(at, size.min(batch.num_rows() - at))))
            .collect();
        RecordBatchIterator::new(parts, batch.schema())
    }

    fn check_all(rows: &[(Option<i64>, Option<&str>)], size: usize, budget: usize) -> Details {
        check(reader(rows, size), &["id".into()], None, &[], budget).unwrap()
    }

    /// `compared`, `varying` and `partly_empty` of one key with these values, in any order.
    fn counts(values: &[Option<&str>]) -> [u64; 3] {
        let rows: Vec<_> = values.iter().map(|value| (Some(1), *value)).collect();
        let back: Vec<_> = rows.iter().rev().copied().collect();
        let found = check_all(&rows, 100, usize::MAX);
        assert_eq!(found, check_all(&back, 1, 0), "{values:?}");
        let column = &found.columns[0];
        [column.compared, column.varying, column.partly_empty]
    }

    #[test]
    fn a_value_can_stay_vary_or_be_missing() {
        let (a, b, none) = (Some("A"), Some("B"), None);
        assert_eq!(counts(&[a]), [0, 0, 0]);
        assert_eq!(counts(&[a, a]), [1, 0, 0]);
        assert_eq!(counts(&[a, b]), [1, 1, 0]);
        assert_eq!(counts(&[a, b, a]), [1, 1, 0]);
        assert_eq!(counts(&[a, none]), [0, 0, 1]);
        assert_eq!(counts(&[none, a, a]), [1, 0, 1]);
        assert_eq!(counts(&[a, Some(""), b]), [1, 1, 1]);
        assert_eq!(counts(&[none, none]), [0, 0, 0]);
        assert_eq!(counts(&[Some("Oslo"), Some("oslo ")]), [1, 1, 0]);
        assert_eq!(counts(&[Some("1"), Some("1.0")]), [1, 1, 0]);
    }

    #[test]
    fn the_same_with_and_without_a_temporary_file() {
        let cities = ["Oslo", "Bergen", "Molde"];
        let n = 60_000i64;
        let rows: Vec<_> = (0..n)
            .map(|i| {
                let id = i * 7919 % 9_001;
                // Every 100th key has another city on its last rows.
                let moved = id % 100 == 0 && i > n / 2;
                let city = cities[(id % 3) as usize + usize::from(moved && id % 3 < 2)];
                ((id != 5).then_some(id), (i % 11 != 0).then_some(city))
            })
            .collect();
        let whole = check_all(&rows, 8192, usize::MAX);
        assert_eq!(
            (whole.rows, whole.keys, whole.repeated),
            (n as u64, 9_000, 9_000)
        );
        assert_eq!(
            whole.empty,
            rows.iter().filter(|row| row.0.is_none()).count() as u64
        );
        let column = &whole.columns[0];
        assert_eq!((column.compared, column.varying), (9_000, 61));
        assert_eq!(column.examples.len(), 5);
        assert!(
            column
                .examples
                .iter()
                .all(|key| key[0].parse::<i64>().unwrap() % 100 == 0)
        );
        for (size, budget) in [(500, 0), (8192, 200_000), (100_000, 0)] {
            assert_eq!(check_all(&rows, size, budget), whole, "{size} {budget}");
        }
        let mut one = reader(&rows, 500);
        let make = |batch| Ok(Ready::new(batch, &[0], &[1])?);
        assert!(groups::read(&mut one, 1, 0, make).unwrap().spill.length() > 0);
    }

    #[test]
    fn problems_are_those_past_the_limits() {
        let rows = [
            (Some(1), Some("Oslo")),
            (Some(1), Some("Bergen")),
            (Some(2), Some("Oslo")),
            (Some(2), None),
            (None, Some("Oslo")),
        ];
        let found = check_all(&rows, 10, usize::MAX);
        let limits = Limits::default();
        assert_eq!(
            found.problems(&limits),
            [
                "city: 1 key has more than one value: 1",
                "1 row has no complete key"
            ]
        );
        let limits = Limits {
            varying: 1,
            partly_empty: Some(0),
            empty: 1,
        };
        assert_eq!(
            found.problems(&limits),
            ["city: 1 key has a value on some rows only"]
        );
        assert!(
            found
                .summary()
                .contains("city: 1 of 1 key has more than one value (100.0%), 1 a value")
        );
        let nothing = check_all(&rows[..1], 10, usize::MAX);
        assert!(nothing.problems(&limits)[0].contains("is the key unique?"));
        assert!(check_all(&[], 10, 0).problems(&limits)[0].contains("no rows"));
    }

    #[test]
    fn wrong_names_are_errors() {
        let rows = [(Some(1), Some("x"))];
        let error = |key: &[&str], columns: Option<&[&str]>, ignore: &[&str]| {
            let names = |names: &[&str]| {
                names
                    .iter()
                    .map(|name| name.to_string())
                    .collect::<Vec<_>>()
            };
            let columns = columns.map(names);
            let found = check(
                reader(&rows, 9),
                &names(key),
                columns.as_deref(),
                &names(ignore),
                0,
            );
            found.unwrap_err().to_string()
        };
        assert_eq!(
            error(&["ID"], None, &[]),
            "column \"ID\" is not in the data"
        );
        assert_eq!(
            error(&["id"], Some(&["town"]), &[]),
            "column \"town\" is not in the data"
        );
        assert_eq!(
            error(&["id", "id"], None, &[]),
            "column \"id\" is in key twice"
        );
        assert!(error(&["id"], None, &["city"]).contains("no column to check"));
        assert!(error(&[], None, &[]).contains("at least one column"));
    }
}
