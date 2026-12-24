//! Comparing vectors, such as embeddings, by key: which are missing, and which have changed.
//!
//! It works in the same two passes as comparing keys: [`collect_vectors`] splits each side
//! into groups by the hash of the key, spilling to a temporary file past a memory budget,
//! and [`compare_vectors`] then matches the sides group by group.
//!
//! Two vectors are compared by the cosine of the angle between them: 1 for the same
//! direction, 0 for unrelated, -1 for opposite. Their lengths do not matter to it.

use std::collections::BTreeMap;
use std::path::Path;

use arrow::array::{Array, ArrayRef, AsArray, RecordBatchReader};
use arrow::compute::{CastOptions, cast, cast_with_options};
use arrow::datatypes::{DataType, Field, Float32Type};
use hashbrown::HashTable;
use hashbrown::hash_table::Entry;

use crate::matching::in_groups;
use crate::store::{NO_DAY, Store, hash};
use crate::{Key, KeydiffError, SideCounts, decode, encode, index_of, key, key_indexes};

/// How far from 1 the length of a vector can be and still count as normalized.
const NORMALIZED: f64 = 1e-3;

/// What the vectors of one side are like.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VectorStats {
    /// Rows without a vector: null, or an empty list.
    pub missing: usize,
    /// How many vectors there are of each number of dimensions. More than one is a mistake
    /// in nearly every case.
    pub dimensions: BTreeMap<usize, usize>,
    /// Vectors of only zeros, which have no direction and so match nothing.
    pub zero: usize,
    /// Vectors with a null, a NaN or an infinity in them.
    pub invalid: usize,
    /// Vectors with a length of 1, as many embedding models give.
    pub normalized: usize,
    /// The sum of all usable vectors of each number of dimensions.
    sums: BTreeMap<usize, Vec<f64>>,
}

impl VectorStats {
    fn note(&mut self, vector: &[f32]) {
        if vector.is_empty() {
            self.missing += 1;
            return;
        }
        *self.dimensions.entry(vector.len()).or_default() += 1;
        let length = dot(vector, vector).sqrt();
        if !length.is_finite() {
            self.invalid += 1;
            return;
        }
        if length == 0.0 {
            self.zero += 1;
            return;
        }
        if (length - 1.0).abs() < NORMALIZED {
            self.normalized += 1;
        }
        let sum = self
            .sums
            .entry(vector.len())
            .or_insert_with(|| vec![0.0; vector.len()]);
        for (sum, &x) in sum.iter_mut().zip(vector) {
            *sum += f64::from(x);
        }
    }

    /// How alike the averages of two sets of vectors are, as a cosine. Well below 1 means the
    /// set as a whole has shifted, as after a change of model. `None` unless both sides have
    /// vectors of one and the same number of dimensions.
    pub fn centroid_similarity(&self, other: &VectorStats) -> Option<f64> {
        let only = |stats: &VectorStats| {
            let mut sums = stats.sums.values();
            sums.next().filter(|_| sums.next().is_none()).cloned()
        };
        let (a, b) = (only(self)?, only(other)?);
        if a.len() != b.len() {
            return None;
        }
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let cosine = dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt();
        cosine.is_finite().then(|| cosine.clamp(-1.0, 1.0))
    }
}

/// Describes the vectors of one column, without needing a key.
pub fn profile_vectors(
    reader: impl RecordBatchReader,
    column: &str,
) -> Result<(usize, VectorStats), KeydiffError> {
    let index = index_of(&reader.schema(), column)?;
    let mut stats = VectorStats::default();
    let mut rows = 0;
    for batch in reader {
        let batch = batch?;
        rows += batch.num_rows();
        Vectors::read(batch.column(index), column)?.for_each(|_, vector| {
            stats.note(vector);
            Ok(())
        })?;
    }
    Ok((rows, stats))
}

/// The vectors read from one side, repeats included, ready to compare.
#[derive(Debug)]
pub struct KeyedVectors {
    /// The names of the key columns.
    pub columns: Vec<String>,
    /// Rows read.
    pub rows: usize,
    /// Rows where any part of the key was null or empty.
    pub empty: usize,
    /// What the vectors are like.
    pub stats: VectorStats,
    store: Store,
}

/// Reads every batch and collects the vectors of one column with their keys, holding at most
/// about `budget` bytes in memory and the rest in a temporary file.
///
/// `key` names the key columns; empty means the first column. A vector is a list of numbers,
/// or text such as `[0.1, 0.2]`, which is how CSV files, JSON and most databases give them.
pub fn collect_vectors(
    reader: impl RecordBatchReader,
    key: &[String],
    column: &str,
    budget: usize,
) -> Result<KeyedVectors, KeydiffError> {
    let schema = reader.schema();
    let key_indexes = key_indexes(&schema, key)?;
    let vector_index = index_of(&schema, column)?;

    let mut store = Store::new(budget);
    let mut stats = VectorStats::default();
    let mut rows = 0;
    let mut empty = 0;
    let mut key = Vec::new();
    let mut record = Vec::new();
    for batch in reader {
        let batch = batch?;
        rows += batch.num_rows();
        let arrays = key_indexes
            .iter()
            .map(|&i| key::id(batch.column(i)))
            .collect::<Result<Vec<_>, _>>()?;
        let parts: Vec<_> = arrays.iter().map(|a| a.as_string::<i32>()).collect();

        Vectors::read(batch.column(vector_index), column)?.for_each(|row, vector| {
            stats.note(vector);
            if parts
                .iter()
                .any(|p| p.is_null(row) || p.value(row).is_empty())
            {
                empty += 1;
                return Ok(());
            }
            key.clear();
            encode(parts.iter().map(|p| p.value(row)), &mut key);
            // The key's length, the key, then the numbers.
            record.clear();
            record.extend_from_slice(&(key.len() as u64).to_le_bytes());
            record.extend_from_slice(&key);
            for x in vector {
                record.extend_from_slice(&x.to_le_bytes());
            }
            store.push_by(hash(&key), &record, NO_DAY)?;
            Ok(())
        })?;
    }

    Ok(KeyedVectors {
        columns: key_indexes
            .into_iter()
            .map(|i| schema.field(i).name().clone())
            .collect(),
        rows,
        empty,
        stats,
        store,
    })
}

/// The reverse of how [`collect_vectors`] packs a record. The numbers go into `vector`.
fn unpack<'a>(record: &'a [u8], vector: &mut Vec<f32>) -> &'a [u8] {
    let (length, rest) = record.split_first_chunk::<8>().expect("a whole record");
    let (key, numbers) = rest.split_at(u64::from_le_bytes(*length) as usize);
    vector.clear();
    vector.extend(
        numbers
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes)),
    );
    key
}

/// A column of vectors.
enum Vectors {
    /// Lists of 32-bit numbers, all in one array.
    Lists(ArrayRef),
    Text(ArrayRef, String),
}

impl Vectors {
    fn read(array: &ArrayRef, column: &str) -> Result<Vectors, KeydiffError> {
        let not_vectors = || KeydiffError::NotVectors {
            column: column.to_string(),
            data_type: array.data_type().to_string(),
        };
        match array.data_type() {
            DataType::List(item) | DataType::LargeList(item) | DataType::FixedSizeList(item, _) => {
                if !item.data_type().is_numeric() && *item.data_type() != DataType::Null {
                    return Err(not_vectors());
                }
                let item = Field::new("item", DataType::Float32, true);
                let strict = CastOptions {
                    safe: false,
                    ..Default::default()
                };
                let lists = cast_with_options(array, &DataType::LargeList(item.into()), &strict)?;
                Ok(Vectors::Lists(lists))
            }
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
                let text = cast(array, &DataType::LargeUtf8)?;
                Ok(Vectors::Text(text, column.to_string()))
            }
            // No row has one.
            DataType::Null => {
                let text = cast(array, &DataType::LargeUtf8)?;
                Ok(Vectors::Text(text, column.to_string()))
            }
            _ => Err(not_vectors()),
        }
    }

    /// Calls `f` with each row and its vector, which is empty where there is none.
    fn for_each(
        &self,
        mut f: impl FnMut(usize, &[f32]) -> Result<(), KeydiffError>,
    ) -> Result<(), KeydiffError> {
        match self {
            Vectors::Lists(lists) => {
                let lists = lists.as_list::<i64>();
                let numbers = lists.values().as_primitive::<Float32Type>();
                let mut patched = Vec::new();
                for (row, ends) in lists.value_offsets().windows(2).enumerate() {
                    let range = ends[0] as usize..ends[1] as usize;
                    if lists.is_null(row) {
                        f(row, &[])?;
                    } else if numbers.null_count() == 0 {
                        f(row, &numbers.values()[range])?;
                    } else {
                        // A null inside a vector makes it unusable, as NaN does.
                        patched.clear();
                        patched.extend(range.map(|i| {
                            if numbers.is_null(i) {
                                f32::NAN
                            } else {
                                numbers.value(i)
                            }
                        }));
                        f(row, &patched)?;
                    }
                }
            }
            Vectors::Text(text, column) => {
                let mut vector = Vec::new();
                for (row, value) in text.as_string::<i64>().iter().enumerate() {
                    vector.clear();
                    let value = value.unwrap_or_default().trim();
                    if !value.is_empty() {
                        parse(value, &mut vector).ok_or_else(|| KeydiffError::BadVector {
                            column: column.clone(),
                            value: value.chars().take(60).collect(),
                        })?;
                    }
                    f(row, &vector)?;
                }
            }
        }
        Ok(())
    }
}

/// Numbers in square brackets with commas between: `[0.1, -2e-3]`.
fn parse(text: &str, vector: &mut Vec<f32>) -> Option<()> {
    let inside = text.strip_prefix('[')?.strip_suffix(']')?.trim();
    if inside.is_empty() {
        return Some(());
    }
    for number in inside.split(',') {
        vector.push(match number.trim() {
            "null" => f32::NAN,
            number => number.parse().ok()?,
        });
    }
    Some(())
}

/// The sum of the products. In eight parts, which the compiler can work on at once, and in
/// 64 bits, since thousands of small errors add up.
fn dot(a: &[f32], b: &[f32]) -> f64 {
    let (a_parts, a_rest) = a.as_chunks::<8>();
    let (b_parts, b_rest) = b.as_chunks::<8>();
    let mut sums = [0.0; 8];
    for (a, b) in a_parts.iter().zip(b_parts) {
        for i in 0..8 {
            sums[i] += f64::from(a[i]) * f64::from(b[i]);
        }
    }
    let rest = a_rest.iter().zip(b_rest);
    let rest: f64 = rest.map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
    sums.iter().sum::<f64>() + rest
}

/// Why the vectors of a key count as different.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Reason {
    /// Only one side has a vector.
    Missing,
    /// They have different numbers of dimensions.
    Dimensions,
    /// One is all zeros, or has a value that is not a number.
    Invalid,
    /// They are less alike than the threshold.
    Changed,
}

impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Reason::Missing => "missing",
            Reason::Dimensions => "dimensions",
            Reason::Invalid => "invalid",
            Reason::Changed => "changed",
        }
    }
}

/// A key whose vectors differ.
#[derive(Debug, Clone, PartialEq)]
pub struct Different {
    pub key: Key,
    pub reason: Reason,
    /// The cosine, if there is one: only for [`Reason::Changed`].
    pub similarity: Option<f64>,
}

/// The result of comparing two sets of vectors.
#[derive(Debug, Default)]
pub struct VectorDiff {
    pub source: SideCounts,
    pub target: SideCounts,
    /// Keys only in the source, sorted.
    pub only_source: Vec<Key>,
    /// Keys only in the target, sorted.
    pub only_target: Vec<Key>,
    /// How many keys are in both.
    pub both: usize,
    /// Of `both`, how many have exactly the same vector.
    pub identical: usize,
    /// Of `both`, those whose vectors differ. By reason, then the least alike first.
    pub different: Vec<Different>,
    /// The average cosine over the keys in both that have one.
    pub mean_similarity: Option<f64>,
    /// See [`VectorStats::centroid_similarity`].
    pub centroid_similarity: Option<f64>,
}

/// Compares the vectors of the keys in both sides. Those with a cosine below `threshold`
/// count as different. Of a key that is repeated on a side, the first row counts.
pub fn compare_vectors(
    source: &KeyedVectors,
    target: &KeyedVectors,
    threshold: f64,
) -> Result<VectorDiff, KeydiffError> {
    // A vector is much more work than a key, so even a few are worth sharing out.
    let small = source.rows + target.rows < 1_000;
    let tallies = in_groups(small, |group, tally: &mut Tally| {
        compare_group(group, source, target, threshold, tally)
    })?;

    let mut diff = VectorDiff::default();
    let (mut source_keys, mut target_keys, mut sum, mut summed) = (0, 0, 0.0, 0);
    for tally in tallies {
        source_keys += tally.source_keys;
        target_keys += tally.target_keys;
        sum += tally.sum;
        summed += tally.summed;
        diff.both += tally.both;
        diff.identical += tally.identical;
        diff.only_source.extend(tally.only_source);
        diff.only_target.extend(tally.only_target);
        diff.different.extend(tally.different);
    }
    diff.only_source.sort_unstable();
    diff.only_target.sort_unstable();
    diff.different.sort_unstable_by(|a, b| {
        let similarity = |d: &Different| d.similarity.unwrap_or_default();
        a.reason
            .cmp(&b.reason)
            .then(similarity(a).total_cmp(&similarity(b)))
            .then_with(|| a.key.cmp(&b.key))
    });

    let counts = |side: &KeyedVectors, keys| SideCounts {
        rows: side.rows,
        keys,
        duplicates: side.rows - side.empty - keys,
        empty: side.empty,
    };
    diff.source = counts(source, source_keys);
    diff.target = counts(target, target_keys);
    diff.mean_similarity = (summed > 0).then_some(sum / summed as f64);
    diff.centroid_similarity = source.stats.centroid_similarity(&target.stats);
    Ok(diff)
}

#[derive(Default)]
struct Tally {
    source_keys: usize,
    target_keys: usize,
    only_source: Vec<Key>,
    only_target: Vec<Key>,
    both: usize,
    identical: usize,
    different: Vec<Different>,
    /// The sum of the cosines, and how many there are.
    sum: f64,
    summed: usize,
}

/// One key of a group.
struct Found {
    /// Where its bytes are.
    key: std::ops::Range<usize>,
    /// Where its vector in the source is.
    vector: std::ops::Range<usize>,
    in_source: bool,
    in_target: bool,
}

/// Holds the source's vectors of one group, and goes through the target's one at a time.
fn compare_group(
    group: usize,
    source: &KeyedVectors,
    target: &KeyedVectors,
    threshold: f64,
    tally: &mut Tally,
) -> Result<(), KeydiffError> {
    let mut keys: Vec<u8> = Vec::new();
    let mut numbers: Vec<f32> = Vec::new();
    let mut found: Vec<Found> = Vec::new();
    // Positions in `found`, looked up by the hash of the key there.
    let mut table: HashTable<usize> = HashTable::new();
    let mut vector = Vec::new();

    source.store.for_each(group, |record, _| {
        let key = unpack(record, &mut vector);
        let index = find(&mut table, &mut found, &mut keys, key);
        if !found[index].in_source {
            let start = numbers.len();
            numbers.extend_from_slice(&vector);
            found[index].vector = start..numbers.len();
            found[index].in_source = true;
            tally.source_keys += 1;
        }
    })?;

    target.store.for_each(group, |record, _| {
        let key = unpack(record, &mut vector);
        let index = find(&mut table, &mut found, &mut keys, key);
        if std::mem::replace(&mut found[index].in_target, true) {
            return;
        }
        tally.target_keys += 1;
        if !found[index].in_source {
            tally.only_target.push(decode(key, target.columns.len()));
            return;
        }
        tally.both += 1;
        let ours = &numbers[found[index].vector.clone()];
        let (reason, similarity) = match alike(ours, &vector) {
            Alike::Identical => {
                tally.identical += 1;
                tally.sum += 1.0;
                tally.summed += 1;
                return;
            }
            Alike::Cosine(cosine) => {
                tally.sum += cosine;
                tally.summed += 1;
                if cosine >= threshold {
                    return;
                }
                (Reason::Changed, Some(cosine))
            }
            Alike::Not(reason) => (reason, None),
        };
        tally.different.push(Different {
            key: decode(key, source.columns.len()),
            reason,
            similarity,
        });
    })?;

    for found in &found {
        if !found.in_target {
            let key = decode(&keys[found.key.clone()], source.columns.len());
            tally.only_source.push(key);
        }
    }
    Ok(())
}

/// The position of this key, added if it is new.
fn find(
    table: &mut HashTable<usize>,
    found: &mut Vec<Found>,
    keys: &mut Vec<u8>,
    key: &[u8],
) -> usize {
    let key_at = |i: usize| &keys[found[i].key.clone()];
    match table.entry(hash(key), |&i| key_at(i) == key, |&i| hash(key_at(i))) {
        Entry::Occupied(entry) => *entry.get(),
        Entry::Vacant(entry) => {
            let index = found.len();
            entry.insert(index);
            found.push(Found {
                key: keys.len()..keys.len() + key.len(),
                vector: 0..0,
                in_source: false,
                in_target: false,
            });
            keys.extend_from_slice(key);
            index
        }
    }
}

enum Alike {
    Identical,
    Cosine(f64),
    Not(Reason),
}

fn alike(a: &[f32], b: &[f32]) -> Alike {
    if a.is_empty() != b.is_empty() {
        return Alike::Not(Reason::Missing);
    }
    if a.len() != b.len() {
        return Alike::Not(Reason::Dimensions);
    }
    if a == b {
        return Alike::Identical;
    }
    let cosine = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
    if cosine.is_finite() {
        Alike::Cosine(cosine.clamp(-1.0, 1.0))
    } else {
        Alike::Not(Reason::Invalid)
    }
}

/// Writes keys to a CSV file: one column per key column.
pub fn write_keys(path: &Path, columns: &[String], keys: &[Key]) -> Result<(), csv::Error> {
    let mut writer = csv::Writer::from_path(path)?;
    writer.write_record(columns)?;
    for key in keys {
        writer.write_record(key)?;
    }
    writer.flush()?;
    Ok(())
}

/// Writes the keys whose vectors differ to a CSV file, with why, and how alike they are.
pub fn write_different(
    path: &Path,
    columns: &[String],
    different: &[Different],
) -> Result<(), csv::Error> {
    let mut writer = csv::Writer::from_path(path)?;
    let extra = ["reason", "similarity"].map(String::from);
    writer.write_record(columns.iter().chain(&extra))?;
    for d in different {
        let similarity = d.similarity.map(|s| format!("{s:.6}")).unwrap_or_default();
        let extra = [d.reason.as_str().to_string(), similarity];
        writer.write_record(d.key.iter().chain(&extra))?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        FixedSizeListArray, Float64Array, Int32Array, ListArray, RecordBatch, RecordBatchIterator,
        StringArray,
    };
    use arrow::datatypes::Float64Type;

    use super::*;

    fn table(ids: &[&str], vectors: ArrayRef) -> impl RecordBatchReader {
        let ids: ArrayRef = Arc::new(StringArray::from(ids.to_vec()));
        let columns = [("id", ids, true), ("v", vectors, true)];
        let batch = RecordBatch::try_from_iter_with_nullable(columns).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new([Ok(batch)], schema)
    }

    fn collect(ids: &[&str], vectors: ArrayRef, budget: usize) -> KeyedVectors {
        collect_vectors(table(ids, vectors), &[], "v", budget).unwrap()
    }

    fn text(vectors: &[Option<&str>]) -> ArrayRef {
        Arc::new(StringArray::from(vectors.to_vec()))
    }

    #[test]
    fn tells_what_is_different_and_why() {
        let ids = [
            "same", "scaled", "turned", "short", "gone", "zero", "nan", "source", "same",
        ];
        let source = text(&[
            Some("[1, 0]"),
            Some("[1, 2]"),
            Some("[1, 0]"),
            Some("[1, 0]"),
            Some("[1, 0]"),
            Some("[1, 0]"),
            Some("[1, 0]"),
            Some("[1, 0]"),
            Some("[0, 1]"), // a repeat: the first one counts
        ]);
        let source = collect(&ids, source, usize::MAX);
        let ids = [
            "same", "scaled", "turned", "short", "gone", "zero", "nan", "target", "",
        ];
        let target = text(&[
            Some("[1, 0]"),
            Some("[2, 4]"),
            Some("[1, 1]"),
            Some("[1, 0, 0]"),
            None,
            Some("[0, 0]"),
            Some("[1, null]"),
            Some("[1, 0]"),
            Some("[1, 0]"),
        ]);
        let target = collect(&ids, target, usize::MAX);
        let diff = compare_vectors(&source, &target, 0.999).unwrap();

        assert_eq!(diff.only_source, [["source"]]);
        assert_eq!(diff.only_target, [["target"]]);
        assert_eq!((diff.both, diff.identical), (7, 1));
        assert_eq!((diff.source.duplicates, diff.target.empty), (1, 1));
        let different: Vec<_> = diff
            .different
            .iter()
            .map(|d| (d.key[0].as_str(), d.reason.as_str()))
            .collect();
        let expected = [
            ("gone", "missing"),
            ("short", "dimensions"),
            ("nan", "invalid"),
            ("zero", "invalid"),
            ("turned", "changed"),
        ];
        assert_eq!(different, expected);
        let turned = diff.different[4].similarity.unwrap();
        assert!((turned - 0.5f64.sqrt()).abs() < 1e-7, "{turned}");

        let stats = &target.stats;
        assert_eq!((stats.missing, stats.zero, stats.invalid), (1, 1, 1));
        assert_eq!(stats.dimensions, BTreeMap::from([(2, 7), (3, 1)]));
        // More than one number of dimensions, so there is no one average.
        assert_eq!(diff.centroid_similarity, None);
    }

    #[test]
    fn every_kind_of_column_reads_the_same() {
        let numbers = || Arc::new(Float64Array::from(vec![1.0, 0.5, -2.0, 0.0]));
        let item = Arc::new(Field::new("item", DataType::Float64, true));
        let lists = [[Some(1.0), Some(0.5)], [Some(-2.0), Some(0.0)]].map(Some);
        let kinds: [ArrayRef; 3] = [
            Arc::new(FixedSizeListArray::new(item, 2, numbers(), None)),
            Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(lists)),
            text(&[Some("[1.0,5e-1]"), Some(" [ -2 , 0 ] ")]),
        ];
        let expected = collect(&["a", "b"], kinds[0].clone(), usize::MAX);
        for kind in kinds {
            let side = collect(&["a", "b"], kind, usize::MAX);
            assert_eq!(side.stats, expected.stats);
            let diff = compare_vectors(&side, &expected, 1.0).unwrap();
            assert_eq!(diff.identical, 2);
        }
    }

    #[test]
    fn other_columns_are_errors() {
        let read = |vectors| collect_vectors(table(&["a"], vectors), &[], "v", 0).unwrap_err();
        let number = read(Arc::new(Int32Array::from(vec![1])));
        assert!(matches!(number, KeydiffError::NotVectors { .. }));
        for bad in ["1, 2", "[1, x]", "[1,, 2]", "hello"] {
            let bad = read(text(&[Some(bad)]));
            assert!(matches!(bad, KeydiffError::BadVector { .. }));
        }
    }

    #[test]
    fn spilling_to_disk_does_not_change_the_result() {
        const DIMENSIONS: usize = 500;
        let ids: Vec<String> = (0..20_000).map(|i| i.to_string()).collect();
        let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
        // Every hundredth vector is changed on the other side.
        let vectors = |changed: bool| -> ArrayRef {
            let numbers = (0..ids.len() * DIMENSIONS).map(|n| {
                let flip = changed && (n / DIMENSIONS).is_multiple_of(100) && n % 2 == 0;
                let x = ((n * 7919) % 1000) as f64 / 1000.0;
                if flip { -x } else { x }
            });
            let item = Arc::new(Field::new("item", DataType::Float64, true));
            let numbers = Arc::new(Float64Array::from_iter_values(numbers));
            Arc::new(FixedSizeListArray::new(
                item,
                DIMENSIONS as i32,
                numbers,
                None,
            ))
        };
        let side = |changed, budget| collect(&ids, vectors(changed), budget);
        let (a, b) = (side(false, usize::MAX), side(true, usize::MAX));
        let expected = compare_vectors(&a, &b, 0.999).unwrap();
        assert_eq!(expected.different.len(), 200);

        let (a, b) = (side(false, 1 << 20), side(true, 1 << 20));
        assert!(a.store.spilled_bytes() > 0 && b.store.spilled_bytes() > 0);
        let spilled = compare_vectors(&a, &b, 0.999).unwrap();
        assert_eq!(spilled.different, expected.different);
        assert_eq!(spilled.identical, expected.identical);
    }
}
