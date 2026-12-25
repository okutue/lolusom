//! `keydiff`: which keys are only in the source, only in the target, and in both, and which of
//! those in both have other [values].
//!
//! A key is one column or several taken together. With a date column, the result is also
//! counted per day, to show which days have gaps.
//!
//! The engine reads Arrow record batches, so it works the same on any source that produces them.
//!
//! It works in two passes, so that memory does not grow with the number of keys:
//!
//! 1. [`collect_keys`] reads each side once and splits its keys into groups, by hash. Past a
//!    memory budget they go to a temporary file. See the `store` module.
//! 2. [`compare`] matches the two sides group by group, several at a time.
//!
//! What does stay in memory is the result: every key found on one side only.

pub mod comparison;
mod day;
mod folders;
mod key;
mod matching;
pub mod schema;
mod store;
pub mod values;
pub mod vectors;

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use arrow::array::{Array, AsArray, RecordBatchReader};
use arrow::datatypes::{Date32Type, Schema};
use arrow::error::ArrowError;
use chrono::NaiveDate;

pub use key::id as key_text;
pub use matching::compare;
use store::{NO_DAY, Store, hash};
use values::{ValueColumn, ValueDiff};

/// What can go wrong while collecting keys.
#[derive(Debug, thiserror::Error)]
pub enum KeydiffError {
    #[error("temporary file for keys: {0}")]
    TemporaryFile(#[from] std::io::Error),
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error("column {0:?} is not in the data")]
    MissingColumn(String),
    #[error(
        "column {0:?} is not in the data, but {1:?} is: names are compared with their capitals"
    )]
    OtherCapitals(String, String),
    #[error("two columns have the name {0:?}, so there is no telling which is meant")]
    TwoColumns(String),
    #[error("key column {0:?} is given twice")]
    KeyTwice(String),
    #[error("column {column:?} has a tolerance, but is not a number on both sides: {data_type}")]
    NotNumbers { column: String, data_type: String },
    #[error(
        "there are no values to compare: the two sides have no column in common but the key and what is ignored"
    )]
    NoValues,
    #[error("reading it a second time: {0}")]
    ReadAgain(String),
    #[error("the data has no columns")]
    NoColumns,
    #[error("date column {column:?} has type {data_type}: use a date, timestamp or text column")]
    NotDates { column: String, data_type: String },
    #[error("date column {column:?} has {value:?}, which does not start with a YYYY-MM-DD date")]
    BadDate { column: String, value: String },
    #[error(
        "vector column {column:?} has type {data_type}: use a list of numbers, or text such as [0.1, 0.2]"
    )]
    NotVectors { column: String, data_type: String },
    #[error("vector column {column:?} has {value:?}, which is not a vector such as [0.1, 0.2]")]
    BadVector { column: String, value: String },
}

/// A key: one text value per key column.
pub type Key = Vec<String>;

/// Which columns to read.
#[derive(Debug, Clone, Default)]
pub struct Columns {
    /// The columns that make up the key, in order. Empty means the first column.
    pub key: Vec<String>,
    /// The column that says which day a row belongs to, if results are wanted per day.
    pub date: Option<String>,
}

/// Memory for the keys of one side when nothing else is asked for: 512 MiB.
pub const DEFAULT_BUDGET: usize = 512 << 20;

/// The keys read from one side, repeats included, ready to compare.
#[derive(Debug)]
pub struct Keys {
    /// The names of the key columns.
    pub columns: Vec<String>,
    /// The name of the date column, if one was asked for.
    pub date_column: Option<String>,
    /// Rows read.
    pub rows: usize,
    /// Rows where any part of the key was null or empty.
    pub empty: usize,
    /// Those rows by day.
    empty_on: BTreeMap<i32, usize>,
    /// The columns whose values were read too. Empty for only the keys.
    pub values: Vec<ValueColumn>,
    store: Store,
}

impl Keys {
    /// Bytes of keys that did not fit in the budget and went to a temporary file.
    pub fn spilled_bytes(&self) -> u64 {
        self.store.spilled_bytes()
    }
}

/// Reads every batch and collects the keys, holding at most about `budget` bytes of them in
/// memory and the rest in a temporary file.
///
/// Keys of any type are compared as text, so a number `1` in one source matches the text
/// `"1"` in another. So does a decimal-point number `1.0`, times are compared in UTC, and
/// a date matches the same date at midnight: see the `key` module.
///
/// `values` are the columns to compare besides the key, from [`values::plan`], or none.
pub fn collect_keys(
    reader: impl RecordBatchReader,
    columns: &Columns,
    values: &[ValueColumn],
    budget: usize,
) -> Result<Keys, KeydiffError> {
    collect(reader, columns, values, Keep::Values, budget)
}

/// What to keep of the values.
#[derive(Clone, Copy)]
pub(crate) enum Keep<'a> {
    /// All of them.
    Values,
    /// Only a [fingerprint](values::fingerprint) of each row, which says whether they differ.
    Fingerprint,
    /// Only rows whose key has one of these hashes.
    ValuesOf(&'a HashSet<u64>),
}

/// Rows looked at in one go. The text of a large batch from Python may not fit in one array.
const ROWS: usize = 8192;

pub(crate) fn collect(
    reader: impl RecordBatchReader,
    columns: &Columns,
    values: &[ValueColumn],
    keep: Keep,
    budget: usize,
) -> Result<Keys, KeydiffError> {
    let schema = reader.schema();
    let key_indexes = key_indexes(&schema, &columns.key)?;
    let date_index = columns
        .date
        .as_ref()
        .map(|name| index_of(&schema, name))
        .transpose()?;
    let value_indexes = values
        .iter()
        .map(|column| index_of(&schema, &column.name))
        .collect::<Result<Vec<_>, _>>()?;

    let mut store = Store::new(budget);
    let mut rows = 0;
    let mut empty = 0;
    let mut empty_on: BTreeMap<i32, usize> = BTreeMap::new();
    let mut key = Vec::new();
    let mut record = Vec::new();
    for whole in reader {
        let whole = whole?;
        // An empty batch is looked at too: a column can have a wrong type.
        for start in (0..whole.num_rows().max(1)).step_by(ROWS) {
            let batch = whole.slice(start, ROWS.min(whole.num_rows() - start));
            rows += batch.num_rows();

            let arrays = key_indexes
                .iter()
                .map(|&i| key::id(batch.column(i)))
                .collect::<Result<Vec<_>, _>>()?;
            let parts: Vec<_> = arrays.iter().map(|a| a.as_string::<i32>()).collect();
            let days = date_index
                .map(|i| day::days(batch.column(i), schema.field(i).name()))
                .transpose()?;
            let read = values
                .iter()
                .zip(&value_indexes)
                .map(|(column, &i)| column.read(batch.column(i)))
                .collect::<Result<Vec<_>, _>>()?;

            for row in 0..batch.num_rows() {
                let day = match &days {
                    Some(days) if days.is_valid(row) => days.value(row),
                    _ => NO_DAY,
                };
                // One missing part makes the whole key unusable, as in a SQL join.
                if parts
                    .iter()
                    .any(|p| p.is_null(row) || p.value(row).is_empty())
                {
                    empty += 1;
                    *empty_on.entry(day).or_default() += 1;
                    continue;
                }
                key.clear();
                encode(parts.iter().map(|p| p.value(row)), &mut key);
                if values.is_empty() {
                    store.push(&key, day)?;
                    continue;
                }
                let hash = hash(&key);
                if let Keep::ValuesOf(wanted) = keep
                    && !wanted.contains(&hash)
                {
                    continue;
                }
                values::pack(&key, &read, row, &mut record);
                if let Keep::Fingerprint = keep {
                    values::to_fingerprint(&mut record, key.len());
                }
                store.push_by(hash, &record, day)?;
            }
        }
    }

    let name = |i: usize| schema.field(i).name().clone();
    Ok(Keys {
        columns: key_indexes.into_iter().map(name).collect(),
        date_column: date_index.map(name),
        rows,
        empty,
        empty_on,
        values: values.to_vec(),
        store,
    })
}

/// Packs the parts of a key into bytes: each part's text, with the length first for every
/// part but the last. So `"x" + "yz"` and `"xy" + "z"` stay different, and a key of one
/// column is just its text.
fn encode<'a>(parts: impl ExactSizeIterator<Item = &'a str>, key: &mut Vec<u8>) {
    let last = parts.len() - 1;
    for (i, part) in parts.enumerate() {
        if i < last {
            // Arrow keeps the text of a column under 2 GiB, so a length fits in 32 bits.
            key.extend_from_slice(&(part.len() as u32).to_le_bytes());
        }
        key.extend_from_slice(part.as_bytes());
    }
}

/// The reverse of [`encode`], for a key of `parts` columns.
fn decode(mut bytes: &[u8], parts: usize) -> Key {
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    let mut key = Vec::with_capacity(parts);
    for _ in 1..parts {
        let (length, rest) = bytes.split_first_chunk::<4>().expect("an encoded key");
        let (part, rest) = rest.split_at(u32::from_le_bytes(*length) as usize);
        key.push(text(part));
        bytes = rest;
    }
    key.push(text(bytes));
    key
}

/// Where the key columns are. No names means the first column.
fn key_indexes(schema: &Schema, key: &[String]) -> Result<Vec<usize>, KeydiffError> {
    if !key.is_empty() {
        if let Some(twice) = (1..key.len()).find(|&i| key[..i].contains(&key[i])) {
            return Err(KeydiffError::KeyTwice(key[twice].clone()));
        }
        return key.iter().map(|name| index_of(schema, name)).collect();
    }
    if schema.fields().is_empty() {
        return Err(KeydiffError::NoColumns);
    }
    Ok(vec![0])
}

fn index_of(schema: &Schema, name: &str) -> Result<usize, KeydiffError> {
    let mut found = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, field)| field.name() == name);
    let first = found.next();
    if found.next().is_some() {
        return Err(KeydiffError::TwoColumns(name.to_string()));
    }
    first.map(|(at, _)| at).ok_or_else(|| {
        let names = schema.fields().iter().map(|field| field.name());
        let near = |other: &&String| other.to_lowercase() == name.to_lowercase();
        match names.into_iter().find(near) {
            Some(other) => KeydiffError::OtherCapitals(name.to_string(), other.clone()),
            None => KeydiffError::MissingColumn(name.to_string()),
        }
    })
}

/// Rows that cannot be matched by key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Unmatched {
    /// Rows whose key another row on the same side has.
    pub duplicates: usize,
    /// Rows without a complete key.
    pub empty: usize,
}

/// The days to report, both ends included. `None` leaves that end open.
#[derive(Debug, Clone, Copy, Default)]
pub struct Window {
    pub since: Option<NaiveDate>,
    pub until: Option<NaiveDate>,
}

impl Window {
    fn is_open(&self) -> bool {
        self.since.is_none() && self.until.is_none()
    }

    /// No date is on none of the days that were asked for. How many keys that leaves out is in
    /// [`Diff::undated`].
    fn contains(&self, day: i32) -> bool {
        let day_of = Date32Type::from_naive_date;
        self.is_open()
            || (day != NO_DAY
                && self.since.is_none_or(|d| day_of(d) <= day)
                && self.until.is_none_or(|d| day <= day_of(d)))
    }
}

/// A key found on one side only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Missing {
    pub day: Option<NaiveDate>,
    pub key: Key,
}

/// How many keys one day has on each side.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DayCounts {
    pub only_source: usize,
    pub only_target: usize,
    pub both: usize,
    /// Of `both`, how many have other values, if those were compared.
    pub changed: usize,
}

impl DayCounts {
    fn add(&mut self, more: &DayCounts) {
        self.only_source += more.only_source;
        self.only_target += more.only_target;
        self.both += more.both;
        self.changed += more.changed;
    }
}

/// What was read from one side.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SideCounts {
    /// Rows read.
    pub rows: usize,
    /// Distinct complete keys.
    pub keys: usize,
    /// Rows whose key had already been seen.
    pub duplicates: usize,
    /// Rows where any part of the key was null or empty.
    pub empty: usize,
}

/// The result of comparing two sets of keys.
#[derive(Debug, PartialEq)]
pub struct Diff {
    /// What was read from the source, whatever the window.
    pub source: SideCounts,
    /// What was read from the target, whatever the window.
    pub target: SideCounts,
    /// Keys only in the source, sorted by day (no date last), then key.
    pub only_source: Vec<Missing>,
    /// Keys only in the target, sorted the same way.
    pub only_target: Vec<Missing>,
    /// How many keys are in both.
    pub both: usize,
    /// Of `both`, how many have a different day on each side.
    pub moved: usize,
    /// Of the source and the target, the rows that repeat a key or have none, on the days that
    /// were asked for.
    pub unmatched: [Unmatched; 2],
    /// Counts per day, in order, with keys without a date last. Empty without a date column.
    pub by_day: Vec<(Option<NaiveDate>, DayCounts)>,
    /// Which rows in both have other values, if those were compared.
    pub values: Option<ValueDiff>,
    /// What the window left out for having no date.
    pub undated: Undated,
}

/// What has no date, and so is on none of the days that were asked for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Undated {
    /// Keys without a date on any side.
    pub keys: usize,
    /// Of those, the ones that only one side has.
    pub one_side: usize,
    /// Rows without a complete key, on both sides.
    pub empty: usize,
}

/// Writes missing keys to a CSV file: one column per key column, then the day if there is a
/// date column that is not already part of the key.
pub fn write_missing(
    path: &Path,
    key_columns: &[String],
    date_column: Option<&str>,
    missing: &[Missing],
) -> Result<(), csv::Error> {
    let mut writer = csv::Writer::from_path(path)?;
    let columns = key_columns.iter().map(String::as_str);
    writer.write_record(columns.chain(date_column))?;
    for Missing { day, key } in missing {
        let day = date_column.map(|_| day_text(*day));
        writer.write_record(key.iter().chain(&day))?;
    }
    writer.flush()?;
    Ok(())
}

/// Writes the counts per day to a CSV file.
pub fn write_by_day(path: &Path, diff: &Diff) -> Result<(), csv::Error> {
    let mut writer = csv::Writer::from_path(path)?;
    let header = ["day", "only_source", "only_target", "both"];
    let changed = diff.values.as_ref().map(|_| "changed");
    writer.write_record(header.into_iter().chain(changed))?;
    for (day, n) in &diff.by_day {
        let counts = [n.only_source, n.only_target, n.both];
        let changed = diff.values.as_ref().map(|_| n.changed);
        let counts = counts.into_iter().chain(changed).map(|n| n.to_string());
        writer.write_record(std::iter::once(day_text(*day)).chain(counts))?;
    }
    writer.flush()?;
    Ok(())
}

/// Writes the values that differ to a CSV file, one line for each: the key, the day as in
/// [`write_missing`], then the column and its value on each side.
pub fn write_changed(
    path: &Path,
    key_columns: &[String],
    date_column: Option<&str>,
    values: &ValueDiff,
) -> Result<(), csv::Error> {
    let mut writer = csv::Writer::from_path(path)?;
    let columns = key_columns.iter().map(String::as_str);
    let extra = ["column", "source", "target"];
    writer.write_record(columns.chain(date_column).chain(extra))?;
    for row in &values.rows {
        let day = date_column.map(|_| day_text(row.day));
        for change in &row.changes {
            let extra = [
                values.columns[change.column].0.clone(),
                change.source.clone().unwrap_or_default(),
                change.target.clone().unwrap_or_default(),
            ];
            writer.write_record(row.key.iter().chain(&day).chain(&extra))?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn day_text(day: Option<NaiveDate>) -> String {
    day.map(|d| d.to_string()).unwrap_or_default()
}

#[cfg(test)]
mod tests;
