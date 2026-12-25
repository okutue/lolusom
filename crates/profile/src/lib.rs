//! `profile`: per column, how many rows, how full, how many distinct values, the smallest and
//! largest, the most common values, and for numbers the average, spread and quartiles.
//!
//! One pass over a stream of Arrow record batches, with the columns spread over
//! [threads](pipeline). Distinct values and their counts are kept exactly up to a limit per
//! column; past it, they switch to fixed-memory estimates: [`HyperLogLog`](hll::HyperLogLog)
//! for the distinct count, [`FrequentValues`](frequent::FrequentValues) for the most common
//! values, and [`Quantiles`](numbers::Quantiles) for the quartiles. Whether a column is unique
//! is still told exactly, up to a much higher limit, by [`Once`](once::Once).

mod column;
mod distinct;
pub mod drift;
mod exact;
mod forms;
mod frequent;
mod hll;
pub mod key;
mod numbers;
mod once;
mod ordered;
mod pipeline;
mod written;

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, ListArray, RecordBatch, RecordBatchReader, StringArray,
    StructArray, UInt64Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow::error::ArrowError;

pub use column::for_each_text;
use column::{column_of, plain_number};
pub use forms::Shape;
pub use numbers::NumberStats;
use serde::{Deserialize, Serialize};

/// Bytes of distinct values to keep per column. Past this it switches to estimates, however
/// few values there are: long texts, or vectors, would fill the memory well before the limit
/// on their number.
const EXACT_BYTES: usize = 64 << 20;

/// What can go wrong while profiling.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error("this is not a profile saved by lolusom: {0}")]
    NotSaved(String),
}

/// What [`Profile::to_json`] gives, with a number for its form.
#[derive(Serialize, Deserialize)]
struct Saved {
    lolusom_profile: u32,
    #[serde(flatten)]
    profile: Profile,
}

const SAVED_FORM: u32 = 1;

/// Settings for [`profile`].
#[derive(Debug, Clone)]
pub struct Options {
    /// How many of the most common values to report per column.
    pub top: usize,
    /// Distinct values counted exactly per column before switching to estimates.
    pub exact_limit: usize,
    /// Values per column that are checked for repeats, once past `exact_limit`. A column with
    /// more, and no repeat among those, has no answer to whether it is unique. Takes 8 bytes
    /// per value, and only for a column without repeats so far. Values that come in order take
    /// much less, and there may then be as many as fit in the same room.
    pub unique_limit: usize,
    /// Counts the distinct values of every column exactly, with about this many bytes of
    /// memory in all, and the rest in temporary files. It also tells for any number of values
    /// whether they are unique. The most common values and the quartiles are as without it.
    pub exact_distinct: Option<usize>,
    /// Rows of the source, if known beforehand, at least about. If that is more than
    /// `unique_limit`, a column soon stops being checked for repeats, unless it is in order.
    pub rows: Option<u64>,
    /// How many different values to show per column, from the first rows.
    pub samples: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            top: 5,
            exact_limit: 100_000,
            unique_limit: 32_000_000,
            exact_distinct: None,
            rows: None,
            samples: 0,
        }
    }
}

/// The profile of a whole source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Profile {
    /// Rows read.
    pub rows: u64,
    /// One entry per column, in the source's order.
    pub columns: Vec<ColumnProfile>,
}

/// The profile of one column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnProfile {
    pub name: String,
    /// The Arrow type, such as `Int64`, `Utf8` or `Date32`.
    pub data_type: String,
    pub rows: u64,
    pub nulls: u64,
    /// Texts that are empty. `None` if this is not a column of text.
    pub empty: Option<u64>,
    /// Texts that are empty or only white space. `None` if this is not a column of text.
    pub blank: Option<u64>,
    /// Numbers that are NaN or infinite. They are not nulls. `None` if not a column of numbers.
    #[serde(default)]
    pub not_finite: Option<u64>,
    /// Numbers below zero. `None` if not a column of numbers.
    #[serde(default)]
    pub negative: Option<u64>,
    /// Whether it is not in the data, but in the names of folders, such as `day=04`.
    #[serde(default)]
    pub from_folder: bool,
    /// How the codes in a column of text are written, such as `SO-#`, and about how many rows have
    /// each. The empty one is for values without a digit. `None` if there are too many ways.
    #[serde(default)]
    pub forms: Option<Vec<(String, u64)>>,
    /// What the texts look like. `None` if this is not a column of text, or without any.
    #[serde(default)]
    pub shape: Option<Shape>,
    /// For dates, also those that are text or numbers: the years, and about how many rows are in each.
    /// `None` if they are not dates, or an older version made this.
    #[serde(default)]
    pub years: Option<Vec<(i64, u64)>>,
    /// Distinct non-null values; an estimate when `distinct_exact` is false.
    pub distinct: u64,
    pub distinct_exact: bool,
    /// Smallest and largest non-null values, as text. `None` if all null, or if the type
    /// has no order.
    pub min: Option<String>,
    pub max: Option<String>,
    /// Average, spread and quartiles. `None` if not a column of numbers, or without any.
    pub numbers: Option<NumberStats>,
    /// Most common values with their counts, largest first.
    pub top: Vec<(String, u64)>,
    /// False when `top` comes from estimates. It then has only the values that are certain
    /// to be common, maybe none, and their counts can be up to half too low.
    pub top_exact: bool,
    /// Whether some value is certain to appear more than once.
    pub repeated: bool,
    /// The first different values, in the order of the rows, if any were asked for.
    pub samples: Vec<String>,
    /// What the column is without its NaN and infinite numbers, if it has any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite: Option<Finite>,
}

/// NaN and infinity are among the values in a profile, as the largest or smallest. But no id is one,
/// and some tools have NaN for a number that is missing. So this is what the other numbers are like.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finite {
    /// The others: `-inf`, `inf` and `NaN`, and how many of each.
    pub without: Vec<(String, u64)>,
    pub min: Option<String>,
    pub max: Option<String>,
    pub repeated: bool,
}

impl ColumnProfile {
    /// Adds the numbers that are not finite, from small to large, as values. `top` is how many of
    /// the most common to keep.
    fn add_not_finite<'a>(&mut self, them: impl Iterator<Item = (&'a str, u64)>, top: usize) {
        let without: Vec<_> = them.map(|(name, n)| (name.to_string(), n)).collect();
        let (Some((first, _)), Some((last, _))) = (without.first(), without.last()) else {
            return;
        };
        let (min, max) = (self.min.clone(), self.max.clone());
        if min.is_none() || first == "-inf" {
            self.min = Some(first.clone());
        }
        if max.is_none() || last != "-inf" {
            self.max = Some(last.clone());
        }
        self.distinct += without.len() as u64;
        // Of estimates, only what is certain to be common is there.
        let is_told = |count: u64| self.top_exact || count * 10 >= self.rows;
        let told = without.iter().filter(|(_, count)| is_told(*count));
        self.top.extend(told.cloned().collect::<Vec<_>>());
        let order = |a: &(String, u64), b: &(String, u64)| b.1.cmp(&a.1).then(a.0.cmp(&b.0));
        self.top.sort_unstable_by(order);
        self.top.truncate(top);
        let repeated = self.repeated;
        self.repeated |= without.iter().any(|(_, count)| *count > 1);
        self.finite = Some(Finite {
            without,
            min,
            max,
            repeated,
        });
    }

    /// With the numbers that are not finite counted as null.
    fn only_finite(&self) -> ColumnProfile {
        let mut column = self.clone();
        if let Some(finite) = column.finite.take() {
            let is_other = |value: &str| finite.without.iter().any(|(name, _)| name == value);
            let count: u64 = finite.without.iter().map(|(_, count)| count).sum();
            column.nulls = column.nulls.saturating_add(count).min(column.rows);
            column.distinct = (column.distinct).saturating_sub(finite.without.len() as u64);
            column.top.retain(|(value, _)| !is_other(value));
            column.min = finite.min;
            column.max = finite.max;
            column.repeated = finite.repeated;
        }
        column
    }

    /// Share of rows that are not null, from 0.0 to 1.0. Zero for an empty source.
    pub fn fill_rate(&self) -> f64 {
        if self.rows == 0 {
            0.0
        } else {
            (self.rows - self.nulls) as f64 / self.rows as f64
        }
    }

    /// Whether each non-null value appears once: what a key column needs (with no nulls).
    /// `None` when there were too many values to tell, or none at all.
    pub fn unique(&self) -> Option<bool> {
        if self.rows == self.nulls {
            None
        } else if self.repeated {
            Some(false)
        } else {
            self.distinct_exact.then_some(true)
        }
    }
}

impl Profile {
    /// The profile of the column with this name.
    pub fn column(&self, name: &str) -> Option<&ColumnProfile> {
        self.columns.iter().find(|c| c.name == name)
    }

    /// The profile as JSON, to keep and compare with a later one.
    pub fn to_json(&self) -> String {
        let mut profile = self.clone();
        for column in &mut profile.columns {
            // JSON has no infinity, as the spread of very large numbers can be.
            column.numbers = column.numbers.filter(|n| {
                let numbers = [n.mean, n.std.unwrap_or(0.0), n.q25, n.median, n.q75];
                numbers.iter().all(|n| n.is_finite())
            });
        }
        let saved = Saved {
            lolusom_profile: SAVED_FORM,
            profile,
        };
        serde_json::to_string(&saved).expect("text and finite numbers")
    }

    /// Reads what [`Profile::to_json`] gave.
    pub fn from_json(text: &str) -> Result<Profile, ProfileError> {
        let saved: Saved =
            serde_json::from_str(text).map_err(|e| ProfileError::NotSaved(e.to_string()))?;
        if saved.lolusom_profile != SAVED_FORM {
            let form = saved.lolusom_profile;
            let message = format!("form {form}, which a newer version of lolusom wrote");
            return Err(ProfileError::NotSaved(message));
        }
        for column in &saved.profile.columns {
            let parts = [
                Some(column.nulls),
                column.blank,
                column.not_finite,
                column.negative,
                Some(column.distinct),
            ];
            if column.rows != saved.profile.rows || parts.iter().flatten().any(|n| *n > column.rows)
            {
                let message = format!("the numbers of column {:?} cannot be right", column.name);
                return Err(ProfileError::NotSaved(message));
            }
        }
        Ok(saved.profile)
    }

    /// The profile as an Arrow record batch: one row per column of the source.
    pub fn to_record_batch(&self) -> RecordBatch {
        let cols = &self.columns;
        let text = |f: fn(&ColumnProfile) -> Option<&str>| -> ArrayRef {
            Arc::new(cols.iter().map(f).collect::<StringArray>())
        };
        let number = |f: fn(&ColumnProfile) -> u64| -> ArrayRef {
            Arc::new(cols.iter().map(f).collect::<UInt64Array>())
        };
        let flag = |f: fn(&ColumnProfile) -> Option<bool>| -> ArrayRef {
            Arc::new(cols.iter().map(f).collect::<BooleanArray>())
        };
        let stat = |f: fn(&NumberStats) -> Option<f64>| -> ArrayRef {
            let stats = cols.iter().map(|c| c.numbers.as_ref().and_then(f));
            Arc::new(stats.collect::<Float64Array>())
        };

        let schema = Arc::new(Schema::new(vec![
            Field::new("column", DataType::Utf8, false),
            Field::new("type", DataType::Utf8, false),
            Field::new("rows", DataType::UInt64, false),
            Field::new("nulls", DataType::UInt64, false),
            Field::new("fill_rate", DataType::Float64, false),
            Field::new("distinct", DataType::UInt64, false),
            Field::new("distinct_exact", DataType::Boolean, false),
            Field::new("unique", DataType::Boolean, true),
            Field::new("min", DataType::Utf8, true),
            Field::new("max", DataType::Utf8, true),
            Field::new("mean", DataType::Float64, true),
            Field::new("std", DataType::Float64, true),
            Field::new("q25", DataType::Float64, true),
            Field::new("median", DataType::Float64, true),
            Field::new("q75", DataType::Float64, true),
            Field::new("top_values", top_values_type(), false),
            Field::new("top_exact", DataType::Boolean, false),
            Field::new("blank", DataType::UInt64, true),
            Field::new("empty", DataType::UInt64, true),
            Field::new("samples", texts_type(), false),
            Field::new("not_finite", DataType::UInt64, true),
            Field::new("negative", DataType::UInt64, true),
        ]));
        let columns = vec![
            text(|c| Some(&c.name)),
            text(|c| Some(&c.data_type)),
            number(|c| c.rows),
            number(|c| c.nulls),
            Arc::new(cols.iter().map(|c| c.fill_rate()).collect::<Float64Array>()),
            number(|c| c.distinct),
            flag(|c| Some(c.distinct_exact)),
            flag(|c| c.unique()),
            text(|c| c.min.as_deref()),
            text(|c| c.max.as_deref()),
            stat(|n| Some(n.mean)),
            stat(|n| n.std),
            stat(|n| Some(n.q25)),
            stat(|n| Some(n.median)),
            stat(|n| Some(n.q75)),
            top_values_array(cols),
            flag(|c| Some(c.top_exact)),
            Arc::new(cols.iter().map(|c| c.blank).collect::<UInt64Array>()),
            Arc::new(cols.iter().map(|c| c.empty).collect::<UInt64Array>()),
            samples_array(cols),
            Arc::new(cols.iter().map(|c| c.not_finite).collect::<UInt64Array>()),
            Arc::new(cols.iter().map(|c| c.negative).collect::<UInt64Array>()),
        ];
        RecordBatch::try_new(schema, columns).expect("columns match the schema")
    }
}

/// `list<struct<value: string, count: uint64>>`
fn top_value_fields() -> Fields {
    Fields::from(vec![
        Field::new("value", DataType::Utf8, false),
        Field::new("count", DataType::UInt64, false),
    ])
}

fn top_values_type() -> DataType {
    DataType::List(Arc::new(Field::new(
        "item",
        DataType::Struct(top_value_fields()),
        false,
    )))
}

/// `list<string>`
fn texts_type() -> DataType {
    DataType::List(Arc::new(Field::new("item", DataType::Utf8, false)))
}

fn samples_array(columns: &[ColumnProfile]) -> ArrayRef {
    let DataType::List(item_field) = texts_type() else {
        unreachable!()
    };
    let texts = columns.iter().flat_map(|c| &c.samples);
    Arc::new(ListArray::new(
        item_field,
        OffsetBuffer::from_lengths(columns.iter().map(|c| c.samples.len())),
        Arc::new(StringArray::from_iter_values(texts)),
        None,
    ))
}

fn top_values_array(columns: &[ColumnProfile]) -> ArrayRef {
    // A list array is one long array of items, plus offsets saying where each list starts.
    let mut offsets = vec![0i32];
    let mut values = Vec::new();
    let mut counts = Vec::new();
    for column in columns {
        for (value, count) in &column.top {
            values.push(value.as_str());
            counts.push(*count);
        }
        offsets.push(values.len() as i32);
    }
    let items = StructArray::new(
        top_value_fields(),
        vec![
            Arc::new(StringArray::from(values)),
            Arc::new(UInt64Array::from(counts)),
        ],
        None,
    );
    let DataType::List(item_field) = top_values_type() else {
        unreachable!()
    };
    Arc::new(ListArray::new(
        item_field,
        OffsetBuffer::new(offsets.into()),
        Arc::new(items),
        None,
    ))
}

/// Profiles every column of a stream of record batches in one pass.
pub fn profile(reader: impl RecordBatchReader, options: &Options) -> Result<Profile, ProfileError> {
    let schema = reader.schema();
    let options = &Options {
        exact_distinct: options
            .exact_distinct
            .map(|bytes| bytes / schema.fields().len().max(1)),
        ..options.clone()
    };
    let fields = schema.fields().iter();
    let plain: Vec<_> = fields
        .map(|field| plain_number(field.data_type()))
        .collect();
    let columns = schema.fields().iter().zip(&plain);
    let columns = columns
        .map(|(field, plain)| column_of(plain.as_ref().unwrap_or(field.data_type()), options))
        .collect();
    let mut samples = Samples::new(schema.fields().len(), options.samples);
    let mut forms: Vec<forms::Forms> = schema
        .fields()
        .iter()
        .map(|_| forms::Forms::new())
        .collect();
    let batches = reader.map(|batch| {
        let batch = batch?;
        samples.look_at(&batch)?;
        for (forms, array) in forms.iter_mut().zip(batch.columns()) {
            forms.look_at(array)?;
        }
        if plain.iter().all(Option::is_none) {
            return Ok(batch);
        }
        let fields = batch.schema_ref().fields().iter().zip(&plain);
        let fields = fields.map(|(field, plain)| match plain {
            Some(plain) => Arc::new(field.as_ref().clone().with_data_type(plain.clone())),
            None => field.clone(),
        });
        let arrays = batch
            .columns()
            .iter()
            .zip(&plain)
            .map(|(array, plain)| match plain {
                Some(plain) => cast(array, plain),
                None => Ok(array.clone()),
            });
        let schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
        RecordBatch::try_new(schema, arrays.collect::<Result<_, _>>()?)
    });
    let (columns, rows) = pipeline::run(batches, columns)?;
    let columns = columns.into_iter().zip(schema.fields());
    let columns = columns.zip(samples.found).zip(forms);
    let columns = columns.map(|(((column, field), samples), forms)| {
        let mut profile = column.finish(field.name(), rows)?;
        // An estimate can be too high, but never above what is possible.
        let most = rows - profile.nulls - u64::from(profile.repeated);
        profile.distinct = profile.distinct.min(most);
        profile.samples = samples;
        profile.data_type = field.data_type().to_string();
        let found = forms.finish();
        (profile.forms, profile.shape, profile.years) = (found.forms, found.shape, found.years);
        profile.from_folder = field.metadata().contains_key("lolusom.from_folder");
        Ok(profile)
    });
    Ok(Profile {
        rows,
        columns: columns.collect::<Result<_, ArrowError>>()?,
    })
}

/// The first different values of each column.
struct Samples {
    wanted: usize,
    found: Vec<Vec<String>>,
    /// How many more values to look at in each column.
    left: Vec<usize>,
}

/// How many values to look at for samples. In a column with few different ones, there may be no
/// others to find.
const LOOK_FOR_SAMPLES: usize = 10_000;

impl Samples {
    fn new(columns: usize, wanted: usize) -> Self {
        Samples {
            wanted,
            found: vec![Vec::new(); columns],
            left: vec![if wanted > 0 { LOOK_FOR_SAMPLES } else { 0 }; columns],
        }
    }

    fn look_at(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        /// Values to turn into text at once.
        const SOME: usize = 256;
        for ((found, left), array) in self
            .found
            .iter_mut()
            .zip(&mut self.left)
            .zip(batch.columns())
        {
            let mut start = 0;
            while *left > 0 && start < array.len() {
                let some = array.slice(start, SOME.min(array.len() - start));
                start += some.len();
                column::for_each_text(some.as_ref(), |value| {
                    *left = left.saturating_sub(1);
                    if found.len() < self.wanted && !found.iter().any(|known| known == value) {
                        found.push(value.to_string());
                    }
                })?;
                if found.len() == self.wanted {
                    *left = 0;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{
        AsArray, BinaryArray, Date32Array, Date64Array, Decimal128Array, Int64Array, ListBuilder,
        NullArray, RecordBatchIterator, StringBuilder,
    };

    use super::*;

    fn reader(batches: Vec<Vec<(&str, ArrayRef)>>) -> impl RecordBatchReader {
        let batches: Vec<_> = batches
            .into_iter()
            .map(|columns| Ok(RecordBatch::try_from_iter(columns).unwrap()))
            .collect();
        let schema = batches[0].as_ref().unwrap().schema();
        RecordBatchIterator::new(batches, schema)
    }

    fn strings(values: &[Option<&str>]) -> ArrayRef {
        Arc::new(StringArray::from(values.to_vec()))
    }

    fn ints(values: &[Option<i64>]) -> ArrayRef {
        Arc::new(Int64Array::from(values.to_vec()))
    }

    fn top(pairs: &[(&str, u64)]) -> Vec<(String, u64)> {
        pairs.iter().map(|(v, c)| (v.to_string(), *c)).collect()
    }

    #[test]
    fn counts_fill_distinct_min_max_and_top() {
        let profile = profile(
            reader(vec![
                vec![
                    ("id", ints(&[Some(3), Some(1)])),
                    ("city", strings(&[Some("Oslo"), None])),
                ],
                vec![
                    ("id", ints(&[Some(10), Some(2)])),
                    ("city", strings(&[Some("Lima"), Some("Oslo")])),
                ],
            ]),
            &Options::default(),
        )
        .unwrap();

        assert_eq!(profile.rows, 4);

        let id = profile.column("id").unwrap();
        assert_eq!(id.data_type, "Int64");
        assert_eq!(id.nulls, 0);
        assert_eq!(id.distinct, 4);
        // Compared as numbers, not as text: 10 is the largest, and "10" < "2" would be wrong.
        assert_eq!(id.min.as_deref(), Some("1"));
        assert_eq!(id.max.as_deref(), Some("10"));
        assert_eq!(id.unique(), Some(true));

        let city = profile.column("city").unwrap();
        assert_eq!(city.nulls, 1);
        assert_eq!(city.fill_rate(), 0.75);
        assert_eq!(city.distinct, 2);
        assert_eq!(city.min.as_deref(), Some("Lima"));
        assert_eq!(city.max.as_deref(), Some("Oslo"));
        assert_eq!(city.top, top(&[("Oslo", 2), ("Lima", 1)]));
        assert_eq!(city.unique(), Some(false));
    }

    #[test]
    fn all_null_column_has_no_min_or_max() {
        let profile = profile(
            reader(vec![vec![("x", strings(&[None, None]))]]),
            &Options::default(),
        )
        .unwrap();
        let x = &profile.columns[0];
        assert_eq!((x.nulls, x.distinct), (2, 0));
        assert_eq!((x.min.as_deref(), x.max.as_deref()), (None, None));
        assert_eq!(x.fill_rate(), 0.0);
    }

    #[test]
    fn dates_show_as_dates() {
        // Days since 1970-01-01.
        let dates: ArrayRef = Arc::new(Date32Array::from(vec![20_460, 20_457]));
        let profile = profile(reader(vec![vec![("day", dates)]]), &Options::default()).unwrap();
        assert_eq!(profile.columns[0].min.as_deref(), Some("2026-01-04"));
        assert_eq!(profile.columns[0].max.as_deref(), Some("2026-01-07"));
    }

    #[test]
    fn switches_to_estimates_past_the_limit() {
        let values: Vec<Option<String>> = (0..1_000)
            .map(|i| {
                Some(if i % 10 == 0 {
                    "common".into()
                } else {
                    format!("v{i}")
                })
            })
            .collect();
        let array: ArrayRef = Arc::new(StringArray::from(values));
        let options = Options {
            top: 1,
            exact_limit: 50,
            ..Options::default()
        };
        let profile = profile(reader(vec![vec![("v", array)]]), &options).unwrap();
        let v = &profile.columns[0];
        assert!(!v.distinct_exact);
        // 900 rare values plus "common": the estimate should be close.
        assert!((850..=950).contains(&v.distinct), "{}", v.distinct);
        assert_eq!(v.top[0].0, "common");
        assert_eq!(v.unique(), Some(false));
    }

    #[test]
    fn a_split_column_adds_up_and_is_the_same_each_time() {
        let batches = |size: usize| -> Vec<Vec<(&str, ArrayRef)>> {
            let texts: Vec<_> = (0..60_000)
                .map(|i| match i % 5 {
                    0 => None,
                    1 | 2 => Some("often".to_string()),
                    _ => Some(format!("text-{i:06}")),
                })
                .collect();
            let chunks = texts.chunks(size);
            chunks
                .map(|texts| {
                    let texts: ArrayRef = Arc::new(StringArray::from(texts.to_vec()));
                    let bytes = cast(&texts, &DataType::Binary).unwrap();
                    vec![("text", texts), ("bytes", bytes)]
                })
                .collect()
        };
        let options = Options {
            exact_limit: 2_000,
            ..Options::default()
        };
        let run = |size| profile(reader(batches(size)), &options).unwrap();
        let first = run(500);
        for column in &first.columns {
            assert_eq!((column.rows, column.nulls), (60_000, 12_000));
            assert!(!column.distinct_exact && column.repeated);
            let error = column.distinct as f64 / 24_001.0 - 1.0;
            assert!(error.abs() < 0.03, "{error}");
            assert_eq!(column.top.len(), 1);
            assert_eq!(column.top[0].0, "often");
            assert!((23_000..=24_000).contains(&column.top[0].1));
        }
        assert_eq!(first.columns[0].min.as_deref(), Some("often"));
        assert_eq!(first.columns[0].max.as_deref(), Some("text-059999"));
        // Whichever thread gets there first, and however far ahead the reader is.
        for _ in 0..20 {
            let again = run(500);
            assert_eq!(format!("{again:?}"), format!("{first:?}"));
        }
        // One batch larger than all that may wait.
        assert_eq!(run(60_000).columns[0].nulls, 12_000);
    }

    #[test]
    fn long_values_switch_to_estimates_by_size() {
        // 80 different values of 1 MiB each: few, but too much to keep. The first comes twice.
        let values = (0..80)
            .chain([0])
            .map(|i| format!("{i}{}", "x".repeat(1 << 20)));
        let array: ArrayRef = Arc::new(StringArray::from_iter_values(values));
        let profile = profile(reader(vec![vec![("v", array)]]), &Options::default()).unwrap();
        let v = &profile.columns[0];
        assert!(!v.distinct_exact);
        assert_eq!(v.distinct, 80);
    }

    #[test]
    fn a_large_column_is_still_known_to_be_unique() {
        let n = 50_000i64;
        // As numbers and as text; each once, and with the first again at the end. In order if
        // `step` is 1, and all over the place if it is large.
        let run = |step: i64, again: i64, unique_limit| {
            let values = (0..n).chain(0..again).map(|i| Some(i * step % n));
            let ids = ints(&values.collect::<Vec<_>>());
            let names = cast(&ids, &DataType::Utf8).unwrap();
            let part = |at| {
                let length = 500.min(ids.len() - at);
                vec![
                    ("id", ids.slice(at, length)),
                    ("name", names.slice(at, length)),
                ]
            };
            let batches = (0..ids.len()).step_by(500).map(part).collect();
            let options = Options {
                exact_limit: 1_000,
                unique_limit,
                ..Options::default()
            };
            profile(reader(batches), &options).unwrap().columns
        };
        // In order, there may be far more than the limit.
        for (step, limit) in [(48_271, 80_000), (1, 80_000), (1, 10_000)] {
            for c in run(step, 0, limit) {
                assert_eq!((c.unique(), c.distinct), (Some(true), n as u64));
                assert!(c.distinct_exact && !c.top_exact);
            }
        }
        for step in [48_271, 1] {
            for c in run(step, 1, 80_000) {
                assert_eq!(c.unique(), Some(false), "{}", c.name);
                assert!(!c.distinct_exact);
            }
        }
        for c in run(48_271, 0, 10_000) {
            assert_eq!(c.unique(), None, "{}", c.name);
            assert!(!c.distinct_exact);
        }
    }

    #[test]
    fn zero_with_and_without_a_minus_is_one_value() {
        let zeros: ArrayRef = Arc::new(Float64Array::from(vec![-0.0, 0.0, 1.0]));
        let profile = profile(reader(vec![vec![("x", zeros)]]), &Options::default()).unwrap();
        let x = &profile.columns[0];
        assert_eq!((x.distinct, x.min.as_deref()), (2, Some("0.0")));
        assert_eq!(x.top, top(&[("0.0", 2), ("1.0", 1)]));
    }

    #[test]
    fn values_without_a_text_are_counted_too() {
        let bytes: ArrayRef = Arc::new(BinaryArray::from(vec![
            Some(b"ok".as_slice()),
            Some(b"\xff\x00"),
            None,
            Some(b"\xfe"),
            Some(b"\xfe"),
        ]));
        let far: ArrayRef = Arc::new(Date64Array::from(vec![
            Some(0),
            Some(i64::MAX),
            None,
            Some(i64::MIN),
            Some(0),
        ]));
        let batch = vec![("bytes", bytes), ("far", far)];
        let profile = profile(reader(vec![batch]), &Options::default()).unwrap();
        let bytes = &profile.columns[0];
        assert_eq!((bytes.nulls, bytes.distinct), (1, 3));
        assert_eq!(bytes.top, top(&[("0xfe", 2), ("0xff00", 1), ("ok", 1)]));
        assert_eq!(bytes.min.as_deref(), Some("ok"));
        assert_eq!(bytes.max.as_deref(), Some("0xff00"));
        assert_eq!(
            (profile.columns[1].nulls, profile.columns[1].distinct),
            (1, 3)
        );
    }

    #[test]
    fn empty_and_blank_texts_are_counted() {
        let texts = strings(&[Some(""), Some(" \t"), Some(" a "), None, Some("")]);
        let short = cast(
            &texts,
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        )
        .unwrap();
        let numbers = ints(&[Some(1); 5]);
        let batch = vec![("text", texts), ("short", short), ("number", numbers)];
        let profile = profile(reader(vec![batch]), &Options::default()).unwrap();
        let blank: Vec<_> = profile.columns.iter().map(|c| (c.empty, c.blank)).collect();
        let text = (Some(2), Some(3));
        assert_eq!(blank, [text, text, (None, None)]);
    }

    #[test]
    fn distinct_is_never_more_than_possible() {
        // The estimates for these are above and below: none may pass the number of values.
        for run in 0..20i64 {
            let values = (0..5_000).map(|i| Some(i * 7_919 + run)).chain([None]);
            let once: Vec<_> = values.collect();
            let mut twice = once.clone();
            twice[4_999] = twice[2_500];
            let options = Options {
                exact_limit: 100,
                unique_limit: 50,
                ..Options::default()
            };
            let batch = vec![("once", ints(&once)), ("twice", ints(&twice))];
            let columns = profile(reader(vec![batch]), &options).unwrap().columns;
            assert!(columns[0].distinct <= 5_000, "{}", columns[0].distinct);
            assert!(columns[1].distinct <= 4_999 + u64::from(!columns[1].repeated));
        }
    }

    #[test]
    fn a_column_without_values_is_not_said_to_be_unique() {
        let batch = vec![
            ("none", ints(&[None, None])),
            ("one", ints(&[Some(1), None])),
        ];
        let some = profile(reader(vec![batch]), &Options::default()).unwrap();
        assert_eq!(some.columns[0].unique(), None);
        assert_eq!(some.columns[1].unique(), Some(true));
        let empty = profile(reader(vec![vec![("x", ints(&[]))]]), &Options::default()).unwrap();
        assert_eq!(empty.columns[0].unique(), None);
    }

    #[test]
    fn samples_are_the_first_different_values() {
        let many = (0..30_000i64).map(|i| Some(i / 20_000)).collect::<Vec<_>>();
        let batches = vec![
            vec![
                ("n", ints(&[None, Some(5), Some(5)])),
                ("t", strings(&[None, None, None])),
            ],
            vec![
                ("n", ints(&[Some(1), Some(9)])),
                ("t", strings(&[Some("b"), Some("a")])),
            ],
        ];
        let options = Options {
            samples: 2,
            ..Options::default()
        };
        let found = profile(reader(batches), &options).unwrap();
        assert_eq!(found.columns[0].samples, ["5", "1"]);
        assert_eq!(found.columns[1].samples, ["b", "a"]);
        // Does not look through the whole column for another value.
        let few = profile(reader(vec![vec![("x", ints(&many))]]), &options).unwrap();
        assert_eq!(few.columns[0].samples, ["0"]);
        let batch = found.to_record_batch();
        let samples = batch.column_by_name("samples").unwrap().as_list::<i32>();
        assert_eq!(samples.value(1).as_string::<i32>().value(1), "a");
    }

    #[test]
    fn list_columns_are_counted_as_text() {
        let mut builder = ListBuilder::new(StringBuilder::new());
        builder.append_value([Some("a"), Some("b")]);
        builder.append_value([Some("a"), Some("b")]);
        builder.append_null();
        let lists: ArrayRef = Arc::new(builder.finish());
        let profile = profile(reader(vec![vec![("tags", lists)]]), &Options::default()).unwrap();
        let tags = &profile.columns[0];
        assert_eq!((tags.nulls, tags.distinct), (1, 1));
        assert_eq!(tags.top, top(&[("[\"a\", \"b\"]", 2)]));
    }

    #[test]
    fn record_batch_has_one_row_per_column() {
        let profile = profile(
            reader(vec![vec![
                ("id", ints(&[Some(1), Some(2)])),
                ("name", strings(&[Some("a"), Some("a")])),
            ]]),
            &Options::default(),
        )
        .unwrap();
        let batch = profile.to_record_batch();
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.num_columns(), 22);
        let top_values = batch.column_by_name("top_values").unwrap().as_list::<i32>();
        let name_top = top_values.value(1);
        let name_top = name_top.as_struct();
        assert_eq!(name_top.column(0).as_string::<i32>().value(0), "a");
        assert_eq!(
            name_top
                .column(1)
                .as_primitive::<arrow::datatypes::UInt64Type>()
                .value(0),
            2
        );
    }

    #[test]
    fn numbers_have_mean_std_and_quartiles() {
        let decimals: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(150), None, Some(250), Some(350)])
                .with_precision_and_scale(10, 2)
                .unwrap(),
        );
        let floats: ArrayRef =
            Arc::new(Float64Array::from(vec![1.0, f64::NAN, f64::INFINITY, 2.0]));
        let profile = profile(
            reader(vec![vec![
                ("whole", ints(&[Some(1), Some(2), Some(3), Some(4)])),
                ("money", decimals),
                ("odd", floats),
                ("text", strings(&[Some("1"), None, None, None])),
            ]]),
            &Options::default(),
        )
        .unwrap();
        let numbers = |name| profile.column(name).unwrap().numbers;
        let whole = numbers("whole").unwrap();
        assert_eq!((whole.q25, whole.median, whole.q75), (1.75, 2.5, 3.25));
        assert_eq!(whole.mean, 2.5);
        assert!((whole.std.unwrap() - (5.0f64 / 3.0).sqrt()).abs() < 1e-12);
        let money = numbers("money").unwrap();
        assert_eq!((money.mean, money.median, money.std), (2.5, 2.5, Some(1.0)));
        assert_eq!(
            profile.column("money").unwrap().max.as_deref(),
            Some("3.50")
        );
        // NaN and infinity count as values, but not towards the average.
        assert_eq!(numbers("odd").unwrap().mean, 1.5);
        assert_eq!(profile.column("odd").unwrap().distinct, 4);
        assert_eq!(numbers("text"), None);
    }

    #[test]
    fn many_different_numbers_are_estimated() {
        let n = 200_000i64;
        // Every number once, and a 7 after each. In one large batch, as pandas can give.
        let values = (0..n).flat_map(|i| [i * 48_271 % n, 7]);
        let array: ArrayRef = Arc::new(Int64Array::from_iter_values(values));
        let options = Options {
            top: 3,
            exact_limit: 1_000,
            ..Options::default()
        };
        let profile = profile(reader(vec![vec![("n", array)]]), &options).unwrap();
        assert_eq!(profile.rows, 2 * n as u64);
        let c = &profile.columns[0];
        assert!(!c.distinct_exact);
        assert!(c.distinct.abs_diff(n as u64) < 6_000, "{}", c.distinct);
        assert_eq!(c.min.as_deref(), Some("0"));
        assert_eq!(c.max.as_deref(), Some("199999"));
        assert_eq!(c.top.len(), 1);
        assert_eq!(c.top[0].0, "7");
        assert_eq!(c.unique(), Some(false));
        let stats = c.numbers.unwrap();
        assert!((stats.mean - (99_999.5 + 7.0) / 2.0).abs() < 1e-6);
        assert_eq!((stats.q25, stats.median), (7.0, 7.0));
        assert!((stats.q75 - 100_000.0).abs() < 1_500.0, "{}", stats.q75);
    }

    #[test]
    fn a_column_of_type_null_is_all_null() {
        let nulls: ArrayRef = Arc::new(NullArray::new(3));
        let profile = profile(reader(vec![vec![("x", nulls)]]), &Options::default()).unwrap();
        let x = &profile.columns[0];
        assert_eq!((x.nulls, x.distinct, x.min.as_deref()), (3, 0, None));
    }

    #[test]
    fn a_text_column_can_start_with_only_nulls() {
        let n = 50_000usize;
        let names: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..n).map(|i| format!("k{}", i * 48_271 % n)),
        ));
        let none = arrow::array::new_null_array(&DataType::Utf8, n);
        // With the number of rows, there is a forecast of how many values are still to come.
        let options = Options {
            exact_limit: 1_000,
            unique_limit: 80_000,
            rows: Some(2 * n as u64),
            ..Options::default()
        };
        for order in [[&none, &names], [&names, &none]] {
            let batches = order.map(|array| vec![("name", array.clone())]);
            let profile = profile(reader(batches.to_vec()), &options).unwrap();
            let name = &profile.columns[0];
            assert_eq!((name.nulls, name.distinct), (n as u64, n as u64));
            assert_eq!(name.unique(), Some(true));
        }
    }

    #[test]
    fn an_error_while_reading_ends_the_profile() {
        let batch = RecordBatch::try_from_iter([("id", ints(&[Some(1)]))]).unwrap();
        let schema = batch.schema();
        let broken = ArrowError::ParseError("bad row".into());
        let reader = RecordBatchIterator::new(vec![Ok(batch), Err(broken)], schema);
        let error = profile(reader, &Options::default()).unwrap_err();
        assert!(error.to_string().contains("bad row"));
    }

    #[test]
    fn exact_distinct_counts() {
        use std::collections::HashSet;
        let n = 60_000u64;
        // In order, mixed up, and with repeats, of which some are far apart.
        let orders: [fn(u64) -> u64; 4] = [
            |i| i,
            |i| i * 48_271 % 60_013,
            |i| i * 48_271 % 20_011,
            |i| i / 2,
        ];
        for order in orders {
            let numbers: Vec<u64> = (0..n).map(order).collect();
            let distinct = numbers.iter().collect::<HashSet<_>>().len() as u64;
            let some = |i: usize| i % 10 != 3;
            let with_nulls = numbers
                .iter()
                .enumerate()
                .map(|(i, v)| some(i).then_some(*v));
            let distinct_some = with_nulls.clone().flatten().collect::<HashSet<_>>().len() as u64;
            let decimals = numbers.iter().map(|&v| i128::from(v) << 70);
            let columns: Vec<(&str, ArrayRef, u64)> = vec![
                (
                    "whole",
                    Arc::new(UInt64Array::from(numbers.clone())),
                    distinct,
                ),
                (
                    "nulls",
                    Arc::new(with_nulls.collect::<UInt64Array>()),
                    distinct_some,
                ),
                (
                    // Beyond what a number with a sign can hold, on both sides of that.
                    "large",
                    Arc::new(
                        numbers
                            .iter()
                            .map(|v| Some((1 << 63) - 30_000 + v))
                            .collect::<UInt64Array>(),
                    ),
                    distinct,
                ),
                (
                    "below zero",
                    Arc::new(
                        numbers
                            .iter()
                            .map(|v| Some(*v as i64 - 30_000))
                            .collect::<Int64Array>(),
                    ),
                    distinct,
                ),
                (
                    "float",
                    Arc::new(
                        numbers
                            .iter()
                            .map(|v| Some(*v as f64 / 7.0))
                            .collect::<Float64Array>(),
                    ),
                    distinct,
                ),
                (
                    "decimal",
                    Arc::new(
                        decimals
                            .map(Some)
                            .collect::<arrow::array::Decimal128Array>(),
                    ),
                    distinct,
                ),
                (
                    "code",
                    Arc::new(
                        numbers
                            .iter()
                            .map(|v| Some(format!("A{v:06}")))
                            .collect::<StringArray>(),
                    ),
                    distinct,
                ),
                (
                    "text",
                    Arc::new(
                        numbers
                            .iter()
                            .map(|v| Some(format!("{v}@x")))
                            .collect::<StringArray>(),
                    ),
                    distinct,
                ),
            ];
            let batch = RecordBatch::try_from_iter(columns.iter().map(|(n, a, _)| (*n, a.clone())));
            let batch = batch.unwrap();
            for bytes in [1 << 30, 1 << 20, 0] {
                let options = Options {
                    exact_limit: 1000,
                    exact_distinct: Some(bytes),
                    ..Options::default()
                };
                let parts = (0..60).map(|i| Ok(batch.slice(i * 1000, 1000)));
                let parts = arrow::array::RecordBatchIterator::new(parts, batch.schema());
                let found = profile(parts, &options).unwrap();
                for (name, array, distinct) in &columns {
                    let column = found.column(name).unwrap();
                    assert_eq!(column.distinct, *distinct, "{name}, {bytes} bytes");
                    assert!(column.distinct_exact && !column.top_exact);
                    let values = array.len() - array.null_count();
                    assert_eq!(column.unique(), Some(*distinct == values as u64), "{name}");
                }
            }
        }
    }
}
