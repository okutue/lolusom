//! The part of [`days`](crate::days) for files: what a database does by itself, counting and
//! adding up per day and taking only some days, is done here on the rows as they are read.

use std::collections::HashMap;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Date32Array, RecordBatch};
use arrow::array::{RecordBatchReader, new_empty_array};
use arrow::compute::{CastOptions, cast, cast_with_options, filter_record_batch};
use arrow::datatypes::{DataType, Date32Type, Decimal128Type, DecimalType, Float64Type, SchemaRef};
use arrow::error::ArrowError;
use chrono::NaiveDate;

use crate::days::{Counts, Day, Days, Sum, Total, add_day};
use crate::{BatchReader, SourceError};

/// Counts the rows per day, and adds up the columns `totals`.
pub(crate) fn count(
    reader: BatchReader,
    date: &str,
    totals: &[String],
) -> Result<Counts, SourceError> {
    let schema = reader.schema();
    let find = |name: &String| {
        let missing = |_| SourceError::MissingColumn(name.clone());
        schema.index_of(name).map_err(missing)
    };
    let at_date = find(&date.to_string())?;
    let at_totals = totals.iter().map(find).collect::<Result<Vec<_>, _>>()?;
    // An error before anything is read, and not only if there are rows.
    for (name, &at) in totals.iter().zip(&at_totals) {
        numbers(&new_empty_array(schema.field(at).data_type()), name)?;
    }

    let mut places: HashMap<Option<i32>, usize> = HashMap::new();
    let mut found: Vec<Found> = Vec::new();
    // For each row of a batch, where its day is in `found`.
    let mut at_rows: Vec<usize> = Vec::new();
    for batch in reader {
        let batch = batch?;
        at_rows.clear();
        let mut last: Option<(Option<i32>, usize)> = None;
        for day in &days(batch.column(at_date), date)? {
            // Rows next to each other are often of the same day.
            let at = match last {
                Some((same, at)) if same == day => at,
                _ => *places.entry(day).or_insert_with(|| {
                    found.push(Found::new(totals.len()));
                    found.len() - 1
                }),
            };
            last = Some((day, at));
            found[at].rows += 1;
            at_rows.push(at);
        }
        for (i, (name, &at)) in totals.iter().zip(&at_totals).enumerate() {
            match numbers(batch.column(at), name)? {
                Numbers::Exact(numbers, scale) => {
                    let numbers = numbers.as_primitive::<Decimal128Type>();
                    for (&at, number) in at_rows.iter().zip(numbers) {
                        let Some(number) = number else { continue };
                        let total = &mut found[at].totals[i];
                        total.filled += 1;
                        total.scale = scale;
                        total.exact = total.exact.and_then(|sum| sum.checked_add(number));
                    }
                }
                Numbers::Float(numbers) => {
                    let numbers = numbers.as_primitive::<Float64Type>();
                    for (&at, number) in at_rows.iter().zip(numbers) {
                        let Some(number) = number else { continue };
                        let total = &mut found[at].totals[i];
                        total.filled += 1;
                        total.is_float = true;
                        total.add(number);
                    }
                }
            }
        }
    }
    let mut counts = Counts::new();
    for (day, at) in places {
        add_day(&mut counts, day, found[at].finish());
    }
    Ok(counts)
}

/// What is found for a day, so far.
struct Found {
    rows: i64,
    totals: Vec<Adding>,
}

struct Adding {
    filled: i64,
    /// Without its point. None if it became too large.
    exact: Option<i128>,
    /// How many digits of `exact` are after the point.
    scale: i8,
    is_float: bool,
    float: f64,
    /// What the additions to `float` lost, by Neumaier's method. Without it, a day with many
    /// rows would seem to differ from the database's sum.
    lost: f64,
}

impl Adding {
    fn add(&mut self, number: f64) {
        let sum = self.float + number;
        self.lost += if self.float.abs() >= number.abs() {
            (self.float - sum) + number
        } else {
            (number - sum) + self.float
        };
        self.float = sum;
    }
}

impl Found {
    fn new(totals: usize) -> Found {
        let nothing = || Adding {
            filled: 0,
            exact: Some(0),
            scale: 0,
            is_float: false,
            float: 0.0,
            lost: 0.0,
        };
        Found {
            rows: 0,
            totals: (0..totals).map(|_| nothing()).collect(),
        }
    }

    fn finish(&self) -> Day {
        let total = |total: &Adding| {
            let sum = match total.exact {
                _ if total.filled == 0 => Sum::Nothing,
                _ if total.is_float => Sum::Float(total.float + total.lost),
                None => Sum::Unknown,
                Some(sum) => Sum::exact(&Decimal128Type::format_decimal(sum, 38, total.scale)),
            };
            Total {
                sum,
                filled: total.filled,
            }
        };
        Day {
            rows: self.rows,
            totals: self.totals.iter().map(total).collect(),
            is_far: false,
        }
    }
}

enum Numbers {
    /// Decimals, with this many digits after the point.
    Exact(ArrayRef, i8),
    Float(ArrayRef),
}

/// A column as numbers to add up. An error if it does not have numbers.
fn numbers(column: &ArrayRef, name: &str) -> Result<Numbers, ArrowError> {
    let scale = match column.data_type() {
        DataType::Decimal32(_, scale)
        | DataType::Decimal64(_, scale)
        | DataType::Decimal128(_, scale)
        | DataType::Decimal256(_, scale) => *scale,
        kind if kind.is_integer() => 0,
        // No row has a value, so there is nothing to add up.
        DataType::Null => 0,
        kind if kind.is_floating() => {
            return Ok(Numbers::Float(cast(column, &DataType::Float64)?));
        }
        other => {
            return Err(ArrowError::ComputeError(format!(
                "counting per day: column {name:?} has no numbers to add up, but {other}"
            )));
        }
    };
    let exact = strict(column, &DataType::Decimal128(38, scale))?;
    Ok(Numbers::Exact(exact, scale))
}

/// A cast in which a value that does not fit is an error. By default it becomes null.
fn strict(column: &ArrayRef, to: &DataType) -> Result<ArrayRef, ArrowError> {
    let options = CastOptions {
        safe: false,
        ..Default::default()
    };
    cast_with_options(column, to, &options)
}

/// The day of each row, in UTC for times with a time zone. Text has to start with YYYY-MM-DD, and
/// an empty one is no day.
fn days(column: &ArrayRef, name: &str) -> Result<Date32Array, ArrowError> {
    let days = match column.data_type() {
        // Arrow keeps these in UTC already, so this only drops the zone.
        DataType::Timestamp(unit, Some(_)) => {
            let utc = cast(column, &DataType::Timestamp(*unit, None))?;
            strict(&utc, &DataType::Date32)?
        }
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, None) | DataType::Null => {
            strict(column, &DataType::Date32)?
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            let text = cast(column, &DataType::Utf8)?;
            let day = |text: &str| {
                let date = text.get(..10).filter(|_| {
                    let rest = &text.as_bytes()[10..];
                    matches!(rest.first(), None | Some(b'T' | b' '))
                });
                date.and_then(|date| date.parse::<NaiveDate>().ok())
                    .map(Date32Type::from_naive_date)
                    .ok_or_else(|| {
                        ArrowError::ComputeError(format!(
                            "column {name:?} has {text:?}, which is not a YYYY-MM-DD date"
                        ))
                    })
            };
            return text
                .as_string::<i32>()
                .iter()
                .map(|text| text.filter(|text| !text.is_empty()).map(day).transpose())
                .collect();
        }
        other => {
            return Err(ArrowError::ComputeError(format!(
                "column {name:?} has no dates, but {other}"
            )));
        }
    };
    Ok(days.as_primitive::<Date32Type>().clone())
}

/// Only the rows of some days.
pub(crate) fn only(reader: BatchReader, days: Days) -> Result<BatchReader, SourceError> {
    let at = reader
        .schema()
        .index_of(&days.date)
        .map_err(|_| SourceError::MissingColumn(days.date.clone()))?;
    let number = Date32Type::from_naive_date;
    let ranges = days.ranges.iter().map(|(a, b)| (number(*a), number(*b)));
    Ok(Box::new(Only {
        ranges: ranges.collect(),
        days,
        at,
        reader,
    }))
}

struct Only {
    reader: BatchReader,
    days: Days,
    /// The same as in `days`, as Arrow has them.
    ranges: Vec<(i32, i32)>,
    /// Where the column with the date is.
    at: usize,
}

impl Only {
    fn wanted(&self, batch: &RecordBatch) -> Result<RecordBatch, ArrowError> {
        if self.days.all {
            return Ok(batch.clone());
        }
        let is_wanted = |day: Option<i32>| match day {
            None => self.days.undated,
            Some(day) => {
                // The last range that starts by then.
                let next = self.ranges.partition_point(|(from, _)| *from <= day);
                next > 0 && day <= self.ranges[next - 1].1
            }
        };
        let days = days(batch.column(self.at), &self.days.date)?;
        let wanted: BooleanArray = days.iter().map(|day| Some(is_wanted(day))).collect();
        filter_record_batch(batch, &wanted)
    }
}

impl Iterator for Only {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.ranges.is_empty() && !self.days.undated {
            return None; // Then there is no need to read at all.
        }
        let batch = self.reader.next()?;
        Some(batch.and_then(|batch| self.wanted(&batch)))
    }
}

impl RecordBatchReader for Only {
    fn schema(&self) -> SchemaRef {
        self.reader.schema()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        Decimal128Array, Float64Array, Int64Array, RecordBatchIterator, StringArray,
        TimestampMicrosecondArray,
    };

    use super::*;

    fn reader(columns: Vec<(&str, ArrayRef)>) -> BatchReader {
        let batch = RecordBatch::try_from_iter_with_nullable(
            columns
                .into_iter()
                .map(|(name, column)| (name, column, true)),
        )
        .unwrap();
        let schema = batch.schema();
        // In two parts, so that a day is spread over both.
        let half = batch.num_rows() / 2;
        let parts = [
            batch.slice(0, half),
            batch.slice(half, batch.num_rows() - half),
        ];
        Box::new(RecordBatchIterator::new(parts.map(Ok), schema))
    }

    fn dates(days: &[Option<i32>]) -> ArrayRef {
        Arc::new(Date32Array::from(days.to_vec()))
    }

    fn day(number: i32) -> NaiveDate {
        Date32Type::to_naive_date_opt(number).unwrap()
    }

    #[test]
    fn rows_and_totals_are_added_up_per_day() {
        let amounts = Decimal128Array::from(vec![Some(150), None, Some(-25), Some(5), None]);
        let columns = vec![
            ("d", dates(&[Some(1), Some(2), Some(1), None, Some(2)])),
            (
                "amount",
                Arc::new(amounts.with_precision_and_scale(12, 2).unwrap()) as ArrayRef,
            ),
            (
                "n",
                Arc::new(Int64Array::from(vec![i64::MAX, 1, i64::MAX, 3, 4])),
            ),
            (
                "f",
                Arc::new(Float64Array::from(vec![1e16, 0.5, 1.0, 1.0, 0.25])),
            ),
        ];
        let totals = ["amount", "n", "f"].map(String::from);
        let counts = count(reader(columns), "d", &totals).unwrap();
        let is = |day: Option<NaiveDate>, rows, sums: [(Sum, i64); 3]| {
            let totals = sums.map(|(sum, filled)| Total { sum, filled }).into();
            assert!(
                counts[&day].is_same(&Day {
                    rows,
                    totals,
                    is_far: false
                }),
                "{:?}",
                counts[&day]
            );
        };
        let exact = Sum::exact;
        // The whole numbers do not fit in an i64 together.
        let large = [
            (exact("1.25"), 2),
            (exact("18446744073709551614"), 2),
            (Sum::Float(10_000_000_000_000_001.0), 2),
        ];
        is(Some(day(1)), 2, large);
        is(
            Some(day(2)),
            2,
            [(Sum::Nothing, 0), (exact("5"), 2), (exact("0.75"), 2)],
        );
        is(
            None,
            1,
            [(exact("0.05"), 1), (exact("3"), 1), (exact("1"), 1)],
        );
    }

    #[test]
    fn only_columns_of_numbers_are_added_up() {
        let error = |totals: &str| {
            let text: ArrayRef = Arc::new(StringArray::from(vec!["a", "b"]));
            let columns = vec![("d", dates(&[Some(1), Some(2)])), ("t", text)];
            let result = count(reader(columns), "d", &[totals.to_string()]);
            result.err().unwrap().to_string()
        };
        assert!(
            error("t").contains("\"t\" has no numbers to add up"),
            "{}",
            error("t")
        );
        assert!(error("x").contains("\"x\" is not in the data"));
    }

    #[test]
    fn days_are_in_utc() {
        // Half past eleven in the evening in UTC, which is the next day in Paris.
        let late = TimestampMicrosecondArray::from(vec![84_600_000_000]);
        let paris: ArrayRef = Arc::new(late.with_timezone("Europe/Paris"));
        assert_eq!(days(&paris, "d").unwrap().value(0), 0);

        let text: ArrayRef = Arc::new(StringArray::from(vec![
            Some("1970-01-02"),
            Some("1970-01-03T23:00:00+02:00"),
            Some(""),
            None,
        ]));
        let found = days(&text, "d").unwrap();
        assert_eq!(
            found.iter().collect::<Vec<_>>(),
            [Some(1), Some(2), None, None]
        );
        for bad in ["3-1-1970", "1970-01-021", "", "ééééééé"]
            .iter()
            .filter(|t| !t.is_empty())
        {
            let text: ArrayRef = Arc::new(StringArray::from(vec![*bad]));
            assert!(days(&text, "d").is_err(), "{bad}");
        }
    }

    #[test]
    fn only_the_rows_of_the_wanted_days_are_left() {
        let left = |ranges: &[(i32, i32)], undated| {
            let numbers: ArrayRef = Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4, 5]));
            let dates = dates(&[Some(1), Some(5), None, Some(3), Some(9), Some(4)]);
            let wanted = Days {
                date: "d".into(),
                ranges: ranges.iter().map(|(a, b)| (day(*a), day(*b))).collect(),
                undated,
                all: false,
            };
            let only = wanted
                .of(reader(vec![("n", numbers), ("d", dates)]))
                .unwrap();
            only.flat_map(|batch| {
                let batch = batch.unwrap();
                let numbers = batch
                    .column(0)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                numbers.values().to_vec()
            })
            .collect::<Vec<_>>()
        };
        assert_eq!(left(&[(1, 1), (4, 6)], false), [0, 1, 5]);
        assert_eq!(left(&[(2, 3)], true), [2, 3]);
        assert_eq!(left(&[], true), [2]);
        assert!(left(&[], false).is_empty());
    }
}
