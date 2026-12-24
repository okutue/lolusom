//! Turning a column into days.

use arrow::array::{Array, ArrayRef, AsArray, Date32Array};
use arrow::compute::{CastOptions, cast, cast_with_options};
use arrow::datatypes::{DataType, Date32Type};
use chrono::NaiveDate;

use crate::KeydiffError;

/// The day of each row, as Arrow dates: days since 1970-01-01. Nulls and empty text give null; anything else must be a date.
///
/// A timestamp with a time zone gives the day in that zone. Text gives the date it starts
/// with, as written: `2026-01-04T23:30:00+02:00` is 4 January.
pub(crate) fn days(array: &ArrayRef, column: &str) -> Result<Date32Array, KeydiffError> {
    match array.data_type() {
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _) => {
            // By default a value that does not fit becomes null; we want to hear about it.
            let strict = CastOptions {
                safe: false,
                ..Default::default()
            };
            let dates = cast_with_options(array, &DataType::Date32, &strict)?;
            Ok(dates.as_primitive::<Date32Type>().clone())
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            let text = cast(array, &DataType::Utf8)?;
            text.as_string::<i32>()
                .iter()
                .map(|value| match value {
                    None | Some("") => Ok(None),
                    Some(value) => parse(value)
                        .map(|day| Some(Date32Type::from_naive_date(day)))
                        .ok_or_else(|| KeydiffError::BadDate {
                            column: column.to_string(),
                            value: value.to_string(),
                        }),
                })
                .collect()
        }
        // A column with no values at all has no type of its own.
        DataType::Null => Ok(Date32Array::new_null(array.len())),
        other => Err(KeydiffError::NotDates {
            column: column.to_string(),
            data_type: other.to_string(),
        }),
    }
}

/// `YYYY-MM-DD`, alone or followed by a time.
fn parse(value: &str) -> Option<NaiveDate> {
    let date = value.get(..10)?;
    let rest = &value[10..];
    if !rest.is_empty() && !rest.starts_with(['T', ' ']) {
        return None;
    }
    date.parse().ok()
}
