//! Turning a key column into text.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, StringArray, new_null_array};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use arrow::error::ArrowError;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use lolusom_text::{needs_own_text, texts};

/// Above this, no other type holds whole numbers, and all digits would be a long text.
const LARGEST_WHOLE: f64 = 18_446_744_073_709_551_616.0; // 2^64

/// A cast to text with 32-bit places. For a part of a long text, the cast of Arrow looks at the place
/// in the whole, and says that it is too large.
pub(crate) fn to_utf8(array: &ArrayRef) -> Result<ArrayRef, ArrowError> {
    if let Some(text) = array.as_string_opt::<i64>() {
        let places = text.value_offsets();
        let (start, end) = (places[0], places[places.len() - 1]);
        let most = i64::from(i32::MAX);
        if end > most && end - start <= most {
            return Ok(Arc::new(text.iter().collect::<StringArray>()));
        }
    }
    cast(array, &DataType::Utf8)
}

/// The values of a column as text.
///
/// Whole numbers in a floating-point column lose their `.0`, so `1.0` becomes `1`. pandas
/// turns a column of whole numbers into floating point as soon as one is missing, and
/// without this none of its keys would match the same numbers elsewhere. For the same reason a
/// decimal loses the zeros at its end: `1.00` is `1` and `1.50` is `1.5`.
///
/// A time with a time zone is given in UTC, without the zone: `11:00+01:00` becomes `10:00`.
/// So the same moment matches across zones, and a time without a zone is taken to be UTC.
/// Delta tables and databases usually keep a zone and CSV files usually do not.
///
/// A time of exactly midnight is given as just its date, so that it matches a date column.
/// pandas has no type for dates alone and stores them as midnight times.
pub(crate) fn text(array: &ArrayRef) -> Result<ArrayRef, ArrowError> {
    if let DataType::Dictionary(_, values) = array.data_type() {
        return text(&cast(array, values)?);
    }
    if let DataType::RunEndEncoded(_, values) = array.data_type() {
        return text(&cast(array, values.data_type())?);
    }
    if needs_own_text(array.data_type()) {
        return cast(&texts(array, true)?, &DataType::Utf8);
    }
    if let DataType::Timestamp(unit, Some(_)) = array.data_type() {
        // Arrow stores a time with a zone as UTC already, so this only drops the zone.
        return text(&cast(array, &DataType::Timestamp(*unit, None))?);
    }
    let none = || new_null_array(&DataType::Utf8, array.len());
    // One time without a text can fail them all.
    let mut text = match to_utf8(array) {
        Err(_) if array.data_type().is_temporal() => none(),
        text => text?,
    };
    if text.logical_null_count() > array.logical_null_count() {
        // A time far outside the calendar has no text, and would seem to be missing.
        text = far(array, text.as_string())?;
    }
    if let DataType::Timestamp(..) | DataType::Date64 = array.data_type() {
        let short = |time: &'_ str| time.strip_suffix("T00:00:00").unwrap_or(time).to_string();
        let times = text.as_string::<i32>().iter();
        let fixed: StringArray = times.map(|time| time.map(short)).collect();
        return Ok(Arc::new(fixed));
    }
    if array.data_type().is_decimal() {
        let short = |number: &'_ str| match number.contains('.') {
            true => number
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string(),
            false => number.to_string(),
        };
        let numbers = text.as_string::<i32>().iter();
        let fixed: StringArray = numbers.map(|number| number.map(short)).collect();
        return Ok(Arc::new(fixed));
    }
    if !array.data_type().is_floating() {
        return Ok(text);
    }
    let numbers = cast(array, &DataType::Float64)?;
    let numbers = numbers.as_primitive::<Float64Type>();
    let fixed: StringArray = numbers
        .iter()
        .zip(text.as_string::<i32>())
        .map(|(number, text)| {
            let number = number?;
            if number.fract() == 0.0 && number.abs() < LARGEST_WHOLE {
                Some((number as i128).to_string())
            } else {
                text.map(str::to_string)
            }
        })
        .collect();
    Ok(Arc::new(fixed))
}

/// The values of a key column as text. NaN and infinity are no id, but what some tools have for a
/// number that is missing: they count as null, as in `check_key`.
pub fn id(array: &ArrayRef) -> Result<ArrayRef, ArrowError> {
    let text = text(array)?;
    let kind = match array.data_type() {
        DataType::Dictionary(_, values) => values,
        DataType::RunEndEncoded(_, values) => values.data_type(),
        kind => kind,
    };
    if !kind.is_floating() {
        return Ok(text);
    }
    let numbers = cast(array, &DataType::Float64)?;
    let numbers = numbers.as_primitive::<Float64Type>();
    if numbers.iter().flatten().all(f64::is_finite) {
        return Ok(text);
    }
    let texts = numbers.iter().zip(text.as_string::<i32>());
    let ids = texts.map(|(number, text)| text.filter(|_| number.is_some_and(f64::is_finite)));
    Ok(Arc::new(ids.collect::<StringArray>()))
}

/// Puts something in the place of each value that has no text: the message that says so, which has
/// its number.
fn far(array: &ArrayRef, text: &StringArray) -> Result<ArrayRef, ArrowError> {
    let options = FormatOptions::default();
    let formatter = ArrayFormatter::try_new(array, &options)?;
    let nulls = array.logical_nulls();
    let filled = |i: usize| nulls.as_ref().is_none_or(|nulls| nulls.is_valid(i));
    let texts = (0..array.len()).map(|i| {
        filled(i).then(|| match text.is_valid(i) {
            true => text.value(i).to_string(),
            false => (formatter.value(i).try_to_string()).unwrap_or_else(|e| e.to_string()),
        })
    });
    Ok(Arc::new(texts.collect::<StringArray>()))
}
