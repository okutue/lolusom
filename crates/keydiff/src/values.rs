//! Comparing the other columns of the rows that are in both sides.
//!
//! The two sides often store the same value differently: `10.50` is a decimal in a database, a
//! floating-point number in pandas and text in a file. So [`plan`] first looks at the types a
//! column has on both sides and picks what to compare it as, its [`Kind`]. Each side then
//! turns its values into text in one agreed form, and equal values have equal text.
//!
//! Making text of every number is slow, though. So if both sides have about the same type,
//! the values are kept as they are, as bytes, and only those that differ become text.
//!
//! A null and an empty text count as equal, as in a key: a CSV file cannot tell them apart.
//! The text `007` is not the number 7: a lost zero is a mistake worth finding.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use arrow::array::{Array, ArrayData, ArrayRef, AsArray, StringArray, StringBuilder, make_array};
use arrow::buffer::{Buffer, NullBuffer};
use arrow::compute::{CastOptions, cast, cast_with_options};
use arrow::datatypes::{DataType, Field, Float32Type, Float64Type, Schema, TimeUnit};
use arrow::error::ArrowError;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use chrono::NaiveDate;

use crate::folders::{is_from_folder, is_guessed};
use crate::{Key, KeydiffError, index_of, key, key_indexes};

/// How many changed rows to keep in full when nothing else is asked for.
pub const DEFAULT_MAX_CHANGED: usize = 100_000;

/// Which values to compare, and how strictly.
#[derive(Debug, Clone, Default)]
pub struct ValueOptions {
    /// The columns to compare. Empty means every column that both sides have.
    pub columns: Vec<String>,
    /// Columns to leave out, such as the time a row was loaded.
    pub ignore: Vec<String>,
    /// How far apart two numbers can be and still count as equal.
    pub tolerance: f64,
    /// The same for single columns, instead of `tolerance`.
    pub tolerances: BTreeMap<String, f64>,
}

/// What a column is compared as.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Text,
    Number {
        tolerance: f64,
        /// One side has 32-bit floating point, which holds about 7 digits: compare as many.
        single: bool,
        /// One side has floating point, so `1e20` can stand for a longer number.
        floating: bool,
        /// One side has whole numbers or decimals and the other floating point. A whole number that
        /// lost digits on its way through floating point is then another number.
        whole: bool,
    },
    Time,
    Boolean,
}

/// One column to compare.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueColumn {
    pub name: String,
    pub kind: Kind,
    /// The type that both sides can be turned into without loss, to compare the bytes. If
    /// there is none, the text is compared.
    pub(crate) raw: Option<DataType>,
}

/// What will be compared.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plan {
    pub columns: Vec<ValueColumn>,
    /// Columns that only the source has, and so cannot be compared.
    pub only_source: Vec<String>,
    /// Columns that only the target has.
    pub only_target: Vec<String>,
    /// Those of `only_source` that come from the names of folders, not from the data.
    pub from_folders: Vec<String>,
}

/// Decides which columns to compare, and as what. `key` is as in [`crate::Columns`].
pub fn plan(
    source: &Schema,
    target: &Schema,
    key: &[String],
    options: &ValueOptions,
) -> Result<Plan, KeydiffError> {
    // Without a named key each side uses its first column, and those can have different names.
    let keys = |schema: &Schema| -> Result<Vec<String>, KeydiffError> {
        let indexes = key_indexes(schema, key)?;
        let names = indexes.iter().map(|&i| schema.field(i).name().clone());
        Ok(names.collect())
    };
    let (source_keys, target_keys) = (keys(source)?, keys(target)?);

    let is_known = |name: &String| source.index_of(name).is_ok() || target.index_of(name).is_ok();
    for name in options.ignore.iter().chain(options.tolerances.keys()) {
        if !is_known(name) {
            return Err(KeydiffError::MissingColumn(name.clone()));
        }
    }

    let others = |schema: &Schema, keys: &[String]| -> Vec<String> {
        let names = schema.fields().iter().map(|field| field.name());
        names
            .filter(|name| !keys.contains(name) && !options.ignore.contains(name))
            .cloned()
            .collect()
    };
    let mut plan = Plan::default();
    let names = if options.columns.is_empty() {
        let theirs = others(target, &target_keys);
        let ours = others(source, &source_keys);
        plan.only_target = theirs
            .iter()
            .filter(|name| !ours.contains(name))
            .cloned()
            .collect();
        let (both, only): (Vec<_>, Vec<_>) =
            ours.into_iter().partition(|name| theirs.contains(name));
        let fields = source.fields().iter().filter(|f| is_from_folder(f));
        let names = fields.map(|field| field.name().clone());
        plan.from_folders = names.filter(|name| only.contains(name)).collect();
        plan.only_source = only;
        both
    } else {
        let wanted = options.columns.iter();
        wanted
            .filter(|name| !options.ignore.contains(name))
            .cloned()
            .collect()
    };

    for name in names {
        let ours = source.field(index_of(source, &name)?);
        let theirs = target.field(index_of(target, &name)?);
        let is_loose = |f: &Field| is_guessed(f) || *f.data_type() == DataType::Null;
        let is_loose = is_loose(ours) || is_loose(theirs);
        let (source, target) = (plain(ours.data_type()), plain(theirs.data_type()));
        let own = options.tolerances.get(&name);
        let mut kind = kind(source, target, *own.unwrap_or(&options.tolerance));
        // On some days a column of numbers in a CSV file has none, or has `N/A` too.
        if let Some(tolerance) = own
            && is_loose
            && kind == Kind::Text
            && [source, target]
                .iter()
                .all(|t| is_text(t) || **t == DataType::Null)
        {
            kind = Kind::Number {
                tolerance: *tolerance,
                single: false,
                floating: true,
                whole: false,
            };
        }
        if own.is_some() && !matches!(kind, Kind::Number { .. }) {
            return Err(KeydiffError::NotNumbers {
                column: name,
                data_type: format!("{source} and {target}"),
            });
        }
        let raw = raw(source, target);
        plan.columns.push(ValueColumn { name, kind, raw });
    }
    let has_none = |schema: &Schema, keys: &[String]| {
        let names = others(schema, keys);
        let own = |name: &String| !schema.field_with_name(name).is_ok_and(is_from_folder);
        !names.iter().any(own)
    };
    let is_only_key = has_none(source, &source_keys) && has_none(target, &target_keys);
    if plan.columns.is_empty() && !(is_only_key && options.columns.is_empty()) {
        return Err(KeydiffError::NoValues);
    }
    Ok(plan)
}

/// The type of the values themselves, however they are stored.
fn plain(data_type: &DataType) -> &DataType {
    match data_type {
        DataType::Dictionary(_, values) => plain(values),
        DataType::RunEndEncoded(_, values) => plain(values.data_type()),
        other => other,
    }
}

/// The type of one side decides if the other has only text, or no values at all.
fn kind(source: &DataType, target: &DataType, tolerance: f64) -> Kind {
    let either = |is: fn(&DataType) -> bool| is(source) || is(target);
    // What can be read as the other type. A number of days is not a date.
    let both = |is: fn(&DataType) -> bool| {
        [source, target]
            .iter()
            .all(|t| is(t) || is_text(t) || **t == DataType::Null)
    };
    let is_time = |t: &DataType| {
        matches!(
            t,
            DataType::Date32 | DataType::Date64 | DataType::Timestamp(..)
        )
    };
    let is_number = |t: &DataType| t.is_numeric();
    let is_boolean = |t: &DataType| *t == DataType::Boolean;
    if either(is_boolean) && both(|t| *t == DataType::Boolean || t.is_numeric()) {
        Kind::Boolean
    } else if either(is_number) && both(is_number) {
        let is_single = |t: &DataType| matches!(t, DataType::Float32 | DataType::Float16);
        let exact =
            either(DataType::is_integer) || (either(DataType::is_decimal) && !either(is_single));
        let whole = exact && either(DataType::is_floating);
        Kind::Number {
            tolerance,
            single: !whole && either(is_single),
            floating: either(DataType::is_floating),
            whole,
        }
    } else if either(is_time) && both(is_time) {
        Kind::Time
    } else {
        Kind::Text
    }
}

/// See [`ValueColumn::raw`].
fn raw(source: &DataType, target: &DataType) -> Option<DataType> {
    let both = |is: fn(&DataType) -> bool| is(source) && is(target);
    let is_whole = |t: &DataType| t.is_integer() && *t != DataType::UInt64;
    if both(is_whole) {
        return Some(DataType::Int64);
    }
    match (source, target) {
        (DataType::Float64, DataType::Float64) => Some(DataType::Float64),
        (DataType::Float32, DataType::Float32 | DataType::Float64)
        | (DataType::Float64, DataType::Float32) => Some(DataType::Float32),
        // Stored in UTC, whatever the zone.
        (DataType::Timestamp(a, _), DataType::Timestamp(b, _)) if a == b => {
            Some(DataType::Timestamp(*a, None))
        }
        (DataType::Decimal128(p, a), DataType::Decimal128(q, b)) if a == b => {
            Some(DataType::Decimal128(*p.max(q), *a))
        }
        (DataType::Date32, DataType::Date32) | (DataType::UInt64, DataType::UInt64) => {
            Some(source.clone())
        }
        _ => None,
    }
}

/// The values of one column of a batch, ready to pack.
pub(crate) enum Values {
    Text(StringArray),
    /// Each value takes `width` bytes.
    Raw {
        bytes: Buffer,
        width: usize,
        nulls: Option<NullBuffer>,
    },
}

impl ValueColumn {
    pub(crate) fn read(&self, array: &ArrayRef) -> Result<Values, ArrowError> {
        let Some(raw) = &self.raw else {
            let text = self.kind.text(array)?;
            return Ok(Values::Text(text.as_string::<i32>().clone()));
        };
        let strict = CastOptions {
            safe: false,
            ..Default::default()
        };
        let mut array = cast_with_options(array, raw, &strict)?;
        // There are two zeros and many ways to store NaN: use one of each.
        if let Some(numbers) = array.as_primitive_opt::<Float64Type>() {
            let same = |x: f64| if x.is_nan() { f64::NAN } else { x + 0.0 };
            array = Arc::new(numbers.unary::<_, Float64Type>(same));
        } else if let Some(numbers) = array.as_primitive_opt::<Float32Type>() {
            let same = |x: f32| if x.is_nan() { f32::NAN } else { x + 0.0 };
            array = Arc::new(numbers.unary::<_, Float32Type>(same));
        }
        let width = raw.primitive_width().expect("a type of fixed width");
        let data = array.to_data();
        Ok(Values::Raw {
            bytes: data.buffers()[0].slice_with_length(data.offset() * width, data.len() * width),
            width,
            nulls: array.nulls().filter(|n| n.null_count() > 0).cloned(),
        })
    }

    /// A packed value as text. Empty for a null.
    fn text<'a>(&self, value: &'a [u8]) -> Cow<'a, str> {
        match &self.raw {
            Some(raw) if !value.is_empty() => {
                let data = ArrayData::builder(raw.clone())
                    .len(1)
                    .add_buffer(Buffer::from(value))
                    .build()
                    .expect("one value of this type");
                let text = self.kind.text(&make_array(data));
                let text = text.expect("it could be read, so it can be shown");
                Cow::Owned(text.as_string::<i32>().value(0).to_string())
            }
            _ => Cow::Borrowed(std::str::from_utf8(value).expect("it was text when packed")),
        }
    }
}

fn is_text(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

impl Kind {
    /// The values of a column as text, in the form that both sides agree on.
    pub(crate) fn text(self, array: &ArrayRef) -> Result<ArrayRef, ArrowError> {
        // Text kept in a dictionary is the same text.
        if let DataType::Dictionary(_, values) = array.data_type() {
            return self.text(&cast(array, values)?);
        }
        if is_text(array.data_type()) {
            let text = cast(array, &DataType::Utf8)?;
            return self.read(&text);
        }
        match self {
            Kind::Number { single, whole, .. } => numbers(array, single, whole),
            // Of the numbers, only 1 and 0 stand for true and false.
            Kind::Boolean if array.data_type().is_numeric() => {
                self.read(&numbers(array, false, false)?)
            }
            Kind::Boolean => {
                let flags = cast(array, &DataType::Boolean)?;
                cast(&flags, &DataType::Utf8)
            }
            Kind::Time | Kind::Text => match key::text(array) {
                Ok(text) => Ok(text),
                Err(_) => formatted(array),
            },
        }
    }

    /// For a text column: puts the values in the agreed form if they can be read as this kind.
    /// The others stay as they are, and so differ from any that can.
    fn read(self, text: &ArrayRef) -> Result<ArrayRef, ArrowError> {
        let values = text.as_string::<i32>();
        match self {
            Kind::Text => Ok(text.clone()),
            Kind::Number { single, .. } => Ok(map(values, |value, out| {
                let trimmed = value.trim();
                match trimmed.parse::<f64>() {
                    Ok(_) if has_extra_zero(trimmed) => out.push_str(value),
                    Ok(_) if single => push_single(trimmed.parse().unwrap_or(f32::NAN), out),
                    Ok(number) if !push_decimal(trimmed, out) => push_number(number, out),
                    Ok(_) => {}
                    Err(_) => out.push_str(value),
                }
            })),
            Kind::Boolean => Ok(map(values, |value, out| {
                out.push_str(match value.trim().to_ascii_lowercase().as_str() {
                    "true" | "t" | "1" => "true",
                    "false" | "f" | "0" => "false",
                    _ => value,
                })
            })),
            Kind::Time => {
                let loose = CastOptions {
                    safe: true,
                    ..Default::default()
                };
                let to = DataType::Timestamp(TimeUnit::Nanosecond, None);
                // Nanoseconds end in 2262, but "no end date" is often 9999-12-31.
                let far = DataType::Timestamp(TimeUnit::Microsecond, None);
                let near = key::text(&cast_with_options(text, &to, &loose)?)?;
                let far = key::text(&cast_with_options(text, &far, &loose)?)?;
                let (near, far) = (near.as_string::<i32>(), far.as_string::<i32>());
                let merged: StringArray = (0..values.len())
                    .map(|i| {
                        let first = [near, far, values].into_iter().find(|t| t.is_valid(i));
                        first.map(|t| t.value(i))
                    })
                    .collect();
                Ok(Arc::new(merged))
            }
        }
    }

    /// Whether two values with different text are equal after all.
    fn is_close(self, a: &str, b: &str) -> bool {
        let Kind::Number {
            tolerance,
            floating,
            whole,
            ..
        } = self
        else {
            return false;
        };
        // The text of a whole number has every digit.
        let are_whole = whole && !a.contains('.') && !b.contains('.');
        if tolerance == 0.0 && (!floating || are_whole) {
            return false;
        }
        if has_extra_zero(a) || has_extra_zero(b) {
            return false;
        }
        // Large numbers without floating point have digits that it would lose.
        if (!floating || are_whole)
            && let Some(apart) = exactly_apart(a, b)
        {
            return apart <= tolerance;
        }
        let (Ok(a), Ok(b)) = (a.parse::<f64>(), b.parse::<f64>()) else {
            return false;
        };
        if !a.is_finite() || !b.is_finite() {
            return a == b;
        }
        // 1.01 - 1.00 is a little more than 0.01 in floating point.
        let rounding = if tolerance == 0.0 {
            0.0
        } else {
            4.0 * f64::EPSILON * a.abs().max(b.abs())
        };
        a == b || (a - b).abs() <= tolerance + rounding
    }
}

/// How far apart two numbers in plain digits are. `None` if one is not, or is too long.
fn exactly_apart(a: &str, b: &str) -> Option<f64> {
    let scale = |text: &str| text.split_once('.').map_or(0, |(_, part)| part.len());
    let digits = scale(a).max(scale(b));
    let number = |text: &str| -> Option<i128> {
        let zeros = "0".repeat(digits - scale(text));
        let plain = |b: u8| b.is_ascii_digit() || matches!(b, b'.' | b'-');
        let text = Some(text).filter(|text| text.bytes().all(plain))?;
        format!("{}{zeros}", text.replacen('.', "", 1)).parse().ok()
    };
    let apart = number(a)?.checked_sub(number(b)?)?.unsigned_abs();
    // The nearest to the exact number, as a tolerance of 0.01 is to that.
    format!("{apart}e-{digits}").parse().ok()
}

/// Any number type as text without needless zeros: `10.50` and `10.5` become the same.
///
/// With `whole`, a large number in floating point has all of its digits, and not only as many as
/// it takes to tell it from others.
fn numbers(array: &ArrayRef, single: bool, whole: bool) -> Result<ArrayRef, ArrowError> {
    if single {
        let numbers = cast(array, &DataType::Float32)?;
        let numbers = numbers.as_primitive::<Float32Type>();
        return Ok(build(numbers.iter(), push_single));
    }
    match array.data_type() {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => {
            let numbers = cast(array, &DataType::Float64)?;
            let numbers = numbers.as_primitive::<Float64Type>();
            Ok(build(numbers.iter(), |number: f64, out| {
                if whole && number.is_finite() && number.fract() == 0.0 {
                    let number = if number == 0.0 { 0.0 } else { number };
                    write!(out, "{number:.0}").expect("writing to text works");
                } else {
                    push_number(number, out);
                }
            }))
        }
        t if t.is_integer() => cast(array, &DataType::Utf8),
        _ => {
            let text = cast(array, &DataType::Utf8)?;
            Ok(map(text.as_string::<i32>(), |value, out| {
                if !push_decimal(value, out) {
                    out.push_str(value);
                }
            }))
        }
    }
}

/// The shortest text that gives the same number again. Whole numbers have no `.0`.
fn push_number(number: f64, out: &mut String) {
    // Minus zero is zero.
    let number = if number == 0.0 { 0.0 } else { number };
    write!(out, "{number}").expect("writing to text works");
}

fn push_single(number: f32, out: &mut String) {
    let number = if number == 0.0 { 0.0 } else { number };
    write!(out, "{number}").expect("writing to text works");
}

/// Whether a number has a zero in front that numbers do not have, as in `007`.
fn has_extra_zero(text: &str) -> bool {
    let digits = text.trim_start_matches(['-', '+']).as_bytes();
    digits.len() > 1 && digits[0] == b'0' && digits[1].is_ascii_digit()
}

/// Adds a number written in plain digits, without zeros that say nothing. False for any other
/// text, such as `1e5`. Keeps every digit, however many there are.
fn push_decimal(text: &str, out: &mut String) -> bool {
    let (sign, digits) = match text.as_bytes().first() {
        Some(b'-') => ("-", &text[1..]),
        Some(b'+') => ("", &text[1..]),
        _ => ("", text),
    };
    let (whole, part) = digits.split_once('.').unwrap_or((digits, ""));
    let plain = |text: &str| text.bytes().all(|b| b.is_ascii_digit());
    if whole.len() + part.len() == 0 || !plain(whole) || !plain(part) {
        return false;
    }
    let part = part.trim_end_matches('0');
    if matches!(whole, "" | "0") && part.is_empty() {
        out.push('0');
        return true;
    }
    out.push_str(sign);
    out.push_str(if whole.is_empty() { "0" } else { whole });
    if !part.is_empty() {
        out.push('.');
        out.push_str(part);
    }
    true
}

/// A text array with each value made by `push`, and nulls where they were.
fn build<T>(values: impl Iterator<Item = Option<T>>, push: impl Fn(T, &mut String)) -> ArrayRef {
    let mut builder = StringBuilder::new();
    let mut text = String::new();
    for value in values {
        builder.append_option(value.map(|value| {
            text.clear();
            push(value, &mut text);
            text.as_str()
        }));
    }
    Arc::new(builder.finish())
}

fn map(values: &StringArray, push: impl Fn(&str, &mut String)) -> ArrayRef {
    build(values.iter(), push)
}

/// For types that cannot be turned into text at once, such as lists.
fn formatted(array: &ArrayRef) -> Result<ArrayRef, ArrowError> {
    let formatter = ArrayFormatter::try_new(array, &FormatOptions::default())?;
    let text: Result<StringArray, _> = (0..array.len())
        .map(|i| {
            array
                .is_valid(i)
                .then(|| formatter.value(i).try_to_string())
                .transpose()
        })
        .collect();
    Ok(Arc::new(text?))
}

/// Packs a key and the values of its row into one record:
///
/// ```text
/// | key length: u32 | key | value | value | ...
/// ```
///
/// A value is its length and its text, or its bytes; see [`push_length`]. A null has length 0.
pub(crate) fn pack(key: &[u8], values: &[Values], row: usize, record: &mut Vec<u8>) {
    record.clear();
    record.extend_from_slice(&(key.len() as u32).to_le_bytes());
    record.extend_from_slice(key);
    for column in values {
        match column {
            Values::Text(text) => {
                let value = if text.is_null(row) {
                    ""
                } else {
                    text.value(row)
                };
                push_length(value.len(), record);
                record.extend_from_slice(value.as_bytes());
            }
            Values::Raw { nulls, .. } if nulls.as_ref().is_some_and(|n| n.is_null(row)) => {
                record.push(0);
            }
            Values::Raw { bytes, width, .. } => {
                let value = &bytes[row * width..][..*width];
                // Copies of a known length are much faster.
                match <[u8; 8]>::try_from(value) {
                    Ok(eight) => {
                        record.push(8);
                        record.extend_from_slice(&eight);
                    }
                    Err(_) => {
                        record.push(*width as u8);
                        record.extend_from_slice(value);
                    }
                }
            }
        }
    }
}

/// Puts 16 bytes in the place of the values of a packed record. They are the same for the same
/// values, and for others as good as never.
pub(crate) fn to_fingerprint(record: &mut Vec<u8>, key_length: usize) {
    let start = 4 + key_length;
    let hash = |seed| {
        let mut hasher = foldhash::quality::FixedState::with_seed(seed).build_hasher();
        hasher.write(&record[start..]);
        hasher.finish().to_le_bytes()
    };
    let (a, b) = (hash(1), hash(2));
    record.truncate(start);
    record.extend_from_slice(&a);
    record.extend_from_slice(&b);
}

/// The key of a record, and its values, still packed.
pub(crate) fn unpack(record: &[u8]) -> (&[u8], &[u8]) {
    let (length, rest) = record.split_first_chunk::<4>().expect("a whole record");
    rest.split_at(u32::from_le_bytes(*length) as usize)
}

/// Seven bits to a byte, and the eighth says that more follow: most lengths take one byte.
fn push_length(mut length: usize, record: &mut Vec<u8>) {
    while length >= 0x80 {
        record.push(length as u8 | 0x80);
        length >>= 7;
    }
    record.push(length as u8);
}

/// Takes the next value off the front of packed values.
fn next_value<'a>(values: &mut &'a [u8]) -> &'a [u8] {
    let (mut length, mut shift) = (0, 0);
    loop {
        let (&byte, rest) = values.split_first().expect("a whole record");
        *values = rest;
        length |= usize::from(byte & 0x7f) << shift;
        shift += 7;
        if byte < 0x80 {
            break;
        }
    }
    let (value, rest) = values.split_at(length);
    *values = rest;
    value
}

/// Calls `f` with each column whose values differ: its position, and the value on each side.
pub(crate) fn differences<'a>(
    columns: &[ValueColumn],
    mut source: &'a [u8],
    mut target: &'a [u8],
    mut f: impl FnMut(usize, Cow<'a, str>, Cow<'a, str>),
) {
    // Nearly every row is the same on both sides.
    if source == target {
        return;
    }
    for (i, column) in columns.iter().enumerate() {
        let (a, b) = (next_value(&mut source), next_value(&mut target));
        if a != b {
            let (a, b) = (column.text(a), column.text(b));
            if a != b && !column.kind.is_close(&a, &b) {
                f(i, a, b);
            }
        }
    }
}

/// One value that differs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    /// The column's position in [`ValueDiff::columns`].
    pub column: usize,
    /// The value on each side, as text. `None` if null or empty.
    pub source: Option<String>,
    pub target: Option<String>,
}

/// A row that is in both sides, with other values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangedRow {
    pub day: Option<NaiveDate>,
    /// The day on each side, of which `day` is one.
    pub days: [Option<NaiveDate>; 2],
    pub key: Key,
    pub changes: Vec<Change>,
}

/// What came of comparing the values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ValueDiff {
    /// The compared columns, and how many rows have another value there.
    pub columns: Vec<(String, usize)>,
    /// Columns that only one side has.
    pub only_source: Vec<String>,
    pub only_target: Vec<String>,
    /// Those of `only_source` that come from the names of folders, not from the data.
    pub from_folders: Vec<String>,
    /// How many rows differ in any column.
    pub changed: usize,
    /// Those rows, sorted by day (no date last), then key. Only the first of them if there are
    /// more than were asked for.
    pub rows: Vec<ChangedRow>,
}

/// Keeps the first changed rows, in order, however many there are.
#[derive(Debug, Default)]
pub(crate) struct Kept {
    rows: Vec<ChangedRow>,
    /// The last row that still fits, once some did not.
    last: Option<(bool, Option<NaiveDate>, Key)>,
}

fn order(row: &ChangedRow) -> (bool, Option<NaiveDate>, &Key) {
    (row.day.is_none(), row.day, &row.key)
}

impl Kept {
    /// Whether a row with this day and key would be kept.
    pub(crate) fn wants(&self, day: Option<NaiveDate>, key: &Key, most: usize) -> bool {
        most > 0
            && self
                .last
                .as_ref()
                .is_none_or(|(undated, last, k)| (day.is_none(), day, key) < (*undated, *last, k))
    }

    pub(crate) fn push(&mut self, row: ChangedRow, most: usize) {
        self.rows.push(row);
        // Sorting out only now and then costs little for each row.
        if self.rows.len() >= most.saturating_mul(2).max(1024) {
            self.cut(most);
        }
    }

    pub(crate) fn add(&mut self, other: Kept, most: usize) {
        self.rows.extend(other.rows);
        self.cut(most);
    }

    fn cut(&mut self, most: usize) {
        if self.rows.len() > most {
            self.rows
                .select_nth_unstable_by(most - 1, |a, b| order(a).cmp(&order(b)));
            self.rows.truncate(most);
            let last = &self.rows[most - 1];
            self.last = Some((last.day.is_none(), last.day, last.key.clone()));
        }
    }

    pub(crate) fn finish(mut self) -> Vec<ChangedRow> {
        self.rows.sort_unstable_by(|a, b| order(a).cmp(&order(b)));
        self.rows
    }
}
