//! What is kept of one column while its values stream past.

use std::any::Any;
use std::cmp::Ordering;
use std::fmt::Write;

use arrow::array::{
    Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, AsArray, PrimitiveArray,
    make_comparator,
};
use arrow::compute::{SortOptions, cast, max, min};
use arrow::datatypes::*;
use arrow::error::ArrowError;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use lolusom_text::{needs_own_text, texts};

use crate::distinct::{Checks, Distinct, Value};
use crate::numbers::{Moments, NumberStats, Quantiles, exact_quartiles};
use crate::pipeline::PARTS;
use crate::{ColumnProfile, EXACT_BYTES, Options};

/// Hashes to keep for a column that will have too many in the end anyway: enough to find a
/// repeat, unless there are hardly any.
const ENOUGH: usize = 4_000_000;

/// The running totals of one column.
pub trait Column: Send {
    fn update(&mut self, array: &ArrayRef) -> Result<(), ArrowError>;
    fn finish(self: Box<Self>, name: &str, rows: u64) -> Result<ColumnProfile, ArrowError>;

    /// Another, empty part of this column if the work is now better shared, or `None`. A part
    /// can take any of the arrays from here on, and is [merged](Column::merge) at the end.
    fn part(&self) -> Option<Box<dyn Column>> {
        None
    }

    /// Takes in a part that this column gave.
    fn merge(&mut self, _part: Box<dyn Column>) -> Result<(), ArrowError> {
        unreachable!("only for a column that gives parts")
    }

    /// To get back the real type of a part.
    fn into_any(self: Box<Self>) -> Box<dyn Any>;
}

/// Tells whether a column will have more values than can be checked for repeats.
struct Forecast {
    /// Rows of the whole source, if known.
    rows: Option<u64>,
    limit: u64,
    seen: u64,
}

impl Forecast {
    fn new(options: &Options) -> Self {
        Forecast {
            rows: options.rows,
            limit: options.unique_limit as u64,
            seen: 0,
        }
    }

    /// Counts an array of so many rows. `nulls` is how many of all those so far have no value.
    fn is_too_many(&mut self, rows: usize, nulls: u64) -> bool {
        self.seen += rows as u64;
        // Expects as many nulls in the rest as there were so far.
        self.rows.is_some_and(|rows| {
            let values = u128::from(rows) * u128::from(self.seen - nulls);
            values > u128::from(self.limit) * u128::from(self.seen)
        })
    }
}

/// The type that numbers are read as, if not the one they are stored as: those in a dictionary, such
/// as a pandas category, and those of half precision.
pub(crate) fn plain_number(data_type: &DataType) -> Option<DataType> {
    match data_type {
        DataType::Dictionary(_, values) if values.is_numeric() => {
            Some(plain_number(values).unwrap_or_else(|| values.as_ref().clone()))
        }
        DataType::Float16 => Some(DataType::Float32),
        _ => None,
    }
}

/// The right kind of [`Column`] for a type: numbers, dates and times are counted as they
/// are, and everything else as text.
pub fn column_of(data_type: &DataType, options: &Options) -> Box<dyn Column> {
    use TimeUnit::*;
    macro_rules! plain {
        ($t:ty) => {
            Box::new(PlainColumn::<$t>::new(data_type, options))
        };
    }
    match data_type {
        DataType::Int8 => plain!(Int8Type),
        DataType::Int16 => plain!(Int16Type),
        DataType::Int32 => plain!(Int32Type),
        DataType::Int64 => plain!(Int64Type),
        DataType::UInt8 => plain!(UInt8Type),
        DataType::UInt16 => plain!(UInt16Type),
        DataType::UInt32 => plain!(UInt32Type),
        DataType::UInt64 => plain!(UInt64Type),
        DataType::Float32 => plain!(Float32Type),
        DataType::Float64 => plain!(Float64Type),
        DataType::Decimal128(..) => plain!(Decimal128Type),
        DataType::Date32 => plain!(Date32Type),
        DataType::Timestamp(Second, _) => plain!(TimestampSecondType),
        DataType::Timestamp(Millisecond, _) => plain!(TimestampMillisecondType),
        DataType::Timestamp(Microsecond, _) => plain!(TimestampMicrosecondType),
        DataType::Timestamp(Nanosecond, _) => plain!(TimestampNanosecondType),
        DataType::Time32(Second) => plain!(Time32SecondType),
        DataType::Time32(Millisecond) => plain!(Time32MillisecondType),
        DataType::Time64(Microsecond) => plain!(Time64MicrosecondType),
        DataType::Time64(Nanosecond) => plain!(Time64NanosecondType),
        _ => Box::new(TextColumn::new(data_type, options)),
    }
}

/// A number as Arrow stores it, and how to count it.
trait Plain: ArrowNativeTypeOp {
    /// Equal for two values exactly when they would look the same as text.
    type Key: Value + Copy + Ord + Send + ToOwned<Owned = Self::Key>;
    fn key(self) -> Self::Key;
    fn from_key(key: Self::Key) -> Self;
    fn number(self) -> f64;
    /// Not NaN, and not infinite.
    fn is_finite(self) -> bool {
        true
    }
}

macro_rules! whole_numbers {
    ($($t:ty),*) => {$(
        impl Plain for $t {
            type Key = $t;
            fn key(self) -> $t {
                self
            }
            fn from_key(key: $t) -> $t {
                key
            }
            fn number(self) -> f64 {
                self as f64
            }
        }
    )*};
}
whole_numbers!(i8, i16, i32, i64, u8, u16, u32, u64, i128);

macro_rules! floats {
    ($($t:ident $bits:ty),*) => {$(
        impl Plain for $t {
            type Key = $bits;
            fn key(self) -> $bits {
                // There are many ways to store NaN, and two to store zero: count them as one.
                if self.is_nan() {
                    $t::NAN.to_bits()
                } else if self == 0.0 {
                    (0.0 as $t).to_bits()
                } else {
                    self.to_bits()
                }
            }
            fn from_key(key: $bits) -> $t {
                $t::from_bits(key)
            }
            fn number(self) -> f64 {
                f64::from(self)
            }
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }
        }
    )*};
}
floats!(f32 u32, f64 u64);

/// Numbers, dates and times.
struct PlainColumn<T: ArrowPrimitiveType<Native: Plain>> {
    data_type: DataType,
    exact_limit: usize,
    checks: Checks,
    forecast: Forecast,
    top: usize,
    nulls: u64,
    /// How many were minus infinity, infinity and NaN. The fields below are about the others.
    not_finite: [u64; 3],
    min: Option<T::Native>,
    max: Option<T::Native>,
    distinct: Distinct<<T::Native as Plain>::Key>,
    /// For numbers, not for dates and times.
    stats: Option<Stats>,
}

struct Stats {
    /// What to divide by: 100 for a decimal with two digits after the point.
    divide_by: f64,
    /// How many were NaN or infinite, and so left out.
    not_finite: u64,
    /// How many were below zero.
    negative: u64,
    moments: Moments,
    /// Only used once distinct values are no longer all counted: until then, quartiles come
    /// from the counts.
    quantiles: Quantiles,
    /// This chunk's numbers. Kept here to use the same memory each time.
    chunk: Vec<f64>,
}

impl Stats {
    fn new(divide_by: f64) -> Self {
        Stats {
            divide_by,
            moments: Moments::default(),
            quantiles: Quantiles::default(),
            chunk: Vec::new(),
            not_finite: 0,
            negative: 0,
        }
    }

    /// Adds these numbers, of which there are so many, to all but the quantiles.
    fn add(&mut self, numbers: impl Iterator<Item = f64>, count: usize) {
        self.chunk.clear();
        self.chunk.extend(numbers.filter(|n| n.is_finite()));
        self.not_finite += (count - self.chunk.len()) as u64;
        self.negative += self.chunk.iter().filter(|n| **n < 0.0).count() as u64;
        self.moments.add(&self.chunk);
    }

    /// `counts` has all of the values, or is `None` if they are not all known.
    fn finish(&self, counts: Option<Vec<(f64, u64)>>) -> Option<NumberStats> {
        let (mean, std) = self.moments.finish()?;
        let [q25, median, q75] = match counts {
            Some(counts) => exact_quartiles(counts)?,
            None => self.quantiles.quartiles()?,
        };
        Some(NumberStats {
            mean,
            std,
            q25,
            median,
            q75,
        })
    }
}

impl<T: ArrowPrimitiveType<Native: Plain>> PlainColumn<T> {
    fn new(data_type: &DataType, options: &Options) -> Self {
        let divide_by = match data_type {
            DataType::Decimal128(_, scale) => 10f64.powi(i32::from(*scale)),
            _ => 1.0,
        };
        PlainColumn {
            data_type: data_type.clone(),
            exact_limit: options.exact_limit,
            checks: Checks {
                unique_limit: options.unique_limit,
                exact: options.exact_distinct,
            },
            forecast: Forecast::new(options),
            top: options.top,
            nulls: 0,
            not_finite: [0; 3],
            min: None,
            max: None,
            distinct: Distinct::new(),
            stats: data_type.is_numeric().then(|| Stats::new(divide_by)),
        }
    }
}

impl<T: ArrowPrimitiveType<Native: Plain>> Column for PlainColumn<T> {
    fn update(&mut self, array: &ArrayRef) -> Result<(), ArrowError> {
        let array = array.as_primitive::<T>();
        self.nulls += array.null_count() as u64;
        // For most columns the check is always true, and costs nothing.
        let finite = || values(array).filter(|v| Plain::is_finite(*v));
        let count = finite().count();
        let (low, high) = if count == array.len() - array.null_count() {
            (min(array), max(array))
        } else {
            for value in values(array).filter(|v| !Plain::is_finite(*v)) {
                let number = value.number();
                let kind = if number.is_nan() {
                    2
                } else {
                    usize::from(number > 0.0)
                };
                self.not_finite[kind] += 1;
            }
            (
                finite().reduce(|a, b| if b.is_lt(a) { b } else { a }),
                finite().reduce(|a, b| if b.is_gt(a) { b } else { a }),
            )
        };
        if let Some(low) = low
            && self.min.is_none_or(|min| low.is_lt(min))
        {
            self.min = Some(low);
        }
        if let Some(high) = high
            && self.max.is_none_or(|max| high.is_gt(max))
        {
            self.max = Some(high);
        }

        if let Some(stats) = &mut self.stats {
            let divide_by = stats.divide_by;
            let numbers = values(array).map(|v| v.number() / divide_by);
            stats.add(numbers, array.len() - array.null_count());
            if !self.distinct.is_exact() {
                stats.quantiles.add(&stats.chunk);
            }
        }

        self.distinct.look_ahead(finite().map(Plain::key));
        in_runs(finite().map(Plain::key), |key, times| {
            self.distinct.add(&key, times);
        });
        if self.forecast.is_too_many(array.len(), self.nulls) {
            self.distinct.give_up_past(ENOUGH);
        }
        if self.distinct.is_over(self.exact_limit, EXACT_BYTES) {
            let mut stats = self.stats.as_mut();
            self.distinct
                .switch_to_estimates(self.checks, |&key, count| {
                    if let Some(stats) = &mut stats {
                        let number = T::Native::from_key(key).number() / stats.divide_by;
                        if number.is_finite() {
                            stats.quantiles.add_times(number, count);
                        }
                    }
                });
        }
        Ok(self.distinct.check()?)
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn finish(self: Box<Self>, name: &str, rows: u64) -> Result<ColumnProfile, ArrowError> {
        let text = |value: T::Native| -> String {
            let one =
                PrimitiveArray::<T>::from_value(value, 1).with_data_type(self.data_type.clone());
            // A date far outside the calendar has no text: show the number it is stored as.
            first_as_text(&one).unwrap_or_else(|| format!("{value:?}"))
        };
        let counted = self.distinct.finish()?;
        let not_finite = self.stats.as_ref().map(|stats| stats.not_finite);
        let negative = self.stats.as_ref().map(|stats| stats.negative);
        let numbers = self.stats.and_then(|stats| {
            let number = |key| T::Native::from_key(key).number() / stats.divide_by;
            let counts = counted.all.then(|| {
                let numbers = counted.values.iter().map(|&(key, n)| (number(key), n));
                numbers.filter(|(n, _)| n.is_finite()).collect()
            });
            stats.finish(counts)
        });
        // Zero looks the same here as among the most common values.
        let min = self.min.map(|low| text(T::Native::from_key(low.key())));
        let max = self.max.map(|high| text(T::Native::from_key(high.key())));
        let top = counted.top(self.top, |&key| text(T::Native::from_key(key)));
        let mut profile = ColumnProfile {
            name: name.to_string(),
            data_type: self.data_type.to_string(),
            rows,
            nulls: self.nulls,
            empty: None,
            blank: None,
            not_finite,
            negative,
            from_folder: false,
            forms: None,
            shape: None,
            years: None,
            samples: Vec::new(),
            distinct: counted.distinct,
            distinct_exact: counted.exact,
            min,
            max,
            numbers,
            top,
            top_exact: counted.all,
            repeated: counted.repeated,
            finite: None,
        };
        let not_finite = ["-inf", "inf", "NaN"].into_iter().zip(self.not_finite);
        profile.add_not_finite(not_finite.filter(|(_, count)| *count > 0), self.top);
        Ok(profile)
    }
}

/// The values that are not null.
fn values<T: ArrowPrimitiveType>(array: &PrimitiveArray<T>) -> impl Iterator<Item = T::Native> {
    let nulls = array.nulls().filter(|nulls| nulls.null_count() > 0);
    // One of the two is empty: without nulls there is no need to check each value.
    let all: &[T::Native] = if nulls.is_none() { array.values() } else { &[] };
    let valid = nulls.into_iter().flat_map(|nulls| nulls.valid_indices());
    all.iter().copied().chain(valid.map(|i| array.values()[i]))
}

/// Calls `add` with each value and how many times it comes in a row, so that sorted data
/// costs one count per run.
fn in_runs<K: PartialEq + Copy>(values: impl Iterator<Item = K>, mut add: impl FnMut(K, u64)) {
    let mut run: Option<(K, u64)> = None;
    values.for_each(|value| match &mut run {
        Some((current, times)) if *current == value => *times += 1,
        _ => {
            if let Some((ended, times)) = run.replace((value, 1)) {
                add(ended, times);
            }
        }
    });
    if let Some((last, times)) = run {
        add(last, times);
    }
}

/// Text, and any type that is counted as text.
struct TextColumn {
    data_type: DataType,
    exact_limit: usize,
    /// For each part, once this is split.
    checks: Checks,
    forecast: Forecast,
    top: usize,
    nulls: u64,
    /// Texts that are empty or only white space. `None` if this is not a column of text.
    blank: Option<u64>,
    /// Of those, the ones without even white space.
    empty: u64,
    distinct: Distinct<str>,
    limits: Limits,
    /// For decimals of more than 38 digits, which are too large to count as numbers.
    stats: Option<Stats>,
}

/// The smallest and largest value so far.
enum Limits {
    /// Of a text column.
    Text(Option<(String, String)>),
    /// Of any other type that has an order, each kept as an array of one row.
    Other(Option<(ArrayRef, ArrayRef)>),
    /// The type has no order, such as a map.
    None,
}

impl TextColumn {
    fn new(data_type: &DataType, options: &Options) -> Self {
        let stats = data_type.is_numeric().then(|| Stats::new(1.0));
        let parts = if stats.is_some() { 1 } else { PARTS };
        TextColumn {
            data_type: data_type.clone(),
            exact_limit: options.exact_limit,
            checks: Checks {
                unique_limit: options.unique_limit.div_ceil(parts),
                exact: options.exact_distinct.map(|bytes| bytes / parts),
            },
            forecast: Forecast::new(options),
            top: options.top,
            nulls: 0,
            blank: holds_text(data_type).then_some(0),
            empty: 0,
            distinct: Distinct::new(),
            limits: match data_type {
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Limits::Text(None),
                _ => Limits::Other(None),
            },
            stats,
        }
    }

    fn add(&mut self, value: &str, times: u64) {
        if let Some(blank) = &mut self.blank
            && value.trim_start().is_empty()
        {
            *blank += times;
            if value.is_empty() {
                self.empty += times;
            }
        }
        self.distinct.add(value, times);
        // Checked for each value: a few long ones can be too much to keep.
        self.check_size(usize::MAX);
    }

    fn check_size(&mut self, limit: usize) {
        if self.distinct.is_over(limit, EXACT_BYTES) {
            self.distinct.switch_to_estimates(self.checks, |_, _| ());
        }
    }

    fn update_text<'a>(&mut self, values: impl Iterator<Item = Option<&'a str>> + Clone) {
        let Limits::Text(limits) = &mut self.limits else {
            unreachable!("a text column")
        };
        let mut all = values.clone().flatten();
        if let Some(first) = all.next() {
            let (mut low, mut high) = (first, first);
            // For sorted data, one comparison for each value.
            all.for_each(|value| {
                if value > high {
                    high = value;
                } else if value < low {
                    low = value;
                }
            });
            let (min, max) = limits.get_or_insert_with(|| (low.to_string(), high.to_string()));
            if low < min.as_str() {
                *min = low.to_string();
            }
            if high > max.as_str() {
                *max = high.to_string();
            }
        }
        self.distinct.look_ahead(values.clone().flatten());
        in_runs(values.flatten(), |value, times| self.add(value, times));
    }

    fn update_other(&mut self, array: &ArrayRef) -> Result<(), ArrowError> {
        if let Limits::Other(limits) = &mut self.limits
            && widen(limits, array).is_err()
        {
            self.limits = Limits::None;
        }
        if let Some(flags) = array.as_boolean_opt() {
            for (value, times) in [("true", flags.true_count()), ("false", flags.false_count())] {
                if times > 0 {
                    self.add(value, times as u64);
                }
            }
            return Ok(());
        }
        for_each_text(array.as_ref(), |value| self.add(value, 1))
    }
}

impl Column for TextColumn {
    fn update(&mut self, array: &ArrayRef) -> Result<(), ArrowError> {
        let nulls = array.logical_null_count();
        self.nulls += nulls as u64;
        let is_too_many = self.forecast.is_too_many(array.len(), self.nulls);
        if nulls == array.len() {
            return Ok(());
        }
        match array.data_type() {
            DataType::Utf8 => self.update_text(array.as_string::<i32>().iter()),
            DataType::LargeUtf8 => self.update_text(array.as_string::<i64>().iter()),
            DataType::Utf8View => self.update_text(array.as_string_view().iter()),
            _ => self.update_other(array)?,
        }
        if let Some(stats) = &mut self.stats {
            let numbers = cast(array, &DataType::Float64)?;
            let numbers = numbers.as_primitive::<Float64Type>();
            stats.add(numbers.iter().flatten(), array.len() - nulls);
            stats.quantiles.add(&stats.chunk);
        }
        self.check_size(self.exact_limit);
        if is_too_many {
            let parts = if self.stats.is_some() { 1 } else { PARTS };
            self.distinct.give_up_past(ENOUGH / parts);
        }
        Ok(self.distinct.check()?)
    }

    /// Once all values are no longer kept: estimates are small, and can be put together.
    fn part(&self) -> Option<Box<dyn Column>> {
        (!self.distinct.is_exact() && self.stats.is_none()).then(|| {
            Box::new(TextColumn {
                data_type: self.data_type.clone(),
                exact_limit: self.exact_limit,
                checks: self.checks,
                forecast: Forecast {
                    seen: 0,
                    ..self.forecast
                },
                top: self.top,
                nulls: 0,
                blank: self.blank.map(|_| 0),
                empty: 0,
                distinct: Distinct::estimated(self.checks),
                limits: match self.limits {
                    Limits::Text(_) => Limits::Text(None),
                    Limits::Other(_) => Limits::Other(None),
                    Limits::None => Limits::None,
                },
                stats: None,
            }) as Box<dyn Column>
        })
    }

    fn merge(&mut self, part: Box<dyn Column>) -> Result<(), ArrowError> {
        let part: Box<Self> = part.into_any().downcast().expect("a part of this column");
        self.nulls += part.nulls;
        if let (Some(blank), Some(more)) = (&mut self.blank, part.blank) {
            *blank += more;
        }
        self.empty += part.empty;
        self.distinct.merge(part.distinct);
        match (&mut self.limits, part.limits) {
            (Limits::Text(limits), Limits::Text(Some((low, high)))) => {
                *limits = Some(match limits.take() {
                    None => (low, high),
                    Some((min, max)) => (min.min(low), max.max(high)),
                });
            }
            (Limits::Other(limits), Limits::Other(Some((low, high)))) => {
                *limits = Some(match limits.take() {
                    None => (low, high),
                    Some((min, max)) => (
                        keep(min, low, Ordering::Less)?,
                        keep(max, high, Ordering::Greater)?,
                    ),
                });
            }
            (limits, Limits::None) => *limits = Limits::None,
            // The part had only nulls, or this type has no order.
            _ => {}
        }
        Ok(())
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn finish(self: Box<Self>, name: &str, rows: u64) -> Result<ColumnProfile, ArrowError> {
        let (min, max) = match self.limits {
            Limits::Text(limits) => limits.unzip(),
            Limits::Other(Some((min, max))) => (first_as_text(&min), first_as_text(&max)),
            Limits::Other(None) | Limits::None => (None, None),
        };
        let counted = self.distinct.finish()?;
        let numbers = self.stats.as_ref().and_then(|stats| {
            let number = |(text, n): &(String, u64)| Some((text.parse().ok()?, *n));
            stats.finish((counted.all).then(|| counted.values.iter().filter_map(number).collect()))
        });
        Ok(ColumnProfile {
            name: name.to_string(),
            data_type: self.data_type.to_string(),
            rows,
            nulls: self.nulls,
            empty: self.blank.map(|_| self.empty),
            blank: self.blank,
            not_finite: self.stats.as_ref().map(|stats| stats.not_finite),
            negative: self.stats.as_ref().map(|stats| stats.negative),
            from_folder: false,
            forms: None,
            shape: None,
            years: None,
            samples: Vec::new(),
            distinct: counted.distinct,
            distinct_exact: counted.exact,
            min,
            max,
            numbers,
            top: counted.top(self.top, String::clone),
            top_exact: counted.all,
            repeated: counted.repeated,
            finite: None,
        })
    }
}

/// Whether the values are text, stored directly or as references to a list of texts.
pub fn holds_text(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
        DataType::Dictionary(_, values) => holds_text(values),
        DataType::RunEndEncoded(_, values) => holds_text(values.data_type()),
        _ => false,
    }
}

/// Widens the limits to take in an array's smallest and largest value. An error if the type
/// has no order.
fn widen(limits: &mut Option<(ArrayRef, ArrayRef)>, array: &ArrayRef) -> Result<(), ArrowError> {
    let compare = make_comparator(array.as_ref(), array.as_ref(), SortOptions::default())?;
    let nulls = array.logical_nulls();
    let valid = |&i: &usize| nulls.as_ref().is_none_or(|nulls| nulls.is_valid(i));
    let Some(first) = (0..array.len()).find(valid) else {
        return Ok(());
    };
    let (mut low, mut high) = (first, first);
    for i in (first + 1..array.len()).filter(valid) {
        if compare(i, low) == Ordering::Less {
            low = i;
        }
        if compare(i, high) == Ordering::Greater {
            high = i;
        }
    }
    let (low, high) = (array.slice(low, 1), array.slice(high, 1));
    *limits = Some(match limits.take() {
        None => (low, high),
        Some((min, max)) => (
            keep(min, low, Ordering::Less)?,
            keep(max, high, Ordering::Greater)?,
        ),
    });
    Ok(())
}

/// Between the value kept so far and a new candidate, keeps the one that compares as `wanted`.
fn keep(current: ArrayRef, candidate: ArrayRef, wanted: Ordering) -> Result<ArrayRef, ArrowError> {
    let compare = make_comparator(candidate.as_ref(), current.as_ref(), SortOptions::default())?;
    let better = compare(0, 0) == wanted;
    Ok(if better { candidate } else { current })
}

/// Calls `f` with each non-null value of `array` as text.
pub fn for_each_text(array: &dyn Array, mut f: impl FnMut(&str)) -> Result<(), ArrowError> {
    if needs_own_text(array.data_type()) {
        texts(array, false)?.iter().flatten().for_each(f);
        return Ok(());
    }
    // Fast path: Arrow's cast kernel converts a whole array to text at once.
    if let Ok(text) = cast(array, &DataType::Utf8) {
        let text = text.as_string::<i32>();
        let nulls = array.logical_nulls();
        let some = text.len() - nulls.as_ref().map_or(0, |nulls| nulls.null_count());
        if text.len() - text.null_count() == some {
            text.iter().flatten().for_each(f);
            return Ok(());
        }
        // The kernel gives null for a value that has no text, such as a date far outside the
        // calendar. Those are still values.
        let formatter = ArrayFormatter::try_new(array, &FormatOptions::default())?;
        let valid = |i: usize| nulls.as_ref().is_none_or(|nulls| nulls.is_valid(i));
        for (i, value) in text.iter().enumerate().filter(|&(i, _)| valid(i)) {
            match (value, formatter.value(i).try_to_string()) {
                (Some(value), _) => f(value),
                (None, Ok(value)) => f(&value),
                // The message says which value it is.
                (None, Err(error)) => f(&error.to_string()),
            }
        }
        return Ok(());
    }
    // Types cast cannot handle go through the display formatter.
    let formatter = ArrayFormatter::try_new(array, &FormatOptions::default())?;
    let mut buffer = String::new();
    for i in (0..array.len()).filter(|&i| array.is_valid(i)) {
        buffer.clear();
        write!(buffer, "{}", formatter.value(i))
            .map_err(|e| ArrowError::ComputeError(e.to_string()))?;
        f(&buffer);
    }
    Ok(())
}

/// The first value of an array as text.
fn first_as_text(array: &dyn Array) -> Option<String> {
    if needs_own_text(array.data_type()) {
        let mut first = None;
        for_each_text(array, |value| first = Some(value.to_string())).ok()?;
        return first;
    }
    let formatter = ArrayFormatter::try_new(array, &FormatOptions::default()).ok()?;
    formatter.value(0).try_to_string().ok()
}
