//! Masks a part of a column.
//!
//! Every array that comes out is made anew, value by value, also of a column that is kept. An array that is
//! passed on can hold more than it shows: the value under a null, the rest of a table it was cut from, or
//! all names of a category.

use std::sync::Arc;

use arrow::array::*;
use arrow::compute::cast;
use arrow::datatypes::*;
use arrow::downcast_primitive_array;
use foldhash::fast::FixedState;
use hashbrown::HashMap;

use crate::rare::{RARE, Seen};
use crate::value::{Factor, RunKey, Tokens, move_day};
use crate::{How, MaskError};

/// Days from the start of the year 1 to that of 1970, which Arrow counts from.
const TO_1970: i32 = 719_162;

/// What a column needs, for each part of it.
pub struct Column {
    pub name: String,
    /// The name that its key is made with.
    pub called: String,
    pub how: How,
    /// How often each text occurs, if rare ones are to be hidden.
    pub seen: Option<Seen>,
}

/// What can be done with a column of this type, the default first. Empty: only `keep` or `drop`, or only
/// `drop`, and one has to be chosen.
pub fn allowed(data_type: &DataType) -> &'static [How] {
    use DataType::*;
    match data_type {
        Dictionary(_, values) => allowed(values),
        RunEndEncoded(_, values) => allowed(values.data_type()),
        Utf8 | LargeUtf8 | Utf8View => &[How::Token, How::Rare, How::Keep, How::Drop],
        t if t.is_integer() || t.is_floating() => &[How::Token, How::Scale, How::Keep, How::Drop],
        Decimal32(..) | Decimal64(..) | Decimal128(..) => {
            &[How::Token, How::Scale, How::Keep, How::Drop]
        }
        Date32 | Date64 | Timestamp(..) => &[How::Shift, How::Keep, How::Drop],
        Boolean | Null => &[How::Keep, How::Drop],
        Binary | LargeBinary | BinaryView | FixedSizeBinary(_) => {
            &[How::Token, How::Keep, How::Drop]
        }
        _ => &[],
    }
}

/// Whether a type without a default can be kept.
pub fn can_be_kept(data_type: &DataType) -> bool {
    use DataType::*;
    match data_type {
        Dictionary(_, values) => can_be_kept(values),
        RunEndEncoded(_, values) => can_be_kept(values.data_type()),
        Decimal256(..) | Time32(_) | Time64(_) | Duration(_) | Interval(_) => true,
        other => allowed(other).contains(&How::Keep),
    }
}

/// The type after masking.
pub fn masked_type(data_type: &DataType, how: How) -> DataType {
    use DataType::*;
    match data_type {
        Dictionary(_, values) => masked_type(values, how),
        RunEndEncoded(_, values) => masked_type(values.data_type(), how),
        _ if matches!(how, How::Keep | How::Shift | How::Drop) => data_type.clone(),
        Utf8 | LargeUtf8 | Utf8View => LargeUtf8,
        Binary | LargeBinary | BinaryView | FixedSizeBinary(_) => LargeBinary,
        // One type for all sizes, as the same id can have another in another table.
        UInt64 => UInt64,
        t if t.is_integer() => Int64,
        t if t.is_floating() => Float64,
        Decimal32(digits, places) | Decimal64(digits, places) | Decimal128(digits, places) => {
            match (how, *places) {
                // Up to four times as large.
                (How::Scale, places) => Decimal128((digits + 1).min(38), places),
                (_, places) if places < 0 => Decimal128(38, 0),
                (_, places) => Decimal128(*digits, places),
            }
        }
        other => other.clone(),
    }
}

impl Column {
    pub fn mask(&self, array: &ArrayRef, run: &RunKey) -> Result<ArrayRef, MaskError> {
        let mut array = array.clone();
        loop {
            let to = match array.data_type() {
                DataType::Dictionary(_, values) => values.as_ref().clone(),
                DataType::RunEndEncoded(_, values) => values.data_type().clone(),
                _ => break,
            };
            array = cast(&array, &to)?;
        }

        match self.how {
            How::Token | How::Rare => self.tokens(&array, run),
            How::Scale => self.scale(&array, run),
            How::Shift => Ok(shift(&array, run.shift())),
            How::Keep | How::Drop => keep(&array),
        }
    }

    fn error(&self, problem: &str) -> MaskError {
        MaskError::Column(self.name.clone(), problem.to_string())
    }

    fn tokens(&self, array: &ArrayRef, run: &RunKey) -> Result<ArrayRef, MaskError> {
        let mut tokens = Tokens::new(run.column(&self.called), run.shift());
        if let Some(texts) = Texts::of(array) {
            // Most columns of text have the same values again and again.
            let mut known: HashMap<&str, String, FixedState> = HashMap::default();
            let mut masked = LargeStringBuilder::with_capacity(array.len(), array.len() * 16);
            for i in 0..array.len() {
                let Some(text) = texts.get(i) else {
                    masked.append_null();
                    continue;
                };
                let token = known.entry(text).or_insert_with(|| match &self.seen {
                    Some(seen) if seen.is_rare(text) => RARE.to_string(),
                    _ => tokens.text(text),
                });
                masked.append_value(token);
            }
            return Ok(Arc::new(masked.finish()));
        }
        if let Some(bytes) = bytes_of(array) {
            let masked = bytes
                .into_iter()
                .map(|bytes| bytes.map(|bytes| tokens.bytes(bytes)));
            return Ok(Arc::new(masked.collect::<LargeBinaryArray>()));
        }
        match array.data_type() {
            DataType::Float16 => {
                let numbers = array.as_primitive::<Float16Type>().iter();
                let masked = numbers
                    .map(|n| n.map(|n| tokens.float(f64::from(n), &format!("{:e}", f32::from(n)))));
                Ok(Arc::new(masked.collect::<Float64Array>()))
            }
            DataType::Float32 => {
                // With the digits of this type: 0.1 is 0.1, and not 0.10000000149.
                let numbers = array.as_primitive::<Float32Type>().iter();
                let masked =
                    numbers.map(|n| n.map(|n| tokens.float(f64::from(n), &format!("{n:e}"))));
                Ok(Arc::new(masked.collect::<Float64Array>()))
            }
            DataType::Float64 => {
                let numbers = array.as_primitive::<Float64Type>().iter();
                let masked = numbers.map(|n| n.map(|n| tokens.float(n, &format!("{n:e}"))));
                Ok(Arc::new(masked.collect::<Float64Array>()))
            }
            _ => {
                let places = places(array.data_type());
                let mut known: HashMap<i128, Option<i128>, FixedState> = HashMap::default();
                let mut mask = |n: i128| {
                    let token = || match places {
                        Some(places) => tokens.decimal(n, places),
                        None => Some(tokens.whole(n)),
                    };
                    *known.entry(n).or_insert_with(token)
                };
                let too_large =
                    "has a number of more than 38 digits, which is too large for a token";
                let to = masked_type(array.data_type(), self.how);
                self.numbers(array, &to, too_large, &mut mask)
            }
        }
    }

    fn scale(&self, array: &ArrayRef, run: &RunKey) -> Result<ArrayRef, MaskError> {
        let factor = Factor::of(&run.column(&self.called));
        let too_large = "has a number that does not fit its type once it is scaled: cast it to a \
                         wider type first, or drop it";
        if array.data_type().is_floating() {
            let numbers = cast(array, &DataType::Float64)?;
            let numbers = numbers.as_primitive::<Float64Type>().iter();
            let scaled = numbers.map(|number| {
                let Some(number) = number else {
                    return Ok(None);
                };
                let scaled = factor.float(number);
                match scaled.is_finite() || !number.is_finite() {
                    true => Ok(Some(scaled)),
                    false => Err(self.error(too_large)),
                }
            });
            return Ok(Arc::new(scaled.collect::<Result<Float64Array, _>>()?));
        }
        let to = masked_type(array.data_type(), self.how);
        self.numbers(array, &to, too_large, &mut |number| factor.whole(number))
    }

    /// Whole numbers, or decimals without their point.
    fn numbers(
        &self,
        array: &ArrayRef,
        to: &DataType,
        too_large: &str,
        mask: &mut dyn FnMut(i128) -> Option<i128>,
    ) -> Result<ArrayRef, MaskError> {
        let numbers = wide(array)?;
        let masked = numbers.iter().map(|number| match number.map(&mut *mask) {
            None => Ok(None),
            Some(Some(masked)) => Ok(Some(masked)),
            Some(None) => Err(self.error(too_large)),
        });
        let masked: Vec<Option<i128>> = masked.collect::<Result<_, _>>()?;
        let wrong = || self.error(too_large);
        Ok(match to {
            DataType::Int64 => Arc::new(narrow::<Int64Type>(&masked).ok_or_else(wrong)?),
            DataType::UInt64 => Arc::new(narrow::<UInt64Type>(&masked).ok_or_else(wrong)?),
            DataType::Decimal128(digits, places) => {
                let most = 10u128.pow(u32::from(*digits));
                if masked
                    .iter()
                    .flatten()
                    .any(|number| number.unsigned_abs() >= most)
                {
                    return Err(wrong());
                }
                let masked: Decimal128Array = masked.into_iter().collect();
                Arc::new(masked.with_precision_and_scale(*digits, *places)?)
            }
            other => unreachable!("numbers do not become {other}"),
        })
    }
}

/// The digits after the point, if these are decimals.
fn places(data_type: &DataType) -> Option<i8> {
    match data_type {
        DataType::Decimal32(_, places)
        | DataType::Decimal64(_, places)
        | DataType::Decimal128(_, places) => Some(*places),
        _ => None,
    }
}

fn narrow<T: ArrowPrimitiveType<Native: TryFrom<i128>>>(
    numbers: &[Option<i128>],
) -> Option<PrimitiveArray<T>> {
    let narrowed = numbers.iter().map(|number| match number {
        None => Some(None),
        Some(number) => T::Native::try_from(*number).ok().map(Some),
    });
    let narrowed: Vec<Option<T::Native>> = narrowed.collect::<Option<_>>()?;
    Some(PrimitiveArray::from_iter(narrowed))
}

fn wide(array: &ArrayRef) -> Result<Decimal128Array, MaskError> {
    macro_rules! widen {
        ($($kind:pat => $t:ty),* $(,)?) => {
            match array.data_type() {
                $($kind => {
                    let numbers = array.as_primitive::<$t>().iter();
                    Ok(numbers.map(|number| number.map(i128::from)).collect())
                })*
                other => Err(MaskError::Type(format!("{other} is not a number"))),
            }
        };
    }
    widen! {
        DataType::Int8 => Int8Type, DataType::Int16 => Int16Type,
        DataType::Int32 => Int32Type, DataType::Int64 => Int64Type,
        DataType::UInt8 => UInt8Type, DataType::UInt16 => UInt16Type,
        DataType::UInt32 => UInt32Type, DataType::UInt64 => UInt64Type,
        DataType::Decimal32(..) => Decimal32Type, DataType::Decimal64(..) => Decimal64Type,
        DataType::Decimal128(..) => Decimal128Type,
    }
}

/// A column of text, of any of its types.
pub enum Texts<'a> {
    Small(&'a StringArray),
    Large(&'a LargeStringArray),
    View(&'a StringViewArray),
}

impl<'a> Texts<'a> {
    pub fn of(array: &'a ArrayRef) -> Option<Self> {
        match array.data_type() {
            DataType::Utf8 => Some(Texts::Small(array.as_string())),
            DataType::LargeUtf8 => Some(Texts::Large(array.as_string())),
            DataType::Utf8View => Some(Texts::View(array.as_string_view())),
            _ => None,
        }
    }

    /// None for a null.
    pub fn get(&self, i: usize) -> Option<&'a str> {
        match self {
            Texts::Small(texts) => texts.is_valid(i).then(|| texts.value(i)),
            Texts::Large(texts) => texts.is_valid(i).then(|| texts.value(i)),
            Texts::View(texts) => texts.is_valid(i).then(|| texts.value(i)),
        }
    }
}

fn bytes_of(array: &ArrayRef) -> Option<Vec<Option<&[u8]>>> {
    match array.data_type() {
        DataType::Binary => Some(array.as_binary::<i32>().iter().collect()),
        DataType::LargeBinary => Some(array.as_binary::<i64>().iter().collect()),
        DataType::BinaryView => Some(array.as_binary_view().iter().collect()),
        DataType::FixedSizeBinary(_) => Some(array.as_fixed_size_binary().iter().collect()),
        _ => None,
    }
}

/// Moves dates, and times by whole days in UTC.
fn shift(array: &ArrayRef, shift: i32) -> ArrayRef {
    /// `per_day` is how many of the units of a time are in a day.
    fn times<T: ArrowPrimitiveType<Native = i64>>(
        array: &ArrayRef,
        shift: i32,
        per_day: i64,
    ) -> ArrayRef {
        let move_time = |time: i64| {
            let (day, rest) = (time.div_euclid(per_day), time.rem_euclid(per_day));
            // Far outside the calendar, a day may not even fit.
            let Some(day) = i32::try_from(day)
                .ok()
                .and_then(|day| day.checked_add(TO_1970))
            else {
                return time;
            };
            let moved = move_day(day, shift, per_day == NANOSECONDS_PER_DAY);
            match moved == day {
                true => time,
                false => i64::from(moved - TO_1970) * per_day + rest,
            }
        };
        let times = array.as_primitive::<T>().iter();
        let moved: PrimitiveArray<T> = times.map(|time| time.map(move_time)).collect();
        Arc::new(moved.with_data_type(array.data_type().clone()))
    }

    const SECONDS_PER_DAY: i64 = 86_400;
    const NANOSECONDS_PER_DAY: i64 = SECONDS_PER_DAY * 1_000_000_000;
    match array.data_type() {
        DataType::Date32 => {
            let days = array.as_primitive::<Date32Type>().iter();
            let moved = days.map(|day| {
                day.map(|day| match day.checked_add(TO_1970) {
                    Some(from_1) => move_day(from_1, shift, false) - TO_1970,
                    None => day,
                })
            });
            Arc::new(moved.collect::<Date32Array>())
        }
        DataType::Date64 => times::<Date64Type>(array, shift, SECONDS_PER_DAY * 1000),
        DataType::Timestamp(TimeUnit::Second, _) => {
            times::<TimestampSecondType>(array, shift, SECONDS_PER_DAY)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            times::<TimestampMillisecondType>(array, shift, SECONDS_PER_DAY * 1000)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            times::<TimestampMicrosecondType>(array, shift, SECONDS_PER_DAY * 1_000_000)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            times::<TimestampNanosecondType>(array, shift, NANOSECONDS_PER_DAY)
        }
        other => unreachable!("only dates are shifted, and not {other}"),
    }
}

/// The same values, in a new array with nothing else in it.
fn keep(array: &ArrayRef) -> Result<ArrayRef, MaskError> {
    fn anew<T: ArrowPrimitiveType>(array: &PrimitiveArray<T>) -> ArrayRef {
        let values: PrimitiveArray<T> = array.iter().collect();
        Arc::new(values.with_data_type(array.data_type().clone()))
    }
    let array = array.as_ref();
    Ok(downcast_primitive_array!(
        array => anew(array),
        DataType::Boolean => Arc::new(array.as_boolean().iter().collect::<BooleanArray>()),
        DataType::Null => Arc::new(NullArray::new(array.len())),
        DataType::Utf8 => Arc::new(array.as_string::<i32>().iter().collect::<StringArray>()),
        DataType::LargeUtf8 => {
            Arc::new(array.as_string::<i64>().iter().collect::<LargeStringArray>())
        }
        DataType::Utf8View => Arc::new(array.as_string_view().iter().collect::<StringViewArray>()),
        DataType::Binary => Arc::new(array.as_binary::<i32>().iter().collect::<BinaryArray>()),
        DataType::LargeBinary => {
            Arc::new(array.as_binary::<i64>().iter().collect::<LargeBinaryArray>())
        }
        DataType::BinaryView => {
            Arc::new(array.as_binary_view().iter().collect::<BinaryViewArray>())
        }
        DataType::FixedSizeBinary(size) => {
            let values = array.as_fixed_size_binary().iter();
            Arc::new(FixedSizeBinaryArray::try_from_sparse_iter_with_size(values, *size)?)
        }
        other => return Err(MaskError::Type(format!("{other} cannot be kept"))),
    ))
}
