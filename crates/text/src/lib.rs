//! Text for bytes, lists and structs, in which two different values never look the same.
//!
//! Arrow's own text for them does not say where a value ends: the list of `a, b` and the list of
//! `a` and `b` are both `[a, b]`. And bytes that are no text have none at all.

mod parts;
mod rounds;
mod written;

use std::fmt::Write;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, LargeStringArray, LargeStringBuilder, make_array};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use arrow::error::ArrowError;
use arrow::util::display::{ArrayFormatter, FormatOptions};

pub use parts::{bytes_of, parts};
pub use rounds::Rounds;
pub use written::{is_date, is_time, keeps_digits};

/// Whether values of this type need [`texts`].
pub fn needs_own_text(data_type: &DataType) -> bool {
    use DataType::*;
    match data_type {
        Dictionary(_, values) => needs_own_text(values),
        RunEndEncoded(_, values) => needs_own_text(values.data_type()),
        Binary | LargeBinary | BinaryView | FixedSizeBinary(_) | Struct(_) | Map(..)
        | Union(..) => true,
        other => is_list(other),
    }
}

fn is_list(data_type: &DataType) -> bool {
    use DataType::*;
    matches!(
        data_type,
        List(_) | LargeList(_) | ListView(_) | LargeListView(_) | FixedSizeList(..)
    )
}

/// The values of a type that [`needs_own_text`]. Bytes are the text they hold, or `0x` and their
/// digits. Lists and structs are as in JSON.
///
/// With `same_numbers`, equal numbers in lists and structs have the same text, whatever their
/// type: `1`, `1.0` and `1.00` are all `1`.
pub fn texts(array: &dyn Array, same_numbers: bool) -> Result<LargeStringArray, ArrowError> {
    write(&make_array(array.to_data()), same_numbers)
}

/// The text of each value, from the inside out: first that of all values in lists, and then that
/// of the lists.
fn write(array: &ArrayRef, same_numbers: bool) -> Result<LargeStringArray, ArrowError> {
    use DataType::*;
    match array.data_type() {
        Dictionary(_, values) => write(&cast(array, values)?, same_numbers),
        RunEndEncoded(_, values) => write(&cast(array, values.data_type())?, same_numbers),
        Binary => Ok(each(array, |i, out| {
            write_bytes(array.as_binary::<i32>().value(i), out)
        })),
        LargeBinary => Ok(each(array, |i, out| {
            write_bytes(array.as_binary::<i64>().value(i), out)
        })),
        BinaryView => Ok(each(array, |i, out| {
            write_bytes(array.as_binary_view().value(i), out)
        })),
        FixedSizeBinary(_) => Ok(each(array, |i, out| {
            write_bytes(array.as_fixed_size_binary().value(i), out)
        })),
        List(_) => {
            let list = array.as_list::<i32>();
            let at = |i: usize| list.value_offsets()[i] as usize;
            lists(
                array,
                list.values(),
                at(0)..at(list.len()),
                same_numbers,
                |i| at(i)..at(i + 1),
            )
        }
        LargeList(_) => {
            let list = array.as_list::<i64>();
            let at = |i: usize| list.value_offsets()[i] as usize;
            lists(
                array,
                list.values(),
                at(0)..at(list.len()),
                same_numbers,
                |i| at(i)..at(i + 1),
            )
        }
        ListView(_) => {
            let list = array.as_list_view::<i32>();
            let at = |i: usize| list.value_offset(i) as usize;
            let size = |i: usize| list.value_size(i) as usize;
            let all = 0..list.values().len();
            lists(array, list.values(), all, same_numbers, |i| {
                at(i)..at(i) + size(i)
            })
        }
        LargeListView(_) => {
            let list = array.as_list_view::<i64>();
            let at = |i: usize| list.value_offset(i) as usize;
            let size = |i: usize| list.value_size(i) as usize;
            let all = 0..list.values().len();
            lists(array, list.values(), all, same_numbers, |i| {
                at(i)..at(i) + size(i)
            })
        }
        FixedSizeList(..) => {
            let list = array.as_fixed_size_list();
            let size = list.value_length() as usize;
            let all = 0..list.values().len();
            lists(array, list.values(), all, same_numbers, |i| {
                i * size..(i + 1) * size
            })
        }
        Map(..) => {
            let map = array.as_map();
            let entries: ArrayRef = Arc::new(map.entries().clone());
            let at = |i: usize| map.value_offsets()[i] as usize;
            lists(array, &entries, at(0)..at(map.len()), same_numbers, |i| {
                at(i)..at(i + 1)
            })
        }
        Struct(fields) => {
            let mut columns = Vec::new();
            for (field, column) in fields.iter().zip(array.as_struct().columns()) {
                let is_text = is_text(column.data_type());
                let column = write(column, same_numbers)?;
                columns.push((quoted(field.name()), is_text, column));
            }
            Ok(each(array, |i, out| {
                out.push('{');
                for (at, (name, is_text, column)) in columns.iter().enumerate() {
                    out.push_str(if at == 0 { "" } else { ", " });
                    out.push_str(name);
                    out.push_str(": ");
                    push_inner(column, i, *is_text, out);
                }
                out.push('}');
            }))
        }
        t if is_text(t) => Ok(cast(array, &LargeUtf8)?.as_string().clone()),
        t if t.is_floating() && same_numbers => {
            let numbers = cast(array, &Float64)?;
            let numbers = numbers.as_primitive::<Float64Type>();
            Ok(each(array, |i, out| {
                // Minus zero is zero.
                let number = numbers.value(i) + 0.0;
                write!(out, "{number}").expect("writing to text works");
            }))
        }
        t => {
            let is_decimal = t.is_decimal();
            let options = FormatOptions::default();
            let values = ArrayFormatter::try_new(array, &options)?;
            Ok(each(array, |i, out| {
                // A value outside the calendar has no text, but the message has its number.
                let text = values.value(i).try_to_string();
                let text = text.unwrap_or_else(|error| error.to_string());
                out.push_str(match is_decimal && same_numbers && text.contains('.') {
                    true => text.trim_end_matches('0').trim_end_matches('.'),
                    false => &text,
                });
            }))
        }
    }
}

/// A text for each value that is not null.
fn each(array: &ArrayRef, mut push: impl FnMut(usize, &mut String)) -> LargeStringArray {
    let mut builder = LargeStringBuilder::new();
    let mut text = String::new();
    // A union, and a column of only nulls, do not say themselves which values are null.
    let nulls = array.logical_nulls();
    for i in 0..array.len() {
        if nulls.as_ref().is_some_and(|nulls| nulls.is_null(i)) {
            builder.append_null();
            continue;
        }
        text.clear();
        push(i, &mut text);
        builder.append_value(&text);
    }
    builder.finish()
}

/// `used` is the part of `values` that the lists have, and `at` gives that of one list.
fn lists(
    array: &ArrayRef,
    values: &ArrayRef,
    used: Range<usize>,
    same_numbers: bool,
    at: impl Fn(usize) -> Range<usize>,
) -> Result<LargeStringArray, ArrowError> {
    let is_text = is_text(values.data_type());
    let texts = write(&values.slice(used.start, used.len()), same_numbers)?;
    Ok(each(array, |i, out| {
        let items = at(i);
        out.push('[');
        for item in items.clone() {
            out.push_str(if item == items.start { "" } else { ", " });
            push_inner(&texts, item - used.start, is_text, out);
        }
        out.push(']');
    }))
}

/// Text inside another value is quoted, so that it is clear where it ends.
fn push_inner(texts: &LargeStringArray, i: usize, is_text: bool, out: &mut String) {
    match (texts.is_null(i), is_text) {
        (true, _) => out.push_str("null"),
        (false, true) => out.push_str(&quoted(texts.value(i))),
        (false, false) => out.push_str(texts.value(i)),
    }
}

/// Also of bytes, which may hold any text.
fn is_text(data_type: &DataType) -> bool {
    use DataType::*;
    match data_type {
        Dictionary(_, values) => is_text(values),
        RunEndEncoded(_, values) => is_text(values.data_type()),
        other => matches!(
            other,
            Utf8 | LargeUtf8 | Utf8View | Binary | LargeBinary | BinaryView | FixedSizeBinary(_)
        ),
    }
}

fn quoted(text: &str) -> String {
    serde_json::Value::from(text).to_string()
}

fn write_bytes(bytes: &[u8], out: &mut String) {
    match std::str::from_utf8(bytes) {
        // Text that looks like digits would be taken for them.
        Ok(text) if !text.starts_with("0x") => out.push_str(text),
        _ => {
            out.push_str("0x");
            for byte in bytes {
                write!(out, "{byte:02x}").expect("writing to text works");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{
        BinaryArray, FixedSizeBinaryArray, Float64Array, Int64Array, ListArray, NullArray,
        StringArray, StructArray, UnionArray,
    };
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{Field, UnionFields};

    use super::*;

    fn all(array: &dyn Array, same: bool) -> Vec<Option<String>> {
        assert!(needs_own_text(array.data_type()));
        let texts = texts(array, same).unwrap();
        texts.iter().map(|text| text.map(String::from)).collect()
    }

    fn list(values: ArrayRef, lengths: &[usize]) -> ListArray {
        let item = Arc::new(Field::new("item", values.data_type().clone(), true));
        let offsets = OffsetBuffer::from_lengths(lengths.iter().copied());
        ListArray::new(item, offsets, values, None)
    }

    #[test]
    fn bytes_all_differ() {
        let values: [Option<&[u8]>; 6] = [
            Some(b"\xff"),
            Some(b"0xff"),
            Some(b"ab"),
            Some(b"\x00\xfe"),
            None,
            Some(b""),
        ];
        let expected = ["0xff", "0x30786666", "ab", "0x00fe", "-", ""];
        let expected = expected.map(|text| (text != "-").then(|| text.to_string()));
        assert_eq!(all(&BinaryArray::from_iter(values), false), expected);
        let fixed = FixedSizeBinaryArray::try_from_iter([b"\xffa", b"ab"].into_iter()).unwrap();
        assert_eq!(all(&fixed, false)[0].as_deref(), Some("0xff61"));
    }

    #[test]
    fn a_type_without_a_mask_has_nulls_too() {
        let only_nulls = list(Arc::new(NullArray::new(3)), &[0, 1, 2]);
        let expected = ["[]", "[null]", "[null, null]"].map(|text| Some(text.to_string()));
        assert_eq!(all(&only_nulls, false), expected);

        let numbers: ArrayRef = Arc::new(Int64Array::from(vec![None, Some(1)]));
        let field = Arc::new(Field::new("n", DataType::Int64, true));
        let fields = UnionFields::try_new([0], [field]).unwrap();
        let union = UnionArray::try_new(fields, vec![0, 0].into(), None, vec![numbers]).unwrap();
        assert_eq!(all(&union, false), [None, Some("{n=1}".to_string())]);
    }

    #[test]
    fn lists_and_structs_all_differ() {
        let words: ArrayRef = Arc::new(StringArray::from(vec![
            Some("a, b"),
            Some("a"),
            Some("b"),
            None,
        ]));
        let lists = list(words.clone(), &[1, 2, 1, 0]);
        let expected = [r#"["a, b"]"#, r#"["a", "b"]"#, "[null]", "[]"];
        assert_eq!(all(&lists, false), expected.map(|t| Some(t.to_string())));
        // Also when it starts later.
        assert_eq!(
            all(&lists.slice(1, 1), false),
            [Some(expected[1].to_string())]
        );

        let field = Arc::new(Field::new("x", DataType::Utf8, true));
        let structs = StructArray::from(vec![(field, words)]);
        assert_eq!(all(&structs, false)[0].as_deref(), Some(r#"{"x": "a, b"}"#));
        assert_eq!(all(&structs, false)[3].as_deref(), Some(r#"{"x": null}"#));
    }

    #[test]
    fn numbers_can_be_the_same() {
        let floats: ArrayRef = Arc::new(Float64Array::from(vec![1.0, -0.0, 2.5]));
        let decimals = cast(&floats, &DataType::Decimal128(10, 3)).unwrap();
        for values in [floats, decimals] {
            assert_eq!(
                all(&list(values, &[3]), true),
                [Some("[1, 0, 2.5]".to_string())]
            );
        }
    }
}
