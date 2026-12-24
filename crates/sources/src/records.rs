//! JSON records, collected one at a time and then read as a table.
//!
//! JSON has no fixed columns: the first record may lack a field that the thousandth has, or
//! have a null where later ones have text. So records first go to a temporary file while we
//! note which fields there are and what they hold, and only then are they read as batches.
//!
//! Nested objects become columns with a dot in the name: `{"customer": {"id": 7}}` has the
//! column `customer.id`. Lists stay as JSON text.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, RecordBatchOptions,
    RecordBatchReader, StringArray,
};
use arrow::compute::kernels::cast_utils::string_to_datetime;
use arrow::compute::{CastOptions, cast_with_options};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use arrow::error::ArrowError;
use chrono::{NaiveDate, Utc};
use serde_json::{Number, Value};

use crate::csv::keeps_digits;
use crate::{BatchReader, SourceError, batch_rows};

/// The name of the only column when records are plain values, such as a list of ids.
const VALUE: &str = "value";

pub(crate) struct Records {
    file: BufWriter<File>,
    /// Every field seen so far, in the order they first appeared.
    columns: Vec<(String, Seen)>,
    /// Where each field is in `columns`.
    positions: HashMap<String, usize>,
    count: u64,
}

/// What kinds of value a field has held.
#[derive(Default, Clone, Copy)]
struct Seen {
    boolean: bool,
    integer: bool,
    float: bool,
    /// A whole number that a floating-point number would round.
    long: bool,
    date: bool,
    time: bool,
    text: bool,
}

/// One record as it is in the file: the position of each field, and its value.
type Row = Vec<(usize, Value)>;

impl Records {
    pub(crate) fn new() -> Result<Self, SourceError> {
        Ok(Records {
            file: BufWriter::new(tempfile::tempfile()?),
            columns: Vec::new(),
            positions: HashMap::new(),
            count: 0,
        })
    }

    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    pub(crate) fn push(&mut self, record: Value) -> Result<(), SourceError> {
        let mut row = Row::new();
        self.flatten(String::new(), record, &mut row);
        serde_json::to_writer(&mut self.file, &row).map_err(std::io::Error::from)?;
        self.file.write_all(b"\n")?;
        self.count += 1;
        Ok(())
    }

    fn flatten(&mut self, name: String, value: Value, row: &mut Row) {
        if let Value::Object(fields) = value {
            for (field, value) in fields {
                let name = if name.is_empty() {
                    field
                } else {
                    format!("{name}.{field}")
                };
                self.flatten(name, value, row);
            }
            return;
        }
        let name = if name.is_empty() { VALUE.into() } else { name };
        let position = match self.positions.get(&name) {
            Some(position) => *position,
            None => {
                self.positions.insert(name.clone(), self.columns.len());
                self.columns.push((name, Seen::default()));
                self.columns.len() - 1
            }
        };
        self.columns[position].1.note(&value);
        if !value.is_null() {
            row.push((position, value));
        }
    }

    /// Reads the records back as batches, now that all the columns are known.
    pub(crate) fn finish(self) -> Result<BatchReader, SourceError> {
        let mut file = self.file.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(0))?;
        let fields: Vec<Field> = self
            .columns
            .into_iter()
            .map(|(name, seen)| Field::new(name, seen.data_type(), true))
            .collect();
        Ok(Box::new(RecordsReader {
            lines: BufReader::new(file),
            schema: Arc::new(Schema::new(fields)),
        }))
    }
}

impl Seen {
    fn note(&mut self, value: &Value) {
        match value {
            Value::Null => {}
            Value::Bool(_) => self.boolean = true,
            Value::Number(n) if n.is_i64() => {
                self.integer = true;
                self.long |= !keeps_digits(&n.to_string());
            }
            Value::Number(n) if n.is_f64() => self.float = true,
            // Once a field has other text in it, whether the rest are dates does not matter.
            Value::String(_) if self.text => {}
            // Some APIs give an empty text for no date.
            Value::String(text) if text.is_empty() => {}
            Value::String(text) if is_date(text) => self.date = true,
            Value::String(text) if is_time(text) => self.time = true,
            _ => self.text = true,
        }
    }

    /// The type that holds everything the field held. Dates and times are recognised, as in
    /// CSV files, so that they match those of other sources.
    fn data_type(self) -> DataType {
        let number = self.integer || self.float;
        let moment = self.date || self.time;
        match (self.boolean, number, moment, self.text) {
            (true, false, false, false) => DataType::Boolean,
            // As text, no digit is lost.
            (false, true, false, false) if self.float && self.long => DataType::Utf8,
            (false, true, false, false) if self.float => DataType::Float64,
            (false, true, false, false) => DataType::Int64,
            (false, false, true, false) if self.time => {
                DataType::Timestamp(TimeUnit::Microsecond, None)
            }
            (false, false, true, false) => DataType::Date32,
            _ => DataType::Utf8,
        }
    }
}

/// Exactly `YYYY-MM-DD`.
fn is_date(text: &str) -> bool {
    text.len() == 10 && text.parse::<NaiveDate>().is_ok()
}

/// A date and a time, with or without an offset from UTC.
fn is_time(text: &str) -> bool {
    let has_date = text.get(..10).is_some_and(is_date);
    has_date && text.len() > 10 && string_to_datetime(&Utc, text).is_ok()
}

/// Reads JSON. A number with more digits than its type can hold becomes text, so that none is
/// lost: `{"id": 123456789012345678901}` has the id `"123456789012345678901"`.
pub(crate) fn parse(json: &[u8]) -> serde_json::Result<Value> {
    // Some servers send the three bytes that mark UTF-8 first.
    let json = json.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(json);
    let mut quoted: Vec<u8> = Vec::new();
    let mut copied = 0;
    let mut at = 0;
    while at < json.len() {
        match json[at] {
            b'"' => {
                at += 1;
                while at < json.len() && json[at] != b'"' {
                    at += 1 + usize::from(json[at] == b'\\');
                }
                at += 1;
            }
            b'-' | b'0'..=b'9' => {
                let is_part = |b: &&u8| matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E');
                let end = at + json[at..].iter().take_while(is_part).count();
                let number = std::str::from_utf8(&json[at..end]).unwrap_or_default();
                let fits = number.parse::<i64>().is_ok() || keeps_digits(number);
                if !fits && serde_json::from_str::<Number>(number).is_ok_and(|n| n.is_f64())
                    || !fits && is_too_large(number)
                {
                    quoted.extend_from_slice(&json[copied..at]);
                    quoted.push(b'"');
                    quoted.extend_from_slice(number.as_bytes());
                    quoted.push(b'"');
                    copied = end;
                }
                at = end;
            }
            _ => at += 1,
        }
    }
    if quoted.is_empty() {
        return serde_json::from_slice(json);
    }
    quoted.extend_from_slice(&json[copied..]);
    serde_json::from_slice(&quoted)
}

/// Such as `1e400`, which is valid JSON, but not a number that can be read.
fn is_too_large(number: &str) -> bool {
    number.parse::<f64>().is_ok_and(f64::is_infinite)
}

struct RecordsReader {
    lines: BufReader<File>,
    schema: SchemaRef,
}

impl RecordsReader {
    fn read(&mut self) -> Result<Option<RecordBatch>, ArrowError> {
        let mut columns: Vec<Vec<Option<Value>>> = vec![Vec::new(); self.schema.fields().len()];
        let mut rows = 0;
        let mut line = String::new();
        while rows < batch_rows(self.schema.fields().len()) {
            line.clear();
            if self.lines.read_line(&mut line)? == 0 {
                break;
            }
            let row: Row =
                serde_json::from_str(&line).map_err(|e| ArrowError::JsonError(e.to_string()))?;
            for (position, value) in row {
                // Fields that the records before this one lacked are null there.
                columns[position].resize(rows, None);
                columns[position].push(Some(value));
            }
            rows += 1;
        }
        if rows == 0 {
            return Ok(None);
        }

        let arrays = columns
            .into_iter()
            .zip(self.schema.fields())
            .map(|(mut values, field)| {
                values.resize(rows, None);
                to_array(values, field.data_type())
            })
            .collect::<Result<_, _>>()?;
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        RecordBatch::try_new_with_options(self.schema.clone(), arrays, &options).map(Some)
    }
}

fn to_array(values: Vec<Option<Value>>, data_type: &DataType) -> Result<ArrayRef, ArrowError> {
    let values = values.into_iter();
    Ok(match data_type {
        DataType::Boolean => Arc::new(BooleanArray::from_iter(
            values.map(|v| v.and_then(|v| v.as_bool())),
        )),
        DataType::Int64 => Arc::new(Int64Array::from_iter(
            values.map(|v| v.and_then(|v| v.as_i64())),
        )),
        DataType::Float64 => Arc::new(Float64Array::from_iter(
            values.map(|v| v.and_then(|v| v.as_f64())),
        )),
        DataType::Utf8 => Arc::new(StringArray::from_iter(values.map(|v| {
            v.map(|v| match v {
                Value::String(text) => text,
                other => other.to_string(),
            })
        }))),
        moment => {
            let text = StringArray::from_iter(values.map(|v| match v {
                Some(Value::String(text)) if !text.is_empty() => Some(text),
                _ => None,
            }));
            // Each was checked when it was collected, so a failure here is worth hearing of.
            let strict = CastOptions {
                safe: false,
                ..Default::default()
            };
            cast_with_options(&text, moment, &strict)?
        }
    })
}

impl Iterator for RecordsReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.read().transpose()
    }
}

impl RecordBatchReader for RecordsReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn numbers_keep_their_digits() {
        let read = |json: &str| parse(json.as_bytes()).unwrap().to_string();
        for same in [
            r#"[1,-2.5,1e-7,9007199254740993,"1\\",0.30000000000000004]"#,
            "7",
        ] {
            assert_eq!(read(same), same);
        }
        let long = r#"{"a":123456789012345678901,"b":[1e400],"c":"12345678901234567890123"}"#;
        let kept = r#"{"a":"123456789012345678901","b":["1e400"],"c":"12345678901234567890123"}"#;
        assert_eq!(read(long), kept);
        assert!(parse(b"[1").is_err());
    }

    use arrow::util::display::array_value_to_string;
    use serde_json::json;

    use super::*;

    /// Each column's name and type, and its values as text.
    fn table(records: &[Value]) -> Vec<(String, String, Vec<String>)> {
        let mut collected = Records::new().unwrap();
        for record in records {
            collected.push(record.clone()).unwrap();
        }
        let reader = collected.finish().unwrap();
        let schema = reader.schema();
        let batches: Vec<_> = reader.map(|b| b.unwrap()).collect();
        assert_eq!(batches.len(), 1);
        schema
            .fields()
            .iter()
            .zip(batches[0].columns())
            .map(|(field, column)| {
                let text = |row| array_value_to_string(column, row).unwrap();
                let values = (0..column.len()).map(text).collect();
                (field.name().clone(), field.data_type().to_string(), values)
            })
            .collect()
    }

    fn column(name: &str, data_type: &str, values: &[&str]) -> (String, String, Vec<String>) {
        let values = values.iter().map(|v| v.to_string()).collect();
        (name.into(), data_type.into(), values)
    }

    #[test]
    fn columns_come_from_every_record_and_keep_their_order() {
        let records = [
            json!({"id": 1, "customer": {"name": "Zoë", "id": null}, "tags": ["a", 1]}),
            json!({"customer": {"id": 7}, "id": 2, "late": true, "empty": {}}),
        ];
        let expected = [
            column("id", "Int64", &["1", "2"]),
            column("customer.name", "Utf8", &["Zoë", ""]),
            column("customer.id", "Int64", &["", "7"]),
            column("tags", "Utf8", &[r#"["a",1]"#, ""]),
            column("late", "Boolean", &["", "true"]),
        ];
        assert_eq!(table(&records), expected);
    }

    #[test]
    fn types_hold_every_value() {
        let of = |values: &[Value]| {
            let records: Vec<_> = values.iter().map(|v| json!({"x": v})).collect();
            let (_, data_type, values) = table(&records).remove(0);
            (data_type, values.join("|"))
        };
        let is = |data_type: &str, values: &str| (data_type.to_string(), values.to_string());

        assert_eq!(of(&[json!(1), json!(2.5)]), is("Float64", "1.0|2.5"));
        assert_eq!(of(&[json!(1), json!("A2")]), is("Utf8", "1|A2"));
        assert_eq!(of(&[json!(true), json!(1)]), is("Utf8", "true|1"));
        // Too large for a 64-bit whole number, and must not lose digits.
        assert_eq!(
            of(&[json!(18_446_744_073_709_551_615_u64)]),
            is("Utf8", "18446744073709551615")
        );
        assert_eq!(of(&[json!(null)]), is("Utf8", ""));
        assert_eq!(
            of(&[json!("2026-01-04"), json!("")]),
            is("Date32", "2026-01-04|")
        );
        assert_eq!(
            of(&[json!("2026-01-04T12:00:00+02:00"), json!("2026-01-05")]),
            is("Timestamp(µs)", "2026-01-04T10:00:00|2026-01-05T00:00:00")
        );
        // Not dates after all.
        assert_eq!(
            of(&[json!("2026-01-04"), json!("2026-13-04")]),
            is("Utf8", "2026-01-04|2026-13-04")
        );
    }

    #[test]
    fn plain_values_are_one_column() {
        let expected = [column("value", "Utf8", &["a", "b"])];
        assert_eq!(table(&[json!("a"), json!("b")]), expected);
    }
}
