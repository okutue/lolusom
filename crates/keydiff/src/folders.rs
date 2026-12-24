//! Columns that come from the names of folders, such as `day=04`. A name does not say whether `04`
//! is a number or a code: the column on the other side does.

use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, RecordBatch, RecordBatchReader, StringArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;

use crate::comparison::Reader;

pub(crate) fn is_from_folder(field: &Field) -> bool {
    field.metadata().contains_key("lolusom.from_folder")
}

/// Whether the type of a column was found by looking at its values, as in a CSV file.
pub(crate) fn is_guessed(field: &Field) -> bool {
    field.metadata().contains_key("lolusom.guessed")
}

/// Whether a column is the text of folder names, and the other side has numbers for it.
pub(crate) fn are_numbers(field: &Field, other: &Field) -> bool {
    let is_whole = |t: &DataType| t.is_numeric();
    is_from_folder(field) && field.data_type() == &DataType::Utf8 && is_whole(other.data_type())
}

/// Both sides, with `04` from a folder name as `4` where the other side has numbers, and with
/// the days of one time zone.
pub(crate) fn aligned(source: Reader, target: Reader, date: Option<&str>) -> (Reader, Reader) {
    let (ours, theirs) = (source.schema(), target.schema());
    let source = aligned_with(source, &theirs, date);
    (source, aligned_with(target, &ours, date))
}

pub(crate) fn aligned_with(reader: Reader, other: &Schema, date: Option<&str>) -> Reader {
    let schema = reader.schema();
    let mut changes = Vec::new();
    let mut fields: Vec<_> = schema.fields().iter().cloned().collect();
    for (i, field) in schema.fields().iter().enumerate() {
        let Ok(other) = other.field_with_name(field.name()) else {
            continue;
        };
        if are_numbers(field, other) {
            changes.push((i, field.data_type().clone()));
        }
        // The same moment can be on two days in two zones: then the day is that in UTC.
        if let (DataType::Timestamp(unit, Some(a)), DataType::Timestamp(_, Some(b))) =
            (field.data_type(), other.data_type())
            && a != b
            && date == Some(field.name())
        {
            let utc = DataType::Timestamp(*unit, Some("UTC".into()));
            fields[i] = Arc::new(field.as_ref().clone().with_data_type(utc.clone()));
            changes.push((i, utc));
        }
    }
    match changes.is_empty() {
        true => reader,
        false => Box::new(Aligned {
            schema: Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
            reader,
            changes,
        }),
    }
}

struct Aligned {
    reader: Reader,
    schema: SchemaRef,
    /// Which columns to change, and the type they get.
    changes: Vec<(usize, DataType)>,
}

impl Iterator for Aligned {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch = self.reader.next()?;
        Some(batch.and_then(|batch| {
            let mut columns = batch.columns().to_vec();
            for (i, to) in &self.changes {
                columns[*i] = match to {
                    DataType::Utf8 => without_zeros(&columns[*i]),
                    time => cast(&columns[*i], time)?,
                };
            }
            RecordBatch::try_new(self.schema.clone(), columns)
        }))
    }
}

impl RecordBatchReader for Aligned {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

fn without_zeros(array: &ArrayRef) -> ArrayRef {
    let texts = array.as_string::<i32>().iter();
    let texts: StringArray = texts.map(|text| text.map(plain_number)).collect();
    Arc::new(texts)
}

/// `04` as `4`. Anything but a whole number stays as it is.
fn plain_number(text: &str) -> &str {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return text;
    }
    match text.trim_start_matches('0') {
        "" => "0",
        number => number,
    }
}

#[cfg(test)]
mod tests {
    use super::plain_number;

    #[test]
    fn zeros_in_front() {
        let numbers = ["04", "23", "000", "A07", "-1", ""].map(plain_number);
        assert_eq!(numbers, ["4", "23", "0", "A07", "-1", ""]);
    }
}
