//! What a folder says about its files: which of them are data, and the columns that are only in
//! the names of its subfolders, such as `day=2026-01-01`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, RecordBatch, RecordBatchReader, StringArray, UInt32Array, new_null_array,
};
use arrow::compute::{cast, take};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;

use crate::csv::Seen;
use crate::{BatchReader, SourceError};

/// A field with this in its metadata comes from the names of folders, not from the data.
pub(crate) const FROM_FOLDER: &str = "lolusom.from_folder";

/// How Hive, Spark and others name the folder of rows without a value.
const NO_VALUE: &str = "__HIVE_DEFAULT_PARTITION__";

/// Whether a file or folder name is one that data tools use for their own bookkeeping, such
/// as `_delta_log`, `_SUCCESS` or `.crc` files. These are skipped when reading a folder.
pub(crate) fn is_hidden(name: &str) -> bool {
    // But `_day=2026-01-01` has data.
    (name.starts_with('_') && !name.contains('=')) || name.starts_with('.')
}

/// An error if a file has data that would be left out, since it is compressed as a whole.
pub(crate) fn check_name(name: &str) -> Result<(), SourceError> {
    let name = name.to_ascii_lowercase();
    let Some((start, end)) = name.rsplit_once('.') else {
        return Ok(());
    };
    let is_packed = matches!(
        end,
        "gz" | "gzip" | "zst" | "bz2" | "zip" | "xz" | "lz4" | "br"
    );
    let is_data = [".csv", ".parquet", ".pq"]
        .iter()
        .any(|kind| start.ends_with(kind));
    match is_packed && is_data {
        true => Err(SourceError::Compressed(name)),
        false => Ok(()),
    }
}

/// The columns in the names of the folders that a file is in.
type Partitions = Vec<(String, Option<String>)>;

fn partitions<'a>(folders: impl Iterator<Item = &'a str>) -> Partitions {
    let pairs = folders.filter_map(|folder| folder.split_once('='));
    let pairs = pairs.filter(|(name, _)| !name.is_empty());
    pairs
        .map(|(name, value)| {
            let value = (value != NO_VALUE && !value.is_empty()).then(|| decoded(value));
            (decoded(name), value)
        })
        .collect()
}

/// Text with characters such as `%3A` put back.
fn decoded(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        let code = text.get(at + 1..at + 3).filter(|_| bytes[at] == b'%');
        let code = code.filter(|code| code.bytes().all(|b| b.is_ascii_hexdigit()));
        match code.and_then(|code| u8::from_str_radix(code, 16).ok()) {
            Some(byte) => {
                out.push(byte);
                at += 3;
            }
            None => {
                out.push(bytes[at]);
                at += 1;
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

/// For each file, the columns in the names of its folders, each with one value: a file's path is
/// given as the names of those folders. A column has the same type for all files.
pub(crate) fn columns_of<'a, I>(
    files: impl Iterator<Item = I>,
) -> Result<Vec<Vec<Constant>>, ArrowError>
where
    I: Iterator<Item = &'a str>,
{
    let files: Vec<Partitions> = files.map(partitions).collect();
    let data_type = |name: &String| {
        // Numbers stay as they are written. `store=001` is a code and `day=04` a number, but the
        // names cannot tell, and what they look like would change with the folders of the day.
        let mut seen = Seen::default();
        let all = files.iter().flatten().filter(|(other, _)| other == name);
        all.flat_map(|(_, value)| value)
            .for_each(|value| seen.note(value));
        match seen.data_type() {
            DataType::Date32 => DataType::Date32,
            _ => DataType::Utf8,
        }
    };
    let mut types: Vec<(String, DataType)> = Vec::new();
    for (name, _) in files.iter().flatten() {
        if types.iter().all(|(other, _)| other != name) {
            types.push((name.clone(), data_type(name)));
        }
    }
    // A file outside of such a folder has the columns too, without a value.
    let constants = |file: &Partitions| {
        let constant = |(name, kind): &(String, DataType)| {
            let value = file.iter().find(|(other, _)| other == name);
            let value = value.and_then(|(_, value)| value.as_deref());
            let text: ArrayRef = Arc::new(StringArray::from(vec![value]));

            let mark = HashMap::from([(FROM_FOLDER.to_string(), String::new())]);
            Ok(Constant {
                field: Arc::new(Field::new(name, kind.clone(), true).with_metadata(mark)),
                value: cast(&text, kind)?,
            })
        };
        types.iter().map(constant).collect()
    };
    files.iter().map(constants).collect()
}

/// A column with the same value in each row.
#[derive(Debug, Clone)]
pub(crate) struct Constant {
    field: Arc<Field>,
    /// Of one row.
    value: ArrayRef,
}

impl Constant {
    /// A column without any value.
    pub(crate) fn null(field: Field) -> Constant {
        Constant {
            value: new_null_array(field.data_type(), 1),
            field: Arc::new(field),
        }
    }

    pub(crate) fn name(&self) -> &str {
        self.field.name()
    }
}

pub(crate) fn fields_of(schema: &Schema) -> Vec<Field> {
    let fields = schema.fields().iter();
    fields.map(|field| field.as_ref().clone()).collect()
}

/// The columns that only some of the files have, to add to the others without any value. An error
/// if a column is gone from one file while another is new there: it may have been renamed. `given`
/// are the columns each file gets anyway, `only` the ones to read, and `name_of` is for that error.
pub(crate) fn only_in_some(
    files: &[Vec<Field>],
    given: &[Vec<Constant>],
    only: Option<&[String]>,
    name_of: impl Fn(usize) -> String,
) -> Result<Vec<Constant>, SourceError> {
    let is_wanted = |name: &str| only.is_none_or(|only| only.iter().any(|one| one == name));
    let mut all: Vec<&Field> = Vec::new();
    let mut names: Vec<HashSet<&str>> = Vec::new();
    for (fields, given) in files.iter().zip(given) {
        let own: HashSet<&str> = fields.iter().map(|field| field.name().as_str()).collect();
        if own.len() < fields.len() {
            return Ok(Vec::new());
        }
        for field in fields.iter().filter(|field| is_wanted(field.name())) {
            match all.iter_mut().find(|known| known.name() == field.name()) {
                None => all.push(field),
                // Without any value, a column may have no type.
                Some(known) if known.data_type().is_null() => *known = field,
                Some(_) => {}
            }
        }
        let given = given.iter().map(Constant::name);
        names.push(own.into_iter().chain(given).collect());
    }
    // Each file must have all that a file with fewer columns has.
    let mut order: Vec<usize> = (0..names.len()).collect();
    order.sort_by_key(|&i| names[i].len());
    for two in order.windows(2) {
        let (first, second) = (two[0].min(two[1]), two[0].max(two[1]));
        let missing_from = |a: usize, b: usize| {
            let mut missing: Vec<&str> = names[b].difference(&names[a]).copied().collect();
            missing.sort_unstable();
            missing
        };
        let (gone, new) = (missing_from(second, first), missing_from(first, second));
        let matters = gone.iter().chain(&new).any(|name| is_wanted(name));
        if !gone.is_empty() && !new.is_empty() && matters {
            return Err(SourceError::OtherColumns(format!(
                "{} has other columns than {}: it does not have {}; it also has {}",
                name_of(second),
                name_of(first),
                gone.join(", "),
                new.join(", ")
            )));
        }
    }
    let null = |field: &Field| Constant::null(field.clone().with_nullable(true));
    Ok(all.into_iter().map(null).collect())
}

/// Adds columns at the end, except those that the data already has. Of two with one name, the
/// first counts.
pub(crate) fn with_columns(inner: BatchReader, columns: &[Constant]) -> BatchReader {
    let schema = inner.schema();
    let is_new = |(i, column): &(usize, &Constant)| {
        let is_known = columns[..*i]
            .iter()
            .any(|other| other.name() == column.name());
        !is_known && schema.index_of(column.name()).is_err()
    };
    let new = columns.iter().enumerate().filter(is_new);
    let columns: Vec<Constant> = new.map(|(_, column)| column.clone()).collect();
    if columns.is_empty() {
        return inner;
    }
    let mut fields: Vec<_> = schema.fields().iter().cloned().collect();
    fields.extend(columns.iter().map(|column| column.field.clone()));
    Box::new(WithColumns {
        inner,
        schema: Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
        columns,
    })
}

struct WithColumns {
    inner: BatchReader,
    schema: SchemaRef,
    columns: Vec<Constant>,
}

impl Iterator for WithColumns {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch = self.inner.next()?;
        Some(batch.and_then(|batch| {
            let mut arrays = batch.columns().to_vec();
            let first = UInt32Array::from(vec![0; batch.num_rows()]);
            for column in &self.columns {
                arrays.push(match column.value.is_null(0) {
                    true => new_null_array(column.field.data_type(), batch.num_rows()),
                    false => take(&column.value, &first, None)?,
                });
            }
            RecordBatch::try_new(self.schema.clone(), arrays)
        }))
    }
}

impl RecordBatchReader for WithColumns {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_in_folder_names() {
        let files = [
            vec!["year=2026", "city=New%20York", "part"],
            vec!["year=2025", "city=__HIVE_DEFAULT_PARTITION__"],
        ];
        let found = columns_of(files.iter().map(|file| file.iter().copied())).unwrap();
        let first: Vec<_> = found[0].iter().map(|c| c.field.name().as_str()).collect();
        assert_eq!(first, ["year", "city"]);
        assert_eq!(found[1][0].field.data_type(), &DataType::Utf8);
        assert!(found[1][1].value.is_null(0));
        assert_eq!(decoded("New%20York 5%"), "New York 5%");
    }

    #[test]
    fn the_type_does_not_depend_on_the_day() {
        let kind = |values: &[&str]| {
            let files = values.iter().map(|value| std::iter::once(*value));
            columns_of(files).unwrap()[0][0].field.data_type().clone()
        };
        for values in [
            ["day=04", "day=04"],
            ["day=10", "day=23"],
            ["day=1", "day=A7"],
        ] {
            assert_eq!(kind(&values), DataType::Utf8);
        }
        assert_eq!(kind(&["d=2026-01-04"]), DataType::Date32);
    }

    #[test]
    fn names_of_files() {
        assert!(check_name("b.csv.gz").is_err());
        assert!(check_name("b.snappy.parquet").is_ok());
        assert!(check_name("notes.zip").is_ok());
        assert!(is_hidden("_SUCCESS") && !is_hidden("_day=1") && !is_hidden("day=1"));
    }
}
