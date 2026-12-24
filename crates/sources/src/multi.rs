//! Many files read as one stream: the files of a folder, one after another.
//!
//! Files are opened one at a time, only when the one before is used up, so a folder of a
//! thousand files never holds a thousand open files or downloads.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, RecordBatch, RecordBatchReader};
use arrow::compute::{CastOptions, cast, cast_with_options};
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use arrow::error::ArrowError;

use crate::csv::in_file;
use crate::{BatchReader, SourceError, pick};

/// How many files to look in for the type of a column that has no values yet.
const MOST_OPEN: usize = 100;

/// Opens one file when called. `Send` so the whole reader can move to another thread.
pub(crate) type Opener = Box<dyn FnOnce() -> Result<BatchReader, SourceError> + Send>;

/// Chains files into one reader. Each part is a name, for messages, and a way to open it.
/// The first file is opened now, to learn the columns; every later file must have the same,
/// in any order. What only some files have, the caller adds to the others.
pub(crate) fn chain(parts: Vec<(String, Opener)>) -> Result<BatchReader, SourceError> {
    let mut rest = VecDeque::from(parts);
    let Some((_, open_first)) = rest.pop_front() else {
        unreachable!("callers check for an empty folder first")
    };
    let first = open_first()?;
    // A column without any value may have no type. The next files that have one tell.
    let mut opened = VecDeque::new();
    // Another file may have nulls where this one cannot, or not have the column.
    let nullable = |field: &FieldRef| Arc::new(field.as_ref().clone().with_nullable(true));
    let mut fields: Vec<FieldRef> = first.schema().fields().iter().map(nullable).collect();
    while fields
        .iter()
        .any(|field| *field.data_type() == DataType::Null)
        && opened.len() < MOST_OPEN
        && let Some((name, open)) = rest.pop_front()
    {
        let reader = open().map_err(|e| in_file(&name, e))?;
        for field in &mut fields {
            if *field.data_type() == DataType::Null
                && let Ok(other) = reader.schema().field_with_name(field.name())
            {
                *field = Arc::new(other.clone().with_nullable(true));
            }
        }
        opened.push_back((name, reader));
    }
    let metadata = first.schema().metadata().clone();
    let schema = Arc::new(Schema::new_with_metadata(fields, metadata));
    let first = match same_columns(&schema, &first.schema()) {
        true => first,
        false => fitted(&schema, first),
    };
    Ok(Box::new(ChainedReader {
        schema,
        current: Some(first),
        opened,
        rest,
    }))
}

struct ChainedReader {
    schema: SchemaRef,
    current: Option<BatchReader>,
    /// The next files, which are open already.
    opened: VecDeque<(String, BatchReader)>,
    rest: VecDeque<(String, Opener)>,
}

impl Iterator for ChainedReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(reader) = &mut self.current {
                match reader.next() {
                    Some(batch) => return Some(batch),
                    None => self.current = None,
                }
            }

            // This file is used up: open the next, or stop when there are none left.
            let (name, reader) = match self.opened.pop_front() {
                Some(next) => next,
                None => {
                    let (name, open) = self.rest.pop_front()?;
                    match open() {
                        Ok(reader) => (name, reader),
                        Err(e) => return Some(Err(self.fail(format!("{name}: {e}")))),
                    }
                }
            };
            match in_order(&self.schema, reader) {
                Ok(reader) => self.current = Some(reader),
                Err(why) => {
                    let message = format!("{name} has other columns than the first file: {why}");
                    return Some(Err(self.fail(message)));
                }
            }
        }
    }
}

impl ChainedReader {
    /// Stops reading after an error, so the caller does not see a half-read folder as whole.
    fn fail(&mut self, message: String) -> ArrowError {
        self.rest.clear();
        self.opened.clear();
        ArrowError::SchemaError(message)
    }
}

impl RecordBatchReader for ChainedReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// The columns in the order of the first file. If they are not the same, an error says how.
fn in_order(first: &Schema, reader: BatchReader) -> Result<BatchReader, String> {
    let schema = reader.schema();
    if same_columns(first, &schema) {
        return Ok(reader);
    }
    let missing_from = |other: &Schema, fields: &Schema| {
        let names = fields.fields().iter().map(|field| field.name().as_str());
        let missing: Vec<_> = names.filter(|name| other.index_of(name).is_err()).collect();
        missing.join(", ")
    };
    let mut why = Vec::new();
    let missing = missing_from(&schema, first);
    if !missing.is_empty() {
        why.push(format!("it does not have {missing}"));
    }
    let extra = missing_from(first, &schema);
    if !extra.is_empty() {
        why.push(format!("it also has {extra}"));
    }
    for field in first.fields() {
        let (name, wanted) = (field.name(), field.data_type());
        if let Ok(other) = schema.field_with_name(name)
            && other.data_type() != wanted
            && !may_fit(other.data_type(), wanted)
        {
            why.push(format!("{name} is {}, not {wanted}", other.data_type()));
        }
    }
    let names: Vec<String> = first.fields().iter().map(|f| f.name().clone()).collect();
    // By name there would be no telling which is which.
    let distinct: HashSet<&String> = names.iter().collect();
    if why.is_empty() && (distinct.len() < names.len() || names.len() != schema.fields().len()) {
        why.push("some have the same name".to_string());
    }
    if !why.is_empty() {
        return Err(why.join("; "));
    }
    let reader = pick(reader, &names).map_err(|e| e.to_string())?;
    let is_same = same_columns(first, &reader.schema());
    Ok(if is_same {
        reader
    } else {
        fitted(&Arc::new(first.clone()), reader)
    })
}

/// Whether values of one type may be kept in the other. Each value is looked at too.
fn may_fit(from: &DataType, to: &DataType) -> bool {
    let is_text = |t: &DataType| {
        let texts = [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View];
        texts.contains(t)
    };
    match (from, to) {
        (DataType::Null, _) => true,
        (DataType::Timestamp(_, a), DataType::Timestamp(_, b)) => a == b,
        _ => (is_text(from) && is_text(to)) || (from.is_numeric() && to.is_numeric()),
    }
}

fn fitted(schema: &SchemaRef, inner: BatchReader) -> BatchReader {
    let schema = schema.clone();
    Box::new(Fitted { inner, schema })
}

/// Files of one table that were written with other types, such as Int32 and Int64. An error if a
/// value would not stay the same.
struct Fitted {
    inner: BatchReader,
    schema: SchemaRef,
}

impl Iterator for Fitted {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch = self.inner.next()?;
        Some(batch.and_then(|batch| {
            let columns = batch.columns().iter().zip(self.schema.fields());
            let columns = columns.map(|(column, field)| fit(column, field));
            RecordBatch::try_new(self.schema.clone(), columns.collect::<Result<_, _>>()?)
        }))
    }
}

impl RecordBatchReader for Fitted {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

fn fit(column: &ArrayRef, field: &Field) -> Result<ArrayRef, ArrowError> {
    let (from, to) = (column.data_type(), field.data_type());
    if from == to {
        return Ok(column.clone());
    }
    let strict = CastOptions {
        safe: false,
        ..Default::default()
    };
    let fits = cast_with_options(column, to, &strict);
    let same = |fits: &ArrayRef| {
        !(from.is_numeric() || from.is_temporal())
            || cast(fits, from).is_ok_and(|back| back.to_data() == column.to_data())
    };
    fits.ok().filter(same).ok_or_else(|| {
        let name = field.name();
        ArrowError::SchemaError(format!(
            "{name} is {from} in one file and {to} in the first that has it, which cannot hold every value"
        ))
    })
}

/// Same column names and types, in the same order. Whether a column may hold nulls can differ.
fn same_columns(a: &Schema, b: &Schema) -> bool {
    a.fields().len() == b.fields().len()
        && a.fields()
            .iter()
            .zip(b.fields())
            .all(|(x, y)| x.name() == y.name() && x.data_type() == y.data_type())
}
