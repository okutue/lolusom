//! Choosing and renaming the columns of a stream.

use std::sync::Arc;

use arrow::array::{RecordBatch, RecordBatchReader};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::error::ArrowError;

use crate::{BatchReader, SourceError};

/// A stream with only some of another's columns, or with other names for them.
struct Changed {
    inner: BatchReader,
    schema: SchemaRef,
    /// Which columns to take, in this order. `None` for all.
    take: Option<Vec<usize>>,
}

impl Iterator for Changed {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch = self.inner.next()?;
        Some(batch.and_then(|batch| {
            let batch = match &self.take {
                Some(take) => batch.project(take)?,
                None => batch,
            };
            RecordBatch::try_new(self.schema.clone(), batch.columns().to_vec())
        }))
    }
}

impl RecordBatchReader for Changed {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// Only these columns, in this order. An error if one is not there.
pub fn pick(inner: BatchReader, names: &[String]) -> Result<BatchReader, SourceError> {
    let schema = inner.schema();
    let take = names
        .iter()
        .map(|name| find(&schema, name))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Box::new(Changed {
        schema: Arc::new(schema.project(&take)?),
        take: Some(take),
        inner,
    }))
}

/// The same columns, with other names: each pair is the name now and the new one.
pub fn rename(inner: BatchReader, names: &[(String, String)]) -> Result<BatchReader, SourceError> {
    let schema = inner.schema();
    let mut fields: Vec<_> = schema.fields().iter().cloned().collect();
    // The other table can have a column of its own with that name: it is another one.
    let is_renamed = |name: &String| names.iter().any(|(old, _)| old == name);
    for field in &mut fields {
        let name = field.name().clone();
        if !is_renamed(&name) && names.iter().any(|(_, new)| *new == name) {
            let aside = format!("{name} (target)");
            *field = Arc::new(field.as_ref().clone().with_name(aside));
        }
    }
    for (old, new) in names {
        let at = find(&schema, old)?;
        fields[at] = Arc::new(fields[at].as_ref().clone().with_name(new));
    }
    for (_, new) in names {
        if fields.iter().filter(|field| field.name() == new).count() > 1 {
            return Err(SourceError::TwoColumns(new.clone()));
        }
    }
    Ok(Box::new(Changed {
        schema: Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
        take: None,
        inner,
    }))
}

fn find(schema: &Schema, name: &str) -> Result<usize, SourceError> {
    schema
        .index_of(name)
        .map_err(|_| SourceError::MissingColumn(name.to_string()))
}
