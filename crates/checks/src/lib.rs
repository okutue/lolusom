//! Checks of one table, for a pipeline: whether the details of a key stay the same on all its rows, and
//! whether time series are regular.

pub mod details;
mod groups;
mod names;
mod rhythm;
pub mod series;
mod spill;

use std::collections::BTreeSet;

use arrow::datatypes::Schema;
use arrow::error::ArrowError;

/// What can go wrong.
#[derive(Debug, thiserror::Error)]
pub enum CheckError {
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error("temporary file: {0}")]
    TemporaryFile(#[from] std::io::Error),
    #[error("column {0:?} is not in the data")]
    Missing(String),
    #[error("column {0:?} is in {1} twice")]
    Twice(String, &'static str),
    #[error("two columns have the name {0:?}, so there is no telling which is meant")]
    Alike(String),
    #[error("{0}")]
    Other(String),
}

/// Where these columns are.
pub(crate) fn places(
    schema: &Schema,
    names: &[String],
    what: &'static str,
) -> Result<Vec<usize>, CheckError> {
    let mut seen = BTreeSet::new();
    let place = |name: &String| {
        if !seen.insert(name.clone()) {
            return Err(CheckError::Twice(name.clone(), what));
        }
        let mut fields = schema.fields().iter().enumerate();
        let mut found = fields.by_ref().filter(|(_, field)| field.name() == name);
        let at = found
            .next()
            .ok_or_else(|| CheckError::Missing(name.clone()))?
            .0;
        match found.next() {
            Some(_) => Err(CheckError::Alike(name.clone())),
            None => Ok(at),
        }
    };
    names.iter().map(place).collect()
}

/// `1 key`, `2 keys`.
pub fn plural(count: u64, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}
