//! `lolusom.compare_schemas`: which columns are missing or have another type.

use std::collections::BTreeMap;

use lolusom_keydiff::schema::{self, SchemaDiff};
use lolusom_sources::StorageOptions;
use pyo3::prelude::*;

use crate::compare::KeyColumns;
use crate::drift::{unknown, unknown_text};
use crate::{Input, LolusomError, MismatchError};

/// A column with another type in the target.
#[pyclass(module = "lolusom", frozen, get_all)]
pub struct ColumnChange {
    column: String,
    source: String,
    target: String,
    change: &'static str,
}

#[pymethods]
impl ColumnChange {
    fn __repr__(&self) -> String {
        format!(
            "ColumnChange(column={:?}, source={:?}, target={:?}, change={:?})",
            self.column, self.source, self.target, self.change
        )
    }
}

/// The result of `compare_schemas`.
#[pyclass(module = "lolusom", frozen)]
pub struct SchemaResult(SchemaDiff, Vec<String>, BTreeMap<String, String>);

#[pymethods]
impl SchemaResult {
    /// The target's names of the columns that have another one there.
    #[getter]
    fn column_map(&self) -> BTreeMap<String, String> {
        self.2.clone()
    }
    #[getter]
    fn only_source(&self) -> Vec<String> {
        self.0.only_source.clone()
    }
    #[getter]
    fn only_target(&self) -> Vec<String> {
        self.0.only_target.clone()
    }
    #[getter]
    fn changed(&self) -> Vec<ColumnChange> {
        let changed = self.0.changed.iter().map(|c| ColumnChange {
            column: c.column.clone(),
            source: c.source.to_string(),
            target: c.target.to_string(),
            change: c.change.name(),
        });
        changed.collect()
    }
    #[getter]
    fn same(&self) -> usize {
        self.0.same
    }
    /// The columns to ignore that neither side has.
    #[getter]
    fn not_found(&self) -> Vec<String> {
        self.1.clone()
    }
    #[getter]
    fn matches(&self) -> bool {
        self.0.problems(false).is_empty()
    }

    /// Raises `MismatchError` if the target cannot hold what the source has.
    #[pyo3(signature = (*, strict = false))]
    fn assert_match(&self, strict: bool) -> PyResult<()> {
        let problems = self.0.problems(strict);
        if problems.is_empty() {
            return Ok(());
        }
        let lines = problems.into_iter().chain(unknown_text(&self.1));
        Err(MismatchError::new_err(lines.collect::<Vec<_>>().join("\n")))
    }

    fn __repr__(&self) -> String {
        format!(
            "SchemaResult(only_source={:?}, only_target={:?}, changed={}, same={})",
            self.0.only_source,
            self.0.only_target,
            self.0.changed.len(),
            self.0.same
        )
    }
}

/// Compares the columns and their types, without reading the rows.
#[pyfunction]
#[pyo3(signature = (source, target, *, ignore = None, column_map = None, storage_options = None, loose_names = false))]
pub fn compare_schemas(
    py: Python<'_>,
    source: Input,
    target: Input,
    ignore: Option<KeyColumns>,
    column_map: Option<BTreeMap<String, String>>,
    storage_options: Option<StorageOptions>,
    loose_names: bool,
) -> PyResult<SchemaResult> {
    let ignore = ignore.map_or(Vec::new(), KeyColumns::into_vec);
    let mut names = column_map.unwrap_or_default();
    let storage = storage_options.unwrap_or_default();
    let source = source.open(py, "source", &storage)?.schema();
    let target = target.open(py, "target", &storage)?.schema();
    if let Some(name) = names.keys().find(|name| source.index_of(name).is_err()) {
        let message = format!("source: column {name:?} of column_map is not in the data");
        return Err(LolusomError::new_err(message));
    }
    if loose_names {
        let found = schema::loose_names(&source, &target, &names, |name| {
            !ignore.iter().any(|ignored| ignored == name)
        });
        names = found.map_err(LolusomError::new_err)?;
    }
    let is_known = |name: &str| source.index_of(name).or(target.index_of(name)).is_ok();
    let not_found = unknown(ignore.iter(), is_known);
    let found = schema::compare(&source, &target, &ignore, &names);
    Ok(SchemaResult(found, not_found, names))
}
