//! `lolusom.check_key`: whether columns are a key, exactly, for any number of rows.

use lolusom_profile::key;
use lolusom_sources::StorageOptions;
use pyo3::prelude::*;

use crate::compare::KeyColumns;
use crate::{Input, LolusomError};

/// The result of `check_key`.
#[pyclass(module = "lolusom", frozen)]
pub struct KeyCheck {
    columns: Vec<String>,
    counts: key::KeyCheck,
}

#[pymethods]
impl KeyCheck {
    #[getter]
    fn columns(&self) -> Vec<String> {
        self.columns.clone()
    }
    #[getter]
    fn rows(&self) -> u64 {
        self.counts.rows
    }
    #[getter]
    fn keys(&self) -> u64 {
        self.counts.keys
    }
    #[getter]
    fn duplicates(&self) -> u64 {
        self.counts.duplicates
    }
    #[getter]
    fn empty(&self) -> u64 {
        self.counts.empty
    }
    #[getter]
    fn is_key(&self) -> bool {
        self.counts.is_key()
    }

    fn __repr__(&self) -> String {
        let c = &self.counts;
        format!(
            "KeyCheck(columns={:?}, is_key={}, rows={}, keys={}, duplicates={}, empty={})",
            self.columns,
            if c.is_key() { "True" } else { "False" },
            c.rows,
            c.keys,
            c.duplicates,
            c.empty
        )
    }
}

/// Checks whether a column, or several together, is a key.
///
/// `memory` is how many MiB to use before going to a temporary file.
#[pyfunction]
#[pyo3(signature = (source, key, *, memory = 1024, storage_options = None))]
pub fn check_key(
    py: Python<'_>,
    source: Input,
    key: KeyColumns,
    memory: usize,
    storage_options: Option<StorageOptions>,
) -> PyResult<KeyCheck> {
    let columns = KeyColumns::names(Some(key))?;
    let storage = storage_options.unwrap_or_default();
    let reader = source.open_exactly(py, &storage, &columns)?;
    let counts = crate::detach(py, || {
        key::check_key(reader, memory.saturating_mul(1 << 20))
    })?
    .map_err(|e| LolusomError::new_err(format!("source: {e}")))?;
    Ok(KeyCheck { columns, counts })
}
