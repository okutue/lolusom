//! `lolusom.check_key`: whether columns are a key, exactly, for any number of rows.

use lolusom_checks::plural;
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

    /// The same as `is_key`, under the name that other results have.
    #[getter]
    fn matches(&self) -> bool {
        self.counts.is_key()
    }

    /// Raises `MismatchError` if there are no rows, or more rows than allowed repeat a key or have none.
    #[pyo3(signature = (*, max_duplicates = 0, max_empty = 0))]
    fn assert_match(&self, max_duplicates: u64, max_empty: u64) -> PyResult<()> {
        let (c, key) = (&self.counts, self.columns.join(" + "));
        let mut problems = Vec::new();
        if c.rows == 0 {
            problems.push(format!("{key}: there are no rows, so nothing was checked"));
        } else if c.keys == 0 {
            problems.push(format!(
                "{key}: no row has a complete key, so nothing was checked"
            ));
        }
        if c.duplicates > max_duplicates {
            let rows = plural(c.duplicates, "row has", "rows have");
            problems.push(format!("{key}: {rows} the key of another row"));
        }
        if c.empty > max_empty {
            let rows = plural(c.empty, "row has", "rows have");
            problems.push(format!("{key}: {rows} no complete key"));
        }
        crate::checks::no_problems(&problems)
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
