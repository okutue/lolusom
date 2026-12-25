//! `lolusom.chunk`: pieces of long texts, for a search index.

use std::sync::{Mutex, PoisonError};

use arrow::array::RecordBatchReader;
use lolusom_chunk::{ChunkError, Chunks, Plan};
use lolusom_sources::{StorageOptions, Wanted};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyList};
use pyo3_arrow::PyRecordBatchReader;

use crate::compare::KeyColumns;
use crate::relate::Columns;
use crate::{LolusomError, table};

/// The result of `chunk`. Gives its rows, once, to whatever takes Arrow data.
#[pyclass(module = "lolusom", name = "Chunks", frozen)]
pub struct PyChunks {
    columns: Vec<String>,
    rows: Mutex<Option<Chunks>>,
}

#[pymethods]
impl PyChunks {
    #[getter]
    fn columns(&self) -> Vec<String> {
        self.columns.clone()
    }

    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = self.take()?;
        Bound::new(py, PyRecordBatchReader::new(Box::new(rows)))?
            .call_method1("__arrow_c_stream__", (requested_schema,))
    }

    /// All rows as lists of text, with `None` for a null.
    fn to_lists<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        table::to_lists(py, self.take()?)
    }

    fn __repr__(&self) -> String {
        format!("Chunks(columns={:?})", self.columns)
    }
}

impl PyChunks {
    /// The rows, which can be read once.
    fn take(&self) -> PyResult<Chunks> {
        let mut rows = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        rows.take().ok_or_else(|| {
            LolusomError::new_err(
                "the chunks were read already: keep them in a table, or call chunk again",
            )
        })
    }
}

fn names(columns: KeyColumns) -> Vec<String> {
    match columns {
        KeyColumns::One(name) => vec![name],
        KeyColumns::Many(names) => names,
    }
}

/// Pieces of long texts, each with an id that stays the same as long as its text does.
#[pyfunction]
#[pyo3(signature = (source, text, key, *, size = 1500, keep = None, storage_options = None))]
pub fn chunk(
    py: Python<'_>,
    source: Columns<'_>,
    text: String,
    key: KeyColumns,
    size: i64,
    keep: Option<KeyColumns>,
    storage_options: Option<StorageOptions>,
) -> PyResult<PyChunks> {
    let key = names(key);
    // Too small in any case.
    let size = usize::try_from(size).unwrap_or(0);
    let keep = keep.map(names).unwrap_or_default();
    let storage = storage_options.unwrap_or_default();
    let reader = match source {
        Columns::Input(input) => {
            let needed = [std::slice::from_ref(&text), &key, &keep].concat();
            // The type of a column in a CSV file depends on all its values, and a new row must not change the
            // ids of the others.
            let wanted = Wanted {
                only: Some(&needed),
                as_text: &needed[..=key.len()],
            };
            input.open_wanted(py, "source", &storage, wanted)?
        }
        lists => lists.open(py, "source", &storage)?,
    };
    let plan = Plan::new(&reader.schema(), &text, &key, &keep, size).map_err(|e| match e {
        ChunkError::Size | ChunkError::NoKey | ChunkError::Again(_) | ChunkError::KeepsText(_) => {
            PyValueError::new_err(e.to_string())
        }
        e => LolusomError::new_err(format!("source: {e}")),
    })?;
    let chunks = plan.read(reader);
    let schema = chunks.schema();
    Ok(PyChunks {
        columns: schema
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect(),
        rows: Mutex::new(Some(chunks)),
    })
}
