//! `lolusom.mask`: a table with other values of the same shape.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use lolusom_mask::{How, MaskError, Masked, Plan};
use lolusom_sources::StorageOptions;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyCapsule, PyDict};
use pyo3_arrow::PyRecordBatchReader;

use crate::{Input, LolusomError};

/// The result of `mask`. Gives its rows, once, to whatever takes Arrow data.
#[pyclass(module = "lolusom", frozen)]
pub struct MaskedData {
    how: Vec<(String, How)>,
    rows: Mutex<Option<Masked>>,
}

#[pymethods]
impl MaskedData {
    /// What is done with each column of the source.
    #[getter]
    fn how<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let found = PyDict::new(py);
        for (name, how) in &self.how {
            found.set_item(name, how.name())?;
        }
        Ok(found)
    }

    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = self
            .rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let rows = rows.ok_or_else(|| {
            LolusomError::new_err(
                "the masked rows were read already: keep them in a table, or call mask again with the same key",
            )
        })?;
        Bound::new(py, PyRecordBatchReader::new(Box::new(rows)))?
            .call_method1("__arrow_c_stream__", (requested_schema,))
    }

    fn __repr__(&self) -> String {
        let columns = self
            .how
            .iter()
            .map(|(name, how)| format!("{name:?}: {:?}", how.name()));
        format!(
            "MaskedData(how={{{}}})",
            columns.collect::<Vec<_>>().join(", ")
        )
    }
}

/// The key, as text or bytes. Never shown.
#[derive(FromPyObject)]
pub enum Key<'py> {
    Text(String),
    Bytes(Bound<'py, PyBytes>),
}

fn wrong(error: MaskError) -> PyErr {
    match error {
        MaskError::ShortKey => PyValueError::new_err(error.to_string()),
        error => LolusomError::new_err(format!("source: {error}")),
    }
}

/// A source with other values of the same shape: equal stays equal, and different stays different.
#[pyfunction]
#[pyo3(signature = (source, *, key = None, how = None, same = None, storage_options = None))]
pub fn mask(
    py: Python<'_>,
    source: Bound<'_, PyAny>,
    key: Option<Key<'_>>,
    how: Option<HashMap<String, String>>,
    same: Option<HashMap<String, String>>,
    storage_options: Option<StorageOptions>,
) -> PyResult<MaskedData> {
    let mut chosen = HashMap::new();
    for (name, word) in how.unwrap_or_default() {
        let how = word.parse().map_err(|()| {
            PyValueError::new_err(format!(
                "how: column {name:?} must be 'token', 'rare', 'scale', 'shift', 'keep' or 'drop', not {word:?}"
            ))
        })?;
        chosen.insert(name, how);
    }
    let key = key.as_ref().map(|key| match key {
        Key::Text(text) => text.as_bytes(),
        Key::Bytes(bytes) => bytes.as_bytes(),
    });
    let storage = storage_options.unwrap_or_default();
    let mut input: Input = source.extract()?;
    if chosen.values().any(|&how| how == How::Rare) {
        // It is read twice, and another version would have other rows.
        input = input.pinned(py, "source", &storage)?;
    }
    let pinned = match &input {
        Input::Delta(table) => Some(table.clone_ref(py)),
        _ => None,
    };
    let is_place = pinned.is_some() || input.location().is_some();
    let again = || match &pinned {
        Some(table) => Ok(Input::Delta(table.clone_ref(py))),
        // What can only be read once has no rows the second time, which is an error in the end.
        None => source.extract::<Input>(),
    };
    let mut reader = input.open(py, "source", &storage)?;
    let same = same.unwrap_or_default();
    let mut plan = Plan::new(&reader.schema(), key, &chosen, &same).map_err(wrong)?;
    let names = plan.rare();
    if !names.is_empty() {
        // Never two at the same time: a database may have one open result.
        if is_place {
            drop(reader);
            reader = again()?.open_only(py, "source", &storage, Some(&names))?;
        }
        let counts = crate::detach(py, || lolusom_mask::count(reader, &names))?.map_err(wrong)?;
        plan = plan.with_counts(counts);
        reader = again()?.open(py, "source", &storage)?;
    }
    Ok(MaskedData {
        how: plan
            .how()
            .map(|(name, how)| (name.to_string(), how))
            .collect(),
        rows: Mutex::new(Some(plan.read(reader))),
    })
}
