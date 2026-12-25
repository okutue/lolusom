//! `lolusom.mask`: a table with other values of the same shape.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use arrow::array::{Array, RecordBatchReader};
use arrow::util::display::{ArrayFormatter, FormatOptions};
use lolusom_mask::{How, MaskError, Masked, Plan};
use lolusom_sources::StorageOptions;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyCapsule, PyDict, PyList};
use pyo3_arrow::PyRecordBatchReader;

use crate::relate::Columns;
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
        let rows = self.take()?;
        Bound::new(py, PyRecordBatchReader::new(Box::new(rows)))?
            .call_method1("__arrow_c_stream__", (requested_schema,))
    }

    /// All rows as lists of text, with `None` for a null.
    fn to_lists<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let wrong = |error| LolusomError::new_err(format!("source: {error}"));
        let mut masked = self.take()?;
        let rows = PyList::empty(py);
        while let Some(batch) = crate::detach(py, || masked.next())? {
            let batch = batch.map_err(wrong)?;
            let options = FormatOptions::default();
            let columns = batch.columns().iter();
            let columns = columns.map(|array| ArrayFormatter::try_new(array.as_ref(), &options));
            let columns = columns.collect::<Result<Vec<_>, _>>().map_err(wrong)?;
            // A column of only nulls does not say itself that they are.
            let nulls: Vec<_> = batch
                .columns()
                .iter()
                .map(|array| array.logical_nulls())
                .collect();
            for row in 0..batch.num_rows() {
                let cells = nulls.iter().zip(&columns).map(|(nulls, text)| {
                    // A date far outside the calendar has no text, but a message that has its number.
                    let text = || {
                        text.value(row)
                            .try_to_string()
                            .unwrap_or_else(|e| e.to_string())
                    };
                    nulls
                        .as_ref()
                        .is_none_or(|nulls| nulls.is_valid(row))
                        .then(text)
                });
                rows.append(PyList::new(py, cells.collect::<Vec<_>>())?)?;
            }
        }
        Ok(rows)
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

impl MaskedData {
    /// The rows, which can be read once.
    fn take(&self) -> PyResult<Masked> {
        let mut rows = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        rows.take().ok_or_else(|| {
            LolusomError::new_err(
                "the masked rows were read already: keep them in a table, or call mask again with the same key",
            )
        })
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
    let mut input: Columns = source.extract()?;
    let mut pinned = None;
    if let Columns::Input(mut place) = input {
        if chosen.values().any(|&how| how == How::Rare) {
            // It is read twice, and another version would have other rows.
            place = place.pinned(py, "source", &storage)?;
        }
        if let Input::Delta(table) = &place {
            pinned = Some(table.clone_ref(py));
        }
        input = Columns::Input(place);
    }
    let is_place =
        matches!(&input, Columns::Input(place) if pinned.is_some() || place.location().is_some());
    let again = || match &pinned {
        Some(table) => Ok(Columns::Input(Input::Delta(table.clone_ref(py)))),
        // What can only be read once has no rows the second time, which is an error in the end.
        None => source.extract::<Columns>(),
    };
    let mut reader = input.open(py, "source", &storage)?;
    let same = same.unwrap_or_default();
    let mut plan = Plan::new(&reader.schema(), key, &chosen, &same).map_err(wrong)?;
    let names = plan.rare();
    if !names.is_empty() {
        // Never two at the same time: a database may have one open result.
        if is_place && let Columns::Input(place) = again()? {
            drop(reader);
            reader = place.open_only(py, "source", &storage, Some(&names))?;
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
