//! `lolusom.profile_json`: what is in a column of JSON documents.

use lolusom_json::{JsonError, JsonKind, JsonPath, JsonProfile};
use lolusom_sources::StorageOptions;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};

use crate::compare::KeyColumns;
use crate::relate::Columns;
use crate::{LolusomError, table};

/// One path of a `JsonProfile`.
#[pyclass(module = "lolusom", name = "JsonPath", frozen)]
pub struct PyJsonPath(JsonPath);

#[pymethods]
impl PyJsonPath {
    #[getter]
    fn path(&self) -> &str {
        &self.0.path
    }
    #[getter]
    fn table(&self) -> &str {
        &self.0.table
    }
    #[getter]
    fn rows(&self) -> u64 {
        self.0.rows
    }
    #[getter]
    fn missing(&self) -> u64 {
        self.0.missing
    }
    #[getter]
    fn nulls(&self) -> u64 {
        self.0.nulls
    }
    #[getter]
    fn fill_rate(&self) -> f64 {
        self.0.fill_rate()
    }
    #[getter]
    fn types<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let types = PyDict::new(py);
        for (name, count) in self.0.types() {
            types.set_item(name, count)?;
        }
        Ok(types)
    }
    #[getter]
    fn mixed(&self) -> bool {
        self.0.mixed
    }
    #[getter]
    fn rounded(&self) -> u64 {
        self.0.rounded
    }
    #[getter]
    fn lengths(&self) -> Option<(usize, usize, usize, usize)> {
        self.0.lengths.map(|[a, b, c, d]| (a, b, c, d))
    }

    fn __repr__(&self) -> String {
        let types = self.0.types();
        let types = types.map(|(name, count)| format!("{name:?}: {count}"));
        format!(
            "JsonPath(path={:?}, rows={}, missing={}, nulls={}, types={{{}}})",
            self.0.path,
            self.0.rows,
            self.0.missing,
            self.0.nulls,
            types.collect::<Vec<_>>().join(", ")
        )
    }
}

/// One kind of documents, or of items in an array.
#[pyclass(module = "lolusom", name = "JsonKind", frozen)]
pub struct PyJsonKind(JsonKind);

#[pymethods]
impl PyJsonKind {
    #[getter]
    fn path(&self) -> &str {
        &self.0.path
    }
    #[getter]
    fn table(&self) -> &str {
        &self.0.table
    }
    #[getter]
    fn value(&self) -> &str {
        &self.0.value
    }
    #[getter]
    fn share(&self) -> f64 {
        self.0.share
    }
    #[getter]
    fn paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let paths = PyDict::new(py);
        for (path, share) in &self.0.paths {
            paths.set_item(path, share)?;
        }
        Ok(paths)
    }
    #[getter]
    fn decided(&self) -> Vec<String> {
        self.0.decided.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "JsonKind(path={:?}, value={:?}, share={:.4}, decided={:?})",
            self.0.path, self.0.value, self.0.share, self.0.decided
        )
    }
}

/// The result of `profile_json`.
#[pyclass(module = "lolusom", name = "JsonProfile", frozen)]
pub struct PyJsonProfile(JsonProfile);

#[pymethods]
impl PyJsonProfile {
    #[getter]
    fn rows(&self) -> u64 {
        self.0.rows
    }
    #[getter]
    fn nulls(&self) -> u64 {
        self.0.nulls
    }
    #[getter]
    fn empty(&self) -> u64 {
        self.0.empty
    }
    #[getter]
    fn invalid(&self) -> u64 {
        self.0.invalid
    }
    #[getter]
    fn invalid_examples(&self) -> Vec<(u64, String)> {
        self.0.invalid_examples.clone()
    }
    #[getter]
    fn repeated_keys(&self) -> u64 {
        self.0.repeated_keys
    }
    #[getter]
    fn too_deep(&self) -> u64 {
        self.0.too_deep
    }
    #[getter]
    fn paths(&self) -> Vec<PyJsonPath> {
        self.0.paths.iter().cloned().map(PyJsonPath).collect()
    }
    #[getter]
    fn kinds(&self) -> Vec<PyJsonKind> {
        self.0.kinds.iter().cloned().map(PyJsonKind).collect()
    }
    #[getter]
    fn not_found(&self) -> Vec<String> {
        self.0.not_found.clone()
    }
    #[getter]
    fn sampled(&self) -> u64 {
        self.0.sampled
    }

    fn summary(&self) -> String {
        self.0.summary()
    }

    fn __getitem__(&self, path: &str) -> PyResult<PyJsonPath> {
        let found = self.0.paths.iter().find(|known| known.path == path);
        found
            .cloned()
            .map(PyJsonPath)
            .ok_or_else(|| PyKeyError::new_err(path.to_string()))
    }

    fn __repr__(&self) -> String {
        format!(
            "JsonProfile(rows={}, invalid={}, paths={}, kinds={})",
            self.0.rows,
            self.0.invalid,
            self.0.paths.len(),
            self.0.kinds.len()
        )
    }

    /// The Arrow stream interface: one row for each path.
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        table::stream(py, self.0.to_record_batch(), requested_schema)
    }

    fn to_polars<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_polars(slf)
    }

    fn to_pandas<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_pandas(slf)
    }
}

/// What is in a column of JSON documents.
#[pyfunction]
#[pyo3(signature = (source, column, *, maps = None, storage_options = None))]
pub fn profile_json(
    py: Python<'_>,
    source: Columns<'_>,
    column: String,
    maps: Option<KeyColumns>,
    storage_options: Option<StorageOptions>,
) -> PyResult<PyJsonProfile> {
    let maps = match maps {
        None => Vec::new(),
        Some(KeyColumns::One(path)) => vec![path],
        Some(KeyColumns::Many(paths)) => paths,
    };
    let storage = storage_options.unwrap_or_default();
    let only = [column];
    let reader = match source {
        // Only this column, if there are others. If it is not there, the error is that of `profile`.
        Columns::Input(input) => input.open_only(py, "source", &storage, Some(&only))?,
        lists => lists.open(py, "source", &storage)?,
    };
    let found = crate::detach(py, || lolusom_json::profile(reader, &only[0], &maps))?;
    found.map(PyJsonProfile).map_err(|error| match error {
        JsonError::Path(_) => PyValueError::new_err(error.to_string()),
        error => LolusomError::new_err(format!("source: {error}")),
    })
}
