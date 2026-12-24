//! `lolusom.profile`: per-column statistics for one source.

use lolusom_profile::{ColumnProfile, Options, Profile};
use lolusom_sources::StorageOptions;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

use crate::compare::KeyColumns;
use crate::{Input, LolusomError, table};

/// The profile of one column.
#[pyclass(module = "lolusom", name = "ColumnProfile", frozen)]
#[derive(Clone)]
pub struct PyColumnProfile(ColumnProfile);

#[pymethods]
impl PyColumnProfile {
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }
    #[getter]
    fn data_type(&self) -> &str {
        &self.0.data_type
    }
    #[getter]
    fn rows(&self) -> u64 {
        self.0.rows
    }
    #[getter]
    fn nulls(&self) -> u64 {
        self.0.nulls
    }
    #[getter]
    fn blank(&self) -> Option<u64> {
        self.0.blank
    }
    #[getter]
    fn not_finite(&self) -> Option<u64> {
        self.0.not_finite
    }
    #[getter]
    fn negative(&self) -> Option<u64> {
        self.0.negative
    }
    #[getter]
    fn empty(&self) -> Option<u64> {
        self.0.empty
    }
    #[getter]
    fn samples(&self) -> Vec<String> {
        self.0.samples.clone()
    }
    #[getter]
    fn fill_rate(&self) -> f64 {
        self.0.fill_rate()
    }
    #[getter]
    fn distinct(&self) -> u64 {
        self.0.distinct
    }
    #[getter]
    fn distinct_exact(&self) -> bool {
        self.0.distinct_exact
    }
    #[getter]
    fn unique(&self) -> Option<bool> {
        self.0.unique()
    }
    #[getter]
    fn min(&self) -> Option<&str> {
        self.0.min.as_deref()
    }
    #[getter]
    fn max(&self) -> Option<&str> {
        self.0.max.as_deref()
    }
    #[getter]
    fn mean(&self) -> Option<f64> {
        self.0.numbers.map(|n| n.mean)
    }
    #[getter]
    fn std(&self) -> Option<f64> {
        self.0.numbers.and_then(|n| n.std)
    }
    #[getter]
    fn q25(&self) -> Option<f64> {
        self.0.numbers.map(|n| n.q25)
    }
    #[getter]
    fn median(&self) -> Option<f64> {
        self.0.numbers.map(|n| n.median)
    }
    #[getter]
    fn q75(&self) -> Option<f64> {
        self.0.numbers.map(|n| n.q75)
    }
    #[getter]
    fn top(&self) -> Vec<(String, u64)> {
        self.0.top.clone()
    }
    #[getter]
    fn top_exact(&self) -> bool {
        self.0.top_exact
    }

    fn __repr__(&self) -> String {
        let c = &self.0;
        format!(
            "ColumnProfile(name={:?}, data_type={:?}, fill_rate={:.3}, distinct={}{}, unique={})",
            c.name,
            c.data_type,
            c.fill_rate(),
            if c.distinct_exact { "" } else { "~" },
            c.distinct,
            match c.unique() {
                Some(true) => "True",
                Some(false) => "False",
                None => "None",
            },
        )
    }
}

/// The result of `profile`: one `ColumnProfile` per column, also readable as an Arrow table.
#[pyclass(module = "lolusom", frozen)]
pub struct ProfileResult {
    pub profile: Profile,
}

#[pymethods]
impl ProfileResult {
    /// Rows read.
    #[getter]
    fn rows(&self) -> u64 {
        self.profile.rows
    }

    /// One profile per column, in the source's order.
    #[getter]
    fn columns(&self) -> Vec<PyColumnProfile> {
        let columns = self.profile.columns.iter();
        columns.cloned().map(PyColumnProfile).collect()
    }

    /// The profile of one column, by name: `result["customer_id"]`.
    fn __getitem__(&self, name: &str) -> PyResult<PyColumnProfile> {
        self.profile
            .column(name)
            .cloned()
            .map(PyColumnProfile)
            .ok_or_else(|| PyKeyError::new_err(name.to_string()))
    }

    fn __len__(&self) -> usize {
        self.profile.columns.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "ProfileResult(rows={}, columns={})",
            self.profile.rows,
            self.profile.columns.len()
        )
    }

    /// The profile as text, to keep in a file or a table for `compare_profiles`.
    fn to_json(&self) -> String {
        self.profile.to_json()
    }

    /// Reads what `to_json` gave.
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        let profile = Profile::from_json(text).map_err(|e| LolusomError::new_err(e.to_string()))?;
        Ok(ProfileResult { profile })
    }

    /// The Arrow stream interface: lets pyarrow, Polars, DuckDB and others read the profile
    /// as a table, one row per column, without copying.
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        table::stream(py, self.profile.to_record_batch(), requested_schema)
    }

    /// The profile as a Polars DataFrame. Needs Polars installed.
    fn to_polars<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_polars(slf)
    }

    /// The profile as a pandas DataFrame. Needs pandas and pyarrow installed.
    fn to_pandas<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_pandas(slf)
    }
}

/// Memory for `exact_distinct`, for all columns together. The rest goes to temporary files.
const EXACT_MEMORY: usize = 512 << 20;

/// Profiles every column of a source.
///
/// `source` is a path or URL, or any object that exports Arrow data.
/// `top` is how many of the most common values to keep per column, and `samples` how many of the
/// first different ones. `columns` names the columns to look at; by default, all. With
/// `exact_distinct`, no number of distinct values is an estimate.
#[pyfunction]
#[pyo3(signature = (source, top = 5, storage_options = None, *, columns = None, samples = 0, exact_distinct = false))]
pub fn profile(
    py: Python<'_>,
    source: Input,
    top: usize,
    storage_options: Option<StorageOptions>,
    columns: Option<KeyColumns>,
    samples: usize,
    exact_distinct: bool,
) -> PyResult<ProfileResult> {
    let path = source.local_path();
    let rows = crate::detach(py, || path.and_then(|path| lolusom_sources::rows(&path)))?;
    let storage = storage_options.unwrap_or_default();
    let reader = match columns {
        None => source.open(py, "source", &storage)?,
        Some(KeyColumns::One(name)) => source.open_exactly(py, &storage, &[name])?,
        Some(KeyColumns::Many(names)) if names.is_empty() => {
            return Err(PyValueError::new_err(
                "columns must name at least one column",
            ));
        }
        Some(KeyColumns::Many(names)) => source.open_exactly(py, &storage, &names)?,
    };
    let options = Options {
        top,
        rows,
        samples,
        exact_distinct: exact_distinct.then_some(EXACT_MEMORY),
        ..Default::default()
    };
    let profile = crate::detach(py, || lolusom_profile::profile(reader, &options))?
        .map_err(|e| LolusomError::new_err(format!("source: {e}")))?;

    Ok(ProfileResult { profile })
}
