//! `lolusom.compare_vectors` and `lolusom.profile_vectors`.

use std::collections::BTreeMap;

use lolusom_keydiff::DEFAULT_BUDGET;
use lolusom_keydiff::vectors::{self, Different, VectorDiff, VectorStats};
use lolusom_sources::StorageOptions;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::compare::{KeyColumns, SideStats, key_to_python};
use crate::{Input, LolusomError};

/// What the vectors of one column are like.
#[pyclass(module = "lolusom", name = "VectorStats", frozen)]
#[derive(Clone)]
pub struct PyVectorStats {
    rows: usize,
    stats: VectorStats,
}

#[pymethods]
impl PyVectorStats {
    #[getter]
    fn rows(&self) -> usize {
        self.rows
    }
    #[getter]
    fn missing(&self) -> usize {
        self.stats.missing
    }
    #[getter]
    fn dimensions(&self) -> BTreeMap<usize, usize> {
        self.stats.dimensions.clone()
    }
    #[getter]
    fn zero(&self) -> usize {
        self.stats.zero
    }
    #[getter]
    fn invalid(&self) -> usize {
        self.stats.invalid
    }
    #[getter]
    fn normalized(&self) -> usize {
        self.stats.normalized
    }

    fn __repr__(&self) -> String {
        let s = &self.stats;
        format!(
            "VectorStats(rows={}, missing={}, dimensions={:?}, zero={}, invalid={}, normalized={})",
            self.rows, s.missing, s.dimensions, s.zero, s.invalid, s.normalized
        )
    }
}

/// A key whose vectors differ.
#[pyclass(module = "lolusom", name = "VectorDifference", frozen)]
pub struct PyDifferent(Different);

#[pymethods]
impl PyDifferent {
    #[getter]
    fn key<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        key_to_python(py, &self.0.key)
    }
    #[getter]
    fn reason(&self) -> &'static str {
        self.0.reason.as_str()
    }
    #[getter]
    fn similarity(&self) -> Option<f64> {
        self.0.similarity
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let key = self.key(py)?.repr()?;
        let similarity = self
            .0
            .similarity
            .map_or("None".to_string(), |s| format!("{s:.6}"));
        Ok(format!(
            "VectorDifference(key={key}, reason='{}', similarity={similarity})",
            self.0.reason.as_str()
        ))
    }
}

/// The result of `compare_vectors`.
#[pyclass(module = "lolusom", frozen)]
pub struct VectorResult {
    diff: VectorDiff,
    source: SideStats,
    target: SideStats,
    source_vectors: PyVectorStats,
    target_vectors: PyVectorStats,
}

#[pymethods]
impl VectorResult {
    #[getter]
    fn only_source<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let keys = self.diff.only_source.iter();
        keys.map(|key| key_to_python(py, key)).collect()
    }
    #[getter]
    fn only_target<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let keys = self.diff.only_target.iter();
        keys.map(|key| key_to_python(py, key)).collect()
    }
    #[getter]
    fn both(&self) -> usize {
        self.diff.both
    }
    #[getter]
    fn identical(&self) -> usize {
        self.diff.identical
    }
    #[getter]
    fn different(&self) -> Vec<PyDifferent> {
        self.diff
            .different
            .iter()
            .cloned()
            .map(PyDifferent)
            .collect()
    }
    #[getter]
    fn mean_similarity(&self) -> Option<f64> {
        self.diff.mean_similarity
    }
    #[getter]
    fn centroid_similarity(&self) -> Option<f64> {
        self.diff.centroid_similarity
    }
    #[getter]
    fn source(&self) -> SideStats {
        self.source.clone()
    }
    #[getter]
    fn target(&self) -> SideStats {
        self.target.clone()
    }
    #[getter]
    fn source_vectors(&self) -> PyVectorStats {
        self.source_vectors.clone()
    }
    #[getter]
    fn target_vectors(&self) -> PyVectorStats {
        self.target_vectors.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "VectorResult(only_source={}, only_target={}, both={}, identical={}, different={})",
            self.diff.only_source.len(),
            self.diff.only_target.len(),
            self.diff.both,
            self.diff.identical,
            self.diff.different.len()
        )
    }
}

/// Compares the vectors, such as embeddings, of a source and a target by key.
#[pyfunction]
#[pyo3(signature = (
    source, target, vector, key = None, *, threshold = 0.999, memory = None,
    storage_options = None
))]
#[allow(clippy::too_many_arguments)] // They are keyword arguments in Python.
pub fn compare_vectors(
    py: Python<'_>,
    source: Input,
    target: Input,
    vector: String,
    key: Option<KeyColumns>,
    threshold: f64,
    memory: Option<usize>,
    storage_options: Option<StorageOptions>,
) -> PyResult<VectorResult> {
    let key = KeyColumns::names(key)?;
    if !(-1.0..=1.0).contains(&threshold) {
        return Err(PyValueError::new_err("threshold must be from -1 to 1"));
    }
    // Half for each side.
    let budget = memory.map_or(DEFAULT_BUDGET, |mib| mib.saturating_mul(1 << 20) / 2);
    let options = storage_options.unwrap_or_default();
    let source = source.open(py, "source", &options)?;
    let target = target.open(py, "target", &options)?;

    crate::detach(py, || {
        let collect = |reader, side| {
            vectors::collect_vectors(reader, &key, &vector, budget)
                .map_err(|e| format!("{side}: {e}"))
        };
        let source = collect(source, "source")?;
        let target = collect(target, "target")?;
        let diff =
            vectors::compare_vectors(&source, &target, threshold).map_err(|e| e.to_string())?;
        let stats = |side: &vectors::KeyedVectors| PyVectorStats {
            rows: side.rows,
            stats: side.stats.clone(),
        };
        Ok(VectorResult {
            source: SideStats::with(&source.columns, diff.source),
            target: SideStats::with(&target.columns, diff.target),
            source_vectors: stats(&source),
            target_vectors: stats(&target),
            diff,
        })
    })?
    .map_err(|message: String| LolusomError::new_err(message))
}

/// Describes the vectors of one column.
#[pyfunction]
#[pyo3(signature = (source, vector, *, storage_options = None))]
pub fn profile_vectors(
    py: Python<'_>,
    source: Input,
    vector: String,
    storage_options: Option<StorageOptions>,
) -> PyResult<PyVectorStats> {
    let reader = source.open(py, "source", &storage_options.unwrap_or_default())?;
    crate::detach(py, || vectors::profile_vectors(reader, &vector))?
        .map(|(rows, stats)| PyVectorStats { rows, stats })
        .map_err(|e| LolusomError::new_err(format!("source: {e}")))
}
