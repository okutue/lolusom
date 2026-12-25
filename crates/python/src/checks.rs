//! `lolusom.check_details` and `lolusom.check_series`: checks of one table.

use lolusom_checks::CheckError;
use lolusom_checks::details::{self, Detail, Details};
use lolusom_checks::series::{self, Regular, Series};
use lolusom_sources::StorageOptions;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;

use crate::compare::{KeyColumns, key_to_python};
use crate::relate::Columns;
use crate::{LolusomError, MismatchError};

fn wrong(error: CheckError) -> PyErr {
    LolusomError::new_err(format!("source: {error}"))
}

/// An error if there are problems, in words.
pub fn no_problems(problems: &[String]) -> PyResult<()> {
    match problems.is_empty() {
        true => Ok(()),
        false => Err(MismatchError::new_err(problems.join("\n"))),
    }
}

/// One column of a `DetailsCheck`.
#[pyclass(module = "lolusom", frozen)]
pub struct ColumnDetail(Detail);

#[pymethods]
impl ColumnDetail {
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }
    #[getter]
    fn compared(&self) -> u64 {
        self.0.compared
    }
    #[getter]
    fn varying(&self) -> u64 {
        self.0.varying
    }
    #[getter]
    fn partly_empty(&self) -> u64 {
        self.0.partly_empty
    }
    #[getter]
    fn examples<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.0
            .examples
            .iter()
            .map(|key| key_to_python(py, key))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "ColumnDetail(name={:?}, compared={}, varying={}, partly_empty={})",
            self.0.name, self.0.compared, self.0.varying, self.0.partly_empty
        )
    }
}

/// The result of `check_details`.
#[pyclass(module = "lolusom", frozen)]
pub struct DetailsCheck {
    key: Vec<String>,
    found: Details,
}

#[pymethods]
impl DetailsCheck {
    #[getter]
    fn key(&self) -> Vec<String> {
        self.key.clone()
    }
    #[getter]
    fn rows(&self) -> u64 {
        self.found.rows
    }
    #[getter]
    fn empty(&self) -> u64 {
        self.found.empty
    }
    #[getter]
    fn keys(&self) -> u64 {
        self.found.keys
    }
    #[getter]
    fn repeated(&self) -> u64 {
        self.found.repeated
    }
    #[getter]
    fn columns(&self) -> Vec<ColumnDetail> {
        self.found
            .columns
            .iter()
            .cloned()
            .map(ColumnDetail)
            .collect()
    }
    /// Whether `assert_match()` would pass.
    #[getter]
    fn matches(&self) -> bool {
        self.found.problems(&details::Limits::default()).is_empty()
    }

    /// Raises `MismatchError` if more keys than allowed have more than one value in a column.
    #[pyo3(signature = (*, max_varying = 0, max_partly_empty = None, max_empty = 0))]
    fn assert_match(
        &self,
        max_varying: u64,
        max_partly_empty: Option<u64>,
        max_empty: u64,
    ) -> PyResult<()> {
        no_problems(&self.found.problems(&details::Limits {
            varying: max_varying,
            partly_empty: max_partly_empty,
            empty: max_empty,
        }))
    }

    fn summary(&self) -> String {
        self.found.summary()
    }

    fn __getitem__(&self, name: &str) -> PyResult<ColumnDetail> {
        let mut columns = self.found.columns.iter();
        let column = columns.find(|column| column.name == name).cloned();
        column
            .map(ColumnDetail)
            .ok_or_else(|| PyKeyError::new_err(name.to_string()))
    }

    fn __repr__(&self) -> String {
        let varying = self
            .found
            .columns
            .iter()
            .filter(|column| column.varying > 0);
        let varying: Vec<&str> = varying.map(|column| column.name.as_str()).collect();
        format!(
            "DetailsCheck(key={:?}, rows={}, keys={}, repeated={}, empty={}, varying={varying:?})",
            self.key, self.found.rows, self.found.keys, self.found.repeated, self.found.empty
        )
    }
}

/// Whether the other columns stay the same on all rows of a key.
#[pyfunction]
#[pyo3(signature = (source, key, *, columns = None, ignore = None, memory = 1024, storage_options = None))]
pub fn check_details(
    py: Python<'_>,
    source: Columns<'_>,
    key: KeyColumns,
    columns: Option<KeyColumns>,
    ignore: Option<KeyColumns>,
    memory: usize,
    storage_options: Option<StorageOptions>,
) -> PyResult<DetailsCheck> {
    let key = KeyColumns::names(Some(key))?;
    let columns = columns.map(KeyColumns::into_vec);
    let ignore = ignore.map_or(Vec::new(), KeyColumns::into_vec);
    let reader = source.open(py, "source", &storage_options.unwrap_or_default())?;
    let memory = memory.saturating_mul(1 << 20);
    let found = crate::detach(py, || {
        details::check(reader, &key, columns.as_deref(), &ignore, memory)
    })?;
    let found = found.map_err(wrong)?;
    Ok(DetailsCheck { key, found })
}

/// Periods without a row, in one series.
#[pyclass(module = "lolusom", frozen)]
pub struct SeriesGap(series::Gap);

#[pymethods]
impl SeriesGap {
    #[getter]
    fn series<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        key_to_python(py, &self.0.series)
    }
    /// The time of the row before the gap.
    #[getter]
    fn after(&self) -> &str {
        &self.0.from
    }
    /// The time of the row that follows it.
    #[getter]
    fn before(&self) -> &str {
        &self.0.to
    }
    #[getter]
    fn missing(&self) -> u64 {
        self.0.missing
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let series = self.series(py)?.repr()?;
        Ok(format!(
            "SeriesGap(series={series}, after={:?}, before={:?}, missing={})",
            self.0.from, self.0.to, self.0.missing
        ))
    }
}

/// The result of `check_series`.
#[pyclass(module = "lolusom", frozen)]
pub struct SeriesCheck(Series);

impl SeriesCheck {
    fn regular<T>(&self, of: impl Fn(&Regular) -> T) -> Option<T> {
        self.0.regular.as_ref().map(of)
    }
}

#[pymethods]
impl SeriesCheck {
    #[getter]
    fn rows(&self) -> u64 {
        self.0.rows
    }
    #[getter]
    fn empty(&self) -> u64 {
        self.0.empty
    }
    #[getter]
    fn series(&self) -> u64 {
        self.0.series
    }
    #[getter]
    fn start(&self) -> Option<&str> {
        self.0.start.as_deref()
    }
    #[getter]
    fn end(&self) -> Option<&str> {
        self.0.end.as_deref()
    }
    #[getter]
    fn duplicates(&self) -> u64 {
        self.0.duplicates
    }
    #[getter]
    fn steps(&self) -> Vec<(String, f64)> {
        self.0.steps.clone()
    }
    #[getter]
    fn frequency(&self) -> Option<String> {
        self.regular(|found| found.frequency.clone())
    }
    #[getter]
    fn closed(&self) -> Option<Vec<&'static str>> {
        self.regular(|found| found.closed.clone())
    }
    #[getter]
    fn gaps(&self) -> Option<u64> {
        self.regular(|found| found.gaps)
    }
    #[getter]
    fn series_with_gaps(&self) -> Option<u64> {
        self.regular(|found| found.series_with_gaps)
    }
    #[getter]
    fn empty_periods(&self) -> Option<u64> {
        self.regular(|found| found.empty_periods)
    }
    #[getter]
    fn off_grid(&self) -> Option<u64> {
        self.regular(|found| found.off_grid)
    }
    #[getter]
    fn shortest(&self) -> Option<u64> {
        self.regular(Regular::shortest)
    }
    #[getter]
    fn median(&self) -> Option<f64> {
        self.regular(Regular::median)
    }
    #[getter]
    fn longest(&self) -> Option<u64> {
        self.regular(Regular::longest)
    }
    #[getter]
    fn ended(&self) -> Option<u64> {
        self.regular(|found| found.ended)
    }
    #[getter]
    fn slower(&self) -> Option<u64> {
        self.regular(|found| found.slower)
    }
    #[getter]
    fn largest_gaps(&self) -> Option<Vec<SeriesGap>> {
        self.regular(|found| found.largest_gaps.iter().cloned().map(SeriesGap).collect())
    }
    /// Whether `assert_match()` would pass.
    #[getter]
    fn matches(&self) -> bool {
        self.0.problems(&series::Limits::default()).is_empty()
    }

    /// Raises `MismatchError` if there is no frequency, or more is wrong than allowed.
    #[pyo3(signature = (*, max_gaps = 0, max_duplicates = 0, max_off_grid = 0, max_empty = 0, min_periods = 0, max_ended = None))]
    #[allow(clippy::too_many_arguments)]
    fn assert_match(
        &self,
        max_gaps: u64,
        max_duplicates: u64,
        max_off_grid: u64,
        max_empty: u64,
        min_periods: u64,
        max_ended: Option<u64>,
    ) -> PyResult<()> {
        no_problems(&self.0.problems(&series::Limits {
            gaps: max_gaps,
            duplicates: max_duplicates,
            off_grid: max_off_grid,
            empty: max_empty,
            periods: min_periods,
            ended: max_ended,
        }))
    }

    fn summary(&self) -> String {
        self.0.summary()
    }

    fn __repr__(&self) -> String {
        let text = |text: Option<String>| text.map_or("None".into(), |text| format!("{text:?}"));
        let number =
            |number: Option<u64>| number.map_or("None".into(), |number| number.to_string());
        format!(
            "SeriesCheck(rows={}, series={}, frequency={}, gaps={}, duplicates={}, off_grid={}, empty={})",
            self.0.rows,
            self.0.series,
            text(self.frequency()),
            number(self.gaps()),
            self.0.duplicates,
            number(self.off_grid()),
            self.0.empty
        )
    }
}

/// Whether a table of time series has one row for each series and period.
#[pyfunction]
#[pyo3(signature = (source, time, *, series = None, frequency = None, memory = 1024, storage_options = None))]
pub fn check_series(
    py: Python<'_>,
    source: Columns<'_>,
    time: &str,
    series: Option<KeyColumns>,
    frequency: Option<&str>,
    memory: usize,
    storage_options: Option<StorageOptions>,
) -> PyResult<SeriesCheck> {
    let names = series.map_or(Vec::new(), KeyColumns::into_vec);
    let reader = source.open(py, "source", &storage_options.unwrap_or_default())?;
    let memory = memory.saturating_mul(1 << 20);
    let found = crate::detach(py, || {
        series::check(reader, time, &names, frequency, memory)
    })?;
    found.map(SeriesCheck).map_err(wrong)
}
