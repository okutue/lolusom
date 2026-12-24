//! `lolusom.compare_profiles`: what changed between two profiles of a table.

use std::ffi::CString;

use lolusom_profile::drift::{self, Drift, Found, Limits};
use pyo3::exceptions::{PyTypeError, PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};

use crate::profile::ProfileResult;
use crate::{MismatchError, table};

/// One thing that moved further than its limit.
#[pyclass(module = "lolusom", frozen)]
pub struct ProfileChange(Drift);

#[pymethods]
impl ProfileChange {
    #[getter]
    fn column(&self) -> Option<&str> {
        self.0.column.as_deref()
    }
    #[getter]
    fn what(&self) -> &str {
        self.0.what
    }
    #[getter]
    fn before(&self) -> &str {
        &self.0.before
    }
    #[getter]
    fn after(&self) -> &str {
        &self.0.after
    }

    fn __repr__(&self) -> String {
        format!("ProfileChange({:?})", self.0.message())
    }
}

/// The result of `compare_profiles`.
#[pyclass(module = "lolusom", frozen)]
pub struct DriftResult(Found, Vec<String>);

impl DriftResult {
    fn text(&self) -> String {
        let lines = self.0.changes.iter().map(Drift::message);
        // A misspelled name is why a column is still there.
        lines
            .chain(unknown_text(&self.1))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// `None` if all was checked.
    fn not_checked_text(&self) -> Option<String> {
        let what = self.not_checked().join("; ");
        (!what.is_empty()).then(|| {
            format!(
                "Not checked: {what}. An older version of lolusom made one of the profiles, so make \
                 it again."
            )
        })
    }
}

#[pymethods]
impl DriftResult {
    #[getter]
    fn changes(&self) -> Vec<ProfileChange> {
        self.0.changes.iter().cloned().map(ProfileChange).collect()
    }
    /// What could not be checked and in which columns, as an older version made a profile.
    #[getter]
    fn not_checked(&self) -> Vec<String> {
        let found = self.0.not_checked.iter();
        let text =
            |(what, columns): &(&str, Vec<String>)| format!("{what} ({})", columns.join(", "));
        found.map(text).collect()
    }
    /// The columns to ignore that neither profile has.
    #[getter]
    fn not_found(&self) -> Vec<String> {
        self.1.clone()
    }
    #[getter]
    fn matches(&self) -> bool {
        self.0.changes.is_empty()
    }

    /// Raises `MismatchError` if anything moved further than its limit.
    fn assert_match(&self) -> PyResult<()> {
        if self.matches() {
            return Ok(());
        }
        Err(MismatchError::new_err(self.text()))
    }

    /// The changes, one a line, and what could not be checked.
    fn summary(&self) -> String {
        let mut text = match self.matches() {
            true => "Nothing moved further than its limit.".to_string(),
            false => self.text(),
        };
        if let Some(not_checked) = self.not_checked_text() {
            text = format!("{text}\n{not_checked}");
        }
        text
    }

    fn __len__(&self) -> usize {
        self.0.changes.len()
    }

    // Otherwise a result without changes would count as False.
    fn __bool__(&self) -> bool {
        true
    }

    fn __repr__(&self) -> String {
        format!("DriftResult(changes={})", self.0.changes.len())
    }

    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        table::stream(
            py,
            drift::to_record_batch(&self.0.changes),
            requested_schema,
        )
    }

    /// The changes as a Polars DataFrame. Needs Polars installed.
    fn to_polars<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_polars(slf)
    }

    /// The changes as a pandas DataFrame. Needs pandas and pyarrow installed.
    fn to_pandas<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_pandas(slf)
    }
}

/// The columns to ignore, and the checks of a column.
type Ignored = (Vec<String>, Vec<(String, String)>);

/// Reads the `ignore` argument: columns, or pairs of a column and a check. A pair can be a list, as
/// that is what JSON and YAML have.
fn ignored(ignore: Option<&Bound<'_, PyAny>>) -> PyResult<Ignored> {
    let (mut columns, mut checks) = (Vec::new(), Vec::new());
    let Some(ignore) = ignore else {
        return Ok((columns, checks));
    };
    if let Ok(name) = ignore.extract::<String>() {
        return Ok((vec![name], checks));
    }
    let wrong = |what: &Bound<'_, PyAny>| {
        let what = what
            .repr()
            .map_or_else(|_| "this".into(), |repr| repr.to_string());
        PyTypeError::new_err(format!(
            "ignore must be a list of columns, or of pairs of a column and a check, such as \
             [\"loaded_at\", (\"amount\", \"negative\")], not {what}"
        ))
    };
    // The keys of a dict would be taken for columns.
    if ignore.is_instance_of::<PyDict>() {
        return Err(wrong(ignore));
    }
    for one in ignore.try_iter().map_err(|_| wrong(ignore))? {
        let one = one?;
        if let Ok(name) = one.extract::<String>() {
            columns.push(name);
        } else if let Ok(pair) = one.extract::<Vec<String>>()
            && let [column, what] = &pair[..]
        {
            checks.push((column.clone(), what.clone()));
        } else {
            return Err(wrong(&one));
        }
    }
    if let Some((_, what)) = checks
        .iter()
        .find(|(_, what)| !drift::CHECKS.contains(&&**what))
    {
        let known = drift::CHECKS.join(", ");
        let message = format!("ignore: there is no check {what:?}. There are: {known}");
        return Err(PyValueError::new_err(message));
    }
    Ok((columns, checks))
}

/// The ignored columns that are not there. Not a warning for whole columns, as one list can be for
/// many tables.
pub(crate) fn unknown<'a>(
    ignored: impl Iterator<Item = &'a String>,
    is_known: impl Fn(&str) -> bool,
) -> Vec<String> {
    let mut unknown: Vec<_> = ignored.filter(|name| !is_known(name)).cloned().collect();
    unknown.sort_unstable();
    unknown.dedup();
    unknown
}

/// Says which columns to ignore are not there. `None` if all are.
pub(crate) fn unknown_text(unknown: &[String]) -> Option<String> {
    let names: Vec<_> = unknown.iter().map(|name| format!("{name:?}")).collect();
    let columns = if names.len() == 1 {
        "column"
    } else {
        "columns"
    };
    let names = names.join(", ");
    (!unknown.is_empty()).then(|| format!("ignore: neither side has the {columns} {names}"))
}

fn warn(py: Python<'_>, text: &str) -> PyResult<()> {
    let text = CString::new(text.replace('\0', "")).unwrap_or_default();
    PyErr::warn(py, &py.get_type::<PyUserWarning>(), &text, 1)
}

/// Compares two profiles of the same table, and gives what moved further than its limit.
#[pyfunction]
#[pyo3(signature = (
    before, after, *, ignore = None, rows = 0.5, nulls = 0.05, values = 0.1, distinct = 0.5,
    mean = 0.5, spread = 0.5, scale = 0.05
))]
#[allow(clippy::too_many_arguments)] // They are keyword arguments in Python.
pub fn compare_profiles(
    py: Python<'_>,
    before: &Bound<'_, ProfileResult>,
    after: &Bound<'_, ProfileResult>,
    ignore: Option<&Bound<'_, PyAny>>,
    rows: Option<f64>,
    nulls: Option<f64>,
    values: Option<f64>,
    distinct: Option<f64>,
    mean: Option<f64>,
    spread: Option<f64>,
    scale: Option<f64>,
) -> PyResult<DriftResult> {
    let named = [
        ("rows", rows),
        ("nulls", nulls),
        ("values", values),
        ("distinct", distinct),
        ("mean", mean),
        ("spread", spread),
        ("scale", scale),
    ];
    for (name, limit) in named {
        if limit.is_some_and(|limit| limit.is_nan() || limit < 0.0) {
            return Err(PyValueError::new_err(format!(
                "{name} must be 0 or more, or None to leave it out"
            )));
        }
    }
    let limits = Limits {
        rows,
        nulls,
        values,
        distinct,
        mean,
        spread,
        scale,
    };
    let (ignore, checks) = ignored(ignore)?;
    // Else a column would be left out as a whole, without a word.
    if let [column, what] = &ignore[..]
        && drift::CHECKS.contains(&&**what)
        && after.get().profile.column(what).is_none()
        && before.get().profile.column(what).is_none()
    {
        return Err(PyValueError::new_err(format!(
            "ignore: there is no column {what:?}. To leave out one check of {column:?}, put the two in \
             a list: ignore=[({column:?}, {what:?})]"
        )));
    }
    let (before, after) = (&before.get().profile, &after.get().profile);
    let is_known = |name: &str| before.column(name).or(after.column(name)).is_some();
    // A pair is meant for one table.
    let pairs = unknown(checks.iter().map(|(column, _)| column), is_known);
    if let Some(text) = unknown_text(&pairs) {
        warn(py, &text)?;
    }
    let named = ignore.iter().chain(checks.iter().map(|(column, _)| column));
    let result = DriftResult(
        drift::compare(before, after, &limits, &ignore, &checks),
        unknown(named, is_known),
    );
    if let Some(text) = result.not_checked_text() {
        // Without this, a bad load can look good to who only looks at `matches`.
        warn(py, &text)?;
    }
    Ok(result)
}
