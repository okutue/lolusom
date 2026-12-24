//! `lolusom.compare`: the keys only in the source, only in the target, and in both, and the
//! values that differ.

use std::collections::BTreeMap;
use std::path::PathBuf;

use arrow::datatypes::{DataType, Field};
use chrono::NaiveDate;
use lolusom_keydiff::comparison::{
    self, CompareOptions, Comparison, Limits, Reopen, Repair, Repairs, Skipped,
};
use lolusom_keydiff::schema;
use lolusom_keydiff::values::{DEFAULT_MAX_CHANGED, ValueDiff, ValueOptions};
use lolusom_keydiff::{Columns, DEFAULT_BUDGET, DayCounts, Key, Missing, SideCounts, Window};
use lolusom_sources::{BatchReader, StorageOptions, Wanted};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyCapsule, PyDict, PyString, PyTuple};

use lolusom_sources::days;

use crate::{Input, LocalPlace, LolusomError, MismatchError, SqlQuery, table};

/// The `key` argument: one column name, or several.
pub enum KeyColumns {
    One(String),
    Many(Vec<String>),
}

impl<'py> FromPyObject<'_, 'py> for KeyColumns {
    type Error = PyErr;

    fn extract(given: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(name) = given.extract() {
            return Ok(KeyColumns::One(name));
        }
        given.extract().map(KeyColumns::Many).map_err(|_| {
            let given = given.repr();
            let given = given.map_or_else(|_| "this".into(), |given| given.to_string());
            PyTypeError::new_err(format!(
                "expected the name of a column or a list of names, not {given}"
            ))
        })
    }
}

impl KeyColumns {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            KeyColumns::One(name) => vec![name],
            KeyColumns::Many(names) => names,
        }
    }

    /// The names. None at all stands for the first column.
    pub fn names(key: Option<KeyColumns>) -> PyResult<Vec<String>> {
        match key {
            None => Ok(Vec::new()),
            Some(KeyColumns::One(name)) => Ok(vec![name]),
            Some(KeyColumns::Many(names)) if names.is_empty() => {
                Err(PyValueError::new_err("key must name at least one column"))
            }
            Some(KeyColumns::Many(names)) => Ok(names),
        }
    }
}

/// The `values` argument: whether to compare them at all, or which columns.
#[derive(FromPyObject)]
pub enum Values {
    All(bool),
    Only(KeyColumns),
}

/// The `tolerance` argument: for all numbers, or by column.
#[derive(FromPyObject)]
pub enum Tolerance {
    All(f64),
    Columns(BTreeMap<String, f64>),
}

fn value_options(
    values: Option<Values>,
    ignore: Option<KeyColumns>,
    tolerance: Option<Tolerance>,
) -> PyResult<Option<ValueOptions>> {
    let columns = match values {
        None | Some(Values::All(false)) => {
            if ignore.is_some() || tolerance.is_some() {
                return Err(PyValueError::new_err(
                    "ignore and tolerance are for comparing values: add values=True",
                ));
            }
            return Ok(None);
        }
        Some(Values::All(true)) => Vec::new(),
        Some(Values::Only(columns)) => KeyColumns::names(Some(columns))?,
    };
    let mut options = ValueOptions {
        columns,
        // An empty list is fine here: nothing to ignore.
        ignore: match ignore {
            None => Vec::new(),
            Some(KeyColumns::One(name)) => vec![name],
            Some(KeyColumns::Many(names)) => names,
        },
        ..Default::default()
    };
    match tolerance {
        None => {}
        Some(Tolerance::All(tolerance)) => options.tolerance = tolerance,
        Some(Tolerance::Columns(tolerances)) => options.tolerances = tolerances,
    }
    let fine = |t: &f64| *t >= 0.0;
    if !fine(&options.tolerance) || !options.tolerances.values().all(fine) {
        return Err(PyValueError::new_err("a tolerance must be 0 or more"));
    }
    Ok(Some(options))
}

/// The `since` and `until` arguments: a `datetime.date`, or text as YYYY-MM-DD.
#[derive(FromPyObject)]
pub enum Day {
    Date(NaiveDate),
    Text(String),
}

impl Day {
    fn parse(self) -> PyResult<NaiveDate> {
        match self {
            Day::Date(date) => Ok(date),
            Day::Text(text) => text
                .parse()
                .map_err(|_| PyValueError::new_err(format!("{text:?} is not a YYYY-MM-DD date"))),
        }
    }
}

/// A key as Python sees it: plain text for one key column, a tuple for several.
pub fn key_to_python<'py>(py: Python<'py>, key: &Key) -> PyResult<Bound<'py, PyAny>> {
    match key.as_slice() {
        [only] => Ok(PyString::new(py, only).into_any()),
        parts => Ok(PyTuple::new(py, parts)?.into_any()),
    }
}

fn keys_to_python<'py>(py: Python<'py>, missing: &[Missing]) -> PyResult<Vec<Bound<'py, PyAny>>> {
    missing.iter().map(|m| key_to_python(py, &m.key)).collect()
}

/// Counts for one side of a comparison.
#[pyclass(module = "lolusom", frozen, get_all)]
#[derive(Clone)]
pub struct SideStats {
    /// The names of the key columns.
    columns: Vec<String>,
    /// Rows read.
    rows: usize,
    /// Distinct complete keys.
    keys: usize,
    /// Rows whose key had already been seen.
    duplicates: usize,
    /// Rows where any part of the key was null or empty.
    empty: usize,
}

#[pymethods]
impl SideStats {
    fn __repr__(&self) -> String {
        format!(
            "SideStats(columns={:?}, rows={}, keys={}, duplicates={}, empty={})",
            self.columns, self.rows, self.keys, self.duplicates, self.empty
        )
    }
}

impl SideStats {
    pub fn with(columns: &[String], counts: SideCounts) -> Self {
        SideStats {
            columns: columns.to_vec(),
            rows: counts.rows,
            keys: counts.keys,
            duplicates: counts.duplicates,
            empty: counts.empty,
        }
    }
}

/// One day of a comparison.
#[pyclass(module = "lolusom", frozen)]
pub struct DayResult {
    day: Option<NaiveDate>,
    only_source: Vec<Missing>,
    only_target: Vec<Missing>,
    counts: DayCounts,
}

#[pymethods]
impl DayResult {
    #[getter]
    fn day(&self) -> Option<NaiveDate> {
        self.day
    }
    #[getter]
    fn only_source<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        keys_to_python(py, &self.only_source)
    }
    #[getter]
    fn only_target<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        keys_to_python(py, &self.only_target)
    }
    #[getter]
    fn both(&self) -> usize {
        self.counts.both
    }
    #[getter]
    fn changed_count(&self) -> usize {
        self.counts.changed
    }

    fn __repr__(&self) -> String {
        format!(
            "DayResult(day={}, only_source={}, only_target={}, both={})",
            self.day.map_or("None".to_string(), |d| d.to_string()),
            self.counts.only_source,
            self.counts.only_target,
            self.counts.both
        )
    }
}

type Pair = (Option<String>, Option<String>);

/// A row in both sides, with other values.
#[pyclass(module = "lolusom", frozen)]
pub struct ChangedRow {
    key: Key,
    day: Option<NaiveDate>,
    /// The columns that differ, each with its value in the source and in the target.
    values: Vec<(String, Pair)>,
}

#[pymethods]
impl ChangedRow {
    #[getter]
    fn key<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        key_to_python(py, &self.key)
    }
    #[getter]
    fn day(&self) -> Option<NaiveDate> {
        self.day
    }
    /// The columns that differ, each with its value in the source and in the target.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.values.clone().into_py_dict(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let (key, values) = (self.key(py)?.repr()?, self.values(py)?.repr()?);
        Ok(format!("ChangedRow(key={key}, values={values})"))
    }
}

/// The result of `compare`.
#[pyclass(module = "lolusom", frozen)]
pub struct CompareResult {
    result: Comparison,
    source: SideStats,
    target: SideStats,
    /// The target's names of the columns that have another one there.
    column_map: BTreeMap<String, String>,
}

#[pymethods]
impl CompareResult {
    #[getter]
    fn column_map(&self) -> BTreeMap<String, String> {
        self.column_map.clone()
    }
    #[getter]
    fn only_source<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        keys_to_python(py, &self.result.diff.only_source)
    }
    #[getter]
    fn only_target<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        keys_to_python(py, &self.result.diff.only_target)
    }
    #[getter]
    fn both(&self) -> usize {
        self.result.diff.both
    }
    /// Rows in both with other values: the first `max_changed` of them.
    #[getter]
    fn changed(&self) -> PyResult<Vec<ChangedRow>> {
        let values = self.values()?;
        let rows = values.rows.iter().map(|row| ChangedRow {
            key: row.key.clone(),
            day: row.day,
            values: row
                .changes
                .iter()
                .map(|c| {
                    let name = values.columns[c.column].0.clone();
                    (name, (c.source.clone(), c.target.clone()))
                })
                .collect(),
        });
        Ok(rows.collect())
    }
    #[getter]
    fn changed_count(&self) -> PyResult<usize> {
        Ok(self.values()?.changed)
    }
    #[getter]
    fn changed_by_column<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.values()?.columns.clone().into_py_dict(py)
    }
    #[getter]
    fn columns_only_source(&self) -> PyResult<Vec<String>> {
        Ok(self.values()?.only_source.clone())
    }
    #[getter]
    fn columns_only_target(&self) -> PyResult<Vec<String>> {
        Ok(self.values()?.only_target.clone())
    }
    /// Days that `skip_equal_days` left out.
    #[getter]
    fn days_skipped(&self) -> usize {
        self.result.skipped.as_ref().map_or(0, |s| s.days)
    }
    /// Keys that `since` and `until` left out for having no date.
    #[getter]
    fn undated(&self) -> usize {
        self.result.diff.undated.keys
    }
    #[getter]
    fn moved(&self) -> usize {
        self.result.diff.moved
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
    fn by_day(&self) -> Vec<DayResult> {
        // Both the days and the missing keys are sorted by day, so each day's keys are the
        // next ones in the list.
        let mut source = self.result.diff.only_source.as_slice();
        let mut target = self.result.diff.only_target.as_slice();
        let mut take = |counts: &DayCounts| {
            let (mine, rest) = source.split_at(counts.only_source);
            source = rest;
            let (theirs, rest) = target.split_at(counts.only_target);
            target = rest;
            (mine.to_vec(), theirs.to_vec())
        };
        self.result
            .diff
            .by_day
            .iter()
            .map(|(day, counts)| {
                let (only_source, only_target) = take(counts);
                DayResult {
                    day: *day,
                    only_source,
                    only_target,
                    counts: *counts,
                }
            })
            .collect()
    }

    /// Whether there is no difference at all: what `assert_match` checks without limits.
    #[getter]
    fn matches(&self) -> bool {
        self.result.problems(&Limits::default()).is_empty()
    }

    /// Raises `MismatchError` if there are more differences than allowed.
    #[pyo3(signature = (
        *, max_only_source = 0, max_only_target = 0, max_changed = 0, max_duplicates = 0,
        max_empty = 0
    ))]
    fn assert_match(
        &self,
        max_only_source: usize,
        max_only_target: usize,
        max_changed: usize,
        max_duplicates: usize,
        max_empty: usize,
    ) -> PyResult<()> {
        let problems = self.result.problems(&Limits {
            only_source: max_only_source,
            only_target: max_only_target,
            changed: max_changed,
            duplicates: max_duplicates,
            empty: max_empty,
        });
        if problems.is_empty() {
            Ok(())
        } else {
            Err(MismatchError::new_err(problems.join("\n")))
        }
    }

    /// The keys to insert, update and delete in the target, and the days to load again.
    #[pyo3(signature = (*, partial = false))]
    fn repairs(&self, partial: bool) -> PyResult<PyRepairs> {
        self.result
            .repairs(partial)
            .map(PyRepairs)
            .map_err(LolusomError::new_err)
    }

    /// The result in a few lines of text.
    fn summary(&self) -> String {
        self.result.summary()
    }

    /// Writes the result to an HTML file that can be opened anywhere.
    #[pyo3(signature = (path, title = "Comparison"))]
    fn save_report(&self, path: PathBuf, title: &str) -> PyResult<()> {
        Ok(std::fs::write(path, self.result.html_page(title))?)
    }

    /// What a notebook shows.
    fn _repr_html_(&self) -> String {
        self.result.html()
    }

    /// The Arrow stream interface: lets pyarrow, Polars, DuckDB and others read all the
    /// differences as one table.
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        table::stream(py, self.result.to_record_batch(), requested_schema)
    }

    /// All the differences as a Polars DataFrame. Needs Polars installed.
    fn to_polars<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_polars(slf)
    }

    /// All the differences as a pandas DataFrame. Needs pandas and pyarrow installed.
    fn to_pandas<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_pandas(slf)
    }

    fn __repr__(&self) -> String {
        let diff = &self.result.diff;
        let changed = diff.values.as_ref();
        let changed = changed.map_or(String::new(), |v| format!(", changed={}", v.changed));
        format!(
            "CompareResult(only_source={}, only_target={}, both={}{changed})",
            diff.only_source.len(),
            diff.only_target.len(),
            diff.both
        )
    }
}

/// What `CompareResult.repairs` gives.
#[pyclass(module = "lolusom", name = "Repairs", frozen)]
pub struct PyRepairs(Repairs);

impl PyRepairs {
    fn all(&self) -> [&Vec<Repair>; 3] {
        [&self.0.insert, &self.0.update, &self.0.delete]
    }
}

fn repair_keys<'py>(py: Python<'py>, keys: &[Repair]) -> PyResult<Vec<Bound<'py, PyAny>>> {
    keys.iter().map(|(key, _)| key_to_python(py, key)).collect()
}

#[pymethods]
impl PyRepairs {
    #[getter]
    fn insert<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        repair_keys(py, &self.0.insert)
    }
    #[getter]
    fn update<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        repair_keys(py, &self.0.update)
    }
    #[getter]
    fn delete<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        repair_keys(py, &self.0.delete)
    }
    #[getter]
    fn days(&self) -> Vec<Option<NaiveDate>> {
        self.0.days.clone()
    }

    fn __len__(&self) -> usize {
        self.all().iter().map(|keys| keys.len()).sum()
    }

    fn __repr__(&self) -> String {
        let [insert, update, delete] = self.all().map(Vec::len);
        let days = self.0.days.len();
        format!("Repairs(insert={insert}, update={update}, delete={delete}, days={days})")
    }

    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        table::stream(py, self.0.to_record_batch(), requested_schema)
    }

    /// One row for each key, as a Polars DataFrame. Needs Polars installed.
    fn to_polars<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_polars(slf)
    }

    /// The same as a pandas DataFrame. Needs pandas and pyarrow installed.
    fn to_pandas<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        table::to_pandas(slf)
    }
}

impl CompareResult {
    /// An error rather than an empty answer, which would look like "nothing changed".
    fn values(&self) -> PyResult<&ValueDiff> {
        self.result.diff.values.as_ref().ok_or_else(|| {
            LolusomError::new_err("the values were not compared: use compare(..., values=True)")
        })
    }
}

/// A side whose days can be counted before it is read: a query or a file.
fn days_table<'a>(
    input: &'a Input,
    location: Option<&'a str>,
    options: &'a StorageOptions,
) -> Option<days::Table<'a>> {
    match input {
        Input::Sql(sql) => Some(days::Table::Query(sql.get().as_query())),
        _ => location.map(|location| days::Table::File { location, options }),
    }
}

/// The side for only some days, and for a file, which days to take from its rows.
fn narrowed(
    py: Python<'_>,
    input: Input,
    part: days::Part,
) -> PyResult<(Input, Option<days::Days>)> {
    Ok(match (input, part) {
        (Input::Sql(sql), days::Part::Query(query)) => {
            let connection = sql.get().connection.clone();
            let query = SqlQuery { query, connection };
            (Input::Sql(Py::new(py, query)?), None)
        }
        (input, days::Part::Days(days)) => (input, Some(days)),
        (input, days::Part::Query(_)) => (input, None),
    })
}

/// Whether the type of a CSV column is a guess, while the other side is known to have text.
fn is_guess_of_text(field: &Field, other: &Field) -> bool {
    let is_guess = |field: &Field| field.metadata().contains_key("lolusom.guessed");
    let is_text = |t: &DataType| {
        let texts = [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View];
        texts.contains(t)
    };
    let other_type = match other.data_type() {
        DataType::Dictionary(_, values) => values,
        other => other,
    };
    let from_folder = other.metadata().contains_key("lolusom.from_folder");
    is_guess(field)
        && !is_text(field.data_type())
        && !is_guess(other)
        && !from_folder
        && is_text(other_type)
}

fn on_days(reader: BatchReader, days: Option<days::Days>, side: &str) -> PyResult<BatchReader> {
    match days {
        None => Ok(reader),
        Some(days) => days
            .of(reader)
            .map_err(|e| LolusomError::new_err(format!("{side}: {e}"))),
    }
}

/// Compares the keys of a source and a target, and with `values` the other columns too.
///
/// `source` and `target` are each a path or URL, or any object that exports Arrow data.
/// `key` names the key column in both, or several; by default, the first column. `date`
/// names a date column, to count results per day; `since` and `until` limit the days.
/// `memory` is how many MiB of keys to hold before using a temporary file. `column_map` gives
/// the target's name for columns that have another name there.
#[pyfunction]
#[pyo3(signature = (
    source, target, key = None, *, date = None, since = None, until = None,
    values = None, ignore = None, tolerance = None, max_changed = DEFAULT_MAX_CHANGED,
    skip_equal_days = false, day_totals = None, memory = None, storage_options = None,
    column_map = None, loose_names = false
))]
#[allow(clippy::too_many_arguments)] // They are keyword arguments in Python.
pub fn compare(
    py: Python<'_>,
    mut source: Input,
    mut target: Input,
    key: Option<KeyColumns>,
    date: Option<String>,
    since: Option<Day>,
    until: Option<Day>,
    values: Option<Values>,
    ignore: Option<KeyColumns>,
    tolerance: Option<Tolerance>,
    max_changed: usize,
    skip_equal_days: bool,
    day_totals: Option<KeyColumns>,
    memory: Option<usize>,
    storage_options: Option<StorageOptions>,
    column_map: Option<BTreeMap<String, String>>,
    loose_names: bool,
) -> PyResult<CompareResult> {
    let key = KeyColumns::names(key)?;
    let window = Window {
        since: since.map(Day::parse).transpose()?,
        until: until.map(Day::parse).transpose()?,
    };
    if date.is_none() && (window.since.is_some() || window.until.is_some()) {
        return Err(PyValueError::new_err("since and until need a date column"));
    }
    if let (Some(since), Some(until)) = (window.since, window.until)
        && since > until
    {
        return Err(PyValueError::new_err(format!(
            "since {since} is after until {until}"
        )));
    }
    let options = CompareOptions {
        columns: Columns { key, date },
        values: value_options(values, ignore, tolerance)?,
        window,
        budget: memory.map_or(2 * DEFAULT_BUDGET, |mib| mib.saturating_mul(1 << 20)),
        max_changed,
    };

    let storage = storage_options.unwrap_or_default();
    let mut skipped = None;
    let given_names = column_map.unwrap_or_default();
    let mut names: Vec<_> = given_names.clone().into_iter().collect();
    if skip_equal_days && (!names.is_empty() || loose_names) {
        return Err(PyValueError::new_err(
            "column_map and loose_names do not go with skip_equal_days: rename the columns in the query, \
             with AS",
        ));
    }
    let mut given = std::collections::BTreeSet::new();
    if let Some((_, twice)) = names.iter().find(|(_, theirs)| !given.insert(theirs)) {
        return Err(PyValueError::new_err(format!(
            "column_map has {twice:?} for two columns"
        )));
    }
    let totals = match day_totals {
        None => Vec::new(),
        some => KeyColumns::names(some)?,
    };
    if !skip_equal_days && !totals.is_empty() {
        return Err(PyValueError::new_err(
            "day_totals is for skip_equal_days: add skip_equal_days=True",
        ));
    }
    let (mut only_source_days, mut only_target_days) = (None, None);
    if skip_equal_days {
        let needs = "skip_equal_days needs lolusom.sql(...) on one side or both, and on the other \
                     a path or URL";
        let (a, b) = (source.location(), target.location());
        let (Some(a), Some(b)) = (
            days_table(&source, a.as_deref(), &storage),
            days_table(&target, b.as_deref(), &storage),
        ) else {
            return Err(PyValueError::new_err(needs));
        };
        if !matches!(a, days::Table::Query(_)) && !matches!(b, days::Table::Query(_)) {
            return Err(PyValueError::new_err(needs));
        }
        let Some(date) = &options.columns.date else {
            return Err(PyValueError::new_err("skip_equal_days needs a date column"));
        };
        if options.values.is_some() && totals.is_empty() {
            return Err(PyValueError::new_err(
                "a day with as many rows can have other values: to compare values with \
                 skip_equal_days, name columns of numbers in day_totals",
            ));
        }
        let days = crate::detach(py, || days::skip_equal_days(a, b, date, &totals))?.map_err(
            |(side, e)| {
                let side = match side {
                    days::Side::Source => "source",
                    days::Side::Target => "target",
                };
                LolusomError::new_err(format!("{side}: {e}"))
            },
        )?;
        skipped = Some(Skipped {
            days: days.equal_days,
            rows: days.equal_rows,
            totals,
        });
        (source, only_source_days) = narrowed(py, source, days.source)?;
        (target, only_target_days) = narrowed(py, target, days.target)?;
    }

    // The table can be written to while it is read: read the same version again.
    let is_same = source.location().is_some() && source.location() == target.location();
    let source = source.pinned(py, "source", &storage)?;
    let target = match &source {
        Input::Delta(table) if is_same => Input::Delta(table.clone_ref(py)),
        _ => target.pinned(py, "target", &storage)?,
    };
    let mut places = source.local_place().zip(target.local_place());
    let (source, target) = if loose_names {
        let (source, ours) = source.with_schema(py, "source", &storage)?;
        let (target, theirs) = target.with_schema(py, "target", &storage)?;
        let Columns { key, date } = &options.columns;
        let first = (ours.fields().first()).filter(|_| key.is_empty());
        let is_in = |names: &[String], name: &str| names.iter().any(|other| other == name);
        let is_needed = |name: &str| {
            let is_value = options.values.as_ref().is_some_and(|values| {
                !is_in(&values.ignore, name)
                    && (values.columns.is_empty() || is_in(&values.columns, name))
            });
            is_value
                || is_in(key, name)
                || date.as_deref() == Some(name)
                || first.is_some_and(|first| first.name() == name)
        };
        let found = schema::loose_names(&ours, &theirs, &given_names, is_needed);
        names = found.map_err(LolusomError::new_err)?.into_iter().collect();
        (source, target)
    } else {
        (source, target)
    };
    let locations = (source.location(), target.location());
    // Only the keys: no need to read the other columns.
    let columns = &options.columns;
    let only = (options.values.is_none() && !columns.key.is_empty())
        .then(|| columns.key.iter().chain(&columns.date).cloned().collect());
    if let Some(only) = &only {
        let only: &Vec<String> = only;
        names.retain(|(name, _)| only.contains(name));
    }
    let only_target = only.as_ref().map(|only| {
        let in_target = |name: &String| {
            let mapped = names.iter().find(|(ours, _)| ours == name);
            mapped.map_or(name, |(_, theirs)| theirs).clone()
        };
        only.iter().map(in_target).collect::<Vec<_>>()
    });
    let source = source.open_only(py, "source", &storage, only.as_deref())?;
    let target = target.open_only(py, "target", &storage, only_target.as_deref())?;
    // What a CSV file has is told by its looks, such as `1.10`. If the other side has text, it is
    // text here too, as it is written.
    let mapped = |name: &str| {
        let theirs = names.iter().find(|(ours, _)| ours == name);
        theirs.map_or(name.to_string(), |(_, theirs)| theirs.clone())
    };
    let (ours, theirs) = (source.schema(), target.schema());
    let pairs: Vec<_> = ours
        .fields()
        .iter()
        .filter_map(|field| Some((field, theirs.field_with_name(&mapped(field.name())).ok()?)))
        .collect();
    let ours_text = pairs.iter().filter(|(a, b)| is_guess_of_text(a, b));
    let ours_text: Vec<String> = ours_text.map(|(a, _)| a.name().clone()).collect();
    let theirs_text = pairs.iter().filter(|(a, b)| is_guess_of_text(b, a));
    let theirs_text: Vec<String> = theirs_text.map(|(_, b)| b.name().clone()).collect();
    let again = |reader, location: Option<&String>, side: &str, only, as_text: &[String]| {
        let Some(location) = location.filter(|_| !as_text.is_empty()) else {
            return Ok(reader);
        };
        let wanted = Wanted { only, as_text };
        crate::detach(py, || {
            lolusom_sources::open_wanted(location, &storage, wanted)
        })?
        .map_err(|e| LolusomError::new_err(format!("{side}: {e}")))
    };
    let source = again(
        source,
        locations.0.as_ref(),
        "source",
        only.as_deref(),
        &ours_text,
    )?;
    let target = again(
        target,
        locations.1.as_ref(),
        "target",
        only_target.as_deref(),
        &theirs_text,
    )?;
    if let Some((a, b)) = &mut places {
        for (place, texts) in [(a, ours_text), (b, theirs_text)] {
            if let LocalPlace::Path(_, as_text) = place {
                *as_text = texts;
            }
        }
    }
    let source = on_days(source, only_source_days, "source")?;
    let target = on_days(target, only_target_days, "target")?;
    for (name, _) in &names {
        if source.schema().index_of(name).is_err() {
            let message = format!("source: column {name:?} of column_map is not in the data");
            return Err(LolusomError::new_err(message));
        }
    }
    let column_map = names.iter().cloned().collect();
    // From here on, the target has the names of the source.
    let names: Vec<_> = names
        .into_iter()
        .map(|(ours, theirs)| (theirs, ours))
        .collect();
    let renamed = |target| match names.is_empty() {
        true => Ok(target),
        false => lolusom_sources::rename(target, &names).map_err(|e| e.to_string()),
    };
    let target = renamed(target).map_err(|e| LolusomError::new_err(format!("target: {e}")))?;

    // Let other Python threads run while Rust reads and compares.
    let mut result = crate::detach(py, || {
        let Some((a, b)) = &places else {
            return comparison::run(source, target, None, &options);
        };
        let open = |place: &LocalPlace| place.open(&storage, None).map_err(|e| e.to_string());
        let again: (Reopen, Reopen) = (&|| open(a), &|| open(b).and_then(renamed));
        comparison::run(source, target, Some(again), &options)
    })?
    .map_err(|e| LolusomError::new_err(e.to_string()))?;
    result.skipped = skipped;
    Ok(CompareResult {
        source: SideStats::with(&result.source_keys, result.diff.source),
        target: SideStats::with(&result.target_keys, result.diff.target),
        column_map,
        result,
    })
}
