//! Python bindings: the `lolusom._core` module, re-exported by the `lolusom` package.
//!
//! This layer only converts between Python and Rust. All the work happens in the other `lolusom-*` crates.

mod api;
mod checks;
mod chunk;
mod compare;
mod delta;
mod drift;
mod json;
mod key;
mod mask;
mod messy;
mod profile;
mod relate;
mod schema;
mod table;
mod vectors;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use arrow::datatypes::SchemaRef;
use lolusom_sources::{BatchReader, DeltaTable, SourceError, StorageOptions, Wanted};
use pyo3::create_exception;
use pyo3::exceptions::{PyAssertionError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_arrow::PyRecordBatchReader;
use pyo3_arrow::input::AnyRecordBatch;

create_exception!(
    lolusom,
    LolusomError,
    PyValueError,
    "Raised when lolusom cannot read, compare or profile the data."
);
create_exception!(
    lolusom,
    MismatchError,
    PyAssertionError,
    "Raised by assert_match when the two sides differ too much."
);

/// Runs this while other Python threads run. The libraries that read files can panic on a damaged
/// one. PyO3 makes an exception of that which `except Exception` does not catch, so a pipeline
/// would stop without its own handling of errors: here it is an error like any other.
fn detach<T: Send>(py: Python<'_>, work: impl FnOnce() -> T + Send) -> PyResult<T> {
    let result = py.detach(|| catch_unwind(AssertUnwindSafe(work)));
    result.map_err(|panic| {
        let text = panic.downcast_ref::<String>().map(String::as_str);
        let text = text.or_else(|| panic.downcast_ref::<&str>().copied());
        LolusomError::new_err(format!(
            "the data cannot be read, and may be damaged ({}). If other programs can read it, please \
             report this",
            text.unwrap_or("no reason given")
        ))
    })
}

/// A path or URL, as text or an `os.PathLike`.
#[derive(FromPyObject)]
enum Location {
    Text(String),
    Path(PathBuf),
}

impl Location {
    fn text(self) -> String {
        match self {
            Location::Text(text) => text,
            Location::Path(path) => path.to_string_lossy().into_owned(),
        }
    }
}

/// Something on this computer, which can be read more than once.
enum LocalPlace {
    /// And the columns of CSV files to read as text.
    Path(String, Vec<String>),
    Delta(DeltaTable),
}

impl LocalPlace {
    fn open(
        &self,
        options: &StorageOptions,
        only: Option<&[String]>,
    ) -> Result<BatchReader, SourceError> {
        match self {
            LocalPlace::Path(path, as_text) => {
                lolusom_sources::open_wanted(path, options, Wanted { only, as_text })
            }
            LocalPlace::Delta(table) => table.open(options, only),
        }
    }
}

/// What `compare` and `profile` accept for a source or target.
///
/// PyO3 tries each variant in order: first text (a path or URL), then an `os.PathLike`, a query,
/// then anything that exports Arrow data (pandas, Polars, pyarrow, DuckDB and others).
#[derive(FromPyObject)]
enum Input {
    Location(String),
    Path(PathBuf),
    Sql(Py<SqlQuery>),
    Api(Py<api::PyApi>),
    Delta(Py<delta::PyDeltaTable>),
    Arrow(Table),
    /// Anything else, for an error that says what to do, and for older versions of pandas.
    Other(Py<PyAny>),
}

/// Data that exports Arrow data.
struct Table(AnyRecordBatch);

impl<'a, 'py> FromPyObject<'a, 'py> for Table {
    type Error = PyErr;

    fn extract(data: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        match without_null_type(&data)? {
            Some(better) => better.extract(),
            None => data.extract(),
        }
        .map(Table)
    }
}

/// Polars exports a column of only nulls, with no type, in a way that Arrow does not read. So
/// these are made columns of text.
fn without_null_type<'py>(data: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let class = data.get_type();
    if class.name()? != "DataFrame" || !class.module()?.to_string().starts_with("polars.") {
        return Ok(None);
    }
    let polars = data.py().import("polars")?;
    let null = polars.getattr("Null")?;
    let types = data.getattr("dtypes")?;
    if !types.contains(&null)? {
        return Ok(None);
    }
    let columns = polars.call_method1("col", (null,))?;
    let texts = columns.call_method1("cast", (polars.getattr("String")?,))?;
    data.call_method1("with_columns", (texts,)).map(Some)
}

/// Data that is none of what [`Input`] takes as it is.
fn from_other(data: &Bound<'_, PyAny>, side: &str) -> PyResult<AnyRecordBatch> {
    let gives_arrow = ["__arrow_c_stream__", "__arrow_c_array__"];
    for name in gives_arrow {
        if data.hasattr(name)? {
            // It should have worked: this gives the reason why it did not.
            return data.extract();
        }
    }
    let class = data.get_type();
    let (module, name) = (class.module()?.to_string(), class.name()?.to_string());
    let package = module.split('.').next().unwrap_or_default();
    if package == "pandas" && name == "DataFrame" {
        // Before version 2.2, pandas needs help from pyarrow.
        let pyarrow = data.py().import("pyarrow").map_err(|e| {
            PyTypeError::new_err(format!(
                "{side}: this version of pandas needs pyarrow, or update pandas to 2.2 ({e})"
            ))
        })?;
        let table = pyarrow
            .getattr("Table")?
            .call_method1("from_pandas", (data,))?;
        return table.extract();
    }
    Err(PyTypeError::new_err(if package == "pyspark" {
        format!(
            "{side}: a Spark {name} cannot be read directly: pass the path of the table, or \
             df.toArrow() (Spark 4), or df.toPandas()"
        )
    } else {
        format!(
            "{side}: expected a path, a URL, lolusom.delta, lolusom.sql, lolusom.api or a table that exports \
             Arrow data, not {module}.{name}"
        )
    }))
}

impl Input {
    /// The path or URL, if this is one.
    fn location(&self) -> Option<String> {
        match self {
            Input::Location(location) => Some(location.clone()),
            Input::Path(path) => Some(path.to_string_lossy().into_owned()),
            _ => None,
        }
    }

    /// The path, if this is a file or folder on this computer.
    fn local_path(&self) -> Option<String> {
        self.location()
            .filter(|location| lolusom_sources::is_local(location))
    }

    fn local_place(&self) -> Option<LocalPlace> {
        if let Input::Delta(table) = self {
            let table = &table.get().0;
            let local = lolusom_sources::is_local(&table.location);
            return local.then(|| LocalPlace::Delta(table.clone()));
        }
        let path = self.local_path()?;
        Some(LocalPlace::Path(path, Vec::new()))
    }

    /// Of a Delta table, always the same version from here on, also if it is written to.
    fn pinned(self, py: Python<'_>, side: &str, options: &StorageOptions) -> PyResult<Self> {
        let pinned = match &self {
            Input::Delta(table) => {
                let table = &table.get().0;
                detach(py, || table.pinned(options))?
            }
            _ => {
                let Some(location) = self.location() else {
                    return Ok(self);
                };
                match detach(py, || lolusom_sources::latest(&location))? {
                    Ok(None) => return Ok(self),
                    Ok(Some(table)) => Ok(table),
                    Err(e) => Err(e),
                }
            }
        };
        let pinned = pinned.map_err(|e| LolusomError::new_err(format!("{side}: {e}")))?;
        Ok(Input::Delta(Py::new(py, delta::PyDeltaTable(pinned))?))
    }

    fn open(self, py: Python<'_>, side: &str, options: &StorageOptions) -> PyResult<BatchReader> {
        self.open_only(py, side, options, None)
    }

    /// The columns, and the input to open after that. Some can only be opened once.
    fn with_schema(
        self,
        py: Python<'_>,
        side: &str,
        options: &StorageOptions,
    ) -> PyResult<(Self, SchemaRef)> {
        let again = match &self {
            Input::Delta(table) => Some(Input::Delta(table.clone_ref(py))),
            _ => self.location().map(Input::Location),
        };
        let reader = self.open(py, side, options)?;
        let schema = reader.schema();
        let opened = || {
            Input::Arrow(Table(AnyRecordBatch::Stream(PyRecordBatchReader::new(
                reader,
            ))))
        };
        Ok((again.unwrap_or_else(opened), schema))
    }

    /// With exactly these columns, in this order.
    fn open_exactly(
        self,
        py: Python<'_>,
        options: &StorageOptions,
        names: &[String],
    ) -> PyResult<BatchReader> {
        let reader = self.open_only(py, "source", options, Some(names))?;
        lolusom_sources::pick(reader, names)
            .map_err(|e| LolusomError::new_err(format!("source: {e}")))
    }

    /// Needs no more than the columns in `only`, but may give more.
    fn open_only(
        self,
        py: Python<'_>,
        side: &str,
        options: &StorageOptions,
        only: Option<&[String]>,
    ) -> PyResult<BatchReader> {
        self.open_wanted(py, side, options, Wanted { only, as_text: &[] })
    }

    /// The same, with some columns of CSV files as they are written.
    fn open_wanted(
        self,
        py: Python<'_>,
        side: &str,
        options: &StorageOptions,
        wanted: Wanted<'_>,
    ) -> PyResult<BatchReader> {
        let only = wanted.only;
        let location = match self {
            Input::Location(location) => location,
            Input::Path(path) => path.to_string_lossy().into_owned(),
            Input::Sql(sql) => {
                let sql = sql.get();
                return detach(py, || {
                    lolusom_sources::open_sql(&sql.query, &sql.connection)
                })?
                .map_err(|e| LolusomError::new_err(format!("{side}: {e}")));
            }
            Input::Api(api) => {
                let api = api.get();
                return detach(py, || lolusom_sources::open_api(&api.0))?
                    .map_err(|e| LolusomError::new_err(format!("{side}: {e}")));
            }
            Input::Delta(table) => {
                let table = &table.get().0;
                return detach(py, || table.open(options, only))?
                    .map_err(|e| LolusomError::new_err(format!("{side}: {e}")));
            }
            Input::Arrow(data) => return data.0.into_reader(),
            Input::Other(data) => return from_other(data.bind(py), side)?.into_reader(),
        };
        // Opening can mean a slow network call, so let other Python threads run meanwhile.
        let opened = detach(py, || {
            lolusom_sources::open_wanted(&location, options, wanted)
        })?;
        opened.map_err(|e| match e {
            // File not found and similar keep their usual Python exception types, and say
            // which file.
            SourceError::Io(io) => {
                let location = lolusom_sources::shown(&location);
                std::io::Error::new(io.kind(), format!("{side}: {location}: {io}")).into()
            }
            other => LolusomError::new_err(format!("{side}: {other}")),
        })
    }
}

/// A query on a database, to pass as a source or target. Made by `lolusom.sql`.
#[pyclass(module = "lolusom", frozen)]
struct SqlQuery {
    #[pyo3(get)]
    query: String,
    /// Not readable from Python, and not shown, since it can hold a password.
    connection: String,
}

impl SqlQuery {
    fn as_query(&self) -> lolusom_sources::days::Query<'_> {
        lolusom_sources::days::Query {
            sql: &self.query,
            connection: &self.connection,
        }
    }
}

#[pymethods]
impl SqlQuery {
    fn __repr__(&self) -> String {
        format!("SqlQuery({:?})", self.query)
    }
}

/// A query on a database with an ODBC driver. It runs when it is compared or profiled.
#[pyfunction]
fn sql(query: String, connection: String) -> SqlQuery {
    SqlQuery { query, connection }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compare::compare, m)?)?;
    m.add_class::<compare::CompareResult>()?;
    m.add_class::<compare::DayResult>()?;
    m.add_class::<compare::ChangedRow>()?;
    m.add_function(wrap_pyfunction!(sql, m)?)?;
    m.add_class::<SqlQuery>()?;
    m.add_function(wrap_pyfunction!(api::api, m)?)?;
    m.add_class::<api::PyApi>()?;
    m.add_class::<compare::SideStats>()?;
    m.add_class::<compare::PyRepairs>()?;
    m.add_function(wrap_pyfunction!(chunk::chunk, m)?)?;
    m.add_class::<chunk::PyChunks>()?;
    m.add_function(wrap_pyfunction!(delta::delta, m)?)?;
    m.add_class::<delta::PyDeltaTable>()?;
    m.add_function(wrap_pyfunction!(schema::compare_schemas, m)?)?;
    m.add_class::<schema::SchemaResult>()?;
    m.add_class::<schema::ColumnChange>()?;
    m.add_function(wrap_pyfunction!(drift::compare_profiles, m)?)?;
    m.add_class::<drift::DriftResult>()?;
    m.add_class::<drift::ProfileChange>()?;
    m.add_function(wrap_pyfunction!(mask::mask, m)?)?;
    m.add_class::<mask::MaskedData>()?;
    m.add_function(wrap_pyfunction!(messy::messy, m)?)?;
    m.add_class::<messy::MessyFile>()?;
    m.add_function(wrap_pyfunction!(key::check_key, m)?)?;
    m.add_class::<key::KeyCheck>()?;
    m.add_function(wrap_pyfunction!(checks::check_details, m)?)?;
    m.add_class::<checks::DetailsCheck>()?;
    m.add_class::<checks::ColumnDetail>()?;
    m.add_function(wrap_pyfunction!(checks::check_series, m)?)?;
    m.add_class::<checks::SeriesCheck>()?;
    m.add_class::<checks::SeriesGap>()?;
    m.add_function(wrap_pyfunction!(relate::relate, m)?)?;
    m.add_class::<relate::RelateResult>()?;
    m.add_function(wrap_pyfunction!(profile::profile, m)?)?;
    m.add_class::<profile::ProfileResult>()?;
    m.add_class::<profile::PyColumnProfile>()?;
    m.add_function(wrap_pyfunction!(json::profile_json, m)?)?;
    m.add_class::<json::PyJsonProfile>()?;
    m.add_class::<json::PyJsonPath>()?;
    m.add_class::<json::PyJsonKind>()?;
    m.add_function(wrap_pyfunction!(vectors::compare_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(vectors::profile_vectors, m)?)?;
    m.add_class::<vectors::VectorResult>()?;
    m.add_class::<vectors::PyVectorStats>()?;
    m.add_class::<vectors::PyDifferent>()?;
    m.add("LolusomError", m.py().get_type::<LolusomError>())?;
    m.add("MismatchError", m.py().get_type::<MismatchError>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
