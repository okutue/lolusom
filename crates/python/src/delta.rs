//! `lolusom.delta`: one version of a Delta table.

use chrono::{DateTime, FixedOffset, NaiveDate, NaiveDateTime, NaiveTime};
use lolusom_sources::{At, DeltaTable};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The `as_of` argument. In order: a datetime is a date in Python too.
#[derive(FromPyObject)]
pub enum Moment {
    Zoned(DateTime<FixedOffset>),
    Naive(NaiveDateTime),
    Date(NaiveDate),
    Text(String),
}

impl Moment {
    /// Milliseconds since 1970. Without a time zone it is UTC.
    fn millis(self) -> PyResult<i64> {
        let naive = match self {
            Moment::Zoned(time) => return Ok(time.timestamp_millis()),
            Moment::Naive(time) => time,
            Moment::Date(day) => day.and_time(NaiveTime::MIN),
            Moment::Text(text) => return parse(&text),
        };
        Ok(naive.and_utc().timestamp_millis())
    }
}

fn parse(text: &str) -> PyResult<i64> {
    // With a T or a space between the date and the time.
    let text = text.trim();
    let with_t = text.replacen(' ', "T", 1);
    if let Ok(time) = DateTime::parse_from_rfc3339(&with_t) {
        return Ok(time.timestamp_millis());
    }
    let naive = ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%dT%H:%M"]
        .iter()
        .find_map(|form| NaiveDateTime::parse_from_str(&with_t, form).ok());
    let day = || {
        text.parse()
            .ok()
            .map(|day: NaiveDate| day.and_time(NaiveTime::MIN))
    };
    match naive.or_else(day) {
        Some(time) => Ok(time.and_utc().timestamp_millis()),
        None => Err(PyValueError::new_err(format!(
            "as_of: {text:?} is not a time such as 2026-01-31 08:00 or 2026-01-31T08:00:00+01:00"
        ))),
    }
}

/// One version of a Delta table, to pass as a source or target. Made by `lolusom.delta`.
#[pyclass(module = "lolusom", name = "DeltaTable", frozen)]
pub struct PyDeltaTable(pub DeltaTable);

#[pymethods]
impl PyDeltaTable {
    fn __repr__(&self) -> String {
        let at = match self.0.at {
            At::Latest => String::new(),
            At::Version(version) => format!(", version={version}"),
            At::Back(back) => format!(", version=-{back}"),
            At::Time(millis) => {
                let time = DateTime::from_timestamp_millis(millis);
                time.map_or(String::new(), |t| format!(", as_of={:?}", t.to_rfc3339()))
            }
        };
        format!(
            "DeltaTable({:?}{at})",
            lolusom_sources::shown(&self.0.location)
        )
    }
}

/// One version of a Delta table: a number, or below zero to count back from the latest, or the
/// one that was the latest at a time.
#[pyfunction]
#[pyo3(signature = (table, version = None, *, as_of = None))]
pub fn delta(
    table: crate::Location,
    version: Option<i64>,
    as_of: Option<Moment>,
) -> PyResult<PyDeltaTable> {
    let at = match (version, as_of) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err("give version or as_of, not both"));
        }
        (None, None) => At::Latest,
        (Some(version), None) => match u64::try_from(version) {
            Ok(version) => At::Version(version),
            Err(_) => At::Back(version.unsigned_abs()),
        },
        (None, Some(time)) => At::Time(time.millis()?),
    };
    let location = table.text();
    Ok(PyDeltaTable(DeltaTable { location, at }))
}
