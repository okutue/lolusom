//! `lolusom.api`: records from a paged web API.

use std::collections::{BTreeMap, HashMap};

use lolusom_sources::Api;
use pyo3::prelude::*;

/// A paged web API, to pass as a source or target. Made by `lolusom.api`.
#[pyclass(module = "lolusom", name = "Api", frozen)]
pub struct PyApi(pub Api);

#[pymethods]
impl PyApi {
    /// Without parameters and headers, since they can hold a token.
    fn __repr__(&self) -> String {
        let url = lolusom_sources::shown(&self.0.url);
        format!("Api({url:?})")
    }
}

/// A parameter's value.
#[derive(FromPyObject)]
pub enum Parameter {
    // Before the whole numbers, since `True` is one of those in Python.
    Flag(bool),
    Number(i64),
    Text(String),
}

impl Parameter {
    fn into_text(self) -> String {
        match self {
            Parameter::Flag(flag) => flag.to_string(),
            Parameter::Number(number) => number.to_string(),
            Parameter::Text(text) => text,
        }
    }
}

/// Records from a web API that gives them a page at a time. It is read when it is compared
/// or profiled.
#[pyfunction]
#[pyo3(signature = (
    url, *, records = None, params = None, headers = None, next = None, cursor = None,
    cursor_param = None, page_param = None, first_page = None, offset_param = None, total = None
))]
#[allow(clippy::too_many_arguments)] // They are keyword arguments in Python.
pub fn api(
    url: String,
    records: Option<String>,
    params: Option<HashMap<String, Parameter>>,
    headers: Option<BTreeMap<String, String>>,
    next: Option<String>,
    cursor: Option<String>,
    cursor_param: Option<String>,
    page_param: Option<String>,
    first_page: Option<u64>,
    offset_param: Option<String>,
    total: Option<String>,
) -> PyApi {
    PyApi(Api {
        url,
        params: params
            .unwrap_or_default()
            .into_iter()
            .map(|(name, value)| (name, value.into_text()))
            .collect(),
        headers: headers.unwrap_or_default(),
        records,
        next,
        cursor,
        cursor_param,
        page_param,
        first_page,
        offset_param,
        total,
    })
}
