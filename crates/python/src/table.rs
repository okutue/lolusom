//! Results that can be read as a table.

use arrow::array::RecordBatch;
use pyo3::PyTypeInfo;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use pyo3_arrow::PyTable;

/// The Arrow stream interface: lets pyarrow, Polars, DuckDB and others read it.
pub fn stream<'py>(
    py: Python<'py>,
    batch: RecordBatch,
    requested_schema: Option<Bound<'py, PyCapsule>>,
) -> PyResult<Bound<'py, PyAny>> {
    let schema = batch.schema();
    let table = PyTable::try_new(vec![batch], schema)?;
    Bound::new(py, table)?.call_method1("__arrow_c_stream__", (requested_schema,))
}

pub fn to_polars<'py, T: PyTypeInfo>(result: &Bound<'py, T>) -> PyResult<Bound<'py, PyAny>> {
    let polars = result.py().import("polars")?;
    polars.call_method1("DataFrame", (result,))
}

pub fn to_pandas<'py, T: PyTypeInfo>(result: &Bound<'py, T>) -> PyResult<Bound<'py, PyAny>> {
    let pyarrow = result.py().import("pyarrow")?;
    pyarrow
        .call_method1("table", (result,))?
        .call_method0("to_pandas")
}
