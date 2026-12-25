//! Results that can be read as a table.

use arrow::array::{Array, RecordBatch, RecordBatchReader};
use arrow::util::display::{ArrayFormatter, FormatOptions};
use pyo3::PyTypeInfo;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyList};
use pyo3_arrow::PyTable;

use crate::LolusomError;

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

/// All rows of a result as lists of text, with `None` for a null.
pub fn to_lists<'py>(
    py: Python<'py>,
    mut result: impl RecordBatchReader + Send,
) -> PyResult<Bound<'py, PyList>> {
    let wrong = |error| LolusomError::new_err(format!("source: {error}"));
    let rows = PyList::empty(py);
    while let Some(batch) = crate::detach(py, || result.next())? {
        let batch = batch.map_err(wrong)?;
        let options = FormatOptions::default();
        let columns = batch.columns().iter();
        let columns = columns.map(|array| ArrayFormatter::try_new(array.as_ref(), &options));
        let columns = columns.collect::<Result<Vec<_>, _>>().map_err(wrong)?;
        // A column of only nulls does not say itself that they are.
        let nulls = batch.columns().iter().map(|array| array.logical_nulls());
        let nulls: Vec<_> = nulls.collect();
        for row in 0..batch.num_rows() {
            let cells = nulls.iter().zip(&columns).map(|(nulls, text)| {
                // A date far outside the calendar has no text, but a message that has its number.
                let text = || {
                    let text = text.value(row).try_to_string();
                    text.unwrap_or_else(|e| e.to_string())
                };
                let is_valid = nulls.as_ref().is_none_or(|nulls| nulls.is_valid(row));
                is_valid.then(text)
            });
            rows.append(PyList::new(py, cells.collect::<Vec<_>>())?)?;
        }
    }
    Ok(rows)
}
