//! `lolusom.messy`: a CSV file with more in it than a header and rows.

use arrow::array::AsArray;
use lolusom_sources::{How, Messy, SourceError};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyList, PyString};
use pyo3_arrow::PyRecordBatchReader;

use crate::{Location, LolusomError};

/// A messy CSV file, looked through once. Gives its rows of data to whatever takes Arrow data.
#[pyclass(module = "lolusom", name = "MessyFile", frozen)]
pub struct MessyFile {
    path: String,
    file: Messy,
}

impl MessyFile {
    /// What was counted per column, for those columns that have any.
    fn per_column<'py>(
        &self,
        py: Python<'py>,
        counts: &[u64],
        order: impl Iterator<Item = usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let found = PyDict::new(py);
        for column in order.filter(|&column| counts[column] > 0) {
            let name = &self.file.columns[column];
            let before: u64 = match found.get_item(name)? {
                Some(before) => before.extract()?, // two columns with one name
                None => 0,
            };
            found.set_item(name, before + counts[column])?;
        }
        Ok(found)
    }
}

/// The error for a file that could not be looked through. One that is not there keeps its usual Python
/// exception.
fn not_read(path: &str, error: SourceError) -> PyErr {
    match error {
        SourceError::Io(io) if io.kind() == std::io::ErrorKind::NotFound => {
            let message = format!("{}: {io}", lolusom_sources::shown(path));
            std::io::Error::new(io.kind(), message).into()
        }
        other => wrong(path, other),
    }
}

fn wrong(path: &str, error: impl std::fmt::Display) -> PyErr {
    // It may be an address with a password in it.
    LolusomError::new_err(format!("{}: {error}", lolusom_sources::shown(path)))
}

#[pymethods]
impl MessyFile {
    #[getter]
    fn path(&self) -> &str {
        &self.path
    }
    #[getter]
    fn columns(&self) -> Vec<String> {
        self.file.columns.clone()
    }
    /// Rows of data, without all that is in `left_out`.
    #[getter]
    fn rows(&self) -> u64 {
        self.file.rows
    }
    #[getter]
    fn delimiter(&self) -> char {
        char::from(self.file.delimiter)
    }
    /// The lines before the header.
    #[getter]
    fn before(&self) -> Vec<String> {
        self.file.before.clone()
    }
    /// The row of units under the header, per column that has one, or None.
    #[getter]
    fn units<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(units) = &self.file.units else {
            return Ok(None);
        };
        let found = PyDict::new(py);
        for (name, unit) in self.file.columns.iter().zip(units) {
            if !unit.is_empty() {
                found.set_item(name, unit)?;
            }
        }
        Ok(Some(found))
    }
    /// Rows that are not data, and how many of each.
    #[getter]
    fn left_out<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let left_out = PyDict::new(py);
        let kinds = [
            ("header repeated", self.file.headers_again),
            ("units row", u64::from(self.file.units.is_some())),
            ("subtotal/trailer", self.file.totals()),
        ];
        for (kind, rows) in kinds {
            if rows > 0 {
                left_out.set_item(kind, rows)?;
            }
        }
        Ok(left_out)
    }
    /// Cells with a text for nothing, such as `N/A`, per column that has them. They are null now.
    #[getter]
    fn nulls<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let order = self.file.nothings_order.iter().copied();
        self.per_column(py, &self.file.nothings, order)
    }
    /// Rows with numbers written as `2.434,10`. They are `2434.10` now.
    #[getter]
    fn decimal_comma_rows(&self) -> u64 {
        self.file.decimal_comma_rows
    }
    /// The cells of those rows that were written anew, per column that has them.
    #[getter]
    fn decimal_commas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let columns = 0..self.file.columns.len();
        self.per_column(py, &self.file.decimal_commas, columns)
    }
    /// The first 20 of the subtotals and trailers that were left out, as they were.
    #[getter]
    fn totals(&self) -> Vec<Vec<String>> {
        self.file.totals_seen.clone()
    }
    /// Rows with something in more cells than there are columns. What is over is cut off.
    #[getter]
    fn too_long_rows(&self) -> u64 {
        self.file.too_long
    }

    /// All rows as lists of text, with an empty text for nothing.
    fn to_lists<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let rows = PyList::empty(py);
        let mut reader =
            crate::detach(py, || self.file.open())?.map_err(|e| wrong(&self.path, e))?;
        while let Some(batch) = crate::detach(py, || reader.next())? {
            let batch = batch.map_err(|e| wrong(&self.path, e))?;
            let columns: Vec<_> = batch
                .columns()
                .iter()
                .map(|c| c.as_string::<i32>())
                .collect();
            for row in 0..batch.num_rows() {
                // A null has an empty text under it.
                let cells = columns.iter().map(|c| PyString::new(py, c.value(row)));
                rows.append(PyList::new(py, cells)?)?;
            }
        }
        Ok(rows)
    }

    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let reader = crate::detach(py, || self.file.open())?.map_err(|e| wrong(&self.path, e))?;
        Bound::new(py, PyRecordBatchReader::new(reader))?
            .call_method1("__arrow_c_stream__", (requested_schema,))
    }

    fn __repr__(&self) -> String {
        let f = &self.file;
        let left_out = f.headers_again + f.totals() + u64::from(f.units.is_some());
        format!(
            "MessyFile({:?}, rows={}, columns={}, left_out={left_out})",
            self.path,
            f.rows,
            f.columns.len()
        )
    }
}

/// Looks through a messy CSV file on this computer: lines before the header, the header again, a row
/// of units, subtotals, texts for nothing, and numbers with a decimal comma.
#[pyfunction]
#[pyo3(signature = (path, *, encoding = None, delimiter = None, nulls = None, decimal_comma = true))]
pub fn messy(
    py: Python<'_>,
    path: Location,
    encoding: Option<String>,
    delimiter: Option<char>,
    nulls: Option<Vec<String>>,
    decimal_comma: bool,
) -> PyResult<MessyFile> {
    let path = path.text();
    let Some(place) = lolusom_sources::local_path(&path) else {
        return Err(wrong(&path, "a messy file must be on this computer"));
    };
    let mut how = How {
        encoding,
        decimal_comma,
        ..How::default()
    };
    if let Some(nulls) = nulls {
        how.nothing = nulls;
    }
    if let Some(delimiter) = delimiter {
        if !matches!(delimiter, ',' | ';' | '\t' | '|') {
            let message = format!("delimiter must be ',', ';', '\\t' or '|', not {delimiter:?}");
            return Err(PyValueError::new_err(message));
        }
        how.delimiter = u8::try_from(delimiter).ok();
    }
    let file = crate::detach(py, || Messy::find(&place, &how))?.map_err(|e| not_read(&path, e))?;
    Ok(MessyFile { path, file })
}
