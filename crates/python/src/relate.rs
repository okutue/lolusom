//! `lolusom.relate`: relationships between the columns of one source.

use lolusom_relate::{Normalize, Options, Relations};
use std::sync::Arc;

use arrow::array::{ArrayRef, LargeStringBuilder, RecordBatch, RecordBatchIterator};
use arrow::datatypes::{DataType, Field, Schema};
use lolusom_sources::{BatchReader, StorageOptions};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

use crate::{Input, LolusomError};

/// The result of `relate`.
#[pyclass(module = "lolusom", frozen)]
pub struct RelateResult(Relations);

#[pymethods]
impl RelateResult {
    #[getter]
    fn rows(&self) -> u64 {
        self.0.rows
    }
    #[getter]
    fn columns(&self) -> Vec<String> {
        self.0.columns.clone()
    }
    /// Distinct filled values per column, as compared on the deciding side.
    #[getter]
    fn distinct(&self) -> Vec<u64> {
        self.0.distinct.clone()
    }
    /// Filled rows per column.
    #[getter]
    fn filled(&self) -> Vec<u64> {
        self.0.filled.clone()
    }
    /// Columns filled on every row with no value twice.
    #[getter]
    fn unique(&self) -> Vec<String> {
        self.names(
            self.0
                .unique
                .iter()
                .enumerate()
                .filter(|(_, u)| **u)
                .map(|(i, _)| i),
        )
    }
    /// `(a, b, rows, repeated, broken)`: `a` decides `b`. `rows` have both filled, `repeated` of them
    /// share their value of `a` with another, `broken` lack the commonest `b` of their `a`.
    #[getter]
    fn decides(&self) -> Vec<(String, String, u64, u64, u64)> {
        let c = &self.0.columns;
        self.0
            .decides
            .iter()
            .map(|d| (c[d.a].clone(), c[d.b].clone(), d.rows, d.repeated, d.broken))
            .collect()
    }
    /// Pairs of columns unique together, both filled on every row (only when no column is unique).
    #[getter]
    fn pair_keys(&self) -> Vec<(String, String)> {
        let c = &self.0.columns;
        self.0
            .pair_keys
            .iter()
            .map(|&(a, b)| (c[a].clone(), c[b].clone()))
            .collect()
    }
    /// Partly filled columns grouped by the rows they are filled on: `(columns, rows filled)`.
    #[getter]
    fn filled_groups(&self) -> Vec<(Vec<String>, u64)> {
        self.0
            .filled_groups
            .iter()
            .map(|(cols, n)| (self.names(cols.iter().copied()), *n))
            .collect()
    }
    /// Pairs of groups (by their place in `filled_groups`) never filled on the same row.
    #[getter]
    fn apart(&self) -> Vec<(usize, usize)> {
        self.0.apart.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RelateResult(rows={}, columns={}, decides={}, unique={:?}, pair_keys={}, filled_groups={})",
            self.0.rows,
            self.0.columns.len(),
            self.0.decides.len(),
            self.unique(),
            self.0.pair_keys.len(),
            self.0.filled_groups.len()
        )
    }
}

impl RelateResult {
    fn names(&self, idx: impl Iterator<Item = usize>) -> Vec<String> {
        idx.map(|i| self.0.columns[i].clone()).collect()
    }
}

/// A source, or its columns as lists of text, which needs no Arrow library in Python.
#[derive(FromPyObject)]
pub enum Columns<'py> {
    Lists(Bound<'py, PyDict>),
    Input(Input),
}

impl Columns<'_> {
    pub fn open(
        self,
        py: Python<'_>,
        side: &str,
        storage: &StorageOptions,
    ) -> PyResult<BatchReader> {
        let lists = match self {
            Columns::Input(input) => return input.open(py, side, storage),
            Columns::Lists(lists) => lists,
        };
        let mut fields = Vec::with_capacity(lists.len());
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(lists.len());
        for (name, values) in lists.iter() {
            let name: String = name.extract()?;
            let wrong = || {
                PyTypeError::new_err(format!(
                    "{side}: column {name:?} must be a list of text and None"
                ))
            };
            let values = values.cast::<PyList>().map_err(|_| wrong())?;
            let mut text = LargeStringBuilder::with_capacity(values.len(), values.len() * 8);
            for value in values.iter() {
                if value.is_none() {
                    text.append_null();
                } else {
                    text.append_value(value.cast::<PyString>().map_err(|_| wrong())?.to_str()?);
                }
            }
            if arrays.first().is_some_and(|a| a.len() != values.len()) {
                return Err(PyValueError::new_err(format!(
                    "{side}: column {name:?} has {} values and the first column {}",
                    values.len(),
                    arrays[0].len()
                )));
            }
            fields.push(Field::new(name, DataType::LargeUtf8, true));
            arrays.push(Arc::new(text.finish()));
        }
        let schema = Arc::new(Schema::new(fields));
        if arrays.is_empty() {
            return Ok(Box::new(RecordBatchIterator::new(
                std::iter::empty(),
                schema,
            )));
        }
        let batch = RecordBatch::try_new(schema.clone(), arrays)
            .map_err(|e| LolusomError::new_err(format!("{side}: {e}")))?;
        Ok(Box::new(RecordBatchIterator::new([Ok(batch)], schema)))
    }
}

/// Relationships between the columns of one source, on every row.
///
/// `decided` (optional) has the same columns and rows, with the values the decided side is
/// compared by: give it values written more loosely to forgive spelling ('Ltd' and 'LIMITED').
/// `normalize` is `"words"` (default: runs of space as one, lower case) or `"none"`.
#[pyfunction]
#[pyo3(signature = (source, *, decided = None, normalize = "words", max_broken = 0.05, min_support = 0.3,
                    same_rows = 0.95, partly = 0.005, max_pairs = 5, threads = 0, storage_options = None))]
#[allow(clippy::too_many_arguments)]
pub fn relate(
    py: Python<'_>,
    source: Columns<'_>,
    decided: Option<Columns<'_>>,
    normalize: &str,
    max_broken: f64,
    min_support: f64,
    same_rows: f64,
    partly: f64,
    max_pairs: usize,
    threads: usize,
    storage_options: Option<StorageOptions>,
) -> PyResult<RelateResult> {
    let how = match normalize {
        "words" => Normalize::Words,
        "none" => Normalize::None,
        other => {
            return Err(PyValueError::new_err(format!(
                "normalize must be 'words' or 'none', not {other:?}"
            )));
        }
    };
    for (name, share) in [
        ("max_broken", max_broken),
        ("min_support", min_support),
        ("same_rows", same_rows),
        ("partly", partly),
    ] {
        if !(0.0..=1.0).contains(&share) {
            return Err(PyValueError::new_err(format!(
                "{name} is a share of the rows, from 0 to 1, not {share}"
            )));
        }
    }
    let options = Options {
        max_broken,
        min_support,
        same_rows,
        partly,
        max_pairs,
        threads,
    };
    let storage = storage_options.unwrap_or_default();
    let reader = source.open(py, "source", &storage)?;
    let other = match decided {
        Some(d) => Some(d.open(py, "decided", &storage)?),
        None => None,
    };
    let found = crate::detach(py, || lolusom_relate::relate(reader, other, how, &options))?
        .map_err(|e| LolusomError::new_err(format!("relate: {e}")))?;
    Ok(RelateResult(found))
}
