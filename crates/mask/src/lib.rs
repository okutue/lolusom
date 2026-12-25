//! Replaces the values of a table by others of the same shape, so that its structure can be shown and its
//! values not.
//!
//! Equal values stay equal and different values stay different, in all tables that are masked with the same
//! key: counts, keys, joins and dependencies are those of the real data. What this does not hide is in
//! `docs/usage.md`.

mod cipher;
mod columns;
mod letters;
mod rare;
#[cfg(test)]
mod tests;
mod value;

use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::str::FromStr;
use std::sync::Arc;

use arrow::array::{RecordBatch, RecordBatchOptions, RecordBatchReader};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;

pub use rare::{Counts, count};

use columns::{Column, allowed, can_be_kept, masked_type};
use value::RunKey;

/// Shorter keys can be guessed.
pub const SHORTEST_KEY: usize = 16;

/// Rows that are masked in one go, by one thread.
const ROWS: usize = 8192;
const MOST_THREADS: usize = 16;

/// What can go wrong. No message has a value of the data in it.
#[derive(Debug, thiserror::Error)]
pub enum MaskError {
    /// Of the source itself.
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error("key must have at least 16 bytes: make one with secrets.token_hex(32)")]
    ShortKey,
    #[error("column {0:?} of {1} is not in the data")]
    Missing(String, &'static str),
    #[error("column {0:?} {1}")]
    Column(String, String),
    #[error("how drops every column")]
    Nothing,
    #[error("{0}")]
    Type(String),
    #[error(
        "the source gave {0} rows the first time and {1} the second: 'rare' needs one that can be read twice"
    )]
    Changed(u64, u64),
    #[error("mask failed on this data: please report this")]
    Panicked,
    /// The libraries that read files can panic on a damaged one.
    #[error(
        "the data cannot be read, and may be damaged. If other programs can read it, please report this"
    )]
    Unreadable,
}

/// What is done with a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How {
    /// Other values of the same shape.
    Token,
    /// The same, but `~rare~` for a value on fewer than five rows.
    Rare,
    /// Numbers times one factor. This can be undone by anyone who tries.
    Scale,
    /// Dates and times some days later.
    Shift,
    /// The real values.
    Keep,
    /// Leaves the column out.
    Drop,
}

const HOWS: [(How, &str); 6] = [
    (How::Token, "token"),
    (How::Rare, "rare"),
    (How::Scale, "scale"),
    (How::Shift, "shift"),
    (How::Keep, "keep"),
    (How::Drop, "drop"),
];

impl How {
    pub fn name(self) -> &'static str {
        let named = HOWS.iter().find(|(how, _)| *how == self);
        named.expect("all are in the list").1
    }
}

impl FromStr for How {
    type Err = ();

    fn from_str(name: &str) -> Result<Self, ()> {
        let named = HOWS.iter().find(|(_, known)| *known == name);
        named.map(|(how, _)| *how).ok_or(())
    }
}

/// What to do with each column of a source, before its rows are read.
pub struct Plan {
    run: RunKey,
    columns: Vec<Column>,
    schema: SchemaRef,
    /// The rows that were counted, if columns were looked through for rare values.
    rows: Option<u64>,
}

impl Plan {
    /// `how` is for columns that are not to have the default of their type. `same` gives a column the key of
    /// another name, so that the two have the same tokens. Without `key`, there is a new one that nobody knows.
    pub fn new(
        schema: &Schema,
        key: Option<&[u8]>,
        how: &HashMap<String, How>,
        same: &HashMap<String, String>,
    ) -> Result<Self, MaskError> {
        let run = match key {
            Some(key) if key.len() < SHORTEST_KEY => return Err(MaskError::ShortKey),
            Some(key) => RunKey::new(key),
            None => {
                let mut key = [0; 32];
                aws_lc_rs::rand::fill(&mut key).map_err(|_| {
                    MaskError::Type("the computer gave no random numbers for a key".into())
                })?;
                RunKey::new(&key)
            }
        };
        let names = [
            (how.keys().collect::<Vec<_>>(), "how"),
            (same.keys().collect(), "same"),
        ];
        for (mut names, option) in names {
            names.sort();
            if let Some(name) = names
                .into_iter()
                .find(|name| schema.index_of(name).is_err())
            {
                return Err(MaskError::Missing(name.clone(), option));
            }
        }
        let columns = schema.fields().iter().map(|field| {
            let name = field.name();
            Ok(Column {
                name: name.clone(),
                called: same.get(name).unwrap_or(name).clone(),
                how: chosen(field, how.get(name).copied())?,
                seen: None,
            })
        });
        let columns = columns.collect::<Result<Vec<_>, MaskError>>()?;
        // Only the name, the type, and whether there can be nulls: the rest of a schema can hold values, such
        // as all categories of a Polars Enum.
        let fields = schema.fields().iter().zip(&columns);
        let fields: Vec<Field> = fields
            .filter(|(_, column)| column.how != How::Drop)
            .map(|(field, column)| {
                let to = masked_type(field.data_type(), column.how);
                Field::new(field.name(), to, field.is_nullable())
            })
            .collect();
        if fields.is_empty() && !columns.is_empty() {
            return Err(MaskError::Nothing);
        }
        Ok(Plan {
            run,
            columns,
            schema: Arc::new(Schema::new(fields)),
            rows: None,
        })
    }

    /// Every column of the source, and what is done with it.
    pub fn how(&self) -> impl Iterator<Item = (&str, How)> {
        self.columns
            .iter()
            .map(|column| (column.name.as_str(), column.how))
    }

    /// The columns to [`count`] first. Give the result to [`Plan::with_counts`].
    pub fn rare(&self) -> Vec<String> {
        let rare = self.columns.iter().filter(|column| column.how == How::Rare);
        rare.map(|column| column.name.clone()).collect()
    }

    pub fn with_counts(mut self, counts: Counts) -> Self {
        self.rows = Some(counts.rows);
        // In the same order, also if two have one name.
        let mut counts: VecDeque<_> = counts.columns.into();
        for column in self
            .columns
            .iter_mut()
            .filter(|column| column.how == How::Rare)
        {
            let at = counts.iter().position(|(name, _)| *name == column.name);
            column.seen = at.and_then(|at| counts.remove(at)).map(|(_, seen)| seen);
        }
        self
    }

    /// The rows of the source, masked as they are read.
    pub fn read(self, source: Box<dyn RecordBatchReader + Send>) -> Masked {
        Masked {
            source,
            plan: self,
            ready: VecDeque::new(),
            rows: 0,
            is_done: false,
        }
    }

    fn mask(&self, batch: &RecordBatch) -> Result<RecordBatch, MaskError> {
        let columns = batch.columns().iter().zip(&self.columns);
        let kept = columns.filter(|(_, column)| column.how != How::Drop);
        let masked = kept.map(|(array, column)| column.mask(array, &self.run));
        let masked = masked.collect::<Result<_, _>>()?;
        let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
        Ok(RecordBatch::try_new_with_options(
            self.schema.clone(),
            masked,
            &options,
        )?)
    }
}

/// What to do with a column, if that is possible with its type.
fn chosen(field: &Field, wanted: Option<How>) -> Result<How, MaskError> {
    let data_type = field.data_type();
    let mut options = allowed(data_type).to_vec();
    let default = options.first().copied();
    if options.is_empty() {
        let can_be_kept = can_be_kept(data_type);
        options.extend(
            can_be_kept
                .then_some(How::Keep)
                .into_iter()
                .chain([How::Drop]),
        );
    }
    match wanted.or(default) {
        Some(how) if options.contains(&how) => Ok(how),
        how => {
            let options: Vec<String> = options
                .iter()
                .map(|how| format!("'{}'", how.name()))
                .collect();
            let options = options.join(", ");
            let kind = kind_of(data_type);
            Err(MaskError::Column(
                field.name().clone(),
                match how {
                    Some(how) => format!(
                        "is {kind}, so it can be {options}, and not '{}'",
                        how.name()
                    ),
                    None => {
                        format!("is {kind}, which cannot be masked: choose in how from {options}")
                    }
                },
            ))
        }
    }
}

/// The name of a type. That of a struct has the names of all that is in it.
fn kind_of(data_type: &DataType) -> String {
    match data_type {
        DataType::Dictionary(_, values) => kind_of(values),
        DataType::Struct(_) => "a Struct".into(),
        DataType::Map(..) => "a Map".into(),
        DataType::Union(..) => "a Union".into(),
        data_type if data_type.is_nested() => "a List".into(),
        data_type => data_type.to_string(),
    }
}

/// The masked rows. After an error there are no more.
pub struct Masked {
    source: Box<dyn RecordBatchReader + Send>,
    plan: Plan,
    ready: VecDeque<RecordBatch>,
    rows: u64,
    is_done: bool,
}

impl Masked {
    /// The next batch of the source, by several threads if it is large.
    fn fill(&mut self) -> Result<(), MaskError> {
        while self.ready.is_empty() && !self.is_done {
            let Some(batch) = self.source.next().transpose()? else {
                self.is_done = true;
                return match self.plan.rows {
                    Some(counted) if counted != self.rows => {
                        Err(MaskError::Changed(counted, self.rows))
                    }
                    _ => Ok(()),
                };
            };
            self.rows += batch.num_rows() as u64;
            let mut parts = vec![batch];
            // Files give small batches: some of these are done at the same time.
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let threads = threads.min(MOST_THREADS);
            if parts[0].num_rows() <= ROWS {
                while parts.len() < threads
                    && let Some(batch) = self.source.next().transpose()?
                {
                    self.rows += batch.num_rows() as u64;
                    parts.push(batch);
                }
            }
            let slices = parts.iter().flat_map(|batch| {
                let starts = (0..batch.num_rows()).step_by(ROWS);
                starts.map(|start| batch.slice(start, ROWS.min(batch.num_rows() - start)))
            });
            self.waiting(slices.collect(), threads)?;
        }
        Ok(())
    }

    fn waiting(&mut self, slices: Vec<RecordBatch>, threads: usize) -> Result<(), MaskError> {
        let plan = &self.plan;
        let work = |part: &[RecordBatch]| {
            let masked = || {
                part.iter()
                    .map(|batch| plan.mask(batch))
                    .collect::<Result<Vec<_>, _>>()
            };
            catch_unwind(AssertUnwindSafe(masked)).unwrap_or(Err(MaskError::Panicked))
        };
        let each = slices.len().div_ceil(threads).max(1);
        if slices.len() <= 1 {
            self.ready.extend(work(&slices)?);
            return Ok(());
        }
        let masked = std::thread::scope(|scope| {
            let parts = slices
                .chunks(each)
                .map(|part| scope.spawn(move || work(part)));
            let parts: Vec<_> = parts.collect();
            let joined = parts
                .into_iter()
                .map(|part| part.join().unwrap_or(Err(MaskError::Panicked)));
            joined.collect::<Vec<_>>()
        });
        for part in masked {
            self.ready.extend(part?);
        }
        Ok(())
    }
}

impl Iterator for Masked {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        // Python would end if a panic came out here.
        let filled = catch_unwind(AssertUnwindSafe(|| self.fill()));
        match filled.unwrap_or(Err(MaskError::Unreadable)) {
            Ok(()) => self.ready.pop_front().map(Ok),
            Err(error) => {
                self.is_done = true;
                self.ready.clear();
                Some(Err(match error {
                    MaskError::Arrow(error) => error,
                    error => ArrowError::ComputeError(error.to_string()),
                }))
            }
        }
    }
}

impl RecordBatchReader for Masked {
    fn schema(&self) -> SchemaRef {
        self.plan.schema.clone()
    }
}
