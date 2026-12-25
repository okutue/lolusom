//! Pieces of long texts for a search index, each with an id that stays the same as long as its text does.
//!
//! An id is made of the key of the document, the text of the piece, and how often the document had the same piece
//! before. It has neither the number of the piece nor the size in it: those would give all pieces after a change new
//! ids, and each would be embedded again.

mod cut;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Int64Array, LargeStringArray, LargeStringBuilder, RecordBatch,
    RecordBatchReader, StringArray, StringBuilder, UInt32Array,
};
use arrow::compute::{cast, take};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;
use aws_lc_rs::digest::{Context, SHA256};
use foldhash::fast::FixedState;
use hashbrown::HashMap;
use lolusom_text::Rounds;

pub use cut::{Piece, cut};

/// Smaller pieces say too little to be found.
pub const SMALLEST: usize = 100;

/// Documents that one thread takes in one go, and about how much text there is in a batch of pieces.
const ROWS: usize = 1024;
const BATCH: usize = 8 << 20;

/// The columns that are added.
const ADDED: [&str; 4] = ["chunk", "chunk_id", "start", "text"];

/// What can go wrong. No message has a value of the data in it.
#[derive(Debug, thiserror::Error)]
pub enum ChunkError {
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error("size must be at least {SMALLEST} characters")]
    Size,
    #[error("key must name at least one column")]
    NoKey,
    #[error("column {0:?} is not in the data")]
    Missing(String),
    #[error("two columns are called {0:?}")]
    Twice(String),
    #[error("column {0:?} is {1}, not text")]
    Type(String, String),
    #[error("keep has {0:?}, which is the text itself: each piece would have the whole document")]
    KeepsText(String),
    #[error(
        "the result would have two columns {0:?}: rename the one in the data, or leave it out of keep"
    )]
    Same(String),
    #[error("key has {0:?} twice")]
    Again(String),
    #[error("there are documents without a key: {0} is null or empty where there is a text")]
    Empty(String),
    #[error("chunk failed on this data: please report this")]
    Panicked,
    #[error(
        "the data cannot be read, and may be damaged. If other programs can read it, please report this"
    )]
    Unreadable,
}

/// What to cut, and what to keep with each piece.
pub struct Plan {
    size: usize,
    text: usize,
    key: Vec<usize>,
    keep: Vec<usize>,
    names: Vec<String>,
    schema: SchemaRef,
}

impl Plan {
    /// `key` tells the documents apart. The columns in `keep` are repeated for each piece.
    pub fn new(
        schema: &Schema,
        text: &str,
        key: &[String],
        keep: &[String],
        size: usize,
    ) -> Result<Plan, ChunkError> {
        if size < SMALLEST {
            return Err(ChunkError::Size);
        }
        if key.is_empty() {
            return Err(ChunkError::NoKey);
        }
        if let Some(at) = (1..key.len()).find(|&at| key[..at].contains(&key[at])) {
            return Err(ChunkError::Again(key[at].clone()));
        }
        let find = |name: &str| {
            let fields = schema.fields().iter().enumerate();
            let mut found = fields.filter(|(_, field)| field.name() == name);
            match (found.next(), found.next()) {
                (None, _) => Err(ChunkError::Missing(name.into())),
                (Some((at, _)), None) => Ok(at),
                _ => Err(ChunkError::Twice(name.into())),
            }
        };
        let all = |names: &[String]| {
            let places = names.iter().map(|name| find(name));
            places.collect::<Result<Vec<usize>, _>>()
        };
        let at = find(text)?;
        if !is_text(schema.field(at).data_type()) {
            let kind = match schema.field(at).data_type() {
                kind if kind.is_nested() => "a list or struct".into(),
                kind => kind.to_string(),
            };
            return Err(ChunkError::Type(text.into(), kind));
        }
        let (key_at, keep_at) = (all(key)?, all(keep)?);
        if keep_at.contains(&at) {
            return Err(ChunkError::KeepsText(text.into()));
        }
        let given = |at: &usize| {
            let field = schema.field(*at);
            Field::new(field.name(), field.data_type().clone(), true)
        };
        let mut fields: Vec<Field> = key_at.iter().map(given).collect();
        for name in ADDED {
            let kind = match name {
                "chunk" | "start" => DataType::Int64,
                "chunk_id" => DataType::Utf8,
                _ => DataType::LargeUtf8,
            };
            fields.push(Field::new(name, kind, false));
        }
        fields.extend(keep_at.iter().map(given));
        for (place, field) in fields.iter().enumerate() {
            if fields[..place]
                .iter()
                .any(|other| other.name() == field.name())
            {
                return Err(ChunkError::Same(field.name().clone()));
            }
        }
        Ok(Plan {
            size,
            text: at,
            key: key_at,
            keep: keep_at,
            names: key.to_vec(),
            schema: Arc::new(Schema::new(fields)),
        })
    }

    /// The pieces, cut as the source is read.
    pub fn read(self, source: Box<dyn RecordBatchReader + Send>) -> Chunks {
        Chunks {
            source: Rounds::new(source, ROWS),
            plan: self,
            ready: VecDeque::new(),
            is_done: false,
        }
    }

    fn cut(&self, part: &RecordBatch) -> Result<Vec<RecordBatch>, ChunkError> {
        let mut texts = part.column(self.text).clone();
        while let Some(values) = packed(texts.data_type()) {
            texts = cast(&texts, &values)?;
        }
        let texts = cast(&texts, &DataType::LargeUtf8)?;
        let texts: &LargeStringArray = texts.as_string();
        let keys = self.key.iter();
        let keys = keys.map(|at| lolusom_keydiff::key_text(part.column(*at)));
        let keys = keys.collect::<Result<Vec<_>, _>>()?;
        let keys: Vec<&StringArray> = keys.iter().map(|key| key.as_string()).collect();

        let given = part.project(&[self.key.as_slice(), &self.keep].concat())?;
        let mut batches = Vec::new();
        let mut pieces = Pieces::default();
        for (row, text) in texts.iter().enumerate() {
            let text = text.unwrap_or_default();
            let found = cut(text, self.size);
            if found.is_empty() {
                continue;
            }
            for (key, name) in keys.iter().zip(&self.names) {
                if key.is_null(row) || key.value(row).is_empty() {
                    return Err(ChunkError::Empty(format!("{name:?}")));
                }
            }
            // What comes with each piece can be as large as the document.
            let given = match found.len() {
                1 => 0,
                _ => lolusom_text::bytes_of(&given.slice(row, 1)),
            };
            let mut document = Context::new(&SHA256);
            for key in &keys {
                update(&mut document, key.value(row));
            }
            // How often each piece was there already.
            let mut seen: HashMap<&str, u64, FixedState> = HashMap::default();
            for (number, piece) in found.into_iter().enumerate() {
                let text = &text[piece.bytes];
                let before = seen.entry(text).or_default();
                let mut id = document.clone();
                update(&mut id, text);
                id.update(&before.to_le_bytes());
                *before += 1;
                pieces.add(row, number, id.finish().as_ref(), piece.start, text);
                pieces.bytes += given;
                if pieces.bytes > BATCH {
                    batches.push(self.batch(part, std::mem::take(&mut pieces))?);
                }
            }
        }
        if !pieces.rows.is_empty() {
            batches.push(self.batch(part, pieces)?);
        }
        Ok(batches)
    }

    fn batch(&self, part: &RecordBatch, mut pieces: Pieces) -> Result<RecordBatch, ArrowError> {
        let rows = UInt32Array::from(pieces.rows);
        let given = |at: &usize| take(part.column(*at), &rows, None);
        let mut columns: Vec<ArrayRef> = self.key.iter().map(given).collect::<Result<_, _>>()?;
        columns.push(Arc::new(Int64Array::from(pieces.numbers)));
        columns.push(Arc::new(pieces.ids.finish()));
        columns.push(Arc::new(Int64Array::from(pieces.starts)));
        columns.push(Arc::new(pieces.texts.finish()));
        for at in &self.keep {
            columns.push(given(at)?);
        }
        RecordBatch::try_new(self.schema.clone(), columns)
    }
}

/// Each part with its length, so that `a` and `bc` are not `ab` and `c`.
fn update(id: &mut Context, part: &str) {
    id.update(&(part.len() as u64).to_le_bytes());
    id.update(part.as_bytes());
}

fn is_text(data_type: &DataType) -> bool {
    match packed(data_type) {
        Some(values) => is_text(&values),
        None => matches!(
            data_type,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null
        ),
    }
}

/// The type of the values, if each is there only once.
fn packed(data_type: &DataType) -> Option<DataType> {
    match data_type {
        DataType::Dictionary(_, values) => Some(values.as_ref().clone()),
        DataType::RunEndEncoded(_, values) => Some(values.data_type().clone()),
        _ => None,
    }
}

/// The columns of a batch of pieces.
#[derive(Default)]
struct Pieces {
    /// Of the documents.
    rows: Vec<u32>,
    numbers: Vec<i64>,
    ids: StringBuilder,
    starts: Vec<i64>,
    texts: LargeStringBuilder,
    bytes: usize,
}

impl Pieces {
    fn add(&mut self, row: usize, number: usize, hash: &[u8], start: usize, text: &str) {
        self.rows.push(row as u32);
        self.numbers.push(number as i64);
        let mut id = String::with_capacity(32);
        for byte in &hash[..16] {
            write!(id, "{byte:02x}").expect("writing to text works");
        }
        self.ids.append_value(id);
        self.starts.push(start as i64);
        self.texts.append_value(text);
        self.bytes += text.len();
    }
}

/// The pieces of all documents, in order. After an error there are no more.
pub struct Chunks {
    source: Rounds,
    plan: Plan,
    ready: VecDeque<RecordBatch>,
    is_done: bool,
}

impl Chunks {
    fn fill(&mut self) -> Result<(), ChunkError> {
        while self.ready.is_empty() && !self.is_done {
            let round = self.source.take()?;
            self.is_done = round.is_empty();
            let plan = &self.plan;
            for pieces in self.source.work(&round, |part| plan.cut(part)) {
                self.ready
                    .extend(pieces.unwrap_or(Err(ChunkError::Panicked))?);
            }
        }
        Ok(())
    }
}

impl Iterator for Chunks {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        // Python would end if a panic came out here.
        let filled = std::panic::AssertUnwindSafe(|| self.fill());
        let filled = std::panic::catch_unwind(filled);
        match filled.unwrap_or(Err(ChunkError::Unreadable)) {
            Ok(()) => self.ready.pop_front().map(Ok),
            Err(error) => {
                self.is_done = true;
                self.ready.clear();
                Some(Err(match error {
                    ChunkError::Arrow(error) => error,
                    error => ArrowError::ComputeError(error.to_string()),
                }))
            }
        }
    }
}

impl RecordBatchReader for Chunks {
    fn schema(&self) -> SchemaRef {
        self.plan.schema.clone()
    }
}
