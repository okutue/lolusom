//! Which texts occur on only a few rows.

use std::collections::HashSet;
use std::hash::BuildHasher;

use arrow::array::RecordBatchReader;
use arrow::compute::cast;
use arrow::datatypes::DataType;
use foldhash::fast::FixedState;
use hashbrown::HashMap;

use crate::MaskError;
use crate::columns::Texts;
use crate::value::plain;

/// What such a text becomes.
pub const RARE: &str = "~rare~";

/// On fewer rows than this, a value is rare.
const FEW: u8 = 5;

/// More different values than this are not a column with a few rare ones. They take about 300 MiB.
const MOST: usize = 10_000_000;

/// How often each text of a column occurs, up to [`FEW`].
#[derive(Default)]
pub struct Seen(HashMap<u64, u8, FixedState>);

impl Seen {
    pub fn is_rare(&self, text: &str) -> bool {
        let plain = plain(text);
        // One that was not there the first time is as rare as can be.
        !plain.is_empty() && self.0.get(&hash(&plain)).is_none_or(|&rows| rows < FEW)
    }
}

/// How `relate` sees a text, so that `Acme` and `ACME ` count together.
fn hash(plain: &str) -> u64 {
    FixedState::default().hash_one(plain)
}

/// The counts of some columns, and the number of rows.
pub struct Counts {
    pub(crate) columns: Vec<(String, Seen)>,
    pub(crate) rows: u64,
}

/// Counts the texts in these columns.
pub fn count(reader: impl RecordBatchReader, names: &[String]) -> Result<Counts, MaskError> {
    count_up_to(reader, names, MOST)
}

pub(crate) fn count_up_to(
    reader: impl RecordBatchReader,
    names: &[String],
    most: usize,
) -> Result<Counts, MaskError> {
    let schema = reader.schema();
    let wanted: HashSet<&String> = names.iter().collect();
    let mut columns = Vec::new();
    for (at, field) in schema.fields().iter().enumerate() {
        if wanted.contains(field.name()) {
            columns.push((at, Seen::default()));
        }
    }
    let mut rows = 0;
    for batch in reader {
        let batch = batch?;
        rows += batch.num_rows() as u64;
        for (at, seen) in &mut columns {
            // As text, whatever it is kept in.
            let text = cast(batch.column(*at), &DataType::LargeUtf8)?;
            let text = Texts::of(&text).expect("it was made text");
            for text in (0..batch.num_rows()).filter_map(|i| text.get(i)) {
                let rows = seen.0.entry(hash(&plain(text))).or_default();
                *rows = rows.saturating_add(1).min(FEW);
            }
            if seen.0.len() > most {
                let name = schema.field(*at).name().clone();
                let problem = format!(
                    "has more than {} million different values, too many to look for rare ones",
                    most / 1_000_000
                );
                return Err(MaskError::Column(name, problem));
            }
        }
    }
    let columns = columns
        .into_iter()
        .map(|(at, seen)| (schema.field(at).name().clone(), seen));
    Ok(Counts {
        columns: columns.collect(),
        rows,
    })
}
