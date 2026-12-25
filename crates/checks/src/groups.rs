//! Puts the rows of a source in groups by their key, with several threads and in bounded memory.

use std::io;
use std::sync::OnceLock;

use arrow::array::{LargeStringArray, RecordBatch, RecordBatchReader};

use crate::CheckError;
use crate::names::as_text;
use crate::spill::Spill;

/// So many that each can be finished by itself, in memory.
pub const GROUPS: usize = 256;

/// Rows that are made ready in one go, and how many such parts are looked at together: fewer if there are many
/// columns, as each value takes 8 bytes until it is put in its group.
const ROWS: usize = 8192;
const TOGETHER: usize = 128;
const VALUES: usize = 8_000_000;
const MOST_THREADS: usize = 8;

/// What is kept of the keys of one group.
pub trait Group: Default + Send {
    /// About what it takes in memory.
    fn size(&self) -> usize;
    /// Puts it in the file, and is empty then.
    fn spill(&mut self, spill: &mut Spill) -> io::Result<()>;
}

/// Rows, made ready by one thread for all.
pub trait Ready: Send + Sync {
    type Group: Group;
    /// The group of a row. None if it is to be left out.
    fn group(&self, row: usize) -> Option<usize>;
    fn add(&self, row: usize, group: &mut Self::Group) -> Result<(), String>;
}

/// The columns of a key as text, which are only made if a key is new.
pub struct Texts {
    batch: RecordBatch,
    columns: Vec<usize>,
    made: OnceLock<Result<Vec<LargeStringArray>, String>>,
}

impl Texts {
    pub fn new(batch: RecordBatch, columns: &[usize]) -> Self {
        Texts {
            batch,
            columns: columns.to_vec(),
            made: OnceLock::new(),
        }
    }

    pub fn get(&self) -> Result<&[LargeStringArray], String> {
        let made = self.made.get_or_init(|| {
            let columns = self
                .columns
                .iter()
                .map(|&at| as_text(self.batch.column(at)));
            columns
                .collect::<Result<_, _>>()
                .map_err(|error| error.to_string())
        });
        made.as_deref().map_err(String::clone)
    }
}

/// All rows of a source.
pub struct Read<G> {
    pub rows: u64,
    /// Those that were left out.
    pub empty: u64,
    pub groups: Vec<G>,
    pub spill: Spill,
}

/// Reads all rows, of which this many columns are looked at. Past about `budget` bytes, the groups go to a
/// temporary file.
pub fn read<R: Ready>(
    reader: &mut impl RecordBatchReader,
    columns: usize,
    budget: usize,
    make: impl Fn(RecordBatch) -> Result<R, CheckError> + Sync,
) -> Result<Read<R::Group>, CheckError> {
    let mut all = Read {
        rows: 0,
        empty: 0,
        groups: (0..GROUPS).map(|_| R::Group::default()).collect(),
        spill: Spill::default(),
    };
    let make = &make;
    let size = (VALUES / 8 / columns.max(1)).clamp(64, ROWS);
    let together = (VALUES / size / columns.max(1)).clamp(8, TOGETHER);
    loop {
        // A table from Python can be one large batch, and files give small ones.
        let mut parts = Vec::with_capacity(together);
        while parts.len() < together
            && let Some(batch) = reader.next().transpose()?
        {
            let starts = (0..batch.num_rows()).step_by(size);
            parts
                .extend(starts.map(|start| batch.slice(start, size.min(batch.num_rows() - start))));
        }
        if parts.is_empty() {
            return Ok(all);
        }
        for parts in parts.chunks(together) {
            let work = |parts: &[RecordBatch]| {
                let made = parts
                    .iter()
                    .map(|part| Ok((part.num_rows(), make(part.clone())?)));
                made.collect::<Result<Vec<_>, CheckError>>()
            };
            let each = parts.len().div_ceil(threads());
            let ready = in_threads(parts.chunks(each).map(|part| move || work(part)))?;
            let ready: Vec<(usize, R)> = ready.into_iter().flatten().collect();
            for (rows, part) in &ready {
                all.rows += *rows as u64;
                all.empty += (0..*rows).filter(|&row| part.group(row).is_none()).count() as u64;
            }
            add(&ready, &mut all.groups)?;
            if all.groups.iter().map(Group::size).sum::<usize>() > budget {
                let mut groups = all.groups.iter_mut();
                groups.try_for_each(|group| group.spill(&mut all.spill))?;
            }
        }
    }
}

/// Each thread has groups of its own, and takes the rows of those.
fn add<R: Ready>(ready: &[(usize, R)], groups: &mut [R::Group]) -> Result<(), CheckError> {
    let each = GROUPS.div_ceil(threads());
    let work = |mine: usize, groups: &mut [R::Group]| {
        for (rows, part) in ready {
            for row in 0..*rows {
                if let Some(group) = part.group(row)
                    && group / each == mine
                {
                    let added = part.add(row, &mut groups[group % each]);
                    added.map_err(CheckError::Other)?;
                }
            }
        }
        Ok(())
    };
    let parts = groups.chunks_mut(each).enumerate();
    in_threads(parts.map(|(mine, groups)| move || work(mine, groups))).map(|_| ())
}

/// Runs this for each group, with several threads. The results are in the order of the groups.
pub fn for_groups<T: Send>(
    work: impl Fn(usize) -> Result<T, CheckError> + Sync,
) -> Result<Vec<T>, CheckError> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let share = || {
        let mut done = Vec::new();
        loop {
            let group = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if group >= GROUPS {
                return Ok(done);
            }
            done.push((group, work(group)?));
        }
    };
    let all = in_threads((0..threads()).map(|_| share))?;
    let mut all: Vec<_> = all.into_iter().flatten().collect();
    all.sort_unstable_by_key(|(group, _)| *group);
    Ok(all.into_iter().map(|(_, result)| result).collect())
}

fn threads() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    cores.min(MOST_THREADS)
}

/// Does all of this at the same time, each on a thread.
fn in_threads<T: Send>(
    all: impl Iterator<Item = impl FnOnce() -> Result<T, CheckError> + Send>,
) -> Result<Vec<T>, CheckError> {
    std::thread::scope(|scope| {
        let threads: Vec<_> = all.map(|work| scope.spawn(work)).collect();
        let joined = threads.into_iter().map(|thread| {
            thread
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        });
        // Waits for all, also after an error.
        joined.collect::<Vec<_>>().into_iter().collect()
    })
}
