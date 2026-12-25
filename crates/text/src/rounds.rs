//! Rows of a source, worked on by several threads and given on in order, in bounded memory.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};

use arrow::array::{RecordBatch, RecordBatchReader};
use arrow::error::ArrowError;

use crate::parts::{bytes_of, parts};

/// What one thread takes in one go, and how many such parts there are for each thread in a round.
const PART: usize = 4 << 20;
const PER_THREAD: usize = 4;
const MOST_THREADS: usize = 16;

/// Takes parts of a source, a round of them at a time.
pub struct Rounds {
    source: Box<dyn RecordBatchReader + Send>,
    /// Of a batch that was too large for the last round.
    left: VecDeque<RecordBatch>,
    is_done: bool,
    /// Rows in a part, at most.
    rows: usize,
    threads: usize,
}

impl Rounds {
    pub fn new(source: Box<dyn RecordBatchReader + Send>, rows: usize) -> Rounds {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        Rounds {
            source,
            left: VecDeque::new(),
            is_done: false,
            rows,
            threads: cores.min(MOST_THREADS),
        }
    }

    /// The next parts, with about [`PART`] bytes for each thread. None at the end of the source.
    pub fn take(&mut self) -> Result<Vec<RecordBatch>, ArrowError> {
        let mut round = Vec::new();
        let mut bytes = 0;
        while round.len() < self.threads * PER_THREAD && bytes < self.threads * PART {
            if let Some(part) = self.left.pop_front() {
                bytes += bytes_of(&part);
                round.push(part);
                continue;
            }
            if self.is_done {
                break;
            }
            match self.source.next().transpose()? {
                Some(batch) => self.left.extend(parts(&batch, self.rows, PART)),
                None => self.is_done = true,
            }
        }
        Ok(round)
    }

    /// Does this for each part, by several threads. The results are in the order of the parts. `None` stands for
    /// a panic.
    pub fn work<T: Send>(
        &self,
        round: &[RecordBatch],
        work: impl Fn(&RecordBatch) -> T + Sync,
    ) -> Vec<Option<T>> {
        let work = |part| catch_unwind(AssertUnwindSafe(|| work(part))).ok();
        if round.len() < 2 {
            return round.iter().map(work).collect();
        }
        // Each takes the next one that is left: they are not all as much work.
        let next = std::sync::atomic::AtomicUsize::new(0);
        let share = || {
            let mut done = Vec::new();
            loop {
                let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(part) = round.get(at) else {
                    return done;
                };
                done.push((at, work(part)));
            }
        };
        let mut all: Vec<Option<T>> = round.iter().map(|_| None).collect();
        std::thread::scope(|scope| {
            let threads = 0..self.threads.min(round.len());
            let threads: Vec<_> = threads.map(|_| scope.spawn(share)).collect();
            for thread in threads {
                for (at, result) in thread.join().unwrap_or_default() {
                    all[at] = result;
                }
            }
        });
        all
    }
}
