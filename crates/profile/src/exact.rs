//! Counts the distinct values of one column exactly, however many there are: with the
//! fingerprints of [`crate::key`], in limited memory and then in a temporary file.

use std::io;

use crate::key::{MAX_THREADS, Print, Seen, are_all_apart, count_distinct, expand};
use crate::ordered::{Ordered, Place};

/// Fingerprints in a full block. There can be many columns, so fewer than for one key.
const BLOCK: usize = 256;

/// A value that can be known by a fingerprint.
pub trait Printed {
    type Print: Print;
    fn print(&self) -> Self::Print;
    /// The fingerprint of the value that has this place. `room` is to work in.
    fn print_at(place: Place, room: &mut String) -> Self::Print;
}

pub struct Exact<P> {
    /// One for each part of the column.
    seen: Vec<Seen<P>>,
    /// How many values there were, repeats included.
    values: u64,
    failed: Option<io::Error>,
}

impl<P: Print> Exact<P> {
    /// With at most about `budget` bytes in memory.
    pub fn new(budget: usize) -> Self {
        Exact {
            seen: vec![Seen::new(budget, BLOCK, true)],
            values: 0,
            failed: None,
        }
    }

    pub fn add(&mut self, print: P, times: u64) {
        self.values += times;
        if self.failed.is_none() {
            self.failed = self.seen[0].add(print).err();
        }
    }

    pub fn add_ordered(&mut self, values: Ordered) {
        self.values += values.count as u64;
        self.seen[0].ordered.push(values);
    }

    pub fn merge(&mut self, other: Self) {
        self.seen.extend(other.seen);
        self.values += other.values;
        self.failed = self.failed.take().or(other.failed);
    }

    /// What went wrong with the temporary file, if anything did.
    pub fn check(&mut self) -> io::Result<()> {
        self.failed.take().map_or(Ok(()), Err)
    }

    /// How many different values there were, and whether any came more than once.
    pub fn finish(
        mut self,
        print_at: impl Fn(Place, &mut String) -> P + Sync,
    ) -> io::Result<(u64, bool)> {
        self.check()?;
        let mut ordered: Vec<_> = self
            .seen
            .iter_mut()
            .flat_map(|s| s.ordered.drain(..))
            .collect();
        let distinct = if are_all_apart(&self.seen, &mut ordered) {
            ordered.iter().map(|o| o.count as u64).sum()
        } else {
            expand(ordered, &mut self.seen, print_at)?;
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            count_distinct(&self.seen, cores.min(MAX_THREADS))?
        };
        Ok((distinct, distinct < self.values))
    }
}
