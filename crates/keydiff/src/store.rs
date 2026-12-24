//! Holds the keys of one side, in memory while they fit and in a temporary file beyond that.
//!
//! Keys are split into [`PARTITIONS`] groups by their hash. Equal keys have equal hashes, so
//! a key is in the same group on both sides, and each group can be compared on its own. Only
//! the groups being compared need to be in memory, not all the keys.
//!
//! A group is a list of blocks, and a block is records packed one after another:
//!
//! ```text
//! | key length: u32 | day: i32 | key bytes | key length: u32 | ...
//! ```
//!
//! Packing keys this way avoids a separate piece of memory for each key, which would cost
//! more than the keys themselves. When the full blocks outgrow the budget they are written
//! to the temporary file, which the system deletes when the store is dropped.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::Mutex;

/// Number of groups. With this many, a group of a billion keys' worth of data is still small.
pub(crate) const PARTITIONS: usize = 256;

/// Size of a full block. A key longer than this gets a block of its own.
const BLOCK: usize = 64 * 1024;

/// Bytes before the key in each record: its length and its day.
const HEADER: usize = 8;

/// The day of a key without one. No real date is this far back.
pub(crate) const NO_DAY: i32 = i32::MIN;

#[derive(Debug)]
pub(crate) struct Store {
    partitions: Vec<Partition>,
    /// Most bytes of full blocks to hold in memory.
    budget: usize,
    /// Bytes of full blocks in memory now.
    held: usize,
    spill: Option<Spill>,
}

#[derive(Debug, Default)]
struct Partition {
    /// The block being filled.
    current: Vec<u8>,
    /// Full blocks still in memory.
    full: Vec<Vec<u8>>,
    /// Full blocks in the temporary file: where each starts, and its length.
    spilled: Vec<(u64, usize)>,
}

#[derive(Debug)]
struct Spill {
    /// Behind a lock because threads comparing different groups read the same file.
    file: Mutex<File>,
    length: u64,
}

impl Store {
    pub(crate) fn new(budget: usize) -> Self {
        Store {
            partitions: (0..PARTITIONS).map(|_| Partition::default()).collect(),
            budget,
            held: 0,
            spill: None,
        }
    }

    pub(crate) fn push(&mut self, key: &[u8], day: i32) -> io::Result<()> {
        self.push_by(hash(key), key, day)
    }

    /// Like [`Store::push`], for a record with more in it than the key: the group is that of
    /// the key's hash.
    pub(crate) fn push_by(&mut self, hash: u64, key: &[u8], day: i32) -> io::Result<()> {
        let partition = &mut self.partitions[partition_of(hash)];
        let size = HEADER + key.len();
        if !partition.current.is_empty() && partition.current.len() + size > BLOCK {
            // One block has filled up, so more will: give the next its full size at once.
            let next = Vec::with_capacity(BLOCK.max(size));
            let block = std::mem::replace(&mut partition.current, next);
            self.held += block.len();
            partition.full.push(block);
        }
        let length = u32::try_from(key.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "a key is over 4 GiB"))?;
        partition.current.extend_from_slice(&length.to_le_bytes());
        partition.current.extend_from_slice(&day.to_le_bytes());
        partition.current.extend_from_slice(key);

        if self.held > self.budget {
            self.spill()?;
        }
        Ok(())
    }

    /// Moves every full block to the temporary file.
    fn spill(&mut self) -> io::Result<()> {
        let spill = match &mut self.spill {
            Some(spill) => spill,
            none => none.insert(Spill {
                file: Mutex::new(tempfile::tempfile()?),
                length: 0,
            }),
        };
        let file = spill.file.get_mut().expect("no thread panicked");
        for partition in &mut self.partitions {
            for block in partition.full.drain(..) {
                file.write_all(&block)?;
                partition.spilled.push((spill.length, block.len()));
                spill.length += block.len() as u64;
            }
        }
        self.held = 0;
        Ok(())
    }

    /// Bytes written to the temporary file so far.
    pub(crate) fn spilled_bytes(&self) -> u64 {
        self.spill.as_ref().map_or(0, |spill| spill.length)
    }

    /// Calls `f` with each key and day of one group. Reads one block at a time.
    pub(crate) fn for_each(
        &self,
        partition: usize,
        mut f: impl FnMut(&[u8], i32),
    ) -> io::Result<()> {
        let partition = &self.partitions[partition];
        if let Some(spill) = &self.spill {
            let mut block = Vec::new();
            for &(start, length) in &partition.spilled {
                block.resize(length, 0);
                {
                    let mut file = spill.file.lock().expect("no thread panicked");
                    file.seek(SeekFrom::Start(start))?;
                    file.read_exact(&mut block)?;
                }
                for_each_record(&block, &mut f);
            }
        }
        for block in &partition.full {
            for_each_record(block, &mut f);
        }
        for_each_record(&partition.current, &mut f);
        Ok(())
    }
}

fn for_each_record(mut block: &[u8], f: &mut impl FnMut(&[u8], i32)) {
    while let Some((length, rest)) = block.split_first_chunk::<4>() {
        let (day, rest) = rest.split_first_chunk::<4>().expect("a whole record");
        let (key, rest) = rest.split_at(u32::from_le_bytes(*length) as usize);
        f(key, i32::from_le_bytes(*day));
        block = rest;
    }
}

/// The same for equal keys, on both sides.
pub(crate) fn hash(key: &[u8]) -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = foldhash::quality::FixedState::default().build_hasher();
    hasher.write(key);
    hasher.finish()
}

/// Uses bits from the middle of the hash: the hash table that compares a group uses the top
/// and bottom ones, which must still differ between the keys of one group.
fn partition_of(hash: u64) -> usize {
    (hash >> 40) as usize % PARTITIONS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything in the store, sorted.
    fn contents(store: &Store) -> Vec<(Vec<u8>, i32)> {
        let mut all = Vec::new();
        for partition in 0..PARTITIONS {
            store
                .for_each(partition, |key, day| all.push((key.to_vec(), day)))
                .unwrap();
        }
        all.sort();
        all
    }

    #[test]
    fn gives_back_every_key_with_and_without_spilling() {
        let mut expected: Vec<(Vec<u8>, i32)> = (0..200_000)
            .map(|i| (format!("key-{i}").into_bytes(), i))
            .collect();
        // An empty key, and one longer than a block.
        expected.push((Vec::new(), NO_DAY));
        expected.push((vec![b'x'; BLOCK * 2], 7));

        for (budget, spills) in [(usize::MAX, false), (0, true)] {
            let mut store = Store::new(budget);
            for (key, day) in &expected {
                store.push(key, *day).unwrap();
            }
            assert_eq!(store.spilled_bytes() > 0, spills);
            let mut sorted = expected.clone();
            sorted.sort();
            assert!(contents(&store) == sorted, "budget {budget}");
        }
    }

    #[test]
    fn groups_are_about_the_same_size() {
        let mut sizes = vec![0; PARTITIONS];
        for i in 0..256_000 {
            sizes[partition_of(hash(format!("ORD-{i:010}").as_bytes()))] += 1;
        }
        // 1000 each on average.
        assert!(sizes.iter().all(|&n| (800..1200).contains(&n)), "{sizes:?}");
    }
}
