//! Misra–Gries: finds the most common values of a column in fixed memory.
//!
//! It keeps at most `capacity` counters. A known value adds one to its counter. A new value
//! takes a free counter if there is one; if not, every counter drops by one, and those at
//! zero are freed.
//!
//! So a count can be too low, by at most the number of times all counters dropped, and never
//! too high. In a column where nothing stands out, such as timestamps to the second, that
//! error is larger than any real count and the counters mean nothing.
//! [`FrequentValues::above_error`] therefore gives only the values whose count is above the
//! error: each of those is sure to be more common than every value that has no counter.
//!
//! Dropping every counter by one is only `error += 1` here: each counter holds its count
//! plus the error there was when it began, so its real count is what it holds minus the error.

use std::borrow::Borrow;

use hashbrown::HashTable;

use crate::distinct::{Value, hash_of};

/// Freed texts up to this long are kept for their memory, so a new one need not ask for more.
const REUSE_BYTES: usize = 256;

pub struct FrequentValues<V: Value + ?Sized> {
    capacity: usize,
    counters: HashTable<Counter<V::Owned>>,
    /// How much too low a count can be.
    error: u64,
    /// No counter holds less than this.
    lowest: u64,
    freed: Vec<V::Owned>,
}

struct Counter<O> {
    hash: u64,
    value: O,
    /// The count plus the error at the time the counter began.
    held: u64,
}

impl<V: Value + ?Sized> FrequentValues<V> {
    /// Starts from exact counts, keeping the largest `capacity` of them.
    pub fn from_counts(capacity: usize, mut counts: Vec<(V::Owned, u64)>) -> Self {
        counts.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        // A value left out here is missing at most as many as the largest left out.
        let error = counts.get(capacity).map_or(0, |(_, count)| *count);
        counts.truncate(capacity);
        let mut counters = HashTable::with_capacity(capacity);
        for (value, count) in counts {
            let hash = hash_of::<V>(value.borrow());
            let held = count + error;
            counters.insert_unique(hash, Counter { hash, value, held }, |c| c.hash);
        }
        FrequentValues {
            capacity,
            counters,
            error,
            lowest: error,
            freed: Vec::new(),
        }
    }

    /// Adds `times` of one value. Says whether the value already had a counter.
    pub fn add(&mut self, hash: u64, value: &V, mut times: u64) -> bool {
        if let Some(counter) = self
            .counters
            .find_mut(hash, |c| c.hash == hash && c.value.borrow() == value)
        {
            counter.held += times;
            return true;
        }
        while times > 0 {
            if self.counters.len() < self.capacity {
                let value = match self.freed.pop() {
                    Some(mut reused) => {
                        value.clone_into(&mut reused);
                        reused
                    }
                    None => value.to_owned(),
                };
                let held = self.error + times;
                self.lowest = self.lowest.min(held);
                self.counters
                    .insert_unique(hash, Counter { hash, value, held }, |c| c.hash);
                return false;
            }
            // Drop all counters, by as much as the value has or until one may reach zero.
            let drop = times.min(self.lowest.saturating_sub(self.error).max(1));
            self.error += drop;
            times -= drop;
            if self.error >= self.lowest {
                self.free_counters_at_zero();
            }
        }
        false
    }

    fn free_counters_at_zero(&mut self) {
        let (error, freed) = (self.error, &mut self.freed);
        let mut lowest = u64::MAX;
        self.counters.retain(|counter| {
            if counter.held > error {
                lowest = lowest.min(counter.held);
                return true;
            }
            if let Some(value) = V::reuse(&mut counter.value, REUSE_BYTES) {
                freed.push(value);
            }
            false
        });
        self.lowest = lowest;
    }

    /// Takes in the counters of another part of the same column, for a last result. Says
    /// whether some value had a counter in both.
    ///
    /// A value is missing at most what each part may be missing, so the errors add up. All
    /// the counters are kept, so this can go over the capacity.
    pub fn merge(&mut self, other: Self) -> bool {
        let mut in_both = false;
        self.error += other.error;
        for counter in self.counters.iter_mut() {
            counter.held += other.error;
        }
        self.lowest = self.error;
        for Counter { hash, value, held } in other.counters {
            let count = held - other.error;
            let known = self
                .counters
                .find_mut(hash, |c| c.hash == hash && c.value == value);
            if let Some(counter) = known {
                counter.held += count;
                in_both = true;
            } else {
                let held = self.error + count;
                self.counters
                    .insert_unique(hash, Counter { hash, value, held }, |c| c.hash);
            }
        }
        in_both
    }

    /// The values that are certain to be common, with their counts. Empty if none stands out.
    pub fn above_error(&self) -> Vec<(V::Owned, u64)> {
        self.counters
            .iter()
            .map(|c| (&c.value, c.held - self.error))
            .filter(|(_, count)| *count > self.error)
            .map(|(value, count)| (value.clone(), count))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(frequent: &mut FrequentValues<str>, value: &str) {
        frequent.add(hash_of(value), value, 1);
    }

    fn top(frequent: &FrequentValues<str>) -> Vec<(String, u64)> {
        let mut top = frequent.above_error();
        top.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        top
    }

    #[test]
    fn keeps_exact_counts_while_there_is_room() {
        let mut frequent = FrequentValues::from_counts(10, vec![]);
        for value in ["a", "b", "a", "c", "a", "b"] {
            add(&mut frequent, value);
        }
        assert_eq!(
            top(&frequent),
            [("a".into(), 3), ("b".into(), 2), ("c".into(), 1)]
        );
    }

    #[test]
    fn heavy_values_survive_many_rare_ones() {
        let mut frequent = FrequentValues::from_counts(8, vec![]);
        for i in 0..10_000 {
            add(&mut frequent, "heavy");
            if i % 2 == 0 {
                add(&mut frequent, "medium");
            }
            add(&mut frequent, &format!("rare-{i}"));
        }
        // The rare values have counters too, but none is certain enough to report.
        let top = top(&frequent);
        assert_eq!(top.len(), 2, "{top:?}");
        assert_eq!(top[0].0, "heavy");
        assert_eq!(top[1].0, "medium");
        // Counts are lower bounds, low by at most n / (capacity + 1).
        let n = 10_000 + 5_000 + 10_000;
        assert!(top[0].1 <= 10_000 && top[0].1 >= 10_000 - n / 9);
    }

    #[test]
    fn says_nothing_when_no_value_stands_out() {
        // As in real taxi pickup times: many values, each seen a few times, far apart.
        let mut frequent = FrequentValues::from_counts(8, vec![]);
        for i in 0..30_000 {
            add(&mut frequent, &format!("time-{}", i * 7 % 10_000));
        }
        assert_eq!(top(&frequent), []);
    }

    #[test]
    fn parts_put_together_keep_what_is_certain() {
        let mut parts: Vec<_> = (0..4)
            .map(|_| FrequentValues::from_counts(8, vec![]))
            .collect();
        for i in 0..40_000 {
            let part = &mut parts[i / 100 % 4];
            add(part, &format!("rare-{i}"));
            if i % 2 == 0 {
                add(part, "heavy");
            }
        }
        // One that a single part saw, and too few times to stand out in the whole.
        (0..9_000).for_each(|_| add(&mut parts[3], "local"));
        let mut whole = parts.remove(0);
        assert!(parts.into_iter().all(|p| whole.merge(p)));
        let top = top(&whole);
        assert_eq!(top[0].0, "heavy");
        let n = 40_000 + 20_000 + 9_000;
        assert!(whole.error <= n / 9);
        assert!(top[0].1 <= 20_000 && top[0].1 >= 20_000 - whole.error);
        assert!(top.iter().all(|(value, _)| !value.starts_with("rare")));
    }

    #[test]
    fn adding_a_run_is_the_same_as_adding_one_by_one() {
        let start: Vec<(u64, u64)> = (0..6).map(|i| (i, i % 3 + 1)).collect();
        let mut runs = FrequentValues::<u64>::from_counts(4, start.clone());
        let mut single = FrequentValues::<u64>::from_counts(4, start);
        let all = |frequent: &FrequentValues<u64>| {
            let counters = frequent.counters.iter();
            let mut all: Vec<_> = counters.map(|c| (c.value, c.held)).collect();
            all.sort_unstable();
            (frequent.error, all)
        };
        for i in 0..2_000u64 {
            let (value, times) = (i * i % 13, i % 5 + 1);
            runs.add(hash_of(&value), &value, times);
            for _ in 0..times {
                single.add(hash_of(&value), &value, 1);
            }
            assert_eq!(all(&runs), all(&single));
        }
    }
}
