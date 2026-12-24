//! Tells whether any value comes more than once, when there are too many to keep them all.
//!
//! Keeps the 64-bit hash of every value, but only until the first repeat is found: most columns
//! repeat something soon, so only those that may be a key take memory, at 8 bytes per value.
//!
//! Values that come in order, as the numbers of a key often do, are kept as [`Ordered`] instead,
//! which takes much less. If none of those overlap, there is no repeat. If some do, their hashes
//! are worked out after all.

use crate::ordered::{Ordered, Place, are_apart};

/// The hashes are kept in groups, by their first bits, so that only a little is sorted at a time.
const GROUPS: usize = 256;

/// Hashes in one block. A group grows by whole blocks, so that nothing has to move.
const BLOCK: usize = 512;

/// From this many hashes on, the last check is shared by all cores.
const MANY: usize = 1 << 20;

pub enum Once {
    /// No value has been found twice so far.
    SoFar(Hashes),
    /// Some value was seen more than once.
    Repeated,
    /// There were more values than may be kept, and no repeat was found among those that were.
    TooMany,
}

pub struct Hashes {
    groups: Vec<Group>,
    count: usize,
    /// Values that are not among the hashes.
    ordered: Vec<Ordered>,
    /// The room those take, in hashes.
    room: usize,
    most: usize,
}

#[derive(Default)]
struct Group {
    /// All full but the last, until parts are put together.
    blocks: Vec<Vec<u64>>,
}

impl Once {
    /// Keeps the hashes of at most `most` values, or as much in another form.
    pub fn new(most: usize) -> Self {
        Once::SoFar(Hashes {
            groups: (0..GROUPS).map(|_| Group::default()).collect(),
            count: 0,
            ordered: Vec::new(),
            room: 0,
            most,
        })
    }

    /// Whether there is still something to find out.
    pub fn is_open(&self) -> bool {
        matches!(self, Once::SoFar(_))
    }

    /// Adds values that are in order, instead of the hash of each.
    pub fn add_ordered(&mut self, values: Ordered) {
        let Once::SoFar(hashes) = self else {
            return;
        };
        hashes.room += values.room();
        if hashes.count + hashes.room > hashes.most {
            *self = Once::TooMany;
            return;
        }
        hashes.ordered.push(values);
    }

    /// Stops if there are more than `enough` hashes: for when there will be too many in the end.
    pub fn give_up_past(&mut self, enough: usize) {
        if let Once::SoFar(hashes) = self
            && hashes.count > enough
        {
            *self = if hashes.has_repeat() {
                Once::Repeated
            } else {
                Once::TooMany
            };
        }
    }

    /// Adds a value by its hash, which must have all its bits well mixed.
    pub fn add(&mut self, hash: u64) {
        let Once::SoFar(hashes) = self else {
            return;
        };
        if hashes.count + hashes.room >= hashes.most {
            *self = Once::TooMany;
            return;
        }
        hashes.count += 1;
        let group = &mut hashes.groups[(hash >> 56) as usize];
        match group.blocks.last_mut() {
            Some(block) if block.len() < BLOCK => block.push(hash),
            _ => {
                // Looked through at 1, 4, 16 blocks and so on, so that a repeat is found early on.
                let blocks = group.blocks.len();
                let look = blocks.is_power_of_two() && blocks.trailing_zeros() % 2 == 0;
                if look && group.has_repeat(&mut Vec::new()) {
                    *self = Once::Repeated;
                    return;
                }
                let mut block = Vec::with_capacity(BLOCK);
                block.push(hash);
                group.blocks.push(block);
            }
        }
    }

    /// Takes in what another part of the same column has seen, whatever the number of values.
    pub fn merge(&mut self, other: Self) {
        match (&mut *self, other) {
            (Once::Repeated, _) | (_, Once::Repeated) => *self = Once::Repeated,
            (Once::TooMany, _) | (_, Once::TooMany) => *self = Once::TooMany,
            (Once::SoFar(hashes), Once::SoFar(others)) => {
                hashes.count += others.count;
                hashes.ordered.extend(others.ordered);
                hashes.room += others.room;
                hashes.most = hashes.most.saturating_add(others.most);
                for (group, mut other) in hashes.groups.iter_mut().zip(others.groups) {
                    group.blocks.append(&mut other.blocks);
                }
            }
        }
    }

    /// How many values there were if each came once. If not, whether one was repeated: `false`
    /// means that it cannot be told. `hash` gives the hash of a value that was in order.
    pub fn finish(mut self, mut hash: impl FnMut(Place) -> u64) -> Result<u64, bool> {
        if let Once::SoFar(hashes) = &mut self {
            let mut ordered = std::mem::take(&mut hashes.ordered);
            let count = ordered.iter().map(|o| o.count).sum::<usize>();
            if hashes.count == 0 && are_apart(&mut ordered) {
                return Ok(count as u64);
            }
            if hashes.count + count > hashes.most {
                return Err(hashes.has_repeat());
            }
            hashes.room = 0;
            for values in ordered {
                values.each(|place| self.add(hash(place)));
                if !self.is_open() {
                    break;
                }
            }
        }
        match self {
            Once::SoFar(hashes) if hashes.has_repeat() => Err(true),
            Once::SoFar(hashes) => Ok(hashes.count as u64),
            Once::Repeated => Err(true),
            Once::TooMany => Err(false),
        }
    }
}

impl Hashes {
    fn has_repeat(&self) -> bool {
        let any = |groups: &[Group]| {
            let mut sorted = Vec::new();
            groups.iter().any(|group| group.has_repeat(&mut sorted))
        };
        if self.count < MANY {
            return any(&self.groups);
        }
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        std::thread::scope(|scope| {
            let shares = self.groups.chunks(GROUPS.div_ceil(cores));
            let threads: Vec<_> = shares
                .map(|share| scope.spawn(move || any(share)))
                .collect();
            // Waits for all of them, whatever the first ones say.
            let found = threads
                .into_iter()
                .map(|t| t.join().expect("does not panic"));
            found.fold(false, |any, found| any | found)
        })
    }
}

impl Group {
    /// Whether two of the hashes are the same. `sorted` is room to work in.
    fn has_repeat(&self, sorted: &mut Vec<u64>) -> bool {
        sorted.clear();
        sorted.extend(self.blocks.iter().flatten());
        sorted.sort_unstable();
        sorted.windows(2).any(|two| two[0] == two[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distinct::hash_of;

    fn seen(most: usize, values: impl IntoIterator<Item = u64>) -> Once {
        let mut once = Once::new(most);
        values.into_iter().for_each(|v| once.add(hash_of(&v)));
        once
    }

    #[test]
    fn finds_one_repeat_wherever_it_is() {
        let n = 600_000;
        assert_eq!(seen(usize::MAX, 0..n).finish(|_| unreachable!()), Ok(n));
        for again in [0, n / 2, n - 1] {
            assert_eq!(
                seen(usize::MAX, (0..n).chain([again])).finish(|_| unreachable!()),
                Err(true)
            );
        }
    }

    #[test]
    fn stops_at_the_most_it_may_keep() {
        assert_eq!(seen(1_000, 0..1_000).finish(|_| unreachable!()), Ok(1_000));
        assert_eq!(seen(1_000, 0..1_001).finish(|_| unreachable!()), Err(false));
    }

    #[test]
    fn parts_put_together_find_a_repeat_between_them() {
        let both = |a: Once, b: Once| {
            let mut a = a;
            a.merge(b);
            a.finish(|_| unreachable!())
        };
        let part = |values| seen(1_000, values);
        assert_eq!(both(part(0..900), part(900..1_800)), Ok(1_800));
        assert_eq!(both(part(0..900), part(899..1_800)), Err(true));
        assert_eq!(both(part(0..900), part(900..5_000)), Err(false));
        assert_eq!(both(part(0..5_000), Once::Repeated), Err(true));
    }

    #[test]
    fn values_in_order_are_checked_against_the_rest() {
        let ordered = |values: std::ops::Range<u64>| {
            let place = |number| Place {
                before: "",
                number,
                digits: 0,
            };
            Ordered::new(values.map(|n| Some(place(n)))).unwrap()
        };
        let finish = |most, parts: &[std::ops::Range<u64>], others: std::ops::Range<u64>| {
            let mut once = seen(most, others);
            parts
                .iter()
                .for_each(|p| once.add_ordered(ordered(p.clone())));
            once.finish(|place| hash_of(&place.number))
        };
        // Far more values than hashes may be kept.
        assert_eq!(finish(100, &[5_000..9_000, 0..5_000], 0..0), Ok(9_000));
        assert_eq!(finish(100, &[0..5_000, 4_999..9_000], 0..0), Err(false));
        assert_eq!(finish(9_999, &[0..5_000, 4_999..9_000], 0..0), Err(true));
        assert_eq!(
            finish(9_999, &[0..500, 500..5_000], 5_000..6_000),
            Ok(6_000)
        );
        assert_eq!(
            finish(9_999, &[0..500, 500..5_000], 4_999..6_000),
            Err(true)
        );
        // No room for them.
        assert_eq!(finish(5, &[0..500, 500..5_000], 0..0), Err(false));
    }

    #[test]
    fn gives_up_when_told_but_not_before_a_last_look() {
        let stop = |mut once: Once| {
            once.give_up_past(100);
            once.finish(|_| unreachable!())
        };
        assert_eq!(stop(seen(1_000, 0..100)), Ok(100));
        assert_eq!(stop(seen(1_000, 0..101)), Err(false));
        assert_eq!(stop(seen(1_000, (0..101).chain([0]))), Err(true));
    }
}
