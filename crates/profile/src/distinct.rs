//! The distinct values of one column: exact counts first, estimates past a limit.

use std::borrow::Borrow;
use std::hash::{BuildHasher, Hash};
use std::io;

use foldhash::quality::FixedState;
use hashbrown::HashTable;

use crate::exact::{Exact, Printed};
use crate::frequent::FrequentValues;
use crate::hll::HyperLogLog;
use crate::key::{Print, hash};
use crate::once::Once;
use crate::ordered::{Ordered, Place, place_of_text};

/// Counters kept for the most common values once a column switches to estimates.
const FREQUENT_CAPACITY: usize = 1024;

/// How many values to put in one [`Ordered`] when switching to estimates.
const IN_ORDER: usize = 8192;

/// A value that can be counted: text, or a number as it is.
pub trait Value: Printed + Hash + Eq + ToOwned<Owned: Ord + Clone + Send> {
    /// Bytes it takes to keep one.
    fn bytes(&self) -> usize;

    /// Takes over the memory of a value no longer needed, if it has any and no more than `most`.
    fn reuse(old: &mut Self::Owned, most: usize) -> Option<Self::Owned>;

    /// This value as a number, if it can be one.
    fn place(&self) -> Option<Place<'_>>;

    /// The hash of the value that has this place. `room` is to work in.
    fn hash_at(place: Place, room: &mut String) -> u64;
}

impl Value for str {
    fn bytes(&self) -> usize {
        self.len()
    }

    fn reuse(old: &mut String, most: usize) -> Option<String> {
        (old.capacity() <= most).then(|| std::mem::take(old))
    }

    fn place(&self) -> Option<Place<'_>> {
        place_of_text(self)
    }

    fn hash_at(place: Place, room: &mut String) -> u64 {
        place.write(room);
        hash_of(room.as_str())
    }
}

impl Printed for str {
    type Print = u128;

    fn print(&self) -> u128 {
        u128::of(hash(self.as_bytes()))
    }

    fn print_at(place: Place, room: &mut String) -> u128 {
        place.write(room);
        room.as_str().print()
    }
}

impl Printed for i128 {
    type Print = u128;

    fn print(&self) -> u128 {
        u128::of(hash(self))
    }

    fn print_at(place: Place, _: &mut String) -> u128 {
        (i128::from(place.number) + i128::from(i64::MIN)).print()
    }
}

/// Numbers of up to 64 bits are their own fingerprint: the number of their place, which goes
/// round for those of `u64` that have none.
macro_rules! own_prints {
    ($($t:ty),*) => {$(
        impl Printed for $t {
            type Print = u64;

            fn print(&self) -> u64 {
                (*self as u64).wrapping_add(1 << 63)
            }

            fn print_at(place: Place, _: &mut String) -> u64 {
                place.number
            }
        }
    )*};
}
own_prints!(i8, i16, i32, i64, u8, u16, u32, u64);

macro_rules! plain_values {
    ($($t:ty),*) => {$(
        impl Value for $t {
            fn bytes(&self) -> usize {
                size_of::<$t>()
            }

            fn reuse(_: &mut $t, _: usize) -> Option<$t> {
                None
            }

            fn place(&self) -> Option<Place<'_>> {
                // Counted from the smallest number of 64 bits, so that negative ones come first.
                let number = i128::from(*self).checked_sub(i64::MIN.into())?;
                Some(Place {
                    before: "",
                    number: number.try_into().ok()?,
                    digits: 0,
                })
            }

            fn hash_at(place: Place, _: &mut String) -> u64 {
                let number = i128::from(place.number) + i128::from(i64::MIN);
                hash_of(&<$t>::try_from(number).expect("it was one of these"))
            }
        }
    )*};
}
plain_values!(i8, i16, i32, i64, u8, u16, u32, u64, i128);

/// The same value always has the same hash, so the same data gives the same estimates.
pub fn hash_of<V: Value + ?Sized>(value: &V) -> u64 {
    FixedState::with_seed(0).hash_one(value)
}

pub enum Distinct<V: Value + ?Sized> {
    Exact(ExactCounts<V>),
    Estimated {
        hll: HyperLogLog,
        frequent: FrequentValues<V>,
        /// Whether some value came more than once.
        once: Once,
        /// Counts them all, if that was asked for. Then there is nothing left for `once` to do.
        exact: Option<Exact<V::Print>>,
        /// Whether `once` or `exact` already has the values of this array.
        in_order: bool,
    },
}

/// What to keep of the values once they are only estimated.
#[derive(Debug, Clone, Copy)]
pub struct Checks {
    /// How many values to check for repeats.
    pub unique_limit: usize,
    /// Bytes of memory to count the distinct values with exactly, if that is wanted.
    pub exact: Option<usize>,
}

impl Checks {
    fn once(&self) -> Once {
        match self.exact {
            None => Once::new(self.unique_limit),
            Some(_) => Once::TooMany,
        }
    }
}

pub struct ExactCounts<V: Value + ?Sized> {
    counts: HashTable<(V::Owned, u64)>,
    /// The bytes of all the values together.
    bytes: usize,
}

impl<V: Value + ?Sized> Distinct<V> {
    pub fn new() -> Self {
        Distinct::Exact(ExactCounts {
            counts: HashTable::new(),
            bytes: 0,
        })
    }

    /// Starts with estimates, for a part of a column that has too many values to keep.
    pub fn estimated(checks: Checks) -> Self {
        Distinct::Estimated {
            hll: HyperLogLog::new(),
            frequent: FrequentValues::from_counts(FREQUENT_CAPACITY, Vec::new()),
            once: checks.once(),
            exact: checks.exact.map(Exact::new),
            in_order: false,
        }
    }

    /// Takes in the estimates of another part of the same column. Both must be estimates.
    pub fn merge(&mut self, other: Self) {
        let (
            Distinct::Estimated {
                hll,
                frequent,
                once,
                exact,
                ..
            },
            Distinct::Estimated {
                hll: other_hll,
                frequent: other_frequent,
                once: other_once,
                exact: other_exact,
                ..
            },
        ) = (self, other)
        else {
            unreachable!("only a column with estimates has parts")
        };
        hll.merge(&other_hll);
        once.merge(other_once);
        if let (Some(exact), Some(other)) = (exact, other_exact) {
            exact.merge(other);
        }
        if frequent.merge(other_frequent) {
            *once = Once::Repeated;
        }
    }

    /// Looks ahead at all the values of an array, before they are [added](Self::add), to see
    /// whether they are in order.
    pub fn look_ahead(&mut self, values: impl Iterator<Item = impl Borrow<V>>) {
        if let Distinct::Estimated {
            once,
            exact,
            in_order,
            ..
        } = self
        {
            *in_order = false;
            if (once.is_open() || exact.is_some())
                && let Some(ordered) = Self::in_order(values)
            {
                match exact {
                    Some(exact) => exact.add_ordered(ordered),
                    None => once.add_ordered(ordered),
                }
                *in_order = true;
            }
        }
    }

    /// Stops checking for repeats if that has taken more than `enough` hashes. For a column
    /// that will have too many in the end.
    pub fn give_up_past(&mut self, enough: usize) {
        if let Distinct::Estimated { once, .. } = self {
            once.give_up_past(enough);
        }
    }

    /// Adds `times` of one value.
    pub fn add(&mut self, value: &V, times: u64) {
        let hash = hash_of(value);
        match self {
            Distinct::Exact(exact) => {
                let known = exact.counts.find_mut(hash, |(v, _)| v.borrow() == value);
                if let Some((_, count)) = known {
                    *count += times;
                    return;
                }
                exact.bytes += value.bytes();
                exact
                    .counts
                    .insert_unique(hash, (value.to_owned(), times), |(v, _)| {
                        hash_of::<V>(v.borrow())
                    });
            }
            Distinct::Estimated {
                hll,
                frequent,
                once,
                exact,
                in_order,
            } => {
                hll.add(hash);
                if let Some(exact) = exact
                    && !*in_order
                {
                    exact.add(value.print(), times);
                }
                if frequent.add(hash, value, times) || times > 1 {
                    *once = Once::Repeated;
                } else if !*in_order {
                    once.add(hash);
                }
            }
        }
    }

    /// The values, if they are in order and all different.
    fn in_order(values: impl Iterator<Item = impl Borrow<V>>) -> Option<Ordered> {
        // Kept here, as the place of a value refers to it.
        let kept: Vec<_> = values.collect();
        Ordered::new(kept.iter().map(|value| value.borrow().place()))
    }

    /// Adds values that are all different to `once`, sorted first where that makes them smaller.
    fn add_all(once: &mut Once, values: &[(V::Owned, u64)]) {
        let hash_each = |once: &mut Once, values: &[(Place, &V)]| {
            values
                .iter()
                .for_each(|(_, value)| once.add(hash_of(*value)));
        };
        let places = values.iter().map(|(value, _)| {
            let value: &V = value.borrow();
            Some((value.place()?, value))
        });
        let Some(mut places) = places.collect::<Option<Vec<_>>>() else {
            for (value, _) in values {
                once.add(hash_of::<V>(value.borrow()));
            }
            return;
        };
        places.sort_unstable_by_key(|(place, _)| (place.before, place.number));
        for alike in places.chunk_by(|a, b| a.0.before == b.0.before) {
            for some in alike.chunks(IN_ORDER) {
                match Ordered::new(some.iter().map(|(place, _)| Some(*place))) {
                    Some(ordered) => once.add_ordered(ordered),
                    None => hash_each(once, some),
                }
            }
        }
    }

    /// Whether these are exact counts of more values, or more bytes, than allowed.
    pub fn is_over(&self, values: usize, bytes: usize) -> bool {
        matches!(self, Distinct::Exact(e) if e.counts.len() > values || e.bytes > bytes)
    }

    pub fn is_exact(&self) -> bool {
        matches!(self, Distinct::Exact(_))
    }

    /// Goes from exact counts to estimates. `each` sees every value and its count so far.
    pub fn switch_to_estimates(&mut self, checks: Checks, mut each: impl FnMut(&V, u64)) {
        let Distinct::Exact(exact) = std::mem::replace(self, Distinct::new()) else {
            unreachable!("switches once, from exact counts")
        };
        let counts: Vec<_> = exact.counts.into_iter().collect();
        let mut hll = HyperLogLog::new();
        let mut once = checks.once();
        let mut every = checks.exact.map(Exact::new);
        if counts.iter().any(|(_, count)| *count > 1) {
            once = Once::Repeated;
        }
        for (value, count) in &counts {
            hll.add(hash_of::<V>(value.borrow()));
            each(value.borrow(), *count);
            if let Some(every) = &mut every {
                every.add(value.borrow().print(), *count);
            }
        }
        if once.is_open() {
            Self::add_all(&mut once, &counts);
        }
        *self = Distinct::Estimated {
            hll,
            once,
            exact: every,
            in_order: false,
            frequent: FrequentValues::from_counts(FREQUENT_CAPACITY, counts),
        };
    }

    /// What went wrong while counting exactly, if anything did.
    pub fn check(&mut self) -> io::Result<()> {
        match self {
            Distinct::Estimated {
                exact: Some(exact), ..
            } => exact.check(),
            _ => Ok(()),
        }
    }

    pub fn finish(self) -> io::Result<Counted<V::Owned>> {
        Ok(match self {
            Distinct::Exact(exact) => {
                let values: Vec<_> = exact.counts.into_iter().collect();
                Counted {
                    distinct: values.len() as u64,
                    exact: true,
                    all: true,
                    repeated: values.iter().any(|(_, count)| *count > 1),
                    values,
                }
            }
            Distinct::Estimated {
                frequent,
                exact: Some(exact),
                ..
            } => {
                let (distinct, repeated) = exact.finish(V::print_at)?;
                Counted {
                    distinct,
                    exact: true,
                    all: false,
                    repeated,
                    values: frequent.above_error(),
                }
            }
            Distinct::Estimated {
                hll,
                frequent,
                once,
                exact: None,
                ..
            } => {
                let mut room = String::new();
                let once = once.finish(|place| V::hash_at(place, &mut room));
                Counted {
                    // If each value came once, there are as many as were seen.
                    distinct: once.unwrap_or_else(|_| hll.estimate()),
                    exact: once.is_ok(),
                    all: false,
                    repeated: once == Err(true),
                    values: frequent.above_error(),
                }
            }
        })
    }
}

/// What came of counting one column.
pub struct Counted<O> {
    pub distinct: u64,
    /// Whether `distinct` is exact.
    pub exact: bool,
    pub repeated: bool,
    /// Whether `values` has them all.
    pub all: bool,
    /// Every value and its count, or only those certain to be common.
    pub values: Vec<(O, u64)>,
}

impl<O> Counted<O> {
    /// The `n` most common values as text, largest count first; ties in the order of the text.
    pub fn top(&self, n: usize, text: impl Fn(&O) -> String) -> Vec<(String, u64)> {
        if n == 0 || self.values.is_empty() {
            return Vec::new();
        }
        // Only values with at least the n-th largest count can be in it: make text of those.
        let mut counts: Vec<u64> = self.values.iter().map(|(_, count)| *count).collect();
        let nth = n.min(counts.len()) - 1;
        let (_, &mut least, _) = counts.select_nth_unstable_by(nth, |a, b| b.cmp(a));
        let mut top: Vec<_> = self
            .values
            .iter()
            .filter(|(_, count)| *count >= least)
            .map(|(value, count)| (text(value), *count))
            .collect();
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        top.truncate(n);
        top
    }
}
