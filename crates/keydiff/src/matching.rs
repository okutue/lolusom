//! Matching the keys of the two sides, one group at a time.

use std::collections::{BTreeMap, HashSet};
use std::num::NonZero;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::datatypes::Date32Type;
use chrono::NaiveDate;
use hashbrown::HashTable;
use hashbrown::hash_table::Entry;

use crate::store::{NO_DAY, PARTITIONS, hash};
use crate::values::{Change, ChangedRow, Kept, ValueDiff, differences, unpack};
use crate::{
    DayCounts, Diff, KeydiffError, Keys, Missing, SideCounts, Undated, Unmatched, Window, decode,
};

/// Below this many rows, starting threads costs more than it saves.
const ROWS_WORTH_THREADS: usize = 100_000;

/// More threads than this would mostly wait for memory and disk.
const MAX_THREADS: usize = 8;

/// Compares two sets of keys, and reports those whose day is in the window.
///
/// Keys are matched whatever their day, so a row whose date was changed on one side is not
/// taken for a missing one. A key in both counts on its day in the source, or on that in the
/// target if only that one is in the window. A key repeated on
/// several days counts on the earliest.
///
/// If the values were read too, those of the keys in both are compared. Of a key that is
/// repeated on a side, the first row counts. The result has at most `most` changed rows, and
/// always the number of all of them.
pub fn compare(
    source: &Keys,
    target: &Keys,
    window: Window,
    most: usize,
) -> Result<Diff, KeydiffError> {
    Ok(compare_by(source, target, window, Look::AtValues(most))?.0)
}

/// How to look at the values of a key in both sides.
#[derive(Clone, Copy)]
pub(crate) enum Look {
    /// Find what is different, and keep this many rows.
    AtValues(usize),
    /// They are only fingerprints: find the keys where these differ.
    AtFingerprints,
}

/// [`compare`], and with [`Look::AtFingerprints`] the hashes of the keys to look into.
pub(crate) fn compare_by(
    source: &Keys,
    target: &Keys,
    window: Window,
    look: Look,
) -> Result<(Diff, Suspects), KeydiffError> {
    let most = match look {
        Look::AtValues(most) => most,
        Look::AtFingerprints => 0,
    };
    assert_eq!(
        source.values, target.values,
        "both sides are read by one plan"
    );
    let small = source.rows + target.rows < ROWS_WORTH_THREADS;
    let tallies = in_groups(small, |partition, tally: &mut Tally| {
        Group::read(partition, source, target, window)?.count(source, target, window, look, tally);
        Ok(())
    })?;

    let mut total = Tally::default();
    for tally in tallies {
        total.add(tally, most);
    }
    let suspects = std::mem::take(&mut total.suspects);
    Ok((total.finish(source, target, window), suspects))
}

/// Runs `work` on every group, on several threads unless it is a small job. Each thread adds
/// to a tally of its own.
pub(crate) fn in_groups<T: Default + Send>(
    small: bool,
    work: impl Fn(usize, &mut T) -> Result<(), KeydiffError> + Sync,
) -> Result<Vec<T>, KeydiffError> {
    let threads = if small {
        1
    } else {
        std::thread::available_parallelism().map_or(1, NonZero::get)
    }
    .min(MAX_THREADS);

    // Each thread takes the next group nobody has taken yet, until there are none left.
    let next = AtomicUsize::new(0);
    let worker = || -> Result<T, KeydiffError> {
        let mut tally = T::default();
        loop {
            let partition = next.fetch_add(1, Ordering::Relaxed);
            if partition >= PARTITIONS {
                return Ok(tally);
            }
            work(partition, &mut tally)?;
        }
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(worker)).collect();
        workers
            .into_iter()
            .map(|worker| worker.join().expect("comparing does not panic"))
            .collect()
    })
}

/// One key of a group, and what each side has of it.
struct Found {
    /// Where the key is in [`Group::bytes`].
    start: usize,
    length: usize,
    source: Side,
    target: Side,
    /// The rows of each side with this key.
    rows: [Rows; 2],
    /// Where its values in the source are, in [`Group::values`].
    ours: Range<usize>,
    /// Where those in the target are, if they are not exactly the same. Empty if they are.
    theirs: Range<usize>,
}

#[derive(Clone, Copy, Default)]
struct Rows {
    count: u32,
    /// Whether any of them is on a day that was asked for.
    inside: bool,
}

impl Rows {
    fn see(&mut self, day: i32, window: Window) {
        self.count = self.count.saturating_add(1);
        self.inside |= window.contains(day);
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Side {
    #[default]
    Absent,
    /// On this day, or [`NO_DAY`].
    On(i32),
}

impl Side {
    /// Notes one more row with this key. The earliest day wins; any day beats none.
    fn see(&mut self, day: i32) {
        *self = match *self {
            Side::On(seen) if day == NO_DAY || (seen != NO_DAY && seen < day) => Side::On(seen),
            _ => Side::On(day),
        };
    }
}

/// The distinct keys of one group, from both sides.
#[derive(Default)]
struct Group {
    /// All the keys, one after another.
    bytes: Vec<u8>,
    found: Vec<Found>,
    /// The values of the source, and those of the target that differ, one after another.
    values: Vec<u8>,
}

impl Group {
    fn read(
        partition: usize,
        source: &Keys,
        target: &Keys,
        window: Window,
    ) -> Result<Group, KeydiffError> {
        let mut group = Group::default();
        // Positions in `found`, looked up by the hash of the key there.
        let mut table: HashTable<usize> = HashTable::new();
        if source.values.is_empty() {
            source.store.for_each(partition, |key, day| {
                let found = group.entry(&mut table, key);
                found.source.see(day);
                found.rows[0].see(day, window);
            })?;
            target.store.for_each(partition, |key, day| {
                let found = group.entry(&mut table, key);
                found.target.see(day);
                found.rows[1].see(day, window);
            })?;
            return Ok(group);
        }
        source.store.for_each(partition, |record, day| {
            let (key, values) = unpack(record);
            let range = group.values.len()..group.values.len() + values.len();
            let found = group.entry(&mut table, key);
            found.rows[0].see(day, window);
            if found.source == Side::Absent {
                found.ours = range;
                group.values.extend_from_slice(values);
                group.entry(&mut table, key).source.see(day);
            } else {
                found.source.see(day);
            }
        })?;
        target.store.for_each(partition, |record, day| {
            let (key, values) = unpack(record);
            let range = group.values.len()..group.values.len() + values.len();
            let found = group.entry(&mut table, key);
            let first = found.target == Side::Absent;
            found.target.see(day);
            found.rows[1].see(day, window);
            if first && found.source != Side::Absent {
                let ours = found.ours.clone();
                if &group.values[ours] != values {
                    group.entry(&mut table, key).theirs = range;
                    group.values.extend_from_slice(values);
                }
            }
        })?;
        Ok(group)
    }

    /// The entry of this key, added if it is new.
    fn entry(&mut self, table: &mut HashTable<usize>, key: &[u8]) -> &mut Found {
        let Group { bytes, found, .. } = self;
        let key_at = |i: usize| &bytes[found[i].start..][..found[i].length];
        let index = match table.entry(hash(key), |&i| key_at(i) == key, |&i| hash(key_at(i))) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let index = found.len();
                entry.insert(index);
                found.push(Found {
                    start: bytes.len(),
                    length: key.len(),
                    source: Side::Absent,
                    target: Side::Absent,
                    rows: [Rows::default(); 2],
                    ours: 0..0,
                    theirs: 0..0,
                });
                bytes.extend_from_slice(key);
                index
            }
        };
        &mut found[index]
    }

    fn count(&self, source: &Keys, target: &Keys, window: Window, look: Look, tally: &mut Tally) {
        let key = |found: &Found, side: &Keys| {
            let bytes = &self.bytes[found.start..][..found.length];
            decode(bytes, side.columns.len())
        };
        let missing = |found: &Found, day: i32, side: &Keys| Missing {
            day: date(day),
            key: key(found, side),
        };
        tally.changed_in.resize(source.values.len(), 0);
        let mut differing = Vec::new();
        for found in &self.found {
            tally.source_keys += usize::from(found.source != Side::Absent);
            tally.target_keys += usize::from(found.target != Side::Absent);

            for (total, rows) in tally.repeats.iter_mut().zip(found.rows) {
                if rows.inside {
                    *total += rows.count.saturating_sub(1) as usize;
                }
            }
            let mut day = match (found.source, found.target) {
                (Side::On(NO_DAY), Side::On(day)) | (Side::On(day), _) => day,
                (Side::Absent, Side::On(day)) => day,
                (Side::Absent, Side::Absent) => continue,
            };
            if !window.contains(day) {
                if day == NO_DAY {
                    tally.undated.keys += 1;
                    let is_one_side = found.source == Side::Absent || found.target == Side::Absent;
                    tally.undated.one_side += usize::from(is_one_side);
                }
                let Side::On(theirs) = found.target else {
                    continue;
                };
                if !window.contains(theirs) {
                    continue;
                }
                // On another day in the target, which is wrong there. One without a day may
                // well belong to a day outside of the window.
                if theirs == NO_DAY {
                    continue;
                }
                day = theirs;
            }
            let counts = tally.by_day.entry(day).or_default();
            if found.target == Side::Absent {
                counts.only_source += 1;
                tally.only_source.push(missing(found, day, source));
            } else if found.source == Side::Absent {
                counts.only_target += 1;
                tally.only_target.push(missing(found, day, target));
            } else {
                counts.both += 1;
                tally.moved += usize::from(found.source != found.target);
                if found.theirs.is_empty() {
                    continue;
                }
                let Look::AtValues(most) = look else {
                    let key = &self.bytes[found.start..][..found.length];
                    tally.suspects.add([hash(key)], MOST_SUSPECTS);
                    continue;
                };
                let ours = &self.values[found.ours.clone()];
                let theirs = &self.values[found.theirs.clone()];
                differing.clear();
                differences(&source.values, ours, theirs, |column, a, b| {
                    differing.push((column, a, b));
                });
                if differing.is_empty() {
                    continue;
                }
                counts.changed += 1;
                for (column, _, _) in &differing {
                    tally.changed_in[*column] += 1;
                }
                let (day, key) = (date(day), key(found, source));
                let days = [found.source, found.target].map(|side| match side {
                    Side::On(day) => date(day),
                    Side::Absent => None,
                });
                if tally.kept.wants(day, &key, most) {
                    let some = |text: &str| (!text.is_empty()).then(|| text.to_string());
                    let changes = differing.iter().map(|(column, a, b)| Change {
                        column: *column,
                        source: some(a),
                        target: some(b),
                    });
                    let changes = changes.collect();
                    let row = ChangedRow {
                        day,
                        days,
                        key,
                        changes,
                    };
                    tally.kept.push(row, most);
                }
            }
        }
    }
}

/// What the groups compared so far add up to.
#[derive(Default)]
struct Tally {
    source_keys: usize,
    target_keys: usize,
    /// Rows of each side that repeat a key, on the days that were asked for.
    repeats: [usize; 2],
    only_source: Vec<Missing>,
    only_target: Vec<Missing>,
    moved: usize,
    undated: Undated,
    by_day: BTreeMap<i32, DayCounts>,
    /// For each compared column, how many rows differ there.
    changed_in: Vec<usize>,
    /// Hashes of the keys whose fingerprints differ.
    suspects: Suspects,
    kept: Kept,
}

/// Past this many, looking for each of them is no faster than looking at every row, and the
/// list itself would be large.
const MOST_SUSPECTS: usize = 2_000_000;

/// The keys whose values have to be looked at, by hash.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Suspects {
    These(HashSet<u64>),
    TooMany,
}

impl Default for Suspects {
    fn default() -> Suspects {
        Suspects::These(HashSet::new())
    }
}

impl Suspects {
    fn add(&mut self, hashes: impl IntoIterator<Item = u64>, most: usize) {
        if let Suspects::These(these) = self {
            these.extend(hashes);
            if these.len() > most {
                *self = Suspects::TooMany;
            }
        }
    }

    fn merge(&mut self, other: Suspects, most: usize) {
        match other {
            Suspects::These(hashes) => self.add(hashes, most),
            Suspects::TooMany => *self = Suspects::TooMany,
        }
    }
}

#[test]
fn a_long_list_of_suspects_is_given_up() {
    let mut a = Suspects::default();
    a.add([1, 2, 2], 2);
    assert_eq!(a, Suspects::These(HashSet::from([1, 2])));
    let mut b = Suspects::default();
    b.add([2, 3], 2);
    a.merge(b, 2);
    assert_eq!(a, Suspects::TooMany);
    a.merge(Suspects::default(), 2);
    assert_eq!(a, Suspects::TooMany);
}

#[test]
fn a_thread_without_work_changes_nothing() {
    let busy = || Tally {
        changed_in: vec![1, 2],
        ..Default::default()
    };
    let mut total = Tally::default();
    for tally in [Tally::default(), busy(), Tally::default(), busy()] {
        total.add(tally, 1);
    }
    assert_eq!(total.changed_in, [2, 4]);
}

impl Tally {
    fn add(&mut self, other: Tally, most: usize) {
        self.source_keys += other.source_keys;
        self.target_keys += other.target_keys;
        self.repeats[0] += other.repeats[0];
        self.repeats[1] += other.repeats[1];
        self.only_source.extend(other.only_source);
        self.only_target.extend(other.only_target);
        self.moved += other.moved;
        self.undated.keys += other.undated.keys;
        self.undated.one_side += other.undated.one_side;
        for (day, counts) in other.by_day {
            self.by_day.entry(day).or_default().add(&counts);
        }
        // Never shorter: a thread that came too late for any group has none.
        let columns = self.changed_in.len().max(other.changed_in.len());
        self.changed_in.resize(columns, 0);
        for (total, count) in self.changed_in.iter_mut().zip(other.changed_in) {
            *total += count;
        }
        self.suspects.merge(other.suspects, MOST_SUSPECTS);
        self.kept.add(other.kept, most);
    }

    /// Puts everything in order, so results are the same on every run.
    fn finish(mut self, source: &Keys, target: &Keys, window: Window) -> Diff {
        let order = |a: &Missing, b: &Missing| {
            (a.day.is_none(), a.day, &a.key).cmp(&(b.day.is_none(), b.day, &b.key))
        };
        self.only_source.sort_unstable_by(order);
        self.only_target.sort_unstable_by(order);

        let both = self.by_day.values().map(|counts| counts.both).sum();
        let changed = self.by_day.values().map(|counts| counts.changed).sum();
        let values = (!source.values.is_empty()).then(|| ValueDiff {
            columns: source
                .values
                .iter()
                .map(|column| column.name.clone())
                .zip(self.changed_in)
                .collect(),
            changed,
            rows: self.kept.finish(),
            ..ValueDiff::default()
        });
        let mut by_day = Vec::new();
        if source.date_column.is_some() || target.date_column.is_some() {
            // A day that the calendar does not have, such as that of an `infinity`, is no day.
            let mut undated: Option<DayCounts> = None;
            for (day, counts) in self.by_day {
                match date(day) {
                    Some(day) => by_day.push((Some(day), counts)),
                    None => undated.get_or_insert_default().add(&counts),
                }
            }
            by_day.extend(undated.map(|counts| (None, counts)));
        }

        let side = |keys: &Keys, distinct: usize| SideCounts {
            rows: keys.rows,
            keys: distinct,
            duplicates: keys.rows - keys.empty - distinct,
            empty: keys.empty,
        };
        if !window.is_open() {
            let empty = [source, target].map(|keys| keys.empty_on.get(&NO_DAY).copied());
            self.undated.empty = empty.into_iter().flatten().sum();
        }
        Diff {
            undated: self.undated,
            source: side(source, self.source_keys),
            target: side(target, self.target_keys),
            only_source: self.only_source,
            only_target: self.only_target,
            both,
            moved: self.moved,
            unmatched: [(source, self.repeats[0]), (target, self.repeats[1])].map(
                |(keys, duplicates)| {
                    let inside = keys
                        .empty_on
                        .iter()
                        .filter(|(day, _)| window.contains(**day));
                    Unmatched {
                        duplicates,
                        empty: inside.map(|(_, rows)| rows).sum(),
                    }
                },
            ),
            by_day,
            values,
        }
    }
}

fn date(day: i32) -> Option<NaiveDate> {
    if day == NO_DAY {
        None
    } else {
        Date32Type::to_naive_date_opt(day)
    }
}
