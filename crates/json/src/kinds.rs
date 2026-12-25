//! Kinds of documents, such as the events of several types in one column: a path whose value tells which other
//! paths there are, such as `$.type`.
//!
//! That needs all paths of a document together, so it looks at a sample. These are the documents with the smallest
//! hashes: the same ones in any order, and all of them if there are few.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use foldhash::quality::FixedState;

use crate::parse::{Document, Kind, Value};
use crate::tree::{MOST_LEVELS, Node, for_each_entry, is_word};
use crate::{JsonKind, JsonPath};

type HashMap<K, V> = hashbrown::HashMap<K, V, FixedState>;
type HashSet<T> = hashbrown::HashSet<T, FixedState>;

const DOCUMENTS: usize = 10_000;
const BYTES: usize = 64 << 20;
/// Longer ones are never in it, or one of them could leave no room for others.
const LONGEST_DOCUMENT: usize = 1 << 20;

/// The path that tells the kind has at most this many values, none of them longer than this, and this many rows for
/// each on average.
const MOST_KINDS: usize = 100;
const LONGEST: usize = 100;
/// In a table, this many paths that may tell the kind are tried, those with the fewest values first, as long as there
/// are no more counts than this in memory.
const MOST_CANDIDATES: usize = 50;
const MOST_COUNTS: usize = 10_000_000;
const ROWS_PER_KIND: u64 = 10;
/// Fewer rows than 1 in so many are exceptions.
const EXCEPTIONS: u64 = 200;
/// A path belongs to some kinds if at most 1 in so many of its rows say otherwise.
const BROKEN: u64 = 10;
/// If there are more kinds than this for each set of paths, they are no kinds: a customer has a VAT number or not.
const KINDS_PER_SET: usize = 4;

/// What one thread adds to the sample.
pub struct Adding<'a> {
    sample: &'a Sample,
    /// How often this thread saw documents that were in the sample at that time.
    times: HashMap<u64, u64>,
}

impl Adding<'_> {
    pub fn add(&mut self, document: &str) {
        if document.len() > LONGEST_DOCUMENT {
            return;
        }
        let hash = FixedState::with_seed(0).hash_one(document);
        if hash > self.sample.most.load(Ordering::Relaxed) {
            return;
        }
        let times = self.times.entry(hash).or_default();
        *times += 1;
        if *times == 1 {
            self.sample.add(hash, document);
        }
    }
}

impl Drop for Adding<'_> {
    fn drop(&mut self) {
        let mut kept = self.sample.lock();
        for (hash, times) in &self.times {
            // Those that are not there made room for others.
            if let Some((_, all)) = kept.documents.get_mut(hash) {
                *all += times;
            }
        }
    }
}

/// The same for all threads.
pub struct Sample {
    /// The largest hash that can still be in it.
    most: AtomicU64,
    kept: Mutex<Kept>,
}

#[derive(Default)]
struct Kept {
    documents: BTreeMap<u64, (Box<str>, u64)>,
    bytes: usize,
}

impl Sample {
    pub fn new() -> Sample {
        Sample {
            most: AtomicU64::new(u64::MAX),
            kept: Mutex::default(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// For one thread. What it adds counts once this is dropped.
    pub fn adding(&self) -> Adding<'_> {
        Adding {
            sample: self,
            times: HashMap::default(),
        }
    }

    fn add(&self, hash: u64, document: &str) {
        let mut kept = self.lock();
        // Another thread may just have found that it is full, or has the same document.
        if hash > self.most.load(Ordering::Relaxed) || kept.documents.contains_key(&hash) {
            return;
        }
        kept.bytes += document.len();
        kept.documents.insert(hash, (document.into(), 0));
        while kept.documents.len() > DOCUMENTS || kept.bytes > BYTES {
            let Some((hash, (document, _))) = kept.documents.pop_last() else {
                break;
            };
            kept.bytes -= document.len();
            // This one can come again, and must not be in it then.
            self.most
                .fetch_min(hash.saturating_sub(1), Ordering::Relaxed);
        }
    }

    fn into_documents(self) -> Vec<(Box<str>, u64)> {
        let kept = self.kept.into_inner();
        let kept = kept.unwrap_or_else(PoisonError::into_inner);
        kept.documents.into_values().collect()
    }
}

/// One row of a table in a document: its paths with a value.
struct Rows<'a, F> {
    paths: &'a [JsonPath],
    /// Gets the table, how often the document is there, and the paths.
    each: F,
}

impl<'a, F: FnMut(usize, u64, &[(usize, Value<'a>)])> Rows<'a, F> {
    fn row(&mut self, table: &Node, value: Value<'a>, times: u64, level: usize) {
        let mut fields = Vec::new();
        self.look(table, value, times, level, &mut fields);
        (self.each)(table.place, times, &fields);
    }

    fn look(
        &mut self,
        node: &Node,
        value: Value<'a>,
        times: u64,
        level: usize,
        fields: &mut Vec<(usize, Value<'a>)>,
    ) {
        if value.kind() == Kind::Null {
            return;
        }
        if !self.paths[node.place].is_table() {
            fields.push((node.place, value));
        }
        if level == MOST_LEVELS {
            return;
        }
        match value.kind() {
            Kind::Array => {
                if let Some(item) = &node.item {
                    value
                        .items()
                        .for_each(|value| self.row(item, value, times, level + 1));
                }
            }
            Kind::Object => {
                let done = for_each_entry(value, |key, value| {
                    match node.below(&key) {
                        Some((below, true)) => self.row(below, value, times, level + 1),
                        Some((below, false)) => self.look(below, value, times, level + 1, fields),
                        None => {}
                    }
                    Ok::<_, std::convert::Infallible>(())
                });
                done.expect("it cannot fail");
            }
            _ => {}
        }
    }
}

/// A path that may tell the kind.
struct Candidate {
    path: usize,
    /// How many different ones it has.
    words: usize,
    kinds: HashMap<Option<Box<str>>, Counts>,
}

/// The rows with one value.
#[derive(Clone)]
struct Counts {
    rows: u64,
    /// For some paths, on how many of these rows they have a value.
    with: Vec<u64>,
}

/// The paths of one table that are looked at.
#[derive(Default)]
struct Table {
    partly: Vec<usize>,
    candidates: Vec<Candidate>,
}

/// Gives the kinds, and how many documents were looked at. `paths` are in their order, and the nodes know their
/// place in it.
pub fn find(sample: Sample, root: &Node, paths: &[JsonPath]) -> (Vec<JsonKind>, u64) {
    let documents = sample.into_documents();
    let sampled = documents.iter().map(|(_, times)| times).sum();
    if paths.is_empty() {
        return (Vec::new(), sampled);
    }

    let mut rows = vec![0; paths.len()];
    let mut filled = vec![0; paths.len()];
    // On how many rows a path has a word, and which: `None` if there are too many.
    let mut told = vec![0; paths.len()];
    let mut words: Vec<Option<HashSet<Box<str>>>> = paths
        .iter()
        .map(|path| (!path.is_table()).then(HashSet::default))
        .collect();
    each_row(&documents, root, paths, |table, times, fields| {
        rows[table] += times;
        for (path, value) in fields {
            filled[*path] += times;
            if let Some(seen) = &mut words[*path]
                && let Some(word) = word(*value)
            {
                told[*path] += times;
                if !seen.contains(&*word) {
                    seen.insert((&*word).into());
                    if seen.len() > MOST_KINDS {
                        words[*path] = None;
                    }
                }
            }
        }
    });

    let mut tables: Vec<Table> = paths.iter().map(|_| Table::default()).collect();
    // The place of a path among the partly filled ones of its table.
    let mut partly = vec![None; paths.len()];
    for (at, path) in paths
        .iter()
        .enumerate()
        .filter(|(_, path)| !path.is_table())
    {
        let table = &mut tables[path.table_place];
        let rows = rows[path.table_place];
        let fewest = filled[at].min(rows - filled[at]);
        if fewest >= ROWS_PER_KIND && fewest * EXCEPTIONS > rows {
            partly[at] = Some(table.partly.len());
            table.partly.push(at);
        }
        let is_always_there = (rows - told[at]) * EXCEPTIONS <= rows;
        let count = words[at].as_ref().map_or(0, HashSet::len);
        if count >= 2 && is_always_there && rows >= ROWS_PER_KIND * count as u64 {
            table.candidates.push(Candidate::new(at, count));
        }
    }
    for table in &mut tables {
        if table.partly.is_empty() {
            table.candidates.clear();
        }
        table.candidates.sort_by_key(|candidate| candidate.words);
        let mut counts = 0;
        let is_enough = |candidate: &Candidate| {
            counts += (candidate.words + 1) * table.partly.len();
            counts > MOST_COUNTS
        };
        let most = table.candidates.iter().position(is_enough);
        let most = most.unwrap_or(usize::MAX).min(MOST_CANDIDATES);
        table.candidates.truncate(most);
    }
    if tables.iter().all(|table| table.candidates.is_empty()) {
        return (Vec::new(), sampled);
    }

    let mut there = Vec::new();
    // Where the value of each path is in the row at hand.
    let mut places = vec![None; paths.len()];
    each_row(&documents, root, paths, |table, times, fields| {
        let table = &mut tables[table];
        if table.candidates.is_empty() {
            return;
        }
        there.clear();
        for (place, (path, _)) in fields.iter().enumerate() {
            places[*path] = Some(place);
            there.extend(partly[*path]);
        }
        for candidate in &mut table.candidates {
            let value = places[candidate.path].map(|place: usize| fields[place].1);
            candidate.add(value, times, table.partly.len(), &there);
        }
        fields.iter().for_each(|(path, _)| places[*path] = None);
    });

    let mut kinds = Vec::new();
    let mut chosen: Vec<Option<(Candidate, Vec<bool>)>> = Vec::new();
    for table in tables {
        let decided = table.candidates.into_iter().filter_map(|candidate| {
            let decided = candidate.decides(table.partly.len());
            let count = decided.iter().filter(|decided| **decided).count();
            (count > 0).then_some((count, candidate, decided))
        });
        // The first of the best.
        let best = decided.reduce(|best, other| {
            let rank = |(count, candidate, _): &(usize, Candidate, Vec<bool>)| {
                (*count, std::cmp::Reverse(candidate.words))
            };
            if rank(&other) > rank(&best) {
                other
            } else {
                best
            }
        });
        chosen.push(best.map(|(_, candidate, by_partly)| {
            let mut decided = vec![false; paths.len()];
            for (at, is_decided) in table.partly.iter().zip(by_partly) {
                decided[*at] = is_decided;
            }
            (Candidate::new(candidate.path, candidate.words), decided)
        }));
    }
    // And now all paths of the best ones. Those of one table are one after another.
    let mut last = vec![0; paths.len()];
    for (at, path) in paths.iter().enumerate() {
        last[path.table_place] = at;
    }
    each_row(&documents, root, paths, |table, times, fields| {
        let Some((candidate, _)) = &mut chosen[table] else {
            return;
        };
        let value = fields.iter().find(|(path, _)| *path == candidate.path);
        there.clear();
        there.extend(fields.iter().map(|(path, _)| *path - table));
        let value = value.map(|(_, value)| *value);
        candidate.add(value, times, last[table] - table + 1, &there);
    });
    for (candidate, decided) in chosen.into_iter().flatten() {
        let all: u64 = candidate.kinds.values().map(|counts| counts.rows).sum();
        let path = candidate.path;
        let table = paths[path].table_place;
        let found = candidate.kinds.into_iter();
        let mut found: Vec<_> = found
            .filter_map(|(value, counts)| Some((value?, counts)))
            .collect();
        found.sort_by(|(a, a_counts), (b, b_counts)| {
            b_counts.rows.cmp(&a_counts.rows).then_with(|| a.cmp(b))
        });
        kinds.extend(found.into_iter().map(|(value, counts)| {
            let there = counts
                .with
                .iter()
                .enumerate()
                .filter(|(_, with)| **with > 0);
            JsonKind {
                path: paths[path].path.clone(),
                table: paths[table].path.clone(),
                value: value.into(),
                share: counts.rows as f64 / all as f64,
                paths: there
                    .map(|(at, with)| {
                        let share = *with as f64 / counts.rows as f64;
                        (paths[table + at].path.clone(), share)
                    })
                    .collect(),
                decided: (0..counts.with.len())
                    .filter(|&at| decided[table + at] && 2 * counts.with[at] > counts.rows)
                    .map(|at| paths[table + at].path.clone())
                    .collect(),
            }
        }));
    }
    (kinds, sampled)
}

fn each_row(
    documents: &[(Box<str>, u64)],
    root: &Node,
    paths: &[JsonPath],
    mut each: impl FnMut(usize, u64, &[(usize, Value)]),
) {
    let mut document = Document::default();
    for (text, times) in documents {
        let Ok(values) = document.read(text) else {
            continue;
        };
        let mut rows = Rows {
            paths,
            each: &mut each,
        };
        rows.row(root, values.root(), *times, 0);
    }
}

/// The text of a value that may be the name of a kind.
fn word(value: Value<'_>) -> Option<Cow<'_, str>> {
    if !is_word(value) || value.written().len() > LONGEST * 12 {
        return None;
    }
    let word = match value.kind() {
        Kind::Text => value.text(),
        _ => Cow::Borrowed(value.written()),
    };
    (word.chars().count() <= LONGEST).then_some(word)
}

impl Candidate {
    fn new(path: usize, words: usize) -> Candidate {
        Candidate {
            path,
            words,
            kinds: HashMap::default(),
        }
    }

    /// A row, and which of so many paths have a value on it.
    fn add(&mut self, value: Option<Value>, times: u64, paths: usize, there: &[usize]) {
        let value = value.and_then(word);
        // Most are there already, and need no copy.
        let counts = match self.kinds.get_mut(&Key(value.as_deref())) {
            Some(counts) => counts,
            None => {
                let counts = Counts {
                    rows: 0,
                    with: vec![0; paths],
                };
                let value = value.map(|value| Box::from(&*value));
                self.kinds.entry(value).insert(counts).into_mut()
            }
        };
        counts.rows += times;
        there.iter().for_each(|&at| counts.with[at] += times);
    }

    /// Which of the partly filled paths this tells.
    fn decides(&self, partly: usize) -> Vec<bool> {
        let rows: u64 = self.kinds.values().map(|counts| counts.rows).sum();
        let decided: Vec<bool> = (0..partly)
            .map(|at| {
                let with: u64 = self.kinds.values().map(|counts| counts.with[at]).sum();
                let broken = self.kinds.values();
                let broken =
                    broken.map(|counts| counts.with[at].min(counts.rows - counts.with[at]));
                broken.sum::<u64>() * BROKEN <= with.min(rows - with)
            })
            .collect();
        let sets: HashSet<Vec<bool>> = self
            .kinds
            .values()
            .map(|counts| {
                let with = counts.with.iter().zip(&decided);
                with.map(|(with, decided)| *decided && 2 * with > counts.rows)
                    .collect()
            })
            .collect();
        match sets.len() * KINDS_PER_SET < self.words {
            true => vec![false; partly],
            false => decided,
        }
    }
}

/// A value to look for, without a copy.
#[derive(PartialEq, Eq, Hash)]
struct Key<'a>(Option<&'a str>);

impl hashbrown::Equivalent<Option<Box<str>>> for Key<'_> {
    fn equivalent(&self, known: &Option<Box<str>>) -> bool {
        self.0 == known.as_deref()
    }
}
