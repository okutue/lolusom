//! What is at each path of the documents seen so far. Two trees can be put together, and the result is the
//! same for any order of the documents.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, Ordering};

use foldhash::quality::FixedState;
use hashbrown::{HashMap, HashSet};
use lolusom_text::{is_date, is_time, keeps_digits};

use crate::parse::{Document, Kind, Value, is_space};
use crate::path::{Owned, is_data};

/// An object with more different keys than this, over all documents, has data as its keys.
pub const MOST_NAMES: usize = 1000;
/// Arrays and objects this deep are counted, and not looked into.
pub const MOST_LEVELS: usize = 20;
/// All of them are in memory.
pub const MOST_PATHS: usize = 100_000;
/// All threads together may have more until their trees are one: each can have the same paths, and keys that turn out
/// to be data.
const MOST_NODES: usize = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Type {
    Array,
    Boolean,
    Date,
    EmptyArray,
    EmptyObject,
    EmptyText,
    Integer,
    JsonText,
    Null,
    Number,
    NumberText,
    Object,
    Text,
    Time,
}

pub const TYPES: usize = 14;

impl Type {
    /// In the order of their names.
    pub const ALL: [Type; TYPES] = [
        Type::Array,
        Type::Boolean,
        Type::Date,
        Type::EmptyArray,
        Type::EmptyObject,
        Type::EmptyText,
        Type::Integer,
        Type::JsonText,
        Type::Null,
        Type::Number,
        Type::NumberText,
        Type::Object,
        Type::Text,
        Type::Time,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Type::Array => "array",
            Type::Boolean => "boolean",
            Type::Date => "date",
            Type::EmptyArray => "empty array",
            Type::EmptyObject => "empty object",
            Type::EmptyText => "empty text",
            Type::Integer => "integer",
            Type::JsonText => "json text",
            Type::Null => "null",
            Type::Number => "number",
            Type::NumberText => "number text",
            Type::Object => "object",
            Type::Text => "text",
            Type::Time => "time",
        }
    }

    /// Types with the same number go together. A null and an empty text go with any.
    pub fn family(self) -> Option<u8> {
        match self {
            Type::Null | Type::EmptyText => None,
            Type::Boolean => Some(0),
            Type::Integer | Type::Number => Some(1),
            Type::Text | Type::NumberText | Type::Date | Type::Time | Type::JsonText => Some(2),
            Type::Object | Type::EmptyObject => Some(3),
            Type::Array | Type::EmptyArray => Some(4),
        }
    }
}

/// All values at one path.
#[derive(Default)]
pub struct Node {
    pub types: [u64; TYPES],
    /// Numbers that a 64-bit floating-point number does not hold with all their digits.
    pub rounded: u64,
    pub names: HashMap<Box<str>, Node, FixedState>,
    /// The values of keys that are data.
    pub entry: Option<Box<Node>>,
    /// That is so for all keys.
    pub is_map: bool,
    pub item: Option<Box<Node>>,
    /// How many arrays have this many items. Large numbers are rounded down by up to 1 in 16.
    pub lengths: BTreeMap<usize, u64>,
    pub shortest: usize,
    pub longest: usize,
    /// It is only here because `maps` asks for it: no document had it yet.
    is_asked: bool,
    /// Its place in the result, once that is known.
    pub place: usize,
}

impl Node {
    pub fn count(&self) -> u64 {
        self.types.iter().sum()
    }

    /// The values of a key of an object at this path. `None` only if it was never there.
    pub fn below(&self, key: &str) -> Option<(&Node, bool)> {
        match self.is_map || is_data(key) {
            true => Some((self.entry.as_deref()?, true)),
            false => Some((self.names.get(key)?, false)),
        }
    }

    /// The smallest length that this share of the arrays, in hundredths, does not exceed.
    pub fn length(&self, share: u64) -> usize {
        let arrays: u128 = self.lengths.values().map(|n| u128::from(*n)).sum();
        let needed = (arrays * u128::from(share)).div_ceil(100);
        let mut seen = 0;
        let found = self.lengths.iter().find(|(_, count)| {
            seen += u128::from(**count);
            seen >= needed
        });
        found.map_or(0, |(length, _)| {
            (*length).clamp(self.shortest, self.longest)
        })
    }

    /// Makes all keys data. Gives how many paths are one with another now, less those that are new.
    fn make_map(&mut self) -> isize {
        self.is_map = true;
        let mut fewer = 0;
        let mut names = std::mem::take(&mut self.names).into_values();
        if self.entry.is_none() {
            // The first is moved, and no path is new.
            self.entry = names.next().map(Box::new);
        }
        if let Some(entry) = &mut self.entry {
            for node in names {
                fewer += 1 + entry.add(node);
            }
        }
        fewer
    }

    /// Whether it has more names than an object with fields. Those that no document has do not count.
    fn has_too_many(&self) -> bool {
        self.names.len() > MOST_NAMES
            && self.names.values().filter(|node| !node.is_asked).count() > MOST_NAMES
    }

    /// The node at the end of these steps, if documents have an object there.
    pub fn find(&self, steps: &[Owned]) -> Option<&Node> {
        let mut node = self;
        for step in steps {
            node = match step {
                Owned::Item => node.item.as_deref()?,
                Owned::Entry => node.entry.as_deref()?,
                Owned::Name(name) => node.below(name)?.0,
            };
        }
        let objects = [Type::Object, Type::EmptyObject].map(|kind| node.types[kind as usize]);
        (objects != [0, 0]).then_some(node)
    }

    /// Adds what is at the same path of other documents. Gives how many paths are one with another now.
    fn add(&mut self, other: Node) -> isize {
        let mut fewer = 0;
        for (count, more) in self.types.iter_mut().zip(other.types) {
            *count += more;
        }
        self.rounded += other.rounded;
        self.is_asked &= other.is_asked;
        if !other.lengths.is_empty() {
            let is_first = self.lengths.is_empty();
            self.shortest = match is_first {
                true => other.shortest,
                false => self.shortest.min(other.shortest),
            };
            self.longest = self.longest.max(other.longest);
            for (length, count) in other.lengths {
                *self.lengths.entry(length).or_default() += count;
            }
        }
        if other.is_map && !self.is_map {
            fewer += self.make_map();
        }
        fewer += join(&mut self.item, other.item);
        fewer += join(&mut self.entry, other.entry);
        for (name, node) in other.names {
            if self.is_map {
                fewer += join(&mut self.entry, Some(Box::new(node)));
            } else if let Some(known) = self.names.get_mut(&name) {
                fewer += 1 + known.add(node);
            } else {
                self.names.insert(name, node);
            }
        }
        if self.has_too_many() {
            fewer += self.make_map();
        }
        fewer
    }
}

fn join(known: &mut Option<Box<Node>>, other: Option<Box<Node>>) -> isize {
    match (known, other) {
        (_, None) => 0,
        (Some(known), Some(other)) => 1 + known.add(*other),
        (known, other) => {
            *known = other;
            0
        }
    }
}

/// More paths than there may be.
#[derive(Debug)]
pub struct TooMany;

/// The paths of the documents that one thread has seen.
pub struct Tree {
    pub root: Node,
    tally: Tally,
}

#[derive(Default)]
struct Tally {
    paths: isize,
    /// Those of all threads, as far as they told.
    nodes: Arc<AtomicIsize>,
    told: isize,
    /// Of the document at hand.
    repeated: bool,
    deep: bool,
    /// For text that may be JSON itself.
    inner: Document,
}

impl Tree {
    /// `maps` are the paths of objects whose keys are data.
    /// `nodes` counts for all threads.
    pub fn new(maps: &[Vec<Owned>], nodes: Arc<AtomicIsize>) -> Tree {
        let mut root = Node::default();
        let mut tally = Tally {
            nodes,
            ..Default::default()
        };
        // Nothing is ever found deeper than this.
        for steps in maps.iter().filter(|steps| steps.len() <= MOST_LEVELS) {
            let mut node = &mut root;
            for step in steps {
                node = match step {
                    Owned::Item => tally.item(node),
                    Owned::Entry => tally.entry(node),
                    Owned::Name(name) => tally.named(node, name),
                };
                node.is_asked = true;
            }
            tally.paths -= node.make_map();
        }
        Tree { root, tally }
    }

    /// Adds a document. Gives whether an object in it has a key twice, and whether it goes too deep.
    pub fn add(&mut self, document: Value) -> Result<(bool, bool), TooMany> {
        self.tally.repeated = false;
        self.tally.deep = false;
        self.tally.add(&mut self.root, document, 0)?;
        Ok((self.tally.repeated, self.tally.deep))
    }

    pub fn join(&mut self, other: Tree) -> Result<(), TooMany> {
        self.tally.paths += other.tally.paths - self.root.add(other.root);
        // They were counted by both.
        self.tally
            .nodes
            .fetch_sub(other.tally.told, Ordering::Relaxed);
        self.tally.check()
    }

    /// Whether there are too many, now that the trees of all threads are one.
    pub fn check(&self) -> Result<(), TooMany> {
        // The root itself is not counted.
        match self.tally.paths >= MOST_PATHS as isize {
            true => Err(TooMany),
            false => Ok(()),
        }
    }
}

impl Tally {
    /// Now and then tells the others how many there are here.
    fn check(&mut self) -> Result<(), TooMany> {
        const STEP: isize = 1000;
        let more = self.paths - self.told;
        if more.abs() < STEP {
            return Ok(());
        }
        self.told = self.paths;
        match self.nodes.fetch_add(more, Ordering::Relaxed) + more > MOST_NODES as isize {
            true => Err(TooMany),
            false => Ok(()),
        }
    }

    fn item<'n>(&mut self, node: &'n mut Node) -> &'n mut Node {
        self.paths += isize::from(node.item.is_none());
        node.item.get_or_insert_default()
    }

    fn entry<'n>(&mut self, node: &'n mut Node) -> &'n mut Node {
        self.paths += isize::from(node.entry.is_none());
        node.entry.get_or_insert_default()
    }

    fn named<'n>(&mut self, node: &'n mut Node, name: &str) -> &'n mut Node {
        if node.is_map || is_data(name) {
            return self.entry(node);
        }
        let is_new = match node.names.get_mut(name) {
            Some(known) => std::mem::take(&mut known.is_asked),
            None => {
                self.paths += 1;
                node.names.insert(name.into(), Node::default());
                true
            }
        };
        if is_new && node.has_too_many() {
            self.paths -= node.make_map();
            return self.entry(node);
        }
        node.names.get_mut(name).expect("it is there now")
    }

    fn add(&mut self, node: &mut Node, value: Value, level: usize) -> Result<(), TooMany> {
        let kind = self.type_of(value);
        node.types[kind as usize] += 1;
        match value.kind() {
            Kind::Number => node.rounded += u64::from(!keeps_digits(value.written())),
            Kind::Array => {
                let length = value.len();
                let is_first = node.lengths.is_empty();
                node.shortest = match is_first {
                    true => length,
                    false => node.shortest.min(length),
                };
                node.longest = node.longest.max(length);
                *node.lengths.entry(rounded_down(length)).or_default() += 1;
            }
            _ => {}
        }
        if !matches!(kind, Type::Array | Type::Object) {
            return Ok(());
        }
        if level == MOST_LEVELS {
            self.deep = true;
            return Ok(());
        }
        if kind == Type::Array {
            let below = self.item(node);
            for item in value.items() {
                self.add(below, item, level + 1)?;
            }
            return self.check();
        }
        let is_repeated = for_each_entry(value, |key, item| {
            let below = self.named(node, &key);
            self.check()?;
            self.add(below, item, level + 1)
        })?;
        self.repeated |= is_repeated;
        Ok(())
    }

    fn type_of(&mut self, value: Value) -> Type {
        match value.kind() {
            Kind::Null => Type::Null,
            Kind::True | Kind::False => Type::Boolean,
            Kind::Object if value.len() == 0 => Type::EmptyObject,
            Kind::Object => Type::Object,
            Kind::Array if value.len() == 0 => Type::EmptyArray,
            Kind::Array => Type::Array,
            Kind::Number => match value.written() {
                number if number.contains(['.', 'e', 'E']) => Type::Number,
                number if number.parse::<i64>().is_ok() => Type::Integer,
                _ => Type::Number,
            },
            Kind::Text => {
                let text = value.text();
                match &*text {
                    "" => Type::EmptyText,
                    text if is_date(text) => Type::Date,
                    text if is_time(text) => Type::Time,
                    text if is_number(text) => Type::NumberText,
                    text if self.is_json(text) => Type::JsonText,
                    _ => Type::Text,
                }
            }
        }
    }

    /// Whether a text is an object or array.
    fn is_json(&mut self, text: &str) -> bool {
        let inside = text.trim_matches(|c| u8::try_from(c).is_ok_and(is_space));
        let is_in = |open, close| inside.starts_with(open) && inside.ends_with(close);
        (is_in('{', '}') || is_in('[', ']')) && self.inner.read(inside).is_ok()
    }
}

/// Calls this for each key of an object, as text, and its value. Of a key that comes more than once, only the last
/// counts. Gives whether there was one.
pub fn for_each_entry<'a, E>(
    object: Value<'a>,
    mut work: impl FnMut(Cow<'a, str>, Value<'a>) -> Result<(), E>,
) -> Result<bool, E> {
    const FEW: usize = 16;
    let keys: Vec<Cow<str>> = object.entries().map(|(key, _)| key.text()).collect();
    // From the back, whether each was there already.
    let mut is_last = vec![true; keys.len()];
    if keys.len() <= FEW {
        for (at, key) in keys.iter().enumerate() {
            is_last[at] = !keys[at + 1..].contains(key);
        }
    } else {
        let mut seen = HashSet::with_capacity_and_hasher(keys.len(), FixedState::default());
        for (at, key) in keys.iter().enumerate().rev() {
            is_last[at] = seen.insert(&**key);
        }
    }
    let entries = object.entries().zip(keys).zip(&is_last);
    for (((_, value), key), _) in entries.filter(|(_, is_last)| **is_last) {
        work(key, value)?;
    }
    Ok(is_last.contains(&false))
}

/// A number in quotes. `007`, `+31` and `1e5` are more likely codes.
fn is_number(text: &str) -> bool {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let (whole, part) = digits.split_once('.').unwrap_or((digits, "0"));
    let all_digits = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    all_digits(whole) && all_digits(part) && (whole == "0" || !whole.starts_with('0'))
}

/// Whether a value may be the name of a kind: a text, a whole number, or true or false.
pub fn is_word(value: Value) -> bool {
    match value.kind() {
        Kind::True | Kind::False => true,
        Kind::Number => !value.written().contains(['.', 'e', 'E']),
        Kind::Text => {
            let text = value.text();
            let is_json = text.starts_with(['{', '[']) && text.ends_with(['}', ']']);
            !(is_json || is_date(&text) || is_time(&text))
        }
        _ => false,
    }
}

/// Keeps the first five bits, which is exact up to 31.
fn rounded_down(length: usize) -> usize {
    let rest = (usize::BITS - 5).saturating_sub(length.leading_zeros());
    length >> rest << rest
}
