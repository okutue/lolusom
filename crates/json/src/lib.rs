//! What is in a column of JSON documents: every path, its types, on how many rows it has a value, how long its
//! arrays are, and which kinds of documents there are.
//!
//! All documents are read, by several threads. The result is the same for any order of the rows and any number of
//! threads. A document is read to the end before anything of it counts, so an invalid one leaves no trace.

mod kinds;
mod parse;
mod path;
#[cfg(test)]
mod tests;
mod tree;

use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::mpsc::{Receiver, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Float64Array, ListArray, RecordBatch,
    RecordBatchReader, StringArray, StructArray, UInt64Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Fields};
use arrow::error::ArrowError;

use kinds::{Adding, Sample};
use parse::{Document, is_space};
use path::{Owned, Step};
use tree::{MOST_PATHS, Node, TooMany, Tree, Type};

/// Rows and bytes of text that one thread works through in one go.
const ROWS: usize = 8192;
const PART: usize = 2 << 20;
const MOST_THREADS: usize = 8;
/// How many invalid documents are named.
const EXAMPLES: usize = 5;

#[derive(Debug, thiserror::Error)]
pub enum JsonError {
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error("column {0:?} is not in the data")]
    Missing(String),
    #[error("two columns are called {0:?}")]
    Twice(String),
    #[error("column {0:?} is {1}, not text with JSON{2}")]
    Type(String, String, &'static str),
    #[error(
        "maps: {0:?} is not a path: write it as in the result, such as '$.prices' or '$.lines[*].prices'"
    )]
    Path(String),
    #[error(
        "more than {MOST_PATHS} different paths. If the keys of an object are data, such as ids or currencies, \
         name it in maps, such as maps=[\"$.prices\"]"
    )]
    TooMany,
}

impl From<TooMany> for JsonError {
    fn from(_: TooMany) -> Self {
        JsonError::TooMany
    }
}

/// What is in the documents.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct JsonProfile {
    pub rows: u64,
    pub nulls: u64,
    /// Text of nothing, or of white space.
    pub empty: u64,
    pub invalid: u64,
    /// The first of those: the row, from 0, and what is wrong.
    pub invalid_examples: Vec<(u64, String)>,
    /// Documents with a key twice in one object. The last one counts.
    pub repeated_keys: u64,
    /// Documents with more than 20 levels. What is below is not looked at.
    pub too_deep: u64,
    /// Those of one table together.
    pub paths: Vec<JsonPath>,
    /// The documents in which kinds were looked for.
    pub sampled: u64,
    pub kinds: Vec<JsonKind>,
    /// Those of `maps` where no document has an object.
    pub not_found: Vec<String>,
}

/// All values at one path.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonPath {
    pub path: String,
    /// The path of which each value would be a row, if this one is a column.
    pub table: String,
    table_place: usize,
    /// The rows of that table.
    pub rows: u64,
    pub missing: u64,
    pub nulls: u64,
    /// The most common first.
    types: Vec<(Type, u64)>,
    /// With types that do not go together.
    pub mixed: bool,
    /// Numbers with more digits than a 64-bit floating-point number holds.
    pub rounded: u64,
    /// How many items its arrays have: the fewest, the median, that of 99%, and the most.
    pub lengths: Option<[usize; 4]>,
}

impl JsonPath {
    pub fn types(&self) -> impl Iterator<Item = (&'static str, u64)> {
        self.types.iter().map(|(kind, count)| (kind.name(), *count))
    }

    /// The share of the rows with a value that is not null.
    pub fn fill_rate(&self) -> f64 {
        let filled = self.rows - self.missing - self.nulls;
        filled as f64 / self.rows.max(1) as f64
    }

    fn is_table(&self) -> bool {
        self.path == self.table
    }
}

/// The rows of a table with one value at the path that tells which others there are.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonKind {
    pub path: String,
    pub table: String,
    pub value: String,
    /// Of the rows of that table in the sample.
    pub share: f64,
    /// Every path with a value on some of these rows, and the share of them.
    pub paths: Vec<(String, f64)>,
    /// The paths that most of these rows have, and rows of some other kinds have not.
    pub decided: Vec<String>,
}

/// Looks through a column of documents. `maps` are the paths of objects whose keys are data.
pub fn profile(
    mut reader: impl RecordBatchReader + Send,
    column: &str,
    maps: &[String],
) -> Result<JsonProfile, JsonError> {
    let asked = maps;
    let maps: Vec<Vec<Owned>> = maps
        .iter()
        .map(|path| path::steps(path).ok_or_else(|| JsonError::Path(path.clone())))
        .collect::<Result<_, _>>()?;
    let schema = reader.schema();
    let places = schema.fields().iter().enumerate();
    let mut places = places.filter(|(_, field)| field.name() == column);
    let (at, field) = places
        .next()
        .ok_or_else(|| JsonError::Missing(column.into()))?;
    if places.next().is_some() {
        return Err(JsonError::Twice(column.into()));
    }
    check_type(column, field.data_type())?;

    let sample = Sample::new();
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = cores.min(MOST_THREADS);
    let (sender, parts) = sync_channel::<(u64, ArrayRef)>(threads);
    // Only the threads have it: if none is left, nothing can be sent.
    let parts = Arc::new(Mutex::new(parts));
    let (nodes, is_wrong) = (Arc::default(), AtomicBool::new(false));
    let mut found = std::thread::scope(|scope| {
        let (maps, sample, is_wrong) = (&maps, &sample, &is_wrong);
        let worker = |_| {
            let (parts, nodes) = (parts.clone(), Arc::clone(&nodes));
            scope.spawn(move || {
                let done = Found::new(maps, nodes).read(&parts, sample);
                is_wrong.fetch_or(done.is_err(), Ordering::Relaxed);
                done
            })
        };
        let workers: Vec<_> = (0..threads).map(worker).collect();
        drop(parts);
        let mut row = 0;
        let mut read = || {
            while let Some(batch) = reader.next().transpose()? {
                let batch = batch.project(&[at])?;
                for part in lolusom_text::parts(&batch, ROWS, PART) {
                    let rows = part.num_rows() as u64;
                    let is_sent = sender.send((row, part.column(0).clone())).is_ok();
                    if !is_sent || is_wrong.load(Ordering::Relaxed) {
                        // The thread says why.
                        return Ok(());
                    }
                    row += rows;
                }
            }
            Ok::<_, ArrowError>(())
        };
        let was_read = read();
        drop(sender);
        let mut all = Vec::new();
        for worker in workers {
            let done = worker
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            all.push(done);
        }
        let mut all = all.into_iter().collect::<Result<Vec<_>, JsonError>>()?;
        was_read?;
        let mut first = all.pop().expect("there is a thread");
        for other in all {
            first.join(other)?;
        }
        first.tree.check()?;
        Ok::<_, JsonError>(first)
    })?;
    found.profile.paths = paths(&mut found.tree.root);
    let paths = &found.profile.paths;
    let (kinds, sampled) = kinds::find(sample, &found.tree.root, paths);
    found.profile.kinds = kinds;
    found.profile.sampled = sampled;
    let asked = asked.iter().zip(&maps);
    let asked = asked.filter(|(_, steps)| found.tree.root.find(steps).is_none());
    found.profile.not_found = asked.map(|(path, _)| path.clone()).collect();
    Ok(found.profile)
}

fn check_type(column: &str, data_type: &DataType) -> Result<(), JsonError> {
    use DataType::*;
    match data_type {
        Utf8 | LargeUtf8 | Utf8View | Binary | LargeBinary | BinaryView | Null => Ok(()),
        Dictionary(_, values) => check_type(column, values),
        RunEndEncoded(_, values) => check_type(column, values.data_type()),
        nested if nested.is_nested() => {
            let kind = match nested {
                Struct(_) => "a Struct",
                Map(..) => "a Map",
                Union(..) => "a Union",
                _ => "a List",
            };
            let help = ". Write it as JSON first, such as with to_json in DuckDB";
            Err(JsonError::Type(column.into(), kind.into(), help))
        }
        other => Err(JsonError::Type(column.into(), other.to_string(), "")),
    }
}

/// What one thread has found.
struct Found {
    tree: Tree,
    profile: JsonProfile,
    document: Document,
}

impl Found {
    fn new(maps: &[Vec<Owned>], nodes: Arc<AtomicIsize>) -> Found {
        Found {
            tree: Tree::new(maps, nodes),
            profile: JsonProfile::default(),
            document: Document::default(),
        }
    }

    fn read(
        mut self,
        parts: &Mutex<Receiver<(u64, ArrayRef)>>,
        sample: &Sample,
    ) -> Result<Found, JsonError> {
        let mut sample = sample.adding();
        loop {
            let part = parts.lock().unwrap_or_else(PoisonError::into_inner).recv();
            let Ok((start, documents)) = part else {
                return Ok(self);
            };
            self.add_all(start, &documents, &mut sample)?;
        }
    }

    fn add_all(
        &mut self,
        start: u64,
        documents: &ArrayRef,
        sample: &mut Adding,
    ) -> Result<(), JsonError> {
        let mut documents = documents.clone();
        while let DataType::Dictionary(_, values) = documents.data_type() {
            documents = cast(&documents, &values.clone())?;
        }
        if let DataType::RunEndEncoded(_, values) = documents.data_type() {
            documents = cast(&documents, &values.data_type().clone())?;
            return self.add_all(start, &documents, sample);
        }
        if *documents.data_type() == DataType::Null {
            self.profile.rows += documents.len() as u64;
            self.profile.nulls += documents.len() as u64;
            return Ok(());
        }
        let is_bytes = matches!(
            documents.data_type(),
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView
        );
        if is_bytes {
            let documents = cast(&documents, &DataType::LargeBinary)?;
            let documents = documents.as_binary::<i64>().iter().enumerate();
            for (at, bytes) in documents {
                let row = start + at as u64;
                match bytes.map(std::str::from_utf8) {
                    None => self.add(row, None, sample)?,
                    Some(Ok(text)) => self.add(row, Some(text), sample)?,
                    Some(Err(_)) => {
                        self.profile.rows += 1;
                        self.invalid(row, "not text in UTF-8".into());
                    }
                }
            }
            return Ok(());
        }
        let documents = cast(&documents, &DataType::LargeUtf8)?;
        let mut documents = documents.as_string::<i64>().iter().enumerate();
        documents.try_for_each(|(at, text)| self.add(start + at as u64, text, sample))
    }

    fn add(&mut self, row: u64, text: Option<&str>, sample: &mut Adding) -> Result<(), JsonError> {
        self.profile.rows += 1;
        let Some(text) = text else {
            self.profile.nulls += 1;
            return Ok(());
        };
        // Some programs start a text with this mark.
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        if text.bytes().all(is_space) {
            self.profile.empty += 1;
            return Ok(());
        }
        match self.document.read(text) {
            Err(wrong) => self.invalid(row, wrong.in_words(text)),
            Ok(values) => {
                let (is_repeated, is_deep) = self.tree.add(values.root())?;
                self.profile.repeated_keys += u64::from(is_repeated);
                self.profile.too_deep += u64::from(is_deep);
                sample.add(text);
            }
        }
        Ok(())
    }

    fn invalid(&mut self, row: u64, reason: String) {
        self.profile.invalid += 1;
        // A thread gets the rows in order.
        if self.profile.invalid_examples.len() < EXAMPLES {
            self.profile.invalid_examples.push((row, reason));
        }
    }

    fn join(&mut self, other: Found) -> Result<(), JsonError> {
        self.tree.join(other.tree)?;
        let (all, other) = (&mut self.profile, other.profile);
        all.rows += other.rows;
        all.nulls += other.nulls;
        all.empty += other.empty;
        all.invalid += other.invalid;
        all.repeated_keys += other.repeated_keys;
        all.too_deep += other.too_deep;
        all.invalid_examples.extend(other.invalid_examples);
        all.invalid_examples.sort();
        all.invalid_examples.truncate(EXAMPLES);
        Ok(())
    }
}

/// All paths: the tables in the order of the documents' levels and names, and in each its paths. Tells each node its
/// place.
fn paths(root: &mut Node) -> Vec<JsonPath> {
    let mut paths = Vec::new();
    let mut tables = vec![(String::from("$"), root)];
    // The tables below a table come right after it, in order.
    while let Some((path, node)) = tables.pop() {
        let rows = node.count();
        if rows == 0 {
            continue;
        }
        let mut below = Vec::new();
        let place = paths.len();
        add_paths(
            path.clone(),
            node,
            &path,
            place,
            rows,
            &mut paths,
            &mut below,
        );
        tables.extend(below.into_iter().rev());
    }
    paths
}

fn add_paths<'n>(
    path: String,
    node: &'n mut Node,
    table: &str,
    table_place: usize,
    rows: u64,
    paths: &mut Vec<JsonPath>,
    tables: &mut Vec<(String, &'n mut Node)>,
) {
    let there = node.count();
    if there == 0 {
        // Only asked for in `maps`.
        return;
    }
    node.place = paths.len();
    let types = Type::ALL
        .iter()
        .map(|kind| (*kind, node.types[*kind as usize]));
    let mut types: Vec<(Type, u64)> = types.filter(|(_, count)| *count > 0).collect();
    let mut families = types.iter().filter_map(|(kind, _)| kind.family());
    let first = families.next();
    let mixed = families.any(|family| Some(family) != first);
    types.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    paths.push(JsonPath {
        path: path.clone(),
        table: table.into(),
        table_place,
        rows,
        missing: rows - there,
        nulls: node.types[Type::Null as usize],
        types,
        mixed,
        rounded: node.rounded,
        lengths: (!node.lengths.is_empty()).then(|| {
            [
                node.shortest,
                node.length(50),
                node.length(99),
                node.longest,
            ]
        }),
    });
    let below = |step: Step| {
        let mut path = path.clone();
        path::push(&mut path, step);
        path
    };
    if let Some(item) = &mut node.item {
        tables.push((below(Step::Item), item));
    }
    if let Some(entry) = &mut node.entry {
        tables.push((below(Step::Entry), entry));
    }
    let mut names: Vec<(&Box<str>, &mut Node)> = node.names.iter_mut().collect();
    names.sort_by_key(|(name, _)| *name);
    for (name, node) in names {
        let path = below(Step::Name(name));
        add_paths(path, node, table, table_place, rows, paths, tables);
    }
}

/// Such as `98.2%`. All and nothing are only said if they are so.
fn percent(share: f64) -> String {
    match share {
        0.0 => "0%".into(),
        1.0 => "100%".into(),
        share => format!("{:.1}%", (share * 100.0).clamp(0.1, 99.9)),
    }
}

impl JsonProfile {
    pub fn summary(&self) -> String {
        let rows = if self.rows == 1 { "row" } else { "rows" };
        let mut lines = vec![format!(
            "{} {rows}: {} null, {} empty, {} not JSON",
            self.rows, self.nulls, self.empty, self.invalid
        )];
        for (row, reason) in &self.invalid_examples {
            lines.push(format!("  row {row}: {reason}"));
        }
        for (count, what) in [
            (
                self.repeated_keys,
                "with a key twice in one object, of which the last counts",
            ),
            (
                self.too_deep,
                "with more than 20 levels: what is below was not looked at",
            ),
        ] {
            if count > 0 {
                lines.push(format!("{count} {what}"));
            }
        }
        for path in &self.not_found {
            lines.push(format!("maps: no document has an object at {path}"));
        }
        let width = self.paths.iter().map(|path| path.path.chars().count());
        let width = width.max().unwrap_or(0).min(40);
        for path in &self.paths {
            if path.is_table() {
                let rows = if path.rows == 1 { "row" } else { "rows" };
                lines.push(format!("{}: {} {rows}", path.table, path.rows));
            }
            let types = path.types().map(|(name, count)| match path.types.len() {
                1 => name.to_string(),
                _ => format!("{name} {count}"),
            });
            let mut line = format!(
                "  {:<width$}  {:>6}  {}",
                path.path,
                percent(path.fill_rate()),
                types.collect::<Vec<_>>().join(", ")
            );
            if let Some([shortest, median, most, longest]) = path.lengths {
                line +=
                    &format!("; {shortest} to {longest} items, median {median}, 99% up to {most}");
            }
            if path.mixed {
                line += "; mixed types";
            }
            if path.rounded > 0 {
                line += &format!("; {} have too many digits for a float", path.rounded);
            }
            lines.push(line);
        }
        for kind in &self.kinds {
            let with = match kind.decided.is_empty() {
                true => "none of its own".into(),
                false => kind.decided.join(", "),
            };
            lines.push(format!(
                "kind {} = {:?}, {} of {}: {with}",
                kind.path,
                kind.value,
                percent(kind.share),
                kind.table
            ));
        }
        lines.join("\n")
    }
}

/// Of the column `types`: a list of the type and its count.
fn type_fields() -> Fields {
    Fields::from(vec![
        Field::new("type", DataType::Utf8, false),
        Field::new("count", DataType::UInt64, false),
    ])
}

impl JsonProfile {
    /// One row for each path.
    pub fn to_record_batch(&self) -> RecordBatch {
        let paths = &self.paths;
        let count = |f: fn(&JsonPath) -> u64| -> ArrayRef {
            Arc::new(
                paths
                    .iter()
                    .map(|path| Some(f(path)))
                    .collect::<UInt64Array>(),
            )
        };
        let length = |at: usize| -> ArrayRef {
            let lengths = paths.iter();
            let lengths = lengths.map(|path| path.lengths.map(|lengths| lengths[at] as u64));
            Arc::new(lengths.collect::<UInt64Array>())
        };
        let types = paths.iter().flat_map(|path| path.types());
        let (names, counts): (Vec<&str>, Vec<u64>) = types.unzip();
        let types = StructArray::new(
            type_fields(),
            vec![
                Arc::new(StringArray::from(names)),
                Arc::new(UInt64Array::from(counts)),
            ],
            None,
        );
        let item = Arc::new(Field::new("item", DataType::Struct(type_fields()), false));
        let types = ListArray::new(
            item,
            OffsetBuffer::from_lengths(paths.iter().map(|path| path.types.len())),
            Arc::new(types),
            None,
        );
        let text = |f: fn(&JsonPath) -> &str| -> ArrayRef {
            Arc::new(StringArray::from_iter_values(paths.iter().map(f)))
        };
        let fill_rate = paths.iter().map(|path| Some(path.fill_rate()));
        let mixed = paths.iter().map(|path| Some(path.mixed));
        let columns: [(&str, ArrayRef, bool); 13] = [
            ("path", text(|path| &path.path), false),
            ("table", text(|path| &path.table), false),
            ("rows", count(|path| path.rows), false),
            ("missing", count(|path| path.missing), false),
            ("nulls", count(|path| path.nulls), false),
            (
                "fill_rate",
                Arc::new(fill_rate.collect::<Float64Array>()),
                false,
            ),
            ("types", Arc::new(types), false),
            ("mixed", Arc::new(mixed.collect::<BooleanArray>()), false),
            ("rounded", count(|path| path.rounded), false),
            ("shortest", length(0), true),
            ("median", length(1), true),
            ("p99", length(2), true),
            ("longest", length(3), true),
        ];
        RecordBatch::try_from_iter_with_nullable(columns).expect("columns of one length")
    }
}
