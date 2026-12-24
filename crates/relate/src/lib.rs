//! Relationships between the columns of one source, on every row: which columns decide others
//! (each value of the first goes with one value of the second, allowing a share of rows that
//! break it), which columns or pairs of columns are keys, and which columns are filled on the
//! same rows.
//!
//! These are what a dimensional design is read from: a key column and the columns it decides
//! make a dimension, columns filled on the same rows make one fact or one record type.
//!
//! Every value is first turned into a number per column (its code; 0 for an empty value), so the
//! work after that is counting over arrays of numbers, on several threads. The deciding side is
//! compared as written (or with `Normalize::Words`), and a second table may give the decided side
//! compared more loosely.

use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::{Array, ArrayRef, AsArray, Float64Array, RecordBatchReader};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use arrow::error::ArrowError;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use foldhash::quality::FixedState;
use hashbrown::{HashMap, HashSet};
use lolusom_text::{needs_own_text, texts};

/// Every pair of columns is looked at, so time and memory grow with the square of their number.
const MOST_COLUMNS: usize = 4000;

/// Rows turned into text at a time.
const SLICE: usize = 8192;

/// What can go wrong.
#[derive(Debug, thiserror::Error)]
pub enum RelateError {
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error("{0}")]
    Shape(String),
}

/// How values are compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Normalize {
    /// As written.
    None,
    /// Runs of white space as one space, trimmed, in lower case: `' Alice  Smith'` is `'alice smith'`.
    #[default]
    Words,
}

/// Settings.
#[derive(Debug, Clone)]
pub struct Options {
    /// Report `a` decides `b` when at most this share of rows breaks it.
    pub max_broken: f64,
    /// ... and at least this share of rows has a value of `a` seen on another row too; otherwise a
    /// column that is almost unique would decide everything.
    pub min_support: f64,
    /// Columns go in one group of "filled on the same rows" when the rows they are filled on
    /// overlap by at least this share (of the rows either is filled on).
    pub same_rows: f64,
    /// A column is "partly filled" when filled on more than this share of rows and fewer than
    /// `1 - partly` of them.
    pub partly: f64,
    /// Most pairs of columns to report as keys, the ones with the fewest values first.
    pub max_pairs: usize,
    /// Threads; 0 for one per processor, up to 16.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            max_broken: 0.05,
            min_support: 0.3,
            same_rows: 0.95,
            partly: 0.005,
            max_pairs: 5,
            threads: 0,
        }
    }
}

/// `a` decides `b`: counted over the rows where both are filled.
#[derive(Debug, Clone, PartialEq)]
pub struct Decides {
    pub a: usize,
    pub b: usize,
    /// Rows where both are filled.
    pub rows: u64,
    /// Of those, rows whose value of `a` is on another such row too.
    pub repeated: u64,
    /// Rows that break it: in each group of one value of `a`, the rows without its commonest `b`.
    pub broken: u64,
}

impl Decides {
    pub fn broken_share(&self) -> f64 {
        if self.rows == 0 {
            0.0
        } else {
            self.broken as f64 / self.rows as f64
        }
    }
    pub fn support(&self) -> f64 {
        if self.rows == 0 {
            0.0
        } else {
            self.repeated as f64 / self.rows as f64
        }
    }
}

/// The relationships of one source.
#[derive(Debug, Clone)]
pub struct Relations {
    pub rows: u64,
    pub columns: Vec<String>,
    /// Distinct filled values per column (as compared on the deciding side).
    pub distinct: Vec<u64>,
    /// Filled rows per column.
    pub filled: Vec<u64>,
    /// Filled on every row, and no value twice.
    pub unique: Vec<bool>,
    /// Every pair that holds within the options, by `a` and then `b`. Columns with only one value
    /// are left out on both sides, and so is a unique `a`, unless `min_support` is 0.
    pub decides: Vec<Decides>,
    /// Pairs of columns unique together, both filled on every row; only looked for when no single
    /// column is unique.
    pub pair_keys: Vec<(usize, usize)>,
    /// Partly filled columns, grouped by the rows they are filled on, each group with its count of
    /// rows filled (those of its first column).
    pub filled_groups: Vec<(Vec<usize>, u64)>,
    /// Groups (by their place in `filled_groups`) that are never filled on the same row.
    pub apart: Vec<(usize, usize)>,
}

/// Columns filled on the same rows, and how many rows they are filled on.
type FilledGroup = (Vec<usize>, u64);

/// One column as codes: 0 for empty, 1.. for its distinct values in order of first sight.
struct Coded {
    codes: Vec<u32>,
    distinct: u32,
}

fn normalized<'a>(text: &'a str, how: Normalize, buffer: &'a mut String) -> &'a str {
    match how {
        Normalize::None => text,
        Normalize::Words => {
            buffer.clear();
            for (i, word) in text.split_whitespace().enumerate() {
                if i > 0 {
                    buffer.push(' ');
                }
                if word.is_ascii() {
                    buffer.extend(word.chars().map(|c| c.to_ascii_lowercase()));
                } else {
                    buffer.push_str(&word.to_lowercase()); // by word: a Greek sigma that ends one
                }
            }
            buffer
        }
    }
}

impl Coded {
    /// Room for `more` rows. Grows by an eighth, not by doubling: this is most of the memory.
    fn make_room(&mut self, more: usize) {
        let needed = self.codes.len() + more;
        if needed > self.codes.capacity() {
            let grown = needed.max(self.codes.len() + self.codes.len() / 8);
            self.codes.reserve_exact(grown - self.codes.len());
        }
    }
}

/// Calls `f` for every row, in order: with its value as text, or with `None` if it has none.
/// As in `check_key`, NaN and infinite numbers are no values, and minus zero is zero. Different
/// values have different texts, also bytes and lists.
fn for_each_value(array: &ArrayRef, f: &mut dyn FnMut(Option<&str>)) -> Result<(), ArrowError> {
    match array.data_type() {
        DataType::Utf8 => array.as_string::<i32>().iter().for_each(f),
        DataType::LargeUtf8 => array.as_string::<i64>().iter().for_each(f),
        DataType::Utf8View => array.as_string_view().iter().for_each(f),
        kind if needs_own_text(kind) => texts(array, false)?.iter().for_each(f),
        DataType::Dictionary(_, values) => return for_each_value(&cast(array, values)?, f),
        DataType::RunEndEncoded(_, values) => {
            return for_each_value(&cast(array, values.data_type())?, f);
        }
        kind if kind.is_floating() => {
            let numbers = cast(array, &DataType::Float64)?;
            let numbers: Float64Array = numbers
                .as_primitive::<Float64Type>()
                .iter()
                .map(|v| v.filter(|v| v.is_finite()).map(|v| v + 0.0))
                .collect();
            let text = cast(&numbers, &DataType::Utf8)?;
            text.as_string::<i32>().iter().for_each(f);
        }
        _ => {
            // The cast is quick, but gives null for a value without a text, such as a date far
            // outside the calendar, or fails. That is still a value, and the formatter shows it, or
            // says which it is.
            let text = cast(array, &DataType::Utf8).ok();
            let text = text.as_ref().map(|text| text.as_string::<i32>());
            let nulls = array.logical_nulls();
            let formatter = ArrayFormatter::try_new(array, &FormatOptions::default())?;
            for i in 0..array.len() {
                match text.filter(|text| text.is_valid(i)) {
                    Some(text) => f(Some(text.value(i))),
                    None if nulls.as_ref().is_some_and(|n| n.is_null(i)) => f(None),
                    None => {
                        let shown = formatter.value(i).try_to_string();
                        f(Some(&shown.unwrap_or_else(|e| e.to_string())));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Reads every batch and codes every column.
fn code_all(
    reader: impl RecordBatchReader,
    how: Normalize,
) -> Result<(Vec<String>, Vec<Coded>), RelateError> {
    let names: Vec<String> = reader
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let mut maps: Vec<HashMap<Box<str>, u32, FixedState>> = names
        .iter()
        .map(|_| HashMap::with_hasher(FixedState::default()))
        .collect();
    let mut cols: Vec<Coded> = names
        .iter()
        .map(|_| Coded {
            codes: Vec::new(),
            distinct: 0,
        })
        .collect();
    let mut buffer = String::new();
    for batch in reader {
        let batch = batch?;
        for (j, array) in batch.columns().iter().enumerate() {
            let (col, map) = (&mut cols[j], &mut maps[j]);
            col.make_room(array.len());
            for from in (0..array.len()).step_by(SLICE) {
                let slice = array.slice(from, SLICE.min(array.len() - from));
                for_each_value(&slice, &mut |value| {
                    let v = value.map_or("", |v| normalized(v, how, &mut buffer));
                    let code = if v.trim().is_empty() {
                        0
                    } else if let Some(&code) = map.get(v) {
                        code
                    } else {
                        col.distinct += 1;
                        map.insert(v.into(), col.distinct);
                        col.distinct
                    };
                    col.codes.push(code);
                })
                .map_err(|e| RelateError::Shape(format!("column {:?}: {e}", names[j])))?;
            }
        }
    }
    Ok((names, cols))
}

/// The rows of each value of a column, one value after the other, and where those of each start.
struct Groups {
    start: Vec<u32>,
    rows: Vec<u32>,
}

fn groups(col: &Coded) -> Groups {
    // First where the rows of each value end; filling in from the last row moves that to the start.
    let mut start = vec![0u32; col.distinct as usize + 2];
    for &c in col.codes.iter().filter(|&&c| c > 0) {
        start[c as usize] += 1;
    }
    for i in 1..start.len() {
        start[i] += start[i - 1];
    }
    let mut rows = vec![0u32; start[start.len() - 1] as usize];
    for (r, &c) in col.codes.iter().enumerate().rev().filter(|&(_, &c)| c > 0) {
        start[c as usize] -= 1;
        rows[start[c as usize] as usize] = r as u32;
    }
    Groups { start, rows }
}

/// Counts `a -> b`. Stops early once more rows break it than `max_broken` of `a`'s filled rows
/// could allow, returning `None`.
fn count_pair(
    g: &Groups,
    b: &Coded,
    seen: &mut [u32],
    touched: &mut Vec<u32>,
    limit: u64,
) -> Option<Decides> {
    let (mut rows, mut repeated, mut broken) = (0u64, 0u64, 0u64);
    for w in g.start.windows(2) {
        let group = &g.rows[w[0] as usize..w[1] as usize];
        if group.len() == 1 {
            rows += u64::from(b.codes[group[0] as usize] > 0);
            continue;
        }
        let (mut n, mut most) = (0u32, 0u32);
        for &r in group {
            let v = b.codes[r as usize];
            if v == 0 {
                continue;
            }
            n += 1;
            let s = &mut seen[v as usize];
            if *s == 0 {
                touched.push(v);
            }
            *s += 1;
            most = most.max(*s);
        }
        for &v in touched.iter() {
            seen[v as usize] = 0;
        }
        touched.clear();
        rows += u64::from(n);
        if n >= 2 {
            repeated += u64::from(n);
        }
        broken += u64::from(n - most);
        if broken > limit {
            return None;
        }
    }
    Some(Decides {
        a: 0,
        b: 0,
        rows,
        repeated,
        broken,
    })
}

/// How many rows may break a pair before counting can stop. Rounded up: a product that comes out just
/// under a whole number must not refuse a pair at exactly the share allowed; the share itself decides.
fn early_stop(max_broken: f64, filled: u64) -> u64 {
    (max_broken * filled as f64).ceil() as u64
}

fn threads(wanted: usize) -> usize {
    let n = if wanted == 0 {
        std::thread::available_parallelism().map_or(4, usize::from)
    } else {
        wanted
    };
    n.clamp(1, 16)
}

/// Pairs of columns unique together (both filled on every row), fewest values first.
fn pair_keys(cols: &[Coded], rows: usize, options: &Options) -> Vec<(usize, usize)> {
    let full: Vec<usize> = (0..cols.len())
        .filter(|&j| {
            let c = &cols[j];
            c.distinct >= 2 && (c.distinct as usize) < rows && c.codes.iter().all(|&v| v > 0)
        })
        .collect();
    let mut candidates = Vec::new();
    for (x, &a) in full.iter().enumerate() {
        for &b in &full[x + 1..] {
            let product = u64::from(cols[a].distinct) * u64::from(cols[b].distinct);
            if product >= rows as u64 {
                candidates.push((product, a, b));
            }
        }
    }
    candidates.sort_unstable();
    let mut found = Vec::new();
    let mut seen: HashSet<u64, FixedState> = HashSet::with_hasher(FixedState::default());
    for (_, a, b) in candidates {
        seen.clear();
        let (ca, cb) = (&cols[a].codes, &cols[b].codes);
        if (0..rows).all(|r| seen.insert(u64::from(ca[r]) << 32 | u64::from(cb[r]))) {
            found.push((a, b));
            if found.len() == options.max_pairs {
                break;
            }
        }
    }
    found
}

/// Partly filled columns grouped by their filled rows, and which groups never meet.
fn filled_groups(
    cols: &[Coded],
    rows: usize,
    options: &Options,
) -> (Vec<FilledGroup>, Vec<(usize, usize)>) {
    let words = rows.div_ceil(64);
    let bits = |c: &Coded| {
        let mut b = vec![0u64; words];
        for (r, &v) in c.codes.iter().enumerate() {
            if v > 0 {
                b[r / 64] |= 1 << (r % 64);
            }
        }
        b
    };
    let count = |b: &[u64]| b.iter().map(|w| u64::from(w.count_ones())).sum::<u64>();
    let mut groups: Vec<(Vec<usize>, Vec<u64>, u64)> = Vec::new();
    for (j, c) in cols.iter().enumerate() {
        let filled = c.codes.iter().filter(|&&v| v > 0).count() as f64 / rows.max(1) as f64;
        if !(filled > options.partly && filled < 1.0 - options.partly) {
            continue;
        }
        let b = bits(c);
        let n = count(&b);
        let mut placed = false;
        for g in &mut groups {
            let both =
                g.1.iter()
                    .zip(&b)
                    .map(|(x, y)| u64::from((x & y).count_ones()))
                    .sum::<u64>();
            let either = g.2 + n - both;
            if both as f64 >= options.same_rows * either as f64 {
                g.0.push(j);
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push((vec![j], b, n));
        }
    }
    let mut apart = Vec::new();
    for x in 0..groups.len() {
        for y in x + 1..groups.len() {
            if groups[x]
                .1
                .iter()
                .zip(&groups[y].1)
                .all(|(p, q)| p & q == 0)
            {
                apart.push((x, y));
            }
        }
    }
    (
        groups.into_iter().map(|(cols, _, n)| (cols, n)).collect(),
        apart,
    )
}

/// Works out the relationships of one source. `decided`, when given, has the same columns and rows,
/// with the values to compare on the decided side (for example written more loosely); otherwise the
/// decided side is `source` itself.
pub fn relate(
    source: impl RecordBatchReader,
    decided: Option<Box<dyn RecordBatchReader + Send>>,
    how: Normalize,
    options: &Options,
) -> Result<Relations, RelateError> {
    let count = source.schema().fields().len();
    if count > MOST_COLUMNS {
        return Err(RelateError::Shape(format!(
            "{count} columns: at most {MOST_COLUMNS}, as every pair of them is looked at"
        )));
    }
    let (names, cols) = code_all(source, how)?;
    let rows = cols.first().map_or(0, |c| c.codes.len());
    if rows > u32::MAX as usize {
        return Err(RelateError::Shape(format!(
            "{rows} rows: at most {} for now",
            u32::MAX
        )));
    }
    let loose = match decided {
        Some(reader) => {
            let (other, lcols) =
                code_all(reader, how).map_err(|e| RelateError::Shape(format!("decided: {e}")))?;
            if other != names {
                return Err(RelateError::Shape(
                    "decided must have the same columns as the source, in the same order".into(),
                ));
            }
            let its_rows = lcols.first().map_or(0, |c| c.codes.len());
            if its_rows != rows {
                return Err(RelateError::Shape(format!(
                    "decided must have as many rows as the source: {its_rows}, not {rows}"
                )));
            }
            Some(lcols)
        }
        None => None,
    };
    let b_side: &[Coded] = loose.as_deref().unwrap_or(&cols);
    let filled: Vec<u64> = cols
        .iter()
        .map(|c| c.codes.iter().filter(|&&v| v > 0).count() as u64)
        .collect();
    let unique: Vec<bool> = cols
        .iter()
        .zip(&filled)
        .map(|(c, &f)| rows > 0 && f == rows as u64 && c.distinct as usize == rows)
        .collect();

    // a: 2 values or more, and not one per row, which has no support at all; b: 2 values or more
    let deciders: Vec<usize> = (0..cols.len())
        .filter(|&j| cols[j].distinct >= 2)
        .filter(|&j| (cols[j].distinct as usize) < rows || options.min_support <= 0.0)
        .collect();
    let widest = b_side
        .iter()
        .map(|c| c.distinct as usize)
        .max()
        .unwrap_or(0)
        + 1;
    let next = AtomicUsize::new(0);
    let mut decides: Vec<Decides> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads(options.threads).min(deciders.len().max(1)))
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    let mut seen = vec![0u32; widest];
                    let mut touched = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&a) = deciders.get(i) else { break };
                        let g = groups(&cols[a]);
                        let limit = early_stop(options.max_broken, filled[a]);
                        for (b, bcol) in b_side.iter().enumerate() {
                            if b == a || cols[b].distinct < 2 {
                                continue;
                            }
                            if let Some(mut d) =
                                count_pair(&g, bcol, &mut seen, &mut touched, limit)
                                && d.rows > 0
                                && d.support() >= options.min_support
                                && d.broken_share() <= options.max_broken
                            {
                                d.a = a;
                                d.b = b;
                                out.push(d);
                            }
                        }
                    }
                    out
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| {
                h.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    decides.sort_by_key(|d| (d.a, d.b));

    let pair_keys = if options.max_pairs == 0 || unique.iter().any(|&u| u) || rows < 2 {
        Vec::new()
    } else {
        pair_keys(&cols, rows, options)
    };
    let (filled_groups, apart) = filled_groups(&cols, rows, options);
    Ok(Relations {
        rows: rows as u64,
        columns: names,
        distinct: cols.iter().map(|c| u64::from(c.distinct)).collect(),
        filled,
        unique,
        decides,
        pair_keys,
        filled_groups,
        apart,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{RecordBatch, RecordBatchIterator, StringArray};
    use arrow::datatypes::{Field, Schema};

    use super::*;

    fn table(
        cols: &[(&str, &[&str])],
    ) -> RecordBatchIterator<std::vec::IntoIter<Result<RecordBatch, ArrowError>>> {
        let schema = Arc::new(Schema::new(
            cols.iter()
                .map(|(n, _)| Field::new(*n, DataType::Utf8, true))
                .collect::<Vec<_>>(),
        ));
        let arrays = cols
            .iter()
            .map(|(_, v)| {
                Arc::new(StringArray::from(
                    v.iter().map(|s| Some(*s)).collect::<Vec<_>>(),
                )) as _
            })
            .collect();
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema)
    }

    fn holds(r: &Relations, a: &str, b: &str) -> Option<Decides> {
        let (ia, ib) = (
            r.columns.iter().position(|c| c == a)?,
            r.columns.iter().position(|c| c == b)?,
        );
        r.decides.iter().find(|d| d.a == ia && d.b == ib).cloned()
    }

    #[test]
    fn customer_decides_name_not_the_reverse_of_an_amount() {
        let t = table(&[
            ("order", &["1", "2", "3", "4", "5", "6"]),
            ("customer", &["c1", "c1", "c2", "c2", "c3", "c3"]),
            ("name", &["Ann", "ann ", "Bob", "Bob", "Cy", "Cy"]),
            ("amount", &["5", "7", "5", "9", "1", "2"]),
        ]);
        let r = relate(t, None, Normalize::Words, &Options::default()).unwrap();
        assert!(r.unique[0]);
        let d = holds(&r, "customer", "name").unwrap();
        assert_eq!((d.rows, d.repeated, d.broken), (6, 6, 0));
        assert!(holds(&r, "customer", "amount").is_none());
        assert!(
            holds(&r, "order", "name").is_none(),
            "a unique column decides nothing"
        );
        assert!(
            r.pair_keys.is_empty(),
            "no pairs are looked for when a column is unique"
        );
    }

    #[test]
    fn a_share_of_broken_rows_is_allowed() {
        let mut a = vec!["x"; 50];
        a.extend(vec!["y"; 50]);
        let mut b = vec!["1"; 50];
        b.extend(vec!["2"; 50]);
        b[0] = "9"; // one row of 100 breaks it
        let r = relate(
            table(&[("a", &a), ("b", &b)]),
            None,
            Normalize::None,
            &Options::default(),
        )
        .unwrap();
        let d = holds(&r, "a", "b").unwrap();
        assert_eq!(d.broken, 1);
        let strict = Options {
            max_broken: 0.0,
            ..Options::default()
        };
        let r = relate(
            table(&[("a", &a), ("b", &b)]),
            None,
            Normalize::None,
            &strict,
        )
        .unwrap();
        assert!(holds(&r, "a", "b").is_none());
    }

    #[test]
    fn exactly_the_share_allowed_still_holds() {
        // For some of these, share * rows rounds to just under the broken rows: 15 / 44 * 44 is less than 15.
        for rows in 4..120usize {
            for broken in 1..rows / 2 {
                let a = vec!["x"; rows];
                let mut b = vec!["1"; rows - broken];
                b.extend(vec!["2"; broken]);
                let options = Options {
                    max_broken: broken as f64 / rows as f64,
                    ..Options::default()
                };
                let t = table(&[("a", &a), ("b", &b)]);
                let cols = code_all(t, Normalize::None).unwrap().1;
                let g = groups(&cols[0]);
                let limit = early_stop(options.max_broken, rows as u64);
                let d = count_pair(&g, &cols[1], &mut [0; 8], &mut Vec::new(), limit);
                assert!(
                    d.is_some_and(|d| d.broken_share() <= options.max_broken),
                    "{broken} of {rows}"
                );
            }
        }
    }

    #[test]
    fn no_pairs_are_looked_for_when_none_are_wanted() {
        let cols: &[(&str, &[&str])] =
            &[("a", &["1", "1", "2", "2"]), ("b", &["1", "2", "1", "2"])];
        let r = relate(
            table(cols),
            None,
            Normalize::None,
            &Options {
                max_pairs: 0,
                ..Options::default()
            },
        )
        .unwrap();
        assert!(r.pair_keys.is_empty());
    }

    #[test]
    fn two_columns_make_a_key_and_record_types_are_apart() {
        let t = table(&[
            ("country", &["uk", "uk", "fr", "fr"]),
            ("year", &["2024", "2025", "2024", "2025"]),
            ("tap", &["1", "", "3", ""]),
            ("refund", &["", "2", "", "4"]),
        ]);
        let options = Options {
            partly: 0.0,
            ..Options::default()
        };
        let r = relate(t, None, Normalize::None, &options).unwrap();
        assert_eq!(r.pair_keys, vec![(0, 1)]);
        assert_eq!(r.filled_groups.len(), 2);
        assert_eq!(r.apart, vec![(0, 1)]);
    }

    #[test]
    fn the_decided_side_can_be_compared_more_loosely() {
        let src = table(&[
            ("id", &["a", "a", "b", "b"]),
            ("firm", &["Acme Ltd", "ACME LIMITED", "Bo", "Bo"]),
        ]);
        let loose = table(&[
            ("id", &["a", "a", "b", "b"]),
            ("firm", &["acme", "acme", "bo", "bo"]),
        ]);
        let r = relate(
            src,
            Some(Box::new(loose)),
            Normalize::None,
            &Options {
                max_broken: 0.0,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(holds(&r, "id", "firm").unwrap().broken, 0);
    }
}
