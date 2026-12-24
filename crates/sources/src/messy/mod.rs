//! Messy exports: CSV files with more in them than a header and rows. Lines before the header, the
//! header again at each page, a row of units, subtotals, `N/A` for nothing, `2.434,10` for a number.
//!
//! What is no data is left out, and all of it is told in [`Messy`]. Values stay text, as written.
//! The file is read twice, a part at a time, so it can be larger than memory: whether a row is a
//! subtotal is known only when it is known how full a usual row is.
//!
//! White space, digits, letters without case, numbers and dates are read as Python reads them, with
//! the tables of Python 3.13. Only characters newer than those can come out otherwise.

mod decode;
mod header;
mod tables;
mod written;

use std::borrow::Cow;
use std::fs::File;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::SystemTime;

use arrow::array::{ArrayRef, RecordBatch, RecordBatchReader, StringBuilder};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;
use regex::Regex;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use self::decode::Decoded;
use self::written::{casefold, digit, is_date, is_digit, is_number, strip};
use crate::csv::{Quotes, Watched};
use crate::{BatchReader, SourceError, batch_rows};

/// What is written for nothing. Compared without case and the white space around it.
const NOTHING: [&str; 12] = [
    "null", "n/a", "#n/a", "none", "nil", "nan", "-", "--", "(null)", "(blank)", "<null>",
    "missing",
];

/// The header is looked for in this many lines.
const HEAD: usize = 30;
/// The row of units is told from this many rows, itself included.
const FIRST: usize = 60;
/// A batch is full at this much text, also with fewer rows than usual.
const FULL: usize = 64 << 20;
/// How many of the left-out rows are kept to show.
const SHOWN: usize = 20;

/// How to look through a file.
#[derive(Debug, Clone)]
pub struct How {
    /// Without one, the file is UTF-8, or UTF-16 if it starts with its mark.
    pub encoding: Option<String>,
    /// Without one, it is found: a comma, semicolon, tab or `|`.
    pub delimiter: Option<u8>,
    /// What is written for nothing.
    pub nothing: Vec<String>,
    /// Whether rows can have numbers written as `2.434,10`.
    pub decimal_comma: bool,
}

impl Default for How {
    fn default() -> Self {
        How {
            encoding: None,
            delimiter: None,
            nothing: NOTHING.map(String::from).to_vec(),
            decimal_comma: true,
        }
    }
}

type Stamp = (u64, Option<SystemTime>);

/// A messy file, looked through once.
#[derive(Debug, Clone)]
pub struct Messy {
    path: PathBuf,
    encoding: Option<String>,
    /// The file as it was then: it must be the same when the rows are read.
    stamp: Stamp,
    lines_before: usize,
    /// The lines before the header that say something.
    pub before: Vec<String>,
    pub delimiter: u8,
    /// The names of the columns, as written.
    pub columns: Vec<String>,
    rules: Rules,
    /// Rows of data.
    pub rows: u64,
    /// The header, again.
    pub headers_again: u64,
    /// The row of units under the header: a unit per column, empty if it has none.
    pub units: Option<Vec<String>>,
    /// Subtotals, totals and trailers: their places among the rows, before any was left out.
    totals: Vec<u64>,
    /// The first of those rows, as they were.
    pub totals_seen: Vec<Vec<String>>,
    /// Texts for nothing that were taken out per column, and the columns by the first of them.
    pub nothings: Vec<u64>,
    pub nothings_order: Vec<usize>,
    /// Rows with numbers written as `2.434,10`, and how many cells of each column are written as
    /// `2434.10` now.
    pub decimal_comma_rows: u64,
    pub decimal_commas: Vec<u64>,
    /// Rows with something in more cells than there are columns, which is cut off.
    pub too_long: u64,
}

impl Messy {
    /// Looks through a file.
    pub fn find(path: &Path, how: &How) -> Result<Messy, SourceError> {
        decode::check_kind(path)?;
        let encoding = how.encoding.as_deref();
        let mut head = decode::open(path, encoding)?;
        let mut lines: Vec<String> = Vec::new();
        for _ in 0..HEAD {
            let line = next_line(&mut head)?;
            if line.is_empty() {
                break;
            }
            lines.push(decode::text(line, lines.len() + 1)?);
        }
        drop(head);
        if let Some(at) = lines.iter().position(|line| line.contains('\0')) {
            let line = at + 1;
            return Err(SourceError::Csv(format!(
                "line {line} has a zero byte. This is no text, or UTF-16: then pass encoding=\"utf-16le\""
            )));
        }
        let (delimiter, lines_before) = header::find(&lines, how.delimiter);
        let before = lines[..lines_before].iter().map(|line| strip(line));
        let mut messy = Messy {
            path: path.to_path_buf(),
            encoding: how.encoding.clone(),
            stamp: stamp(path)?,
            lines_before,
            before: before
                .filter(|line| !line.is_empty())
                .map(str::to_string)
                .collect(),
            delimiter,
            columns: Vec::new(),
            rules: Rules::default(),
            rows: 0,
            headers_again: 0,
            units: None,
            totals: Vec::new(),
            totals_seen: Vec::new(),
            nothings: Vec::new(),
            nothings_order: Vec::new(),
            decimal_comma_rows: 0,
            decimal_commas: Vec::new(),
            too_long: 0,
        };
        let mut records = messy.records()?;
        let mut record = csv::StringRecord::new();
        if !records.next(&mut record)? {
            return Err(SourceError::NoHeader);
        }
        messy.columns = record.iter().map(str::to_string).collect();
        messy.nothings = vec![0; messy.columns.len()];
        messy.decimal_commas = vec![0; messy.columns.len()];
        messy.rules = Rules::new(&messy.columns, how);
        messy.look_through(records)?;
        Ok(messy)
    }

    /// The first pass, over all rows.
    fn look_through(&mut self, mut records: Records) -> Result<(), SourceError> {
        let columns = self.columns.len();
        let rules = self.rules.clone();
        let mut record = csv::StringRecord::new();
        let mut first: Vec<Vec<String>> = Vec::new();
        // How many rows have so many cells filled, and the rows that may be totals.
        let mut full = vec![0u64; columns + 1];
        let mut maybe: Vec<(u64, usize)> = Vec::new();
        let mut maybe_seen: Vec<(u64, Vec<String>)> = Vec::new();
        let mut rows = 0u64;
        while records.next(&mut record)? {
            // Arrow counts text in 32 bits, and a batch may have some already.
            if record
                .iter()
                .any(|cell| cell.len() > i32::MAX as usize - 2 * FULL)
            {
                let message = "a cell of about 2 GB: is a quote not closed?";
                return Err(SourceError::Csv(message.to_string()));
            }
            let row = match rules.clean(&record) {
                Row::Blank => continue,
                Row::Header => {
                    self.headers_again += 1;
                    continue;
                }
                Row::Data(row) => row,
            };
            self.too_long += u64::from(row.too_long);
            if let Some(changed) = &row.decimal_comma {
                self.decimal_comma_rows += 1;
                for &column in changed {
                    self.decimal_commas[column] += 1;
                }
            }
            for &column in &row.nothings {
                if self.nothings[column] == 0 {
                    self.nothings_order.push(column);
                }
                self.nothings[column] += 1;
            }
            let filled = filled(&row.cells);
            full[filled] += 1;
            // A usual row has at most all cells filled.
            if filled as f64 <= 0.6 * columns as f64 && row.cells.iter().any(|c| says_total(c)) {
                maybe.push((rows, filled));
                if maybe_seen.len() < 50 * SHOWN {
                    maybe_seen.push((rows, record.iter().map(str::to_string).collect()));
                }
            }
            if first.len() < FIRST {
                first.push(row.cells.iter().map(|cell| cell.to_string()).collect());
            }
            rows += 1;
        }
        records.reader.get_ref().quotes.check()?;
        if rows > 20 && has_units(&first) {
            full[filled(&first[0])] -= 1;
            rows -= 1;
            maybe.retain(|&(row, _)| row > 0);
            let units = first[0].iter().map(|cell| strip(cell).to_string());
            self.units = Some(units.collect());
        }
        let usual = median(&full);
        let totals = maybe
            .iter()
            .filter(|&&(_, filled)| filled as f64 <= 0.6 * usual);
        self.totals = totals.map(|&(row, _)| row).collect();
        let seen = maybe_seen.into_iter();
        let seen = seen.filter(|(row, _)| self.totals.binary_search(row).is_ok());
        self.totals_seen = seen.map(|(_, cells)| cells).take(SHOWN).collect();
        self.rows = rows - self.totals.len() as u64;
        Ok(())
    }

    /// Subtotals, totals and trailers left out.
    pub fn totals(&self) -> u64 {
        self.totals.len() as u64
    }

    /// The records of the file, from the header on.
    fn records(&self) -> Result<Records, SourceError> {
        let mut input = decode::open(&self.path, self.encoding.as_deref())?;
        for _ in 0..self.lines_before {
            next_line(&mut input)?;
        }
        let reader = csv::ReaderBuilder::new()
            .delimiter(self.delimiter)
            .has_headers(false)
            .flexible(true)
            .buffer_capacity(1 << 17)
            .from_reader(Watched {
                input,
                quotes: Quotes::new(self.delimiter, self.lines_before as u64),
            });
        Ok(Records {
            reader,
            path: self.path.clone(),
            encoding: self.encoding.clone(),
        })
    }

    /// The columns: all text, and null where there is nothing.
    pub fn schema(&self) -> SchemaRef {
        let field = |name: &String| Field::new(name, DataType::Utf8, true);
        Arc::new(Schema::new(
            self.columns.iter().map(field).collect::<Vec<_>>(),
        ))
    }

    /// Reads the rows, a part at a time. Can be done more than once.
    pub fn open(&self) -> Result<BatchReader, SourceError> {
        if stamp(&self.path)? != self.stamp {
            return Err(SourceError::Csv(format!(
                "{} was changed after it was looked through",
                self.path.display()
            )));
        }
        let mut records = self.records()?;
        records.next(&mut csv::StringRecord::new())?;
        // The row of units is the first one, and `totals` counts it.
        let units = self.units.iter().map(|_| 0);
        Ok(Box::new(Rows {
            records,
            schema: self.schema(),
            rules: self.rules.clone(),
            stamp: self.stamp,
            left_out: units.chain(self.totals.iter().copied()).collect(),
            row: 0,
            next_left_out: 0,
            left: self.rows,
            done: false,
        }))
    }
}

fn stamp(path: &Path) -> Result<Stamp, SourceError> {
    let metadata = File::open(path)?.metadata()?;
    Ok((metadata.len(), metadata.modified().ok()))
}

/// The bytes up to and with the next end of a line: `\n`, `\r\n` or `\r`. None at the end.
fn next_line(input: &mut impl BufRead) -> Result<Vec<u8>, SourceError> {
    let mut line = Vec::new();
    loop {
        let part = input.fill_buf()?;
        if part.is_empty() {
            return Ok(line);
        }
        let end = part.iter().position(|b| matches!(b, b'\n' | b'\r'));
        let taken = end.map_or(part.len(), |end| end + 1);
        let last = part[taken - 1];
        line.extend_from_slice(&part[..taken]);
        input.consume(taken);
        if end.is_some() {
            if last == b'\r' && input.fill_buf()?.first() == Some(&b'\n') {
                line.push(b'\n');
                input.consume(1);
            }
            return Ok(line);
        }
    }
}

struct Records {
    reader: csv::Reader<Watched<Decoded>>,
    path: PathBuf,
    encoding: Option<String>,
}

impl Records {
    fn next(&mut self, record: &mut csv::StringRecord) -> Result<bool, SourceError> {
        let read = self.reader.read_record(record);
        read.map_err(|error| match error.into_kind() {
            csv::ErrorKind::Io(error) => SourceError::Io(error),
            csv::ErrorKind::Utf8 { .. } => self.not_utf8(),
            other => SourceError::Csv(format!("{other:?}")),
        })
    }

    /// The error for text that is not UTF-8. The reader does not count all kinds of line ends, so
    /// the line is looked for here.
    fn not_utf8(&self) -> SourceError {
        let find = || -> Result<u64, SourceError> {
            let mut input = decode::open(&self.path, self.encoding.as_deref())?;
            let mut line = 1;
            loop {
                let bytes = next_line(&mut input)?;
                if bytes.is_empty() || std::str::from_utf8(&bytes).is_err() {
                    return Ok(line);
                }
                line += 1;
            }
        };
        find().map_or_else(|error| error, decode::not_utf8)
    }
}

/// What a row is looked through for.
#[derive(Debug, Clone, Default)]
struct Rules {
    /// The names of the columns, to compare without case.
    names: Arc<[String]>,
    nothing: Arc<[String]>,
    decimal_comma: bool,
}

enum Row<'a> {
    /// Nothing in any cell.
    Blank,
    Header,
    Data(Data<'a>),
}

struct Data<'a> {
    /// As many as there are columns; empty for nothing.
    cells: Vec<Cow<'a, str>>,
    /// The columns with a text for nothing.
    nothings: Vec<usize>,
    /// If the row has decimal commas: the columns of the cells written anew.
    decimal_comma: Option<Vec<usize>>,
    too_long: bool,
}

impl Rules {
    fn new(columns: &[String], how: &How) -> Rules {
        let one_way = |text: &String| casefold(strip(&text.nfc().collect::<String>())).into_owned();
        let names = columns
            .iter()
            .map(|name| casefold(strip(name)).into_owned());
        Rules {
            names: names.collect(),
            nothing: how.nothing.iter().map(one_way).collect(),
            decimal_comma: how.decimal_comma,
        }
    }

    fn clean<'a>(&self, record: &'a csv::StringRecord) -> Row<'a> {
        let columns = self.names.len();
        if record.iter().all(|cell| strip(cell).is_empty()) {
            return Row::Blank;
        }
        if self.is_header(record) {
            return Row::Header;
        }
        let mut over = record.iter().skip(columns);
        let too_long = over.any(|cell| !strip(cell).is_empty());
        let mut cells: Vec<Cow<str>> = Vec::with_capacity(columns);
        // One way to write `Siobhán`.
        cells.extend(record.iter().take(columns).map(|cell| {
            if cell.is_ascii() || is_nfc_quick(cell.chars()) == IsNormalized::Yes {
                Cow::Borrowed(cell)
            } else {
                Cow::Owned(cell.nfc().collect())
            }
        }));
        cells.resize(columns, Cow::Borrowed(""));
        let mut decimal_comma = None;
        if self.decimal_comma {
            decimal_comma = decimal_point(&mut cells);
        }
        let mut nothings = Vec::new();
        for (column, cell) in cells.iter_mut().enumerate() {
            if self.is_nothing(cell) {
                *cell = Cow::Borrowed("");
                nothings.push(column);
            }
        }
        Row::Data(Data {
            cells,
            nothings,
            decimal_comma,
            too_long,
        })
    }

    /// Whether at least 8 of 10 cells under a name are that name, and there is nothing under no name:
    /// `Berlin,0` under `,0` is a row.
    fn is_header(&self, record: &csv::StringRecord) -> bool {
        let named = || {
            self.names
                .iter()
                .enumerate()
                .filter(|(_, name)| !name.is_empty())
        };
        let mut left = named().count();
        let needed = 0.8 * left as f64;
        let mut same = 0;
        for (at, name) in named() {
            if ((same + left) as f64) < needed {
                return false;
            }
            left -= 1;
            let cell = strip(record.get(at).unwrap_or(""));
            same += usize::from(if cell.is_ascii() && name.is_ascii() {
                cell.eq_ignore_ascii_case(name)
            } else {
                casefold(cell) == *name
            });
        }
        let unnamed = self
            .names
            .iter()
            .zip(record)
            .filter(|(name, _)| name.is_empty());
        let mut unnamed = unnamed.map(|(_, cell)| strip(cell));
        same > 0 && same as f64 >= needed && unnamed.all(str::is_empty)
    }

    fn is_nothing(&self, cell: &str) -> bool {
        if cell.is_empty() {
            return false;
        }
        let cell = strip(cell);
        if cell.is_ascii() {
            let same = |n: &String| n.len() == cell.len() && cell.eq_ignore_ascii_case(n);
            return self.nothing.iter().any(same);
        }
        let folded = casefold(cell);
        self.nothing.iter().any(|n| folded == *n)
    }
}

fn filled<T: AsRef<str>>(cells: &[T]) -> usize {
    cells
        .iter()
        .filter(|cell| !strip(cell.as_ref()).is_empty())
        .count()
}

/// Writes the numbers of a row with a decimal point, if the row has them with a decimal comma, and
/// says in which columns. That is so if one cell can be nothing else: `12,5`, `2.434,10` or
/// `1 234,56`. Then `2.410` is 2410 in that row, but `192.168.178.100` is no number.
fn decimal_point(cells: &mut [Cow<str>]) -> Option<Vec<usize>> {
    static PATTERNS: LazyLock<[Regex; 3]> = LazyLock::new(|| {
        let after = r"[\s\x1c-\x1f]*[^\d\s\x1c-\x1f,.]{0,3}";
        let spaced = r"\d{1,3}(?:[ \u{a0}\u{202f}]\d{3})+";
        let dotted = r"\d{1,3}(?:\.\d{3})+";
        [
            format!(r"^[^\d,.\-]*-?(?:{dotted},\d+|{spaced},\d{{1,2}}|\d+,\d{{1,2}}){after}$"),
            format!(r"^([^\d\-]*?)(-?{spaced}),(\d+)({after})$"),
            format!(r"^([^\d\-]*?)(-?{dotted}|-?\d+)(,\d+)?({after})$"),
        ]
        .map(|pattern| Regex::new(&pattern).expect("a pattern of our own"))
    });
    let [sure, spaced, number] = &*PATTERNS;
    let is_sure = |cell: &Cow<str>| cell.contains(',') && sure.is_match(strip(cell));
    if !cells.iter().any(is_sure) {
        return None;
    }
    let mut changed = Vec::new();
    for (column, cell) in cells.iter_mut().enumerate() {
        if !cell.contains(['.', ',']) {
            continue;
        }
        let text = strip(cell);
        let written = if let Some(parts) = spaced.captures(text) {
            let whole = parts[2].replace([' ', '\u{a0}', '\u{202f}'], "");
            format!("{}{whole}.{}{}", &parts[1], &parts[3], &parts[4])
        } else if let Some(parts) = number.captures(text).filter(|_| !is_address(text)) {
            let decimals = parts.get(3).map_or("", |part| &part.as_str()[1..]);
            if decimals.is_empty() && !parts[2].contains('.') {
                continue;
            }
            let point = if decimals.is_empty() { "" } else { "." };
            let whole = parts[2].replace('.', "");
            format!("{}{whole}{point}{decimals}{}", &parts[1], &parts[4])
        } else {
            continue;
        };
        *cell = Cow::Owned(written);
        changed.push(column);
    }
    Some(changed)
}

/// Whether this is an address such as `192.168.178.100`. `1.200.000.000` is a number: an address has
/// no zero before another digit.
fn is_address(text: &str) -> bool {
    let is_part = |part: &str| {
        let add = |sum: u32, c| Some(sum.saturating_mul(10).saturating_add(digit(c)?));
        let mut digits = part.chars();
        let is_padded = digits.next().and_then(digit) == Some(0) && digits.next().is_some();
        !part.is_empty()
            && !is_padded
            && part
                .chars()
                .try_fold(0, add)
                .is_some_and(|value| value <= 255)
    };
    text.split('.').count() == 4 && text.split('.').all(is_part)
}

/// Whether a cell says that its row is a subtotal, a total or the end of the file.
fn says_total(cell: &str) -> bool {
    static WORDS: LazyLock<Regex> = LazyLock::new(|| {
        // Without case, Python takes the Turkish letters for an `i` too.
        let words = r"sub ?totals?|grand total|totals?|tra[iİı]ler|control total";
        let ends = r"end of (?:f[iİı]le|extract|report)";
        let counts = r"records?[\s\x1c-\x1f]*=[\s\x1c-\x1f]*\d+|page \d+ of \d+";
        // Whole words, where a word is of letters, numbers and `_`: also `²`, which `\b` leaves out.
        let apart = r"(?-i:[^\p{L}\p{N}_])";
        let pattern = format!("(?i)(?:^|{apart})(?:{words}|{ends}|{counts})(?:{apart}|$)");
        Regex::new(&pattern).expect("a pattern of our own")
    });
    cell.chars().next().is_some_and(|c| !is_digit(c)) && WORDS.is_match(cell)
}

/// Whether the first row says in what the columns are: words above numbers and dates.
fn has_units(first: &[Vec<String>]) -> bool {
    let typed = |text: &str| is_number(text) || is_date(text);
    let filled = |row: &[String], at: usize| !strip(&row[at]).is_empty();
    let holds_typed = |at: usize| {
        let values = first[1..]
            .iter()
            .filter(|row| filled(row, at))
            .map(|row| &row[at]);
        let (mut all, mut good) = (0, 0);
        for value in values {
            all += 1;
            good += usize::from(typed(value));
        }
        all > 0 && good as f64 >= 0.8 * f64::from(all)
    };
    let cells: Vec<usize> = (0..first[0].len())
        .filter(|&at| filled(&first[0], at))
        .collect();
    let is_unit = |&&at: &&usize| {
        let unit = &first[0][at];
        strip(unit).chars().count() <= 20 && !typed(unit) && holds_typed(at)
    };
    cells.len() >= 3 && cells.iter().filter(is_unit).count() as f64 >= 0.6 * cells.len() as f64
}

/// The middle of the values, of which `counts` says how many there are of each.
fn median(counts: &[u64]) -> f64 {
    let all: u64 = counts.iter().sum();
    if all == 0 {
        return 0.0;
    }
    let at = |place: u64| {
        let mut before = 0;
        let found = counts.iter().position(|count| {
            before += count;
            before > place
        });
        found.unwrap_or(0) as f64
    };
    (at((all - 1) / 2) + at(all / 2)) / 2.0
}

/// The second pass, which gives the rows.
struct Rows {
    records: Records,
    schema: SchemaRef,
    rules: Rules,
    stamp: Stamp,
    left_out: Vec<u64>,
    row: u64,
    next_left_out: usize,
    /// Rows still to give: as many as were counted, or the file is another.
    left: u64,
    done: bool,
}

impl Rows {
    fn batch(&mut self) -> Result<Option<RecordBatch>, SourceError> {
        let most = batch_rows(self.schema.fields().len());
        let room = usize::try_from(self.left).unwrap_or(most).min(most);
        let new = |_| StringBuilder::with_capacity(room, room * 8);
        let mut columns: Vec<StringBuilder> = self.schema.fields().iter().map(new).collect();
        let mut record = csv::StringRecord::new();
        let (mut rows, mut text) = (0, 0);
        let mut ended = false;
        while rows < most && text < FULL {
            if !self.records.next(&mut record)? {
                ended = true;
                break;
            }
            let Row::Data(row) = self.rules.clean(&record) else {
                continue;
            };
            let at = self.row;
            self.row += 1;
            if self.left_out.get(self.next_left_out) == Some(&at) {
                self.next_left_out += 1;
                continue;
            }
            for (column, cell) in columns.iter_mut().zip(&row.cells) {
                text += cell.len();
                column.append_option(Some(cell).filter(|cell| !cell.is_empty()));
            }
            rows += 1;
        }
        let given = rows as u64;
        let changed = ended && stamp(&self.records.path)? != self.stamp;
        if changed || given > self.left || (ended && given != self.left) {
            let message = "the file was changed while it was read";
            return Err(SourceError::Csv(message.to_string()));
        }
        self.left -= given;
        if rows == 0 {
            return Ok(None);
        }
        let arrays = columns
            .into_iter()
            .map(|mut c| Arc::new(c.finish()) as ArrayRef);
        Ok(Some(RecordBatch::try_new(
            self.schema.clone(),
            arrays.collect(),
        )?))
    }
}

impl Iterator for Rows {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let batch = self
            .batch()
            .map_err(|e| ArrowError::ExternalError(Box::new(e)));
        self.done = !matches!(batch, Ok(Some(_)));
        batch.transpose()
    }
}

impl RecordBatchReader for Rows {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

#[cfg(test)]
mod tests;
