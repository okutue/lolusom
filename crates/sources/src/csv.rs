//! CSV files. They do not say what their columns hold, so a first pass over the whole input
//! finds a type for each column that keeps every value as it is written.
//!
//! The danger is a type that makes two different values the same. So a column is text if it has
//! a code such as `007` or `12E3`, a number that no type can hold, or a date that does not exist.

use std::collections::HashMap;
use std::fmt::Display;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use arrow::compute::kernels::cast_utils::string_to_datetime;
use arrow::csv::ReaderBuilder;
use arrow::csv::reader::Format;
use arrow::datatypes::{DECIMAL128_MAX_PRECISION, DataType, Field, Schema, TimeUnit};
use chrono::{Datelike, NaiveDate, Utc};

use crate::{BatchReader, SourceError, batch_rows};

/// A field with this in its metadata has a type that was found by looking at the values.
pub(crate) const GUESSED: &str = "lolusom.guessed";

/// The columns of a file, and what they hold.
#[derive(Debug, Clone)]
pub(crate) struct Columns {
    names: Vec<String>,
    seen: Vec<Seen>,
}

impl Columns {
    /// Finds the columns of an input, reading all of it.
    pub(crate) fn find<R: Read + Seek>(input: &mut R) -> Result<Columns, SourceError> {
        skip_mark(input)?;

        let mut reader = csv::ReaderBuilder::new()
            .buffer_capacity(1 << 17)
            .from_reader(Watched {
                input,
                quotes: Quotes::new(b',', 0),
            });
        let found = Columns::read(&mut reader);
        // This is the cause of what else may be wrong.
        reader.get_ref().quotes.check()?;
        found.map_err(|wrong| match wrong {
            Wrong::File(error) => error,
            Wrong::Row(at, what) => {
                let line = skip_mark(reader.get_mut().input)
                    .and_then(|()| line_of(reader.get_mut().input, at));
                match line {
                    Ok(line) => SourceError::Csv(format!("line {line} {what}")),
                    Err(error) => error,
                }
            }
        })
    }

    fn read<R: Read>(reader: &mut csv::Reader<R>) -> Result<Columns, Wrong> {
        let mut names = Vec::new();
        for name in reader.byte_headers().map_err(problem)? {
            names.push(text(name, 0)?.to_string());
        }
        check_header(&names).map_err(Wrong::File)?;
        let mut seen = vec![Seen::default(); names.len()];
        let mut record = csv::ByteRecord::new();
        while reader.read_byte_record(&mut record).map_err(problem)? {
            for (seen, value) in seen.iter_mut().zip(&record) {
                if value.is_empty() {
                    continue;
                }
                let at = record.position().map_or(0, |at| at.byte());
                seen.note(text(value, at)?);
            }
        }
        Ok(Columns { names, seen })
    }

    /// The same, with these columns as text, exactly as they are written.
    pub(crate) fn with_text(mut self, names: &[String]) -> Columns {
        for (name, seen) in self.names.iter().zip(&mut self.seen) {
            seen.text |= names.contains(name);
        }
        self
    }

    /// Reads the rows of the input these were found in.
    pub(crate) fn open<R>(&self, mut input: R) -> Result<BatchReader, SourceError>
    where
        R: Read + Seek + Send + 'static,
    {
        skip_mark(&mut input)?;
        let fields = self.names.iter().zip(&self.seen);
        let fields: Vec<Field> = fields.map(|(name, seen)| guessed(name, seen)).collect();
        let reader = ReaderBuilder::new(Arc::new(Schema::new(fields)))
            .with_format(Format::default().with_header(true))
            .with_batch_size(batch_rows(self.names.len()))
            .build(BufReader::with_capacity(1 << 16, input))?;
        Ok(Box::new(reader))
    }

    /// Gives a column the same type in all files. Each file may have the columns in its own
    /// order, and of those with one name the first goes with the first.
    pub(crate) fn agree(files: &mut [Columns]) {
        let mut all: HashMap<(String, usize), Seen> = HashMap::new();
        for file in &*files {
            for (place, seen) in file.places().into_iter().zip(&file.seen) {
                all.entry(place).or_default().add(seen);
            }
        }
        for file in files {
            file.seen = file.places().iter().map(|place| all[place]).collect();
        }
    }

    /// The columns of each file, as far as they are known from its values.
    pub(crate) fn fields(&self) -> Vec<Field> {
        let columns = self.names.iter().zip(&self.seen);
        columns.map(|(name, seen)| guessed(name, seen)).collect()
    }

    fn places(&self) -> Vec<(String, usize)> {
        let mut times: HashMap<&String, usize> = HashMap::new();
        let mut place = |name| {
            let times = times.entry(name).or_default();
            *times += 1;
            (name.clone(), *times)
        };
        self.names.iter().map(&mut place).collect()
    }
}

fn guessed(name: &str, seen: &Seen) -> Field {
    let mark = HashMap::from([(GUESSED.to_string(), String::new())]);
    Field::new(name, seen.data_type(), true).with_metadata(mark)
}

/// What is wrong with a file: as a whole, or in the row that starts at or after this byte.
enum Wrong {
    File(SourceError),
    Row(u64, String),
}

fn problem(error: csv::Error) -> Wrong {
    match error.kind() {
        csv::ErrorKind::UnequalLengths {
            pos,
            expected_len,
            len,
        } => Wrong::Row(
            pos.as_ref().map_or(0, |at| at.byte()),
            format!("has {len} values, but there are {expected_len} columns"),
        ),
        _ => Wrong::File(SourceError::Csv(error.to_string())),
    }
}

fn text(value: &[u8], at: u64) -> Result<&str, Wrong> {
    let what = "has bytes that are not UTF-8: save the file as UTF-8";
    std::str::from_utf8(value).map_err(|_| Wrong::Row(at, what.to_string()))
}

/// The line of the first text at or after a byte. The CSV reader is a line behind where lines end
/// with `\r\n`, or are blank.
fn line_of(input: &mut impl Read, at: u64) -> Result<u64, SourceError> {
    let (mut line, mut after_cr) = (1, false);
    for (place, byte) in (0..).zip(BufReader::new(input).bytes()) {
        let byte = byte?;
        if place >= at && !matches!(byte, b'\r' | b'\n') {
            break;
        }
        line += u64::from(byte == b'\r' || (byte == b'\n' && !after_cr));
        after_cr = byte == b'\r';
    }
    Ok(line)
}

fn check_header(names: &[String]) -> Result<(), SourceError> {
    let Some(first) = names.first() else {
        return Err(SourceError::NoHeader);
    };
    let start = first.trim_start().to_ascii_lowercase();
    if start.starts_with("<!doctype") || start.starts_with("<html") {
        let message = "this is a web page, maybe one to sign in, and not a CSV file";
        return Err(SourceError::Csv(message.into()));
    }
    let separators = [(';', "semicolons"), ('\t', "tabs"), ('|', "vertical bars")];
    let used = separators.iter().find(|(mark, _)| first.contains(*mark));
    if names.len() == 1
        && let Some((_, used)) = used
    {
        return Err(SourceError::Csv(format!(
            "the columns are separated by {used}, and only commas can be read here. In Python, \
             lolusom.messy(path) reads this file"
        )));
    }
    Ok(())
}

/// Goes to the start, past the three bytes that Excel and other Windows tools start UTF-8 files
/// with, so that they do not end up in the first column's name.
fn skip_mark<R: Read + Seek>(input: &mut R) -> Result<(), SourceError> {
    input.seek(SeekFrom::Start(0))?;
    let mut first = Vec::with_capacity(3);
    input.by_ref().take(3).read_to_end(&mut first)?;
    if first.starts_with(&[0xFF, 0xFE]) || first.starts_with(&[0xFE, 0xFF]) {
        let message = "the file is UTF-16: save it as UTF-8";
        return Err(SourceError::Csv(message.into()));
    }
    let start = if first == [0xEF, 0xBB, 0xBF] { 3 } else { 0 };
    input.seek(SeekFrom::Start(start))?;
    Ok(())
}

/// What the values of a column have been so far.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Seen {
    boolean: bool,
    integer: bool,
    /// A whole number of more than 64 bits.
    large: bool,
    float: bool,
    /// A number in a form that a decimal cannot have: with an exponent, NaN or infinity.
    odd: bool,
    /// Not all numbers keep their digits as a 64-bit floating-point number.
    rounded: bool,
    /// Most digits before and after the point.
    whole: usize,
    scale: usize,
    date: bool,
    /// Digits of a second there are at most, for a date with a time.
    time: Option<usize>,
    /// A date that cannot be counted in nanoseconds.
    far: bool,
    text: bool,
}

impl Seen {
    pub(crate) fn note(&mut self, value: &str) {
        // Once a column is text, the rest does not matter.
        if self.text || value.is_empty() {
            return;
        }
        match value.as_bytes()[0] {
            b'0'..=b'9' if self.note_moment(value) => {}
            b'0'..=b'9' | b'+' | b'-' | b'.' if self.note_number(value) => {}
            _ if value.eq_ignore_ascii_case("true") || value.eq_ignore_ascii_case("false") => {
                self.boolean = true;
            }
            _ if matches!(value, "NaN" | "nan" | "inf" | "-inf") => {
                self.float = true;
                self.odd = true;
            }
            _ => self.text = true,
        }
    }

    fn note_number(&mut self, value: &str) -> bool {
        let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
        let (digits, exponent) = match digits.split_once(['e', 'E']) {
            Some((digits, exponent)) => (digits, Some(exponent)),
            None => (digits, None),
        };
        let (whole, part) = match digits.split_once('.') {
            Some((whole, part)) => (whole, Some(part)),
            None => (digits, None),
        };
        let are_digits = |text: &str| text.bytes().all(|b| b.is_ascii_digit());
        let part_digits = part.unwrap_or_default();
        if !are_digits(whole) || !are_digits(part_digits) || whole.len() + part_digits.len() == 0 {
            return false;
        }
        // A code, of which the zero would be lost.
        if whole.len() > 1 && whole.starts_with('0') {
            return false;
        }
        if let Some(exponent) = exponent {
            let signed = exponent.strip_prefix(['+', '-']);
            let power = signed.unwrap_or(exponent);
            // Tools write 1e+16 or 1.0E16. Without either mark, 12E3 is more likely a code.
            if power.is_empty() || !are_digits(power) || (signed.is_none() && part.is_none()) {
                return false;
            }
            self.odd = true;
        }
        if part.is_some() || exponent.is_some() {
            self.float = true;
        } else if value.parse::<i64>().is_ok() {
            self.integer = true;
        } else {
            self.large = true;
        }
        self.rounded = self.rounded || !keeps_digits(value);
        self.whole = self.whole.max(whole.len());
        self.scale = self.scale.max(part_digits.len());
        true
    }

    fn note_moment(&mut self, value: &str) -> bool {
        let bytes = value.as_bytes();
        // Quick, since most values are no dates.
        if bytes.len() < 10 || bytes[4] != b'-' || bytes[7] != b'-' {
            return false;
        }
        let number = |from: usize, to: usize| -> Option<u32> {
            let digits = value.get(from..to)?;
            let all = digits.bytes().all(|b| b.is_ascii_digit());
            all.then(|| digits.parse().ok())?
        };
        let date = || {
            let year = i32::try_from(number(0, 4)?).ok()?;
            NaiveDate::from_ymd_opt(year, number(5, 7)?, number(8, 10)?)
        };
        let Some(date) = date() else {
            return false;
        };
        let far = !(1678..=2261).contains(&date.year());
        if bytes.len() == 10 {
            self.date = true;
            self.far |= far;
            return true;
        }
        let is_time = bytes.len() >= 19
            && matches!(bytes[10], b'T' | b' ')
            && (bytes[13], bytes[16]) == (b':', b':')
            && [(11, 13), (14, 16), (17, 19)]
                .iter()
                .all(|&(a, b)| number(a, b).is_some());
        if !is_time {
            return false;
        }
        let part = match bytes.get(19) {
            Some(b'.') => bytes[20..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count(),
            _ => 0,
        };
        if part > 9 || string_to_datetime(&Utc, value).is_err() {
            return false;
        }
        self.time = self.time.max(Some(part));
        self.far |= far;
        true
    }

    fn add(&mut self, other: &Seen) {
        self.boolean |= other.boolean;
        self.integer |= other.integer;
        self.large |= other.large;
        self.float |= other.float;
        self.odd |= other.odd;
        self.rounded |= other.rounded;
        self.whole = self.whole.max(other.whole);
        self.scale = self.scale.max(other.scale);
        self.date |= other.date;
        self.time = self.time.max(other.time);
        self.far |= other.far;
        self.text |= other.text;
    }

    /// The type that holds every value.
    pub(crate) fn data_type(&self) -> DataType {
        let number = self.integer || self.large || self.float;
        let moment = self.date || self.time.is_some();
        match (self.boolean, number, moment) {
            _ if self.text => DataType::Utf8,
            (false, false, false) => DataType::Null,
            (true, false, false) => DataType::Boolean,
            (false, true, false) => self.number_type(),
            (false, false, true) => match self.time {
                None => DataType::Date32,
                Some(0) => DataType::Timestamp(TimeUnit::Second, None),
                Some(1..=3) => DataType::Timestamp(TimeUnit::Millisecond, None),
                Some(4..=6) => DataType::Timestamp(TimeUnit::Microsecond, None),
                Some(_) if self.far => DataType::Utf8,
                Some(_) => DataType::Timestamp(TimeUnit::Nanosecond, None),
            },
            _ => DataType::Utf8,
        }
    }

    fn number_type(&self) -> DataType {
        if !self.float {
            return match self.large {
                true => DataType::Utf8,
                false => DataType::Int64,
            };
        }
        if !self.rounded && !self.large {
            return DataType::Float64;
        }
        let digits = u8::try_from(self.whole + self.scale).unwrap_or(u8::MAX);
        match i8::try_from(self.scale) {
            Ok(scale) if !self.odd && digits <= DECIMAL128_MAX_PRECISION => {
                DataType::Decimal128(digits, scale)
            }
            _ => DataType::Utf8,
        }
    }
}

/// Whether a number, as text, can be a 64-bit floating-point number and back without another
/// digit. About 16 digits can.
pub(crate) fn keeps_digits(number: &str) -> bool {
    if number.len() <= 15 && !number.contains(['e', 'E']) {
        return true;
    }
    let digits = Digits::of(number);
    let length = digits.clone().count();
    if length == 0 {
        return true;
    }
    if length > 64 {
        // More digits than any type here holds.
        return false;
    }
    let Some(float) = number
        .parse()
        .ok()
        .filter(|f: &f64| f.is_finite() && *f != 0.0)
    else {
        return false;
    };
    // On the stack, since there can be many numbers.
    let mut text = [0; 64];
    let mut left = &mut text[..];
    if write!(left, "{:.*e}", length - 1, float).is_err() {
        // Also too many, with the point and the exponent.
        return false;
    }
    let unused = left.len();
    let text = std::str::from_utf8(&text[..64 - unused]).expect("digits");
    Digits::of(text).eq(digits)
}

/// The digits of a number that count: without zeros at the start and the end, and without the
/// exponent.
#[derive(Clone)]
struct Digits<'a>(&'a [u8]);

impl Digits<'_> {
    fn of(number: &str) -> Digits<'_> {
        let end = number.find(['e', 'E']).unwrap_or(number.len());
        let bytes = &number.as_bytes()[..end];
        let counts = |b: &u8| matches!(b, b'1'..=b'9');
        let start = bytes.iter().position(counts).unwrap_or(end);
        let end = bytes.iter().rposition(counts).map_or(start, |at| at + 1);
        Digits(&bytes[start..end])
    }
}

impl Iterator for Digits<'_> {
    type Item = u8;

    fn next(&mut self) -> Option<u8> {
        loop {
            let (first, rest) = self.0.split_first()?;
            self.0 = rest;
            if first.is_ascii_digit() {
                return Some(*first);
            }
        }
    }
}

/// Finds a quote that is not closed. The reader takes all that follows it as one value, and says
/// nothing.
pub(crate) struct Quotes {
    delimiter: u8,
    state: State,
    line: u64,
    /// Where the last quoted value starts, and whether it goes on over a line end.
    opened: u64,
    is_long: bool,
    wrong: Option<u64>,
}

#[derive(Default, Clone, Copy)]
enum State {
    #[default]
    Start,
    Plain,
    Quoted,
    /// After a quote in a quoted value: its end, or the first of two that stand for one.
    Quote,
}

impl Quotes {
    /// For what comes after so many lines.
    pub(crate) fn new(delimiter: u8, line: u64) -> Quotes {
        Quotes {
            delimiter,
            state: State::Start,
            line,
            opened: 0,
            is_long: false,
            wrong: None,
        }
    }

    fn look(&mut self, bytes: &[u8]) {
        let mut state = self.state;
        // Most pieces have no quotes at all.
        if matches!(state, State::Start | State::Plain) && !bytes.contains(&b'"') {
            self.line += bytes.iter().map(|b| u64::from(*b == b'\n')).sum::<u64>();
            self.state = match bytes.last() {
                None => state,
                Some(b'\n' | b'\r') => State::Start,
                Some(&last) if last == self.delimiter => State::Start,
                Some(_) => State::Plain,
            };
            return;
        }
        for &byte in bytes {
            self.line += u64::from(byte == b'\n');
            state = match (state, byte) {
                (State::Quoted, b'"') => State::Quote,
                (State::Quoted, _) => {
                    self.is_long |= byte == b'\n';
                    State::Quoted
                }
                (State::Start, b'"') => {
                    self.opened = self.line + 1;
                    self.is_long = false;
                    State::Quoted
                }
                (State::Quote, b'"') => State::Quoted,
                (_, b'\n' | b'\r') => State::Start,
                (_, byte) if byte == self.delimiter => State::Start,
                (State::Quote, _) => {
                    // Text after the closing quote: it is the opening one of another value.
                    if self.is_long && self.wrong.is_none() {
                        self.wrong = Some(self.opened);
                    }
                    State::Plain
                }
                _ => State::Plain,
            };
        }
        self.state = state;
    }

    /// An error if a quote is not closed.
    pub(crate) fn check(&self) -> Result<(), SourceError> {
        match self.problem() {
            None => Ok(()),
            Some(line) => Err(SourceError::Csv(format!(
                "the quote that opens on line {line} is not closed where its value ends"
            ))),
        }
    }

    /// The line of the first quote that is not closed.
    fn problem(&self) -> Option<u64> {
        let is_open = matches!(self.state, State::Quoted);
        self.wrong.or(is_open.then_some(self.opened))
    }
}

pub(crate) struct Watched<R> {
    pub(crate) input: R,
    pub(crate) quotes: Quotes,
}

impl<R: Read> Read for Watched<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = self.input.read(buffer)?;
        self.quotes.look(&buffer[..count]);
        Ok(count)
    }
}

/// An error in one of several files.
pub(crate) fn in_file(name: &impl Display, error: SourceError) -> SourceError {
    SourceError::InFile(name.to_string(), Box::new(error))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(values: &[&str]) -> DataType {
        let mut seen = Seen::default();
        values.iter().for_each(|value| seen.note(value));
        seen.data_type()
    }

    #[test]
    fn types_keep_every_value() {
        use DataType::{Boolean, Date32, Decimal128, Float64, Int64, Null, Utf8};
        let time = |unit| DataType::Timestamp(unit, None);
        for (values, expected) in [
            (&["", ""][..], Null),
            (&["1", "-2", "+3", "0"], Int64),
            (&["1", "2.5", ".5", "5.", "-0.25"], Float64),
            (&["1.5E3", "1e-05", "1e+16", "NaN"], Float64),
            (&["true", "FALSE"], Boolean),
            (&["true", "1"], Utf8),
            // Codes.
            (&["7", "007"], Utf8),
            (&["00.5"], Utf8),
            (&["12E3"], Utf8),
            (&["1", "A2"], Utf8),
            (&["1.2.3"], Utf8),
            (&["-"], Utf8),
            (&["1e"], Utf8),
            // Too large, or with too many digits.
            (&["9223372036854775808"], Utf8),
            (&["9007199254740993", "1"], Int64),
            (&["9007199254740993", "1.5"], Decimal128(17, 1)),
            (&["12345678901234567.89"], Decimal128(19, 2)),
            (&["12345678901234567.89", "1.0E3"], Utf8),
            (&["1.0E400"], Utf8),
            (&["0.1234567890123456789012345678901234567890"], Utf8),
            // As a 64-bit number is written in full.
            (
                &["0.1", "0.30000000000000004", "1.7976931348623157e+308"],
                Float64,
            ),
            // Dates that do not exist are text.
            (&["2026-01-31"], Date32),
            (&["2026-01-31", "2026-02-30"], Utf8),
            (&["2026-01-31T25:00:00"], Utf8),
            (
                &["2026-01-31", "2026-01-31 10:00:00"],
                time(TimeUnit::Second),
            ),
            (&["2026-01-31T10:00:00.12Z"], time(TimeUnit::Millisecond)),
            (
                &["2026-01-31T10:00:00.123456789"],
                time(TimeUnit::Nanosecond),
            ),
            (&["2026-01-31T10:00:00.123456789", "0001-01-01"], Utf8),
            (&["2026-01-31", "1"], Utf8),
        ] {
            assert_eq!(kind(values), expected, "{values:?}");
        }
    }

    #[test]
    fn a_number_can_have_any_number_of_digits() {
        for digits in [30, 59, 64, 65, 80_000] {
            assert!(
                !keeps_digits(&format!("1.{}", "7".repeat(digits))),
                "{digits}"
            );
        }
        assert!(keeps_digits(&format!("1.5{}", "0".repeat(80_000))));
    }

    #[test]
    fn an_error_names_the_line_in_the_file() {
        let line = |text: &str| {
            let error = Columns::find(&mut std::io::Cursor::new(text.as_bytes())).unwrap_err();
            let error = error.to_string();
            error.split(' ').nth(2).unwrap().parse::<u32>().unwrap()
        };
        for end in ["\n", "\r\n"] {
            let file = |text: &str| text.replace('\n', end);
            assert_eq!(line(&file("id,name\n1,a\n2,b,c\n")), 3);
            assert_eq!(line(&file("id,name\n1,a\n2\n3,c\n")), 3);
            assert_eq!(line(&file("id,name\n1,\"a\nb\"\n\n\n2,b,c\n")), 6);
            assert_eq!(line(&file("\u{feff}id,name\n2,b,c\n")), 2);
        }
    }

    #[test]
    fn quotes_that_are_not_closed() {
        let line = |text: &str| {
            let mut quotes = Quotes::new(b',', 0);
            // In small pieces, as they may be read.
            text.as_bytes()
                .chunks(3)
                .for_each(|piece| quotes.look(piece));
            quotes.problem()
        };
        assert_eq!(line("a,b\n1,\"x\"\n2,\"say \"\"hi\"\"\"\n"), None);
        assert_eq!(line("a,b\n1,\"two\nlines\"\r\n2,5\" pipe\n"), None);
        assert_eq!(line("a\n\"x\""), None);
        assert_eq!(line("a,b\n1,x\n2,\"Smith\n3,Lee\n"), Some(3));
        assert_eq!(line("a,b\n1,\"Smith\n2,\"Lee\"\n"), Some(2));
    }
}
