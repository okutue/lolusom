//! How the codes in a column of text are written, such as `SO-#` for `SO-10023`: new ids in each
//! load are fine, and ids of another kind are not. And what any text looks like: how long it is, and
//! whether it has capitals, or spaces around it.

use std::collections::{BTreeMap, HashMap};

use arrow::array::{ArrayRef, AsArray, UInt64Array};
use arrow::compute::{cast, take};
use arrow::datatypes::{DataType, Date32Type, Float64Type};
use arrow::error::ArrowError;
use chrono::Datelike;

use serde::{Deserialize, Serialize};

use crate::column::{for_each_text, holds_text};
use crate::written::{is_day, is_day_in_any_year, is_month, whole_number, written_in_any_year};

/// With more forms than this the text is no code, but names, addresses or random letters.
const MOST_FORMS: usize = 20;

/// How many outlines to keep, the most common ones, and how many to count while looking.
const KEPT_OUTLINES: usize = 20;
const MOST_OUTLINES: usize = 1000;

/// With dates in more years than this, they are no dates.
const MOST_YEARS: usize = 500;

/// What the texts in a column look like, without those that are empty or only white space. All are
/// numbers of rows, estimated from a part of them if there are many.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Shape {
    /// How many letters long, from short to long. Long ones are rounded down by up to 1 in 16.
    pub lengths: Vec<(u32, u64)>,
    /// With white space before or after it.
    pub spaced: u64,
    /// With letters that can be capitals.
    pub cased: u64,
    /// Of those, the ones without small letters, and without capitals.
    pub upper: u64,
    pub lower: u64,
    /// And those that start with a small letter. `None` in a profile of an older version.
    #[serde(default)]
    pub small_first: Option<u64>,
    /// With white space twice in a row between the words. `None` as above.
    #[serde(default)]
    pub doubled: Option<u64>,
    /// With a letter of any alphabet in it: a name or a note, and not a number or a date. `None` as
    /// above.
    #[serde(default)]
    pub letters: Option<u64>,
    /// Between quotes, as when a CSV file is read in the wrong way. `None` as above.
    #[serde(default)]
    pub quoted: Option<u64>,
    /// How they are built: `# A` for `1234 AB` and for `7 Main Street`, the most common first. The
    /// empty one is for all others. `None` as above.
    #[serde(default)]
    pub outlines: Option<Vec<(String, u64)>>,
}

impl Shape {
    fn add(&mut self, text: &str, times: u64) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let length = u32::try_from(text.chars().count()).unwrap_or(u32::MAX);
        // Keeps the first five bits, which is exact up to 31.
        let rest = 27u32.saturating_sub(length.leading_zeros());
        let length = length >> rest << rest;
        match self
            .lengths
            .binary_search_by_key(&length, |(known, _)| *known)
        {
            Ok(i) => self.lengths[i].1 += times,
            Err(i) => self.lengths.insert(i, (length, times)),
        }
        if trimmed.len() < text.len() {
            self.spaced += times;
        }
        let mut after_space = false;
        let is_doubled = trimmed.chars().any(|c| {
            let is_second = after_space && c.is_whitespace();
            after_space = c.is_whitespace();
            is_second
        });
        *self.doubled.get_or_insert(0) += if is_doubled { times } else { 0 };
        let has_upper = text.chars().any(char::is_uppercase);
        let has_lower = text.chars().any(char::is_lowercase);
        if has_upper || has_lower {
            self.cased += times;
            self.upper += if has_lower { 0 } else { times };
            self.lower += if has_upper { 0 } else { times };
        }
        let has_letters = text.chars().any(char::is_alphabetic);
        *self.letters.get_or_insert(0) += if has_letters { times } else { 0 };
        let quote = trimmed
            .chars()
            .next()
            .filter(|c| ['"', '\'', '`'].contains(c));
        let is_quoted = trimmed.len() > 1 && quote.is_some_and(|quote| trimmed.ends_with(quote));
        *self.quoted.get_or_insert(0) += if is_quoted { times } else { 0 };
        let is_small = trimmed.starts_with(char::is_lowercase);
        *self.small_first.get_or_insert(0) += if is_small { times } else { 0 };
    }

    pub(crate) fn rows(&self) -> u64 {
        self.lengths.iter().map(|(_, count)| count).sum()
    }

    /// The average length, and the standard deviation.
    pub(crate) fn length(&self) -> (f64, f64) {
        let rows = self.rows() as f64;
        let average = |f: &dyn Fn(f64) -> f64| {
            let sum = |(length, count): &(u32, u64)| f(f64::from(*length)) * *count as f64;
            self.lengths.iter().map(sum).sum::<f64>() / rows
        };
        let mean = average(&|length| length);
        (mean, average(&|length| (length - mean).powi(2)).sqrt())
    }
}

/// The forms of the values in one column, over all of its rows.
pub(crate) struct Forms {
    /// `None` if not a column of text, or with too many forms.
    counts: Option<HashMap<String, u64>>,
    /// `None` if not a column of text.
    shape: Option<Shape>,
    outlines: HashMap<String, u64>,
    years: Years,
    seen: u64,
}

/// What [`Forms`] found.
pub(crate) struct Found {
    /// The most common first. The empty form stands for values without a digit.
    pub forms: Option<Vec<(String, u64)>>,
    pub shape: Option<Shape>,
    /// In the order of the years. `None` if fewer than half of the values are dates.
    pub years: Option<Vec<(i64, u64)>>,
}

impl Forms {
    pub(crate) fn new() -> Self {
        Forms {
            counts: Some(HashMap::new()),
            shape: Some(Shape::default()),
            outlines: HashMap::new(),
            years: Years::default(),
            seen: 0,
        }
    }

    pub(crate) fn look_at(&mut self, array: &ArrayRef) -> Result<(), ArrowError> {
        if !holds_text(array.data_type()) {
            (self.counts, self.shape) = (None, None);
        }
        let as_numbers = match array.data_type() {
            DataType::Date32 | DataType::Date64 | DataType::Timestamp(..) => DataType::Date32,
            DataType::Dictionary(_, values) if values.is_numeric() => DataType::Float64,
            other if other.is_numeric() => DataType::Float64,
            _ => DataType::Null,
        };
        if self.shape.is_none() && (as_numbers == DataType::Null || self.years.are_none()) {
            return Ok(());
        }
        let mut start = 0;
        while start < array.len() {
            // Of a large column, a part of the rows from everywhere is enough.
            let (step, until) = match self.seen {
                0..10_000 => (1, 10_000),
                10_000..200_000 => (16, 200_000),
                _ => (128, u64::MAX),
            };
            let end = array.len().min(start + (until - self.seen) as usize);
            let rows = (start..end).step_by(step).map(|row| row as u64);
            let some = take(array, &UInt64Array::from_iter_values(rows), None)?;
            self.seen += (end - start) as u64;
            start = end;
            let times = step as u64;
            let Some(shape) = &mut self.shape else {
                let some = cast(&some, &as_numbers)?;
                match some.as_primitive_opt::<Date32Type>() {
                    Some(days) => {
                        for day in days.iter().flatten() {
                            let year = Date32Type::to_naive_date_opt(day).map(|day| day.year());
                            self.years.add(year.map(i64::from), None, times);
                        }
                    }
                    None => {
                        for number in some.as_primitive::<Float64Type>().iter().flatten() {
                            self.years.add_number(number, times);
                        }
                    }
                }
                continue;
            };
            for_each_text(some.as_ref(), |value| {
                shape.add(value, times);
                self.years.add_text(value, times);
                if let Some(outline) = outline_of(value) {
                    // Of so many ways, one more is as good as any other.
                    let is_full = self.outlines.len() >= MOST_OUTLINES;
                    match self.outlines.get_mut(&outline) {
                        Some(count) => *count += times,
                        None if is_full => {
                            *self.outlines.entry(String::new()).or_default() += times
                        }
                        None => drop(self.outlines.insert(outline, times)),
                    }
                }
                if let Some(counts) = &mut self.counts {
                    let form = form_of(value).unwrap_or_default();
                    *counts.entry(form).or_default() += times;
                    if counts.len() > MOST_FORMS {
                        self.counts = None;
                    }
                }
            })?;
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Found {
        let most_common_first = |counts: HashMap<String, u64>| {
            let mut counts: Vec<_> = counts.into_iter().collect();
            counts.sort_by(|(a, x), (b, y)| y.cmp(x).then(a.cmp(b)));
            counts
        };
        let forms = most_common_first(self.counts.unwrap_or_default());
        let mut others = self.outlines.remove("").unwrap_or(0);
        let mut outlines = most_common_first(self.outlines);
        let rest = outlines.split_off(outlines.len().min(KEPT_OUTLINES));
        others += rest.iter().map(|(_, count)| count).sum::<u64>();
        if others > 0 {
            outlines.push((String::new(), others));
        }
        let mut shape = self.shape.filter(|shape| !shape.lengths.is_empty());
        if let Some(shape) = &mut shape {
            shape.outlines = Some(outlines);
        }
        Found {
            forms: (!forms.is_empty()).then_some(forms),
            shape,
            years: self.years.finish(),
        }
    }
}

/// How many rows have a date in each year.
#[derive(Default)]
struct Years {
    /// Of days, and of what can also be only a month, such as 202601.
    of_days: BTreeMap<i64, u64>,
    of_months: BTreeMap<i64, u64>,
    looked_at: u64,
    values: u64,
}

impl Years {
    /// Whether so many values had no date that there will be none.
    fn are_none(&self) -> bool {
        let (days, months) = (self.of_days.len(), self.of_months.len());
        (self.looked_at >= 2000 && days + months == 0) || days.max(months) > MOST_YEARS
    }

    fn add(&mut self, of_day: Option<i64>, of_month: Option<i64>, times: u64) {
        if self.are_none() {
            return;
        }
        self.looked_at += 1;
        self.values += times;
        if let Some(year) = of_day {
            *self.of_days.entry(year).or_default() += times;
        }
        if let Some(year) = of_month {
            *self.of_months.entry(year).or_default() += times;
        }
    }

    fn add_number(&mut self, number: f64, times: u64) {
        // Zero and -1 stand for no date.
        if number == 0.0 || number == -1.0 {
            return;
        }
        let number = (number.fract() == 0.0 && number.abs() < 1e8).then_some(number as i64);
        let day = number.filter(|&n| is_day(n) || is_day_in_any_year(n));
        let month = number.filter(|&n| is_month(n));
        self.add(day.map(|n| n / 10_000), month.map(|n| n / 100), times);
    }

    fn add_text(&mut self, text: &str, times: u64) {
        if self.are_none() {
            return;
        }
        let text = text.trim();
        if let Some(year) = usual_date(text) {
            return self.add(Some(year), None, times);
        }
        // Most texts are no dates, and quick to tell.
        let digits = text.bytes().filter(u8::is_ascii_digit).count();
        if digits < 4 || text.len() > 64 {
            if !text.is_empty() {
                self.add(None, None, times);
            }
        } else if let Some(date) = written_in_any_year(text) {
            self.add(Some(date.year), None, times);
        } else {
            match whole_number(text) {
                // `00260131`.
                Some(n) if text.len() == 8 && digits == 8 && n > 0 => {
                    let is_date = is_day(n) || is_day_in_any_year(n);
                    self.add(is_date.then_some(n / 10_000), None, times);
                }
                Some(n) => self.add_number(n as f64, times),
                None => self.add(None, None, times),
            }
        }
    }

    fn finish(self) -> Option<Vec<(i64, u64)>> {
        if self.are_none() {
            return None;
        }
        let count = |years: &BTreeMap<i64, u64>| years.values().sum::<u64>();
        let (days, months) = (count(&self.of_days), count(&self.of_months));
        // 200112 can be a month, and 0020-01-12. But 260101 is no month of the year 2601.
        let are_months = months > days
            || (months == days
                && self
                    .of_months
                    .keys()
                    .all(|year| (1900..=2100).contains(year)));
        let years = if are_months {
            self.of_months
        } else {
            self.of_days
        };
        let dates = days.max(months);
        (dates > 0 && dates * 2 >= self.values).then(|| years.into_iter().collect())
    }
}

/// The year of a date such as `2026-01-31`, the most usual way to write one.
fn usual_date(text: &str) -> Option<i64> {
    let bytes: &[u8; 10] = text.as_bytes().try_into().ok()?;
    let number = |from: usize, to: usize| {
        let digits = &bytes[from..to];
        let sum = |sum, b: &u8| sum * 10 + i64::from(b - b'0');
        (digits.iter().all(u8::is_ascii_digit)).then(|| digits.iter().fold(0, sum))
    };
    let (month, day) = (number(5, 7)?, number(8, 10)?);
    let is_date = bytes[4] == b'-' && bytes[7] == b'-';
    (is_date && (1..=12).contains(&month) && (1..=31).contains(&day)).then_some(number(0, 4)?)
}

/// How a text is built: `A` for words of letters, `W` for those of an alphabet without capitals, `#`
/// for digits and `*` for both in one word, with the signs between them. Several words are as good as
/// one, and only the start of a long text counts. `None` for a text of only white space.
pub(crate) fn outline_of(text: &str) -> Option<String> {
    const MOST: usize = 16;
    let mut outline = String::with_capacity(MOST);
    let mut length = 0;
    // What the word so far has: digits, letters, and letters that can be capitals.
    let mut word = (false, false, false);
    let mut add = |sign: char, is_word: bool| {
        let is_next_word = matches!(sign, 'A' | 'W')
            && outline
                .strip_suffix(' ')
                .is_some_and(|before| before.ends_with(sign));
        if is_word && is_next_word {
            outline.pop();
            length -= 1;
        } else if is_word || !outline.ends_with(sign) {
            outline.push(sign);
            length += 1;
        }
        length < MOST
    };
    let sign_of = |word| match word {
        (true, true, _) => '*',
        (true, false, _) => '#',
        (_, _, true) => 'A',
        _ => 'W',
    };
    let none = (false, false, false);
    let mut has_room = true;
    for c in text.trim().chars() {
        let of_it = match c {
            '0'..='9' => (true, false, false),
            'a'..='z' | 'A'..='Z' => (false, true, true),
            _ if c.is_ascii() || !c.is_alphanumeric() => none,
            _ => (
                c.is_numeric(),
                c.is_alphabetic(),
                c.is_uppercase() || c.is_lowercase(),
            ),
        };
        if of_it != none {
            word = (word.0 | of_it.0, word.1 | of_it.1, word.2 | of_it.2);
            continue;
        }
        if word != none {
            has_room = add(sign_of(word), true);
            word = none;
        }
        has_room = has_room && add(if c.is_whitespace() { ' ' } else { c }, false);
        if !has_room {
            break;
        }
    }
    if word != none && has_room {
        add(sign_of(word), true);
    }
    outline.truncate(outline.trim_end().len());
    (!outline.is_empty()).then_some(outline)
}

/// A code with `#` for its digits: `SO-10023` is `SO-#` and `X15000` is `X#`. A word that has more
/// than letters and then digits, such as the parts of a UUID, is `*` as a whole. `None` without
/// any digit.
pub(crate) fn form_of(text: &str) -> Option<String> {
    if !text.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut form = String::with_capacity(text.len());
    for part in text.split_inclusive(|c: char| !c.is_alphanumeric()) {
        let word = part.trim_end_matches(|c: char| !c.is_alphanumeric());
        let letters = word.trim_end_matches(|c: char| c.is_ascii_digit());
        if letters.contains(|c: char| c.is_ascii_digit()) {
            form.push('*');
        } else {
            form.push_str(letters);
            if letters.len() < word.len() {
                form.push('#');
            }
        }
        form.push_str(&part[word.len()..]);
    }
    Some(form)
}

/// The form with `*` for each word. Of random letters and digits, some happen to look like a code.
pub(crate) fn loosely(form: &str) -> String {
    let mut loose = String::with_capacity(form.len());
    for c in form.chars() {
        match c.is_alphanumeric() || c == '#' || c == '*' {
            true if loose.ends_with('*') => {}
            true => loose.push('*'),
            false => loose.push(c),
        }
    }
    loose
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::StringArray;

    use super::*;

    #[test]
    fn codes_have_a_form() {
        for (text, form) in [
            ("SO-10023", "SO-#"),
            ("X15000", "X#"),
            ("0042", "#"),
            ("INV/2026-01", "INV/#-#"),
            ("1f0c-9a", "*-*"),
            ("2026-01-05T08", "#-#-*"),
            ("caf\u{e9}7", "caf\u{e9}#"),
        ] {
            assert_eq!(form_of(text).unwrap(), form);
        }
        assert_eq!(form_of("open"), None);
        assert_eq!(loosely("SO-#/*"), "*-*/*");
    }

    #[test]
    fn texts_have_a_shape() {
        let mut shape = Shape::default();
        for text in ["Ann", " ann", "ANN", "\u{e9}t\u{e9} ", "42", "", "  "] {
            shape.add(text, 2);
        }
        shape.add(&"x".repeat(1000), 1);
        let lengths = vec![(2, 2), (3, 4), (4, 4), (992, 1)];
        assert_eq!(shape.lengths, lengths);
        assert_eq!((shape.spaced, shape.cased), (4, 9));
        assert_eq!((shape.upper, shape.lower), (2, 5));
        assert_eq!((shape.letters, shape.quoted), (Some(9), Some(0)));
        for text in ["'a'", "\"\u{5317}\"", "'", "\"a'", "'90s"] {
            shape.add(text, 1);
        }
        assert_eq!((shape.letters, shape.quoted), (Some(13), Some(2)));
    }

    #[test]
    fn texts_have_an_outline() {
        for (text, outline) in [
            ("1234 AB", "# A"),
            ("7 MAIN  STREET", "# A"),
            ("NL91ABNA0417164300", "*"),
            ("SO-1234567", "A-#"),
            (" Jean-Paul de Wit ", "A-A"),
            ("ann.li7@example.com", "A.*@A.A"),
            ("\u{5317}\u{4eac} \u{4e0a}", "W"),
            ("--- x", "- A"),
        ] {
            assert_eq!(outline_of(text).as_deref(), Some(outline), "{text}");
        }
        assert_eq!(outline_of("  "), None);
        assert_eq!(outline_of(&"a, ".repeat(99)).unwrap(), "A, A, A, A, A, A");
    }

    #[test]
    fn dates_have_a_year() {
        let years = |values: &[&str]| {
            let mut forms = Forms::new();
            let texts: ArrayRef = Arc::new(values.iter().map(Some).collect::<StringArray>());
            forms.look_at(&texts).unwrap();
            let of_texts = forms.finish().years;
            if let Ok(numbers) = cast(&texts, &DataType::Int64)
                && numbers.null_count() == 0
            {
                let mut forms = Forms::new();
                forms.look_at(&numbers).unwrap();
                assert_eq!(forms.finish().years, of_texts, "{values:?}");
            }
            of_texts.unwrap_or_default()
        };
        assert_eq!(
            years(&["2026-01-31", "31/01/0026", "?"]),
            [(26, 1), (2026, 1)]
        );
        assert_eq!(years(&["20260131", "00260131", "0"]), [(26, 1), (2026, 1)]);
        assert_eq!(years(&["202601", "202512"]), [(2025, 1), (2026, 1)]);
        assert_eq!(years(&["200112"]), [(2001, 1)]);
        assert_eq!(years(&["260101"]), [(26, 1)]);
        assert_eq!(years(&["1", "2", "SO-20260131"]), []);
    }

    #[test]
    fn the_end_of_a_large_column_counts_too() {
        let mut forms = Forms::new();
        let id = |i: usize| {
            if i < 270_000 {
                format!("SO-{i}")
            } else {
                format!("X{i}")
            }
        };
        let ids: ArrayRef = Arc::new((0..300_000).map(|i| Some(id(i))).collect::<StringArray>());
        forms.look_at(&ids.slice(0, 5)).unwrap();
        forms.look_at(&ids.slice(5, 299_995)).unwrap();
        let found = forms.finish().forms.unwrap();
        assert_eq!(found[1].0, "X#");
        assert!((28_000..32_000).contains(&found[1].1), "{found:?}");
    }
}
