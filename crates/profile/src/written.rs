//! Dates that are written as text, in the many ways that tools and people do.

/// What a text says, if it is a date.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Written {
    pub year: i64,
    /// Whether it has a time that is not midnight.
    pub has_time: bool,
    /// The time, if it has no `:` in it, such as in `20260131081500`. Then it can also be a number that
    /// counts up on each day.
    pub counter: Option<Counter>,
}

/// A time as a number that counts up: how many seconds or so of the day have gone, and how many a day
/// has.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Counter {
    pub at: i64,
    pub per_day: i64,
    /// Whether there is more behind it, such as parts of a second.
    pub is_rounded: bool,
}

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const DAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// Whether a word is one of these names, or its first three letters.
fn is_name(word: &str, names: &[&str]) -> bool {
    let is = |name: &&str| word.eq_ignore_ascii_case(name) || word.eq_ignore_ascii_case(&name[..3]);
    names.iter().any(is)
}

pub(crate) fn is_month_name(word: &str) -> bool {
    is_name(word, &MONTHS) || word.eq_ignore_ascii_case("Sept")
}

/// Some digits or some letters, and the signs before it.
struct Token<'a> {
    gap: &'a str,
    text: &'a str,
    is_number: bool,
}

impl Token<'_> {
    /// The number, if it has so many digits.
    fn number(&self, least: usize, most: usize) -> Option<i64> {
        let fits = self.is_number && (least..=most).contains(&self.text.len());
        fits.then(|| self.text.parse().ok()).flatten()
    }

    fn is_small(&self, most: i64) -> bool {
        self.number(1, 2).is_some_and(|n| n <= most)
    }

    fn is_word(&self, letters: usize) -> bool {
        !self.is_number && self.text.chars().count() >= letters
    }

    fn is_month(&self) -> bool {
        !self.is_number && is_month_name(self.text)
    }
}

fn tokens(text: &str) -> Vec<Token<'_>> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(char::is_alphanumeric) {
        let (gap, from) = rest.split_at(start);
        let is_number = from.starts_with(|c: char| c.is_ascii_digit());
        let is_other = |c: char| !c.is_alphanumeric() || c.is_ascii_digit() != is_number;
        let (text, after) = from.split_at(from.find(is_other).unwrap_or(from.len()));
        found.push(Token {
            gap,
            text,
            is_number,
        });
        rest = after;
    }
    found
}

/// Reads a date such as `2026-01-31`, `31/01/2026 08:15`, `Sat, 31 Jan 2026`, `31 januari 2026`,
/// `31-JAN-26` or `20260131081500`. `None` for any other text, and for `20260131`, which is a number.
/// `None` too for a year that dates do not have, as in `17-03-0042`: that is an order.
pub(crate) fn written(text: &str) -> Option<Written> {
    read(text, false)
}

/// The same, for a text that is known to be a date.
pub(crate) fn written_in_any_year(text: &str) -> Option<Written> {
    read(text, true)
}

fn read(text: &str, any_year: bool) -> Option<Written> {
    let text = text.trim();
    if text.len() > 64 {
        return None;
    }
    // `08:15 17/03/2026`.
    if let Some((time, date)) = text.split_once(' ')
        && time.contains(':')
        && time.starts_with(|c: char| c.is_ascii_digit())
    {
        let is_half = |half: &&str| ["AM ", "PM ", "am ", "pm "].contains(half);
        let date = match date.get(..3).filter(is_half) {
            Some(_) => &date[3..],
            None => date,
        };
        let found = read(date, any_year).filter(|date| !date.has_time)?;
        let has_time = time.contains(|c: char| ('1'..='9').contains(&c));
        return Some(Written { has_time, ..found });
    }
    let all = tokens(text);
    let first = all.first()?;
    // A day of the week in front, in any language if the month is a word too.
    let has_day_name = !first.is_number && !first.is_month();
    let is_known_name = is_name(first.text, &DAYS);
    let all = &all[usize::from(has_day_name)..];
    if !first.gap.is_empty() {
        return None;
    }
    if !has_day_name && let Some(found) = compact(all, any_year) {
        return Some(found);
    }
    // `31st` and `31 of January` or `31 de enero de 2026`.
    let is_filler = |i: usize| {
        let ending = ["st", "nd", "rd", "th"].contains(&all[i].text) && all[i].gap.is_empty();
        (ending && i > 0 && all[i - 1].is_number) || ["of", "de"].contains(&all[i].text)
    };
    let kept = (0..all.len()).filter(|&i| !is_filler(i));
    let parts: Vec<&Token> = kept.map(|i| &all[i]).collect();
    let (year, used, has_name) = match parts[..] {
        [y, m, d, ..]
            if y.number(4, 4).is_some() && (m.is_small(12) || m.is_month()) && d.is_small(31) =>
        {
            (y.number(4, 4)?, 3, m.is_month())
        }
        [d, m, y, ..]
            if d.is_small(31) && (m.is_small(31) || m.is_word(3)) && y.number(4, 4).is_some() =>
        {
            if m.is_number && !m.is_small(12) && !d.is_small(12) {
                return None;
            }
            (y.number(4, 4)?, 3, !m.is_number)
        }
        [m, d, y, ..] if m.is_month() && d.is_small(31) && y.number(4, 4).is_some() => {
            (y.number(4, 4)?, 3, true)
        }
        // `Sat Jan 31 08:15:00 2026`.
        [m, d, h, min, s, y] if m.is_month() && d.is_small(31) && y.number(4, 4).is_some() => {
            let (has_time, _) = time(&[h, min, s])?;
            return Some(Written {
                year: y.number(4, 4)?,
                has_time,
                counter: None,
            });
        }
        [d, m, y, ..] if d.is_small(31) && m.is_month() && y.number(2, 2).is_some() => {
            let short = y.number(2, 2)?;
            (short + if short < 50 { 2000 } else { 1900 }, 3, true)
        }
        // Only a month.
        [y, m] if y.number(4, 4).is_some() && m.text.len() == 2 && m.is_small(12) => {
            (y.number(4, 4)?, 2, false)
        }
        [m, y] if m.is_month() && y.number(4, 4).is_some_and(is_usual_year) => {
            (y.number(4, 4)?, 2, true)
        }
        _ => return None,
    };
    if has_day_name && !is_known_name && !has_name {
        return None;
    }
    // Not the order in `17-03-0042` or `0042-03-17`. The first of January of any year can stand for no
    // date.
    let is_first = parts[..used].iter().all(|part| {
        part.number(4, 4).is_some()
            || part.number(1, 2) == Some(1)
            || is_name(part.text, &MONTHS[..1])
    });
    let is_stand_in = year == 9999 || (is_first && (year == 1 || year >= 1000));
    if !any_year && !(1700..=2999).contains(&year) && !is_stand_in {
        return None;
    }
    let (has_time, counter) = time(&parts[used..])?;
    Some(Written {
        year,
        has_time,
        counter,
    })
}

/// A year that dates have, or that stands for none.
pub(crate) fn is_usual_year(year: i64) -> bool {
    (1900..=2100).contains(&year) || [1, 1753, 1800, 1899, 2999, 9999].contains(&year)
}

/// Whether what comes after a date is a time other than midnight, and that time if it has no signs.
/// `None` if it is no time at all.
fn time(rest: &[&Token]) -> Option<(bool, Option<Counter>)> {
    let mut numbers: Vec<&Token> = Vec::new();
    let (mut is_morning, mut may_be_short) = (false, false);
    for token in rest {
        // The time zone, which has nothing to do with it.
        let is_zone = token.gap.contains('+') || (numbers.len() > 2 && token.gap.contains('-'));
        if is_zone && !numbers.is_empty() {
            break;
        }
        if token.is_number {
            may_be_short |= numbers.is_empty() && token.gap == " ";
            numbers.push(token);
        } else if numbers.is_empty() {
            // Not `2026-01-31-ORD-123`.
            if !["T", "at"].contains(&token.text) {
                return None;
            }
            may_be_short = true;
        } else if token.is_word(6) {
            return None;
        } else {
            is_morning |= token.text.eq_ignore_ascii_case("am");
        }
    }
    let is_zero = |token: &&Token| token.text.bytes().all(|b| b == b'0');
    match numbers[..] {
        [] => Some((false, None)),
        // `081500`, and `0815` only where it cannot be a number that counts up.
        [one, ref others @ ..] if one.text.len() == 6 || (one.text.len() == 4 && may_be_short) => {
            let counter = clock(one.text, !others.iter().all(is_zero))?;
            Some((!numbers.iter().all(is_zero), Some(counter)))
        }
        [hour, minute, ref others @ ..] if others.len() <= 2 => {
            let seconds = others.first().is_none_or(|s| s.is_small(60));
            // `2026-01-31-12-42` is a store and a number.
            let has_signs = !minute.gap.contains('-') || !others.is_empty();
            if !hour.is_small(24) || !minute.is_small(59) || !seconds || !has_signs {
                return None;
            }
            let is_twelve = is_morning && hour.text == "12";
            let skip = usize::from(is_twelve);
            let has_time = !numbers[skip..].iter().all(is_zero);
            // `2026-01-31-08-15-00`.
            let digits: String = numbers.iter().take(3).map(|n| n.text).collect();
            let counter = clock(&digits, others.len() > 1).filter(|_| minute.gap.contains('-'));
            Some((has_time, counter))
        }
        _ => None,
    }
}

/// Digits that are a time, such as `0815`, `081500` or `081500123`.
fn clock(digits: &str, is_rounded: bool) -> Option<Counter> {
    let part = |from: usize, to: usize| match digits.get(from..to) {
        Some(part) => part.parse::<i64>().ok(),
        None => Some(0),
    };
    let (hour, minute, second) = (part(0, 2)?, part(2, 4)?, part(4, 6)?);
    if !digits.bytes().all(|b| b.is_ascii_digit()) || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let (at, per_day) = match digits.len() {
        4 => (hour * 60 + minute, 1_440),
        6 => ((hour * 60 + minute) * 60 + second, 86_400),
        9 => (
            ((hour * 60 + minute) * 60 + second) * 1000 + part(6, 9)?,
            86_400_000,
        ),
        _ => return None,
    };
    Some(Counter {
        at,
        per_day,
        is_rounded,
    })
}

/// A date and a time without signs in them: `20260131081500` or `20260131T081500Z`.
fn compact(all: &[Token], any_year: bool) -> Option<Written> {
    let first = all.first().filter(|first| first.is_number)?;
    let (day, time) = first.text.split_at_checked(8)?;
    let (time, rest) = match (time.len(), all) {
        (4 | 6 | 9, _) => (time, &all[1..]),
        (0, [_, t, time, ..]) if t.text == "T" => (time.text, &all[3..]),
        (0, [_, time, ..]) if time.text.len() == 6 => (time.text, &all[2..]),
        _ => return None,
    };
    let number = |from: usize, to: usize| day[from..to].parse::<i64>().ok();
    let (year, month, date) = (number(0, 4)?, number(4, 6)?, number(6, 8)?);
    let is_day = (any_year || (1700..=2999).contains(&year) || year == 9999 || day == "00010101")
        && (1..=12).contains(&month)
        && (1..=31).contains(&date);
    // Parts of a second, or a time zone.
    let is_end = rest.len() <= 4
        && rest
            .iter()
            .all(|token| token.is_number || !token.is_word(6));
    // `.0` is of a tool that stores whole numbers so if one is missing.
    let is_part = |token: &&Token| token.is_number && token.text.bytes().any(|b| b != b'0');
    let counter = clock(time, rest.iter().any(|token| is_part(&token)))?;
    (is_day && is_end).then(|| Written {
        year,
        has_time: time.bytes().any(|b| b != b'0'),
        counter: Some(counter),
    })
}

/// Whether a number is a month, as 202601.
pub(crate) fn is_month(n: i64) -> bool {
    (190_001..=999_912).contains(&n) && (1..=12).contains(&(n % 100))
}

/// Whether a number is a day, as 20260131.
pub(crate) fn is_day(n: i64) -> bool {
    let is_old = (1753..1900).contains(&(n / 10_000)) && (1..=12).contains(&(n / 100 % 100));
    (is_old || is_month(n / 100)) && (1..=31).contains(&(n % 100))
}

/// Whether a number is a day in any year, as 260131 for 0026-01-31 or 10260131.
pub(crate) fn is_day_in_any_year(n: i64) -> bool {
    (10_101..=99_991_231).contains(&n)
        && (1..=12).contains(&(n / 100 % 100))
        && (1..=31).contains(&(n % 100))
}

pub(crate) fn whole_number(text: &str) -> Option<i64> {
    let number = text.parse::<f64>().ok()?;
    (number.fract() == 0.0 && number.abs() < 1e15).then_some(number as i64)
}

/// How a date is written, whatever its month and day: the form, with one name for all words. With
/// `31 févr. 2026` the same as `31 mars 2026`, and not as `31/03/2026`.
pub(crate) fn any_words(form: &str) -> String {
    let mut found = String::with_capacity(form.len());
    let mut in_word = false;
    for c in form.chars() {
        match c.is_alphabetic() {
            true if in_word => {}
            true => found.push('a'),
            false if in_word && c == '.' => {}
            false => found.push(c),
        }
        in_word = c.is_alphabetic();
    }
    found
}

/// A form without the names of months in it: `INV-MAR-#` the same as `INV-APR-#`.
pub(crate) fn any_month(form: &str) -> String {
    let parts = form.split_inclusive(|c: char| !c.is_alphabetic());
    let same = parts.map(|part| {
        let word = part.trim_end_matches(|c: char| !c.is_alphabetic());
        match is_month_name(word) {
            true => format!("a{}", &part[word.len()..]),
            false => part.to_string(),
        }
    });
    same.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_in_many_ways() {
        for text in [
            "2026-01-31",
            "2026/1/31",
            "31.01.2026",
            "01/31/2026",
            "31 Jan 2026",
            "31-JAN-26",
            "January 31, 2026",
            "31st January 2026",
            "31 of January 2026",
            "Sat 31 Jan 2026",
            "Saturday, January 31, 2026",
            "Sat 2026-01-31",
            "za 31 januari 2026",
            "31 janv. 2026",
            "31 de enero de 2026",
            "2026-01",
            "Jan 2026",
            "2026-01-31 00:00:00.000",
            "2026-01-31T00:00:00+01:00",
            "31/01/2026 12:00 AM",
            "20260131000000",
            "20260131T000000Z",
        ] {
            let found = written(text).unwrap_or_else(|| panic!("{text}"));
            assert_eq!((found.year, found.has_time), (2026, false), "{text}");
        }
        for text in [
            "2026-01-31 08:15",
            "2026-01-31T08:15:00.123456Z",
            "2026-01-31T00:15:00-05:00",
            "2026-01-31-08.15.00",
            "2026-01-31 0815",
            "31/01/2026 08:15",
            "31 Jan 2026 08:15 PM",
            "31-JAN-26 08.15.00.000000 AM",
            "Sat Jan 31 08:15:00 2026",
            "Sat, 31 Jan 2026 08:15:00 +0100",
            "Sat, 31 Jan 2026 08:15:00 GMT",
            "20260131081500",
            "20260131081500123",
            "202601310815",
            "20260131_081500",
            "20260131T0815",
            "20260131081500.0",
            "2026-01-31-08-15-00",
            "08:15 31/01/2026",
            "8:15 PM 31 Jan 2026",
        ] {
            let found = written(text).unwrap_or_else(|| panic!("{text}"));
            assert_eq!((found.year, found.has_time), (2026, true), "{text}");
        }
    }

    #[test]
    fn what_is_no_date() {
        for text in [
            "",
            "20260131",
            "MAR-123",
            "MAR-1234",
            "SO-2026-01-31",
            "2026-01-31-ORD-000123",
            "2026-01-31-0042",
            "2026-01-31-7",
            "2026-01-31-12-42",
            "17-03-0042",
            "0042-03-17",
            "01-01-0042",
            "12-MAR-1234",
            "INV-MAR-26-1234",
            "202601310060",
            "192.168.10.1",
            "+31 12 1999",
            "31/31/2026",
            "2026-13-01",
            "Main Street 12, 2026",
            "20261331081500",
            "20260131996100",
            "12345678901234",
            "550e8400-e29b-41d4-a716-446655440000",
            "é",
        ] {
            assert_eq!(written(text), None, "{text}");
        }
    }
}
