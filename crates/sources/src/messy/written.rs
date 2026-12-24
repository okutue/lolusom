//! What is written in a cell: a number, a date, digits. Read as Python does, with its `float` and
//! `strptime`.

use std::borrow::Cow;
use std::sync::LazyLock;

use chrono::NaiveDate;
use regex::Regex;

use super::tables::{CURRENCY, FOLDED, OTHER_DIGITS, ZEROS};

/// White space as Python has it: also the four separators from U+001C.
pub(super) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub(super) fn strip(text: &str) -> &str {
    // Most cells have nothing to strip, which their first and last byte tell.
    if let [first, .., last] | [first @ last] = text.as_bytes()
        && first.is_ascii_graphic()
        && last.is_ascii_graphic()
    {
        return text;
    }
    text.trim_matches(is_space)
}

/// The value of a digit in any script.
pub(super) fn digit(c: char) -> Option<u32> {
    if c.is_ascii() {
        return c.to_digit(10);
    }
    let zero = ZEROS[..ZEROS.partition_point(|&zero| zero <= c)].last()?;
    Some(c as u32 - *zero as u32).filter(|&value| value < 10)
}

fn within(ranges: &[(char, char)], c: char) -> bool {
    let after = ranges.partition_point(|&(from, _)| from <= c);
    after > 0 && c <= ranges[after - 1].1
}

/// Whether this is a digit of any kind, also a superscript one.
pub(super) fn is_digit(c: char) -> bool {
    digit(c).is_some() || within(OTHER_DIGITS, c)
}

/// Text to compare without case: `Straße` and `STRASSE` are both `strasse`.
pub(super) fn casefold(text: &str) -> Cow<'_, str> {
    if text.is_ascii() {
        if !text.bytes().any(|b| b.is_ascii_uppercase()) {
            return Cow::Borrowed(text);
        }
        return Cow::Owned(text.to_ascii_lowercase());
    }
    let mut folded = String::with_capacity(text.len());
    for c in text.chars() {
        match FOLDED.binary_search_by_key(&c, |&(from, _)| from) {
            Ok(at) => folded.push_str(FOLDED[at].1),
            Err(_) => folded.extend(c.to_lowercase()),
        }
    }
    Cow::Owned(folded)
}

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("a pattern of our own")
}

/// Whether a cell holds a number, also with a currency, thousands separators, brackets, a percent sign or a unit:
/// `£1,234.50`, `(12.00)`, `USD 99`, `44.32 DR`.
pub(super) fn is_number(text: &str) -> bool {
    static UNIT: LazyLock<Regex> =
        LazyLock::new(|| regex(r"^(.*?\d[\d.,)]*)[\s\x1c-\x1f]+([A-Za-z][\p{L}\p{N}_\-/]{0,11})$"));
    static SPACED: LazyLock<Regex> = LazyLock::new(|| regex(r"\d[\d ]*\d"));
    static CODE_FIRST: LazyLock<Regex> = LazyLock::new(|| regex(r"^[A-Z]{3}([-\d.(])"));
    static CODE_LAST: LazyLock<Regex> = LazyLock::new(|| regex(r"([\d.)])[A-Z]{3}(\n?)$"));

    let text = strip(text);
    // No number is so long; and a long list of codes would take a step for each of them.
    if text.chars().nth(100).is_some() {
        return false;
    }
    if let Some(parts) = UNIT.captures(text) {
        let unit = &parts[2];
        // `USD` is a currency code, handled below.
        if !(unit.len() == 3 && unit.bytes().all(|b| b.is_ascii_uppercase())) {
            return is_number(&parts[1]);
        }
    }
    if let Some(run) = SPACED.find(text) {
        // Spaces are thousands separators in `1 234 567`, but not in `0161 496 0873`.
        let mut groups = run.as_str().split(' ').filter(|group| !group.is_empty());
        let first = groups.next().map_or(0, |group| group.chars().count());
        let mut more = groups.peekable();
        if more.peek().is_some() && !(first <= 3 && more.all(|g| g.chars().count() == 3)) {
            return false;
        }
    }
    let bare: String = text
        .chars()
        .filter(|&c| c != ',' && c != ' ' && !within(CURRENCY, c))
        .collect();
    let last = CODE_LAST.replace(&bare, "$1$2");
    // Both are looked for in the text as it was.
    let bare = if CODE_FIRST.is_match(&bare) {
        last.get(3..).unwrap_or("").to_string()
    } else {
        last.into_owned()
    };
    let bare = match bare.strip_prefix('(').and_then(|b| b.strip_suffix(')')) {
        Some(inside) => format!("-{inside}"),
        None => bare,
    };
    plain_number(bare.strip_suffix('%').unwrap_or(&bare))
}

/// Whether Python's `float` reads it, as a finite number below 10^15.
fn plain_number(text: &str) -> bool {
    static FLOAT: LazyLock<Regex> = LazyLock::new(|| {
        let digits = "[0-9]+(?:_[0-9]+)*";
        regex(&format!(
            r"^[+-]?(?:{digits}\.?(?:{digits})?|\.{digits})(?:[eE][+-]?{digits})?$"
        ))
    });
    // `float` does not strip the four separators from U+001C.
    let text: String = text
        .trim()
        .chars()
        .map(|c| digit(c).and_then(|d| char::from_digit(d, 10)).unwrap_or(c))
        .collect();
    FLOAT.is_match(&text)
        && (text.replace('_', "").parse::<f64>()).is_ok_and(|x| x.is_finite() && x.abs() < 1e15)
}

/// A way to write a date, as in Python's `strptime`.
struct Form(Regex);

impl Form {
    fn new(form: &str) -> Form {
        let mut pattern = String::from("(?i)^");
        let mut chars = form.chars();
        while let Some(c) = chars.next() {
            if c != '%' {
                match c {
                    ' ' => pattern.push_str(r"\s+"),
                    '.' => pattern.push_str(r"\."),
                    _ => pattern.push(c),
                }
                continue;
            }
            pattern.push_str(match chars.next() {
                Some('d') => r"(?P<d>3[0-1]|[1-2]\d|0[1-9]|[1-9]| [1-9])",
                Some('m') => "(?P<m>1[0-2]|0[1-9]|[1-9])",
                Some('Y') => r"(?P<y>\d\d\d\d)",
                Some('y') => r"(?P<yy>\d\d)",
                Some('H') => r"(?:2[0-3]|[0-1]\d|\d| \d)",
                Some('I') => "(?:1[0-2]|0[1-9]|[1-9]| [1-9])",
                Some('M') => r"(?:[0-5]\d|\d)",
                Some('S') => r"(?P<s>6[0-1]|[0-5]\d|\d)",
                Some('f') => "[0-9]{1,6}",
                Some('p') => "(?:am|pm)",
                Some('b') => "(?P<b>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
                Some('B') => {
                    "(?P<b>september|february|november|december|january|october|august|march|april|june|july|may)"
                }
                other => unreachable!("%{other:?} in our own form"),
            });
        }
        Form(regex(&pattern))
    }

    /// The first way it matches from the start, and nothing may be left over: `strptime` does not
    /// go back for another.
    fn reads(&self, text: &str) -> bool {
        let Some(found) = self.0.captures(text) else {
            return false;
        };
        if found.get(0).is_none_or(|all| all.end() != text.len()) {
            return false;
        }
        let number = |name| {
            let part = found.name(name)?.as_str();
            let digits = part.chars().filter_map(digit);
            Some(digits.fold(0u32, |sum, d| sum * 10 + d))
        };
        let month = number("m").or_else(|| {
            const MONTHS: &str = "janfebmaraprmayjunjulaugsepoctnovdec";
            let name = found.name("b")?.as_str().to_lowercase(); // `ſep` is no month
            let at = MONTHS.find(name.get(..3)?)?;
            u32::try_from(at / 3 + 1).ok()
        });
        let year = number("y").or_else(|| number("yy").map(|y| y + 2000));
        let (Some(year), Some(month), Some(day)) = (year, month, number("d")) else {
            return false;
        };
        let year = i32::try_from(year).unwrap_or(0);
        year > 0
            && NaiveDate::from_ymd_opt(year, month, day).is_some()
            && number("s").is_none_or(|second| second < 60)
    }
}

/// Whether a cell holds a date, with or without a time and a time zone.
pub(super) fn is_date(text: &str) -> bool {
    static SHORT: LazyLock<Regex> = LazyLock::new(|| regex(r"^\d{1,2}[A-Za-z]{3}\d{2}(?:\d{2})?$"));
    static SHORT_FORMS: LazyLock<Vec<Form>> =
        LazyLock::new(|| ["%d%b%y", "%d%b%Y"].map(Form::new).into());
    static FORMS: LazyLock<Vec<Form>> = LazyLock::new(|| {
        let forms = [
            "%Y-%m-%d",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d %I:%M %p",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y/%m/%d",
            "%Y/%m/%d %H:%M",
            "%d-%b-%Y",
            "%d %b %Y",
            "%b %d %Y",
            "%d %B %Y",
            "%B %d %Y",
            "%d/%m/%Y",
            "%d/%m/%Y %H:%M",
            "%d/%m/%Y %H:%M:%S",
            "%d/%m/%Y %I:%M %p",
            "%d-%m-%Y",
            "%d-%m-%Y %H:%M",
            "%d-%m-%Y %I:%M %p",
            "%d.%m.%Y",
            "%d.%m.%Y %H:%M",
            "%m/%d/%Y",
            "%m/%d/%Y %H:%M",
            "%m/%d/%Y %H:%M:%S",
            "%m/%d/%Y %I:%M %p",
            "%m/%d/%Y %I:%M:%S %p",
            "%m-%d-%Y",
            "%m-%d-%Y %H:%M",
            "%m-%d-%Y %H:%M:%S",
            "%m-%d-%Y %I:%M %p",
        ];
        forms.map(Form::new).into()
    });
    static OFFSET: LazyLock<Regex> = LazyLock::new(|| regex(r"[+-]\d{2}:?\d{2}$"));
    const ZONES: [&str; 21] = [
        "z", "utc", "gmt", "bst", "cet", "cest", "eet", "eest", "est", "edt", "cst", "cdt", "mst",
        "mdt", "pst", "pdt", "jst", "sgt", "hkt", "aest", "aedt",
    ];

    let words: Vec<&str> = text
        .split(is_space)
        .filter(|word| !word.is_empty())
        .collect();
    let text = words.join(" ");
    if SHORT.is_match(&text) {
        return SHORT_FORMS.iter().any(|form| form.reads(&text));
    }
    let separators = text
        .chars()
        .filter(|c| matches!(c, '-' | '/' | '.' | ' '))
        .count();
    if !(6..=35).contains(&text.chars().count()) || text.starts_with(['+', '-']) || separators < 2 {
        return false;
    }
    let before = text.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let zone = text[before.len()..].to_ascii_lowercase();
    let apart = before.ends_with(|c| c == ' ' || digit(c).is_some());
    let text = if apart && !zone.is_empty() && ZONES.contains(&zone.as_str()) {
        strip(before)
    } else if let Some(offset) = OFFSET.find(&text).filter(|_| text.contains(':')) {
        strip(&text[..offset.start()])
    } else {
        &text
    };
    FORMS.iter().any(|form| form.reads(text))
}
