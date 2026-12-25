//! The token of one value.
//!
//! All is decided by the value itself, never by what else is in the column, so that two tables with the
//! same key agree, and rows can be masked as they come.

use std::borrow::Cow;
use std::fmt::Write;

use chrono::{Datelike, NaiveDate};
use foldhash::fast::FixedState;
use hashbrown::HashMap;

use crate::cipher::{Cipher, MOST, Secret, derive, number_of};
use crate::letters::{Place, character, is_known, place, small};

/// Goes into every key. Another number gives other tokens: only for other rules.
const RULES: &[u8] = b"lolusom.mask.1/";

/// Texts with this many words or more are free text.
const WORDS: usize = 6;
/// And so are texts of more characters than this.
const LONGEST: usize = 200;

/// Whole numbers of more digits are texts like any other.
const MOST_DIGITS: usize = 38;
/// 2^53: below this, every whole number is a `f64`.
const EXACT: u128 = 1 << 53;
/// 2^63: the size of the smallest `Int64`, which has no positive number.
const SMALLEST: u128 = 1 << 63;

/// From 1.25 up to 4, in units of 1 / [`UNIT`]: at least 1.25, so that two whole numbers stay apart when
/// they are rounded.
const LEAST_FACTOR: u64 = 1_250_000_000;
const FACTORS: u64 = 2_750_000_000;
const UNIT: u128 = 1_000_000_000;

/// The key of a run, which all others come from.
pub struct RunKey(Vec<u8>);

impl RunKey {
    pub fn new(key: &[u8]) -> Self {
        RunKey(key.to_vec())
    }

    /// How many days all dates move.
    pub fn shift(&self) -> i32 {
        let number = number_of(&derive(&self.0, &[RULES, b"shift"]));
        1 + (number % 30) as i32
    }

    pub fn column(&self, name: &str) -> Secret {
        derive(&self.0, &[RULES, b"column/", name.as_bytes()])
    }
}

/// What a number is multiplied by, in units of 1 / [`UNIT`].
#[derive(Debug, Clone, Copy)]
pub struct Factor(u64);

impl Factor {
    pub fn of(column: &Secret) -> Self {
        Factor(LEAST_FACTOR + number_of(&derive(column, &[b"factor"])) % FACTORS)
    }

    /// Rounded, half away from zero. None if it does not fit.
    pub fn whole(self, number: i128) -> Option<i128> {
        let (factor, size) = (u128::from(self.0), number.unsigned_abs());
        let (large, rest) = (size / UNIT, size % UNIT);
        let scaled = large
            .checked_mul(factor)?
            .checked_add((rest * factor + UNIT / 2) / UNIT)?;
        let scaled = i128::try_from(scaled).ok()?;
        Some(if number < 0 { -scaled } else { scaled })
    }

    pub fn float(self, number: f64) -> f64 {
        if number.is_nan() {
            return f64::NAN;
        }
        number * (self.0 as f64 / UNIT as f64)
    }
}

/// Days from the first of January of the year 1, which all days are counted from here. Up to the year 9000:
/// later dates mean "no end", and stay.
const DAYS: i32 = 3_286_817;
/// The years 1800 up to 2200, which nearly all real dates are in.
const USUAL: (i32, i32) = (657_071, 803_168);
/// The years 1678 up to 2262: what a time in nanoseconds can hold.
const NANOSECONDS: (i32, i32) = (612_512, 825_813);

/// Moves a day. The last days of a range become the first, so that no two are the same. The usual years
/// are a range of their own, so that a date moves the same way in every type.
pub fn move_day(day: i32, shift: i32, in_nanoseconds: bool) -> i32 {
    let (first, last) = match in_nanoseconds {
        true => NANOSECONDS,
        false => (0, DAYS),
    };
    let ranges = [(first, USUAL.0), USUAL, (USUAL.1, last)];
    match ranges.iter().find(|(from, to)| (*from..*to).contains(&day)) {
        Some((from, to)) => from + (day - from + shift) % (to - from),
        None => day,
    }
}

/// Makes the tokens of one column.
pub struct Tokens {
    column: Secret,
    shift: i32,
    /// The keys that were needed so far, by what they are for.
    ciphers: HashMap<String, Cipher, FixedState>,
}

impl Tokens {
    pub fn new(column: Secret, shift: i32) -> Self {
        Tokens {
            column,
            shift,
            ciphers: HashMap::with_hasher(FixedState::default()),
        }
    }

    fn cipher(&mut self, use_for: &str) -> &Cipher {
        // Looked up by reference first, as nearly all are there.
        if !self.ciphers.contains_key(use_for) {
            let cipher = Cipher::new(&derive(&self.column, &[use_for.as_bytes()]));
            self.ciphers.insert(use_for.to_string(), cipher);
        }
        &self.ciphers[use_for]
    }

    /// Of a whole number, with its sign. As many digits, and it fits in the same types. Zero stays.
    pub fn whole(&mut self, number: i128) -> i128 {
        let size = number.unsigned_abs();
        if number < 0 && size == SMALLEST {
            return number;
        }
        // Below 10^38, so it fits.
        let token = self.size(size) as i128;
        if number < 0 { -token } else { token }
    }

    /// Of a number below 10^38, without its sign.
    fn size(&mut self, size: u128) -> u128 {
        debug_assert!(size < 10u128.pow(MOST_DIGITS as u32));
        if size == 0 {
            return 0;
        }
        let digits = size.ilog10();
        let (mut from, mut to) = (10u128.pow(digits), 10u128.pow(digits + 1));
        // What fits in an `Int64` or `UInt64`, or is exact in a `Float64`, has to do so after this too.
        for edge in [EXACT, 1 << 63, 1 << 64] {
            if size < edge {
                to = to.min(edge);
            } else {
                from = from.max(edge);
            }
        }
        from + self
            .cipher(&format!("number/{from}"))
            .permute(to - from, size - from)
    }

    /// Of the digits of a number that is not whole, or is very large: as many digits, of which the last is
    /// again not zero. `exponent` is the power of ten to multiply them by.
    pub fn digits(&mut self, digits: u128, exponent: i32) -> u128 {
        debug_assert!(!digits.is_multiple_of(10));
        let from = 10u128.pow(digits.ilog10());
        let cipher = self.cipher(&format!("digits/{from}/{exponent}"));
        let mut token = digits;
        loop {
            token = from + cipher.permute(9 * from, token - from);
            if !token.is_multiple_of(10) {
                return token;
            }
        }
    }

    pub fn float(&mut self, number: f64, shortest: &str) -> f64 {
        let is_exact = |number: f64| number.abs() < EXACT as f64;
        if number == 0.0 {
            return 0.0; // also of -0
        }
        if number.is_nan() {
            return f64::NAN; // without what other programs keep in one
        }
        if number.is_infinite() {
            return number;
        }
        if is_exact(number) && number.fract() == 0.0 {
            return self.whole(number as i128) as f64;
        }
        // As `-1.25e-7`: the fewest digits that are this number, and no other.
        let (mantissa, exponent) = shortest.split_once('e').expect("written with an exponent");
        let places = mantissa
            .split_once('.')
            .map_or(0, |(_, places)| places.len());
        let exponent = exponent.parse::<i32>().expect("a number") - places as i32;
        let digits = mantissa.bytes().filter(u8::is_ascii_digit);
        let mut digits = digits.fold(0, |all, digit| all * 10 + u128::from(digit - b'0'));
        loop {
            digits = self.digits(digits, exponent);
            let token: f64 = format!("{digits}e{exponent}").parse().expect("a number");
            // The largest numbers can become too large, and the smallest zero. And below 2^53 it could be the
            // token of a whole number.
            if token.is_finite() && token != 0.0 && is_exact(token) == is_exact(number) {
                return if number < 0.0 { -token } else { token };
            }
        }
    }

    /// `number` without its point, which has this many digits after it. None if a whole number has more than
    /// 38 digits.
    pub fn decimal(&mut self, number: i128, places: i8) -> Option<i128> {
        if places <= 0 {
            let whole =
                number.checked_mul(10i128.checked_pow(u32::from(places.unsigned_abs()))?)?;
            let fits = whole.unsigned_abs() < 10u128.pow(MOST_DIGITS as u32);
            return fits.then(|| self.whole(whole));
        }
        if number == 0 {
            return Some(0);
        }
        // 10.50 is 10.5, and 10.00 is 10.
        let (mut digits, mut zeros) = (number.unsigned_abs(), 0);
        while zeros < places && digits.is_multiple_of(10) {
            digits /= 10;
            zeros += 1;
        }
        let back = 10i128.pow(zeros as u32);
        if zeros == places {
            let whole = digits as i128 * number.signum();
            return Some(self.whole(whole) * back);
        }
        let token = self.digits(digits, i32::from(zeros) - i32::from(places));
        Some(token as i128 * back * number.signum())
    }

    /// Of a text. Empty and blank texts stay.
    pub fn text(&mut self, text: &str) -> String {
        let plain = plain(text);
        if plain.is_empty() {
            return text.to_string();
        }
        if let Some(token) = self.number_in_text(text, &plain) {
            return token;
        }
        if let Some(day) = date_in(&plain) {
            return self.date_in_text(text, day);
        }
        let mut shape = String::with_capacity(plain.len());
        let mut places: Vec<Place> = Vec::with_capacity(plain.len());
        let mut is_known_all = true;
        for c in plain.chars() {
            match place(c) {
                Some(found) => {
                    shape.push(found.class.sign());
                    places.push(found);
                }
                None => {
                    is_known_all &= is_known(c);
                    shape.push(c);
                }
            }
        }
        let is_long = plain.split(' ').count() >= WORDS || plain.chars().count() > LONGEST;
        if is_long || !is_known_all || places.is_empty() {
            return self.tag(text);
        }
        let sizes: Vec<u32> = places.iter().map(|place| place.class.size()).collect();
        let mut values: Vec<u32> = places.iter().map(|place| place.at).collect();
        let could_be_a_date = shape.starts_with("9999-99-99");
        loop {
            values = self.fill(&shape, &sizes, &values, &[b"long/text/", plain.as_bytes()]);
            let token = write_over(text, &values);
            // A token that looks like a date would be that of a date too.
            if !could_be_a_date || date_in(&self::plain(&token)).is_none() {
                return token;
            }
        }
    }

    /// Of bytes: as many others.
    pub fn bytes(&mut self, bytes: &[u8]) -> Vec<u8> {
        let values: Vec<u32> = bytes.iter().map(|&byte| byte.into()).collect();
        let shape = "b".repeat(bytes.len());
        let filled = self.fill(
            &shape,
            &vec![256; bytes.len()],
            &values,
            &[b"long/bytes/", bytes],
        );
        filled.into_iter().map(|value| value as u8).collect()
    }

    /// Other values for the places of a shape, each below its size. `whole` is the value itself, and what it is.
    fn fill(&mut self, shape: &str, sizes: &[u32], values: &[u32], whole: &[&[u8]]) -> Vec<u32> {
        let sizes_all = sizes.iter().map(|&size| u128::from(size));
        let count = sizes_all.fold(1, u128::saturating_mul);
        if count >= MOST {
            // Too many to number: from the value itself. That two get the same is as good as impossible.
            let stream = Cipher::new(&derive(&self.column, whole));
            return stream
                .stream()
                .zip(sizes)
                .map(|(random, size)| random % size)
                .collect();
        }
        let numbered = values.iter().zip(sizes);
        let x = numbered.fold(0, |x, (&value, &size)| {
            x * u128::from(size) + u128::from(value)
        });
        let mut x = self.cipher(&format!("shape/{shape}")).permute(count, x);
        let mut filled = vec![0; sizes.len()];
        for (value, &size) in filled.iter_mut().zip(sizes).rev() {
            *value = (x % u128::from(size)) as u32;
            x /= u128::from(size);
        }
        filled
    }

    /// Only how long a text is, and whether two are the same.
    fn tag(&self, text: &str) -> String {
        let secret = derive(&self.column, &[b"text/", text.as_bytes()]);
        let (characters, words) = (text.chars().count(), text.split_whitespace().count());
        let mut tag = format!("<{characters} chars, {words} words, #");
        for byte in &secret[..16] {
            write!(tag, "{byte:02x}").expect("room for text");
        }
        tag.push('>');
        tag
    }

    /// If it is a whole number: the token that the number has, with the same zeros in front.
    fn number_in_text(&mut self, text: &str, plain: &str) -> Option<String> {
        let digits = plain.strip_prefix('-').unwrap_or(plain);
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let size = digits.trim_start_matches('0');
        if size.len() > MOST_DIGITS {
            return None;
        }
        let zeros = digits.len() - size.len();
        let size: u128 = if size.is_empty() {
            0
        } else {
            size.parse().ok()?
        };
        if size == 0 || (plain.len() > digits.len() && zeros == 0 && size == SMALLEST) {
            return Some(text.to_string());
        }
        let token = self.size(size).to_string();
        let values: Vec<u32> = std::iter::repeat_n(0, zeros)
            .chain(token.bytes().map(|digit| u32::from(digit - b'0')))
            .collect();
        Some(write_over(text, &values))
    }

    /// Moves the date that a text starts with. What follows, such as the time, stays.
    fn date_in_text(&self, text: &str, date: NaiveDate) -> String {
        let moved = move_day(date.num_days_from_ce() - 1, self.shift, false);
        let date = NaiveDate::from_num_days_from_ce_opt(moved + 1).expect("a day in the calendar");
        let trimmed = text.trim_start();
        let start = text.len() - trimmed.len();
        // The first ten characters are digits and minus signs.
        format!(
            "{}{}{}",
            &text[..start],
            date.format("%Y-%m-%d"),
            &trimmed[10..]
        )
    }
}

/// A text without white space around it, with one space for each run of it inside, and in small letters.
/// That is how `relate` compares texts, and so the token is made of this. The capitals and the white space
/// are put back in it.
pub fn plain(text: &str) -> Cow<'_, str> {
    let is_plain = |c: char| c != ' ' && !c.is_whitespace() && small(c) == c;
    if text.chars().all(is_plain) {
        return Cow::Borrowed(text);
    }
    let mut plain = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !plain.is_empty() {
            plain.push(' ');
        }
        plain.extend(word.chars().map(small));
    }
    Cow::Owned(plain)
}

/// The text with other letters and digits, and the same capitals, in the places of the old.
fn write_over(text: &str, values: &[u32]) -> String {
    let mut values = values.iter();
    let write = |c: char| match place(c) {
        Some(found) => {
            let at = *values.next().expect("a value for each place");
            character(Place { at, ..found })
        }
        None => c,
    };
    let written = text.chars().map(write).collect();
    debug_assert!(values.next().is_none());
    written
}

/// The date, if a plain text is just a date, `2026-01-31`, or a date and time as in ISO 8601. One character
/// more, and it is not: whatever follows a date is not masked. Only of the usual years, as a code can look
/// like a date too, and that would only change a little. `9999-12-31` is for "no end", and stays.
fn date_in(plain: &str) -> Option<NaiveDate> {
    let text = plain.as_bytes();
    let two = |at: usize| match text.get(at..at + 2)? {
        [a @ b'0'..=b'9', b @ b'0'..=b'9'] => Some(u32::from(a - b'0') * 10 + u32::from(b - b'0')),
        _ => None,
    };
    let is = |at: usize, wanted: u8| text.get(at) == Some(&wanted);
    if !(is(4, b'-') && is(7, b'-')) {
        return None;
    }
    let year = two(0)? * 100 + two(2)?;
    let date = NaiveDate::from_ymd_opt(year as i32, two(5)?, two(8)?)?;
    let is_usual = (USUAL.0..USUAL.1).contains(&(date.num_days_from_ce() - 1));
    if !is_usual && (date.year(), date.ordinal()) != (9999, 365) {
        return None;
    }
    if text.len() == 10 {
        return Some(date);
    }
    let is_time = (is(10, b't') || is(10, b' ')) && two(11)? < 24 && is(13, b':') && two(14)? < 60;
    if !is_time {
        return None;
    }
    let mut at = 16;
    if is(at, b':') {
        if two(at + 1)? > 59 {
            return None;
        }
        at += 3;
        if is(at, b'.') {
            let digits = text[at + 1..]
                .iter()
                .take_while(|byte| byte.is_ascii_digit())
                .count();
            if !(1..=9).contains(&digits) {
                return None;
            }
            at += 1 + digits;
        }
    }
    if at < text.len() && is(at, b' ') {
        at += 1;
        if at == text.len() {
            return None;
        }
    }
    let end = match text.get(at) {
        None => at,
        Some(b'z') => at + 1,
        Some(b'+' | b'-') => {
            // Not any number, as that would stay.
            if two(at + 1)? > 14 {
                return None;
            }
            at += 3;
            if at == text.len() {
                at
            } else {
                at += usize::from(is(at, b':'));
                if two(at)? > 59 {
                    return None;
                }
                at + 2
            }
        }
        Some(_) => return None,
    };
    (end == text.len()).then_some(date)
}
