//! What a text says: a date, a time, or a number with all its digits.

use std::io::Write;

use arrow::compute::kernels::cast_utils::string_to_datetime;
use chrono::{NaiveDate, Utc};

/// Exactly `YYYY-MM-DD`.
pub fn is_date(text: &str) -> bool {
    let digits = |(at, b): (usize, &u8)| match at {
        4 | 7 => *b == b'-',
        _ => b.is_ascii_digit(),
    };
    text.len() == 10
        && text.as_bytes().iter().enumerate().all(digits)
        && text.parse::<NaiveDate>().is_ok()
}

/// A date and a time, with or without an offset from UTC.
pub fn is_time(text: &str) -> bool {
    let has_date = text.get(..10).is_some_and(is_date);
    has_date && text.len() > 10 && string_to_datetime(&Utc, text).is_ok()
}

/// Whether a number, as text, can be a 64-bit floating-point number and back without another
/// digit. About 16 digits can.
pub fn keeps_digits(number: &str) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn a_date_is_written_in_one_way() {
        assert!(is_date("2024-02-29") && is_date("0001-01-01"));
        for other in [
            "2023-02-29",
            "+2024-1-01",
            "2024-1-011",
            "2024/01/01",
            "20240101",
            "",
        ] {
            assert!(!is_date(other), "{other}");
        }
        assert!(is_time("2026-01-31T09:30") && is_time("2026-01-31 09:30:00.5+02:00"));
        for other in ["2026-01-31", "2026-01-31T", "2026-01-31 24:30", "09:30"] {
            assert!(!is_time(other), "{other}");
        }
    }
}
