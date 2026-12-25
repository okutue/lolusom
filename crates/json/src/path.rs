//! How a path is written, such as `$.lines[*].sku`, and which keys are no names but data.

use std::fmt::Write;

use lolusom_text::is_time;

/// One step down in a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step<'a> {
    /// The items of an array.
    Item,
    /// The values of an object whose keys are data.
    Entry,
    Name(&'a str),
}

pub fn push(path: &mut String, step: Step) {
    match step {
        Step::Item => path.push_str("[*]"),
        Step::Entry => path.push_str(".*"),
        Step::Name(name) if is_plain(name) => {
            path.push('.');
            path.push_str(name);
        }
        Step::Name(name) => {
            write!(path, ".{}", serde_json::Value::from(name)).expect("writing to text works");
        }
    }
}

/// Whether a name needs no quotes.
fn is_plain(name: &str) -> bool {
    let is_letter = |b: u8| b.is_ascii_alphabetic() || b == b'_';
    name.bytes().next().is_some_and(is_letter)
        && name.bytes().all(|b| is_letter(b) || b.is_ascii_digit())
}

/// The steps of a path as [`push`] writes it: `None` for a name, which is then in the second list.
pub fn steps(path: &str) -> Option<Vec<Owned>> {
    let mut rest = path.strip_prefix('$')?;
    let mut steps = Vec::new();
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("[*]") {
            steps.push(Owned::Item);
            rest = after;
            continue;
        }
        rest = rest.strip_prefix('.')?;
        if let Some(after) = rest.strip_prefix('*') {
            steps.push(Owned::Entry);
            rest = after;
        } else if rest.starts_with('"') {
            let mut names = serde_json::Deserializer::from_str(rest).into_iter::<String>();
            steps.push(Owned::Name(names.next()?.ok()?));
            rest = &rest[names.byte_offset()..];
        } else {
            let end = rest.find(['.', '[']).unwrap_or(rest.len());
            let (name, after) = rest.split_at(end);
            steps.push(Owned::Name(is_plain(name).then(|| name.to_string())?));
            rest = after;
        }
    }
    Some(steps)
}

/// A [`Step`] with its name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Owned {
    Item,
    Entry,
    Name(String),
}

/// Longer keys are no names. In bytes.
const LONGEST_NAME: usize = 200;

/// Whether no field would be called this: a number, a date, a time, a long id, an e-mail address or a long text.
pub fn is_data(key: &str) -> bool {
    if key.len() > LONGEST_NAME {
        return true;
    }
    let first = key.bytes().next().unwrap_or(b' ');
    if first.is_ascii_digit() || matches!(first, b'+' | b'-') {
        let digits = key.strip_prefix(['+', '-']).unwrap_or(key);
        let may_follow = |b: u8| b.is_ascii_digit() || b" .,:/_+-".contains(&b);
        if digits.starts_with(|c: char| c.is_ascii_digit()) && digits.bytes().all(may_follow)
            || is_time(key)
        {
            return true;
        }
    }
    let is_long_id = key.len() >= 16
        && key.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
        && key.bytes().any(|b| b.is_ascii_digit());
    is_long_id || key.contains('@') && is_email(key)
}

fn is_email(key: &str) -> bool {
    let Some((name, domain)) = key.split_once('@') else {
        return false;
    };
    // A point with something before and after it.
    let mut points = domain.char_indices().filter(|(_, c)| *c == '.');
    let has_point = points.any(|(at, _)| at > 0 && at + 1 < domain.len());
    !name.is_empty() && !domain.contains('@') && has_point && !key.contains(char::is_whitespace)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_read_as_they_are_written() {
        let names = ["a", "_b1", "a.b", "", "q\"", "[0]", "*", "2024", "漢", "\n"];
        let mut path = String::from("$");
        let mut expected = vec![];
        for name in names {
            push(&mut path, Step::Name(name));
            push(&mut path, Step::Item);
            expected.extend([Owned::Name(name.into()), Owned::Item]);
        }
        push(&mut path, Step::Entry);
        expected.push(Owned::Entry);
        assert!(
            path.starts_with("$.a[*]._b1[*].\"a.b\"[*].\"\"[*].\"q\\\"\"[*].\"[0]\"[*].\"*\"[*]")
        );
        assert_eq!(steps(&path).unwrap(), expected);
        assert_eq!(steps("$"), Some(vec![]));
        for wrong in [
            "", "a", "$a", "$.", "$.a b", "$.a[0]", "$.\"a", "$..a", "$.*x",
        ] {
            assert_eq!(steps(wrong), None, "{wrong}");
        }
    }

    #[test]
    fn keys_that_are_data() {
        assert!(is_data(&"x".repeat(201)) && !is_data(&"x".repeat(200)));
        for key in [
            "17",
            "2026-01-31",
            "2026-01-31T09:30:00Z",
            "+44 20",
            "-1",
            "1.5",
            "a@b.no",
            "507f1f77bcf86cd799439011",
            "123e4567-e89b-12d3-a456-426614174000",
            "09:30",
        ] {
            assert!(is_data(key), "{key}");
        }
        for key in [
            "24h_volume",
            "3ds",
            "_1",
            "a1",
            "$oid",
            "",
            "-",
            "+",
            "a@b",
            "@b.no",
            "a@.no",
            "a b@c.no",
            "EUR",
            "deadbeefdeadbeef",
            "a@b@c.no",
        ] {
            assert!(!is_data(key), "{key}");
        }
    }
}
