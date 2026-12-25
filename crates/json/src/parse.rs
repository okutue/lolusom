//! Reads a JSON text to a list of what is in it, without a copy of its values.
//!
//! The libraries that read JSON lose what is asked here: the digits of a number, a key that comes twice, and
//! documents that go very deep.

use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Null,
    True,
    False,
    Number,
    Text,
    Object,
    Array,
}

/// A value, or a key of an object. 16 bytes, as there can be very many.
#[derive(Debug, Clone, Copy)]
struct Token {
    /// Where it starts, without the quote of a text.
    start: u32,
    /// Where it ends, or how many values an array or object has.
    end: u32,
    /// The token after this one and all that is in it.
    next: u32,
    kind: Kind,
    /// A text with a `\` in it.
    escaped: bool,
}

/// All values of a document, each before what is in it. An object has a key before each value.
#[derive(Default)]
pub struct Document {
    tokens: Vec<Token>,
    /// The arrays and objects that are open.
    open: Vec<u32>,
}

/// What a document is not. Never has text of the document in it.
#[derive(Debug, PartialEq, Eq)]
pub struct Wrong {
    /// In bytes.
    at: usize,
    what: &'static str,
}

impl Wrong {
    pub fn in_words(&self, text: &str) -> String {
        let before = text.as_bytes()[..self.at.min(text.len())].iter();
        let before = before.filter(|b| **b & 0xC0 != 0x80).count();
        format!("character {}: {}", before + 1, self.what)
    }
}

/// White space, as JSON has it.
pub fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

const VALUE: &str = "expected a value";

/// What comes next.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Next {
    Value,
    /// Just after `[`.
    ValueOrEnd,
    /// Just after `{`.
    KeyOrEnd,
    Key,
    Colon,
    /// After a value.
    Comma,
}

/// A valid document. Its values are those of the text it was read from.
#[derive(Clone, Copy)]
pub struct Values<'a> {
    text: &'a str,
    tokens: &'a [Token],
}

/// One value of a document.
#[derive(Clone, Copy)]
pub struct Value<'a> {
    values: Values<'a>,
    at: usize,
}

impl Document {
    pub fn read<'a>(&'a mut self, text: &'a str) -> Result<Values<'a>, Wrong> {
        if self.tokens.capacity() > 1 << 20 {
            // After a very large one.
            self.tokens = Vec::new();
        }
        self.tokens.clear();
        self.open.clear();
        if u32::try_from(text.len()).is_err() {
            return Err(Wrong {
                at: 0,
                what: "a document of over 4 GB",
            });
        }
        self.fill(text.as_bytes())?;
        Ok(Values {
            text,
            tokens: &self.tokens,
        })
    }

    fn push(&mut self, kind: Kind, start: usize, end: usize, escaped: bool) {
        self.tokens.push(Token {
            start: start as u32,
            end: end as u32,
            next: self.tokens.len() as u32 + 1,
            kind,
            escaped,
        });
    }

    fn fill(&mut self, text: &[u8]) -> Result<(), Wrong> {
        let mut at = 0;
        let mut next = Next::Value;
        loop {
            while at < text.len() && is_space(text[at]) {
                at += 1;
            }
            let wrong = |what| Err(Wrong { at, what });
            let Some(&b) = text.get(at) else {
                return match next == Next::Comma && self.open.is_empty() {
                    true => Ok(()),
                    false => wrong("the document ends too early"),
                };
            };
            match (next, b) {
                (Next::Comma, _) if self.open.is_empty() => {
                    return wrong("there is more after the document");
                }
                (Next::ValueOrEnd | Next::Comma, b']') | (Next::KeyOrEnd | Next::Comma, b'}') => {
                    let ends = if b == b']' { Kind::Array } else { Kind::Object };
                    let open = self.open.last().copied().unwrap_or(0) as usize;
                    if self.tokens[open].kind != ends {
                        return wrong("expected a comma, or the other bracket");
                    }
                    self.open.pop();
                    self.tokens[open].next = self.tokens.len() as u32;
                    next = Next::Comma;
                    at += 1;
                }
                (Next::Comma, b',') => {
                    let open = self.open[self.open.len() - 1] as usize;
                    next = match self.tokens[open].kind {
                        Kind::Object => Next::Key,
                        _ => Next::Value,
                    };
                    at += 1;
                }
                (Next::Comma, _) => return wrong("expected a comma or a bracket"),
                (Next::Colon, b':') => {
                    next = Next::Value;
                    at += 1;
                }
                (Next::Colon, _) => return wrong("expected a colon"),
                (Next::Key | Next::KeyOrEnd, b'"') => {
                    at = self.text(text, at)?;
                    next = Next::Colon;
                }
                (Next::Key | Next::KeyOrEnd, _) => return wrong("expected a key in quotes"),
                (Next::Value | Next::ValueOrEnd, _) => {
                    if let Some(&open) = self.open.last() {
                        self.tokens[open as usize].end += 1;
                    }
                    next = Next::Comma;
                    let word = |word: &[u8]| text[at..].starts_with(word);
                    at = match b {
                        b'"' => self.text(text, at)?,
                        b'-' | b'0'..=b'9' => self.number(text, at)?,
                        b'{' | b'[' => {
                            let is_object = b == b'{';
                            self.open.push(self.tokens.len() as u32);
                            let kind = if is_object { Kind::Object } else { Kind::Array };
                            self.push(kind, at, 0, false);
                            next = if is_object {
                                Next::KeyOrEnd
                            } else {
                                Next::ValueOrEnd
                            };
                            at + 1
                        }
                        b'n' if word(b"null") => self.word(Kind::Null, at, 4),
                        b't' if word(b"true") => self.word(Kind::True, at, 4),
                        b'f' if word(b"false") => self.word(Kind::False, at, 5),
                        _ => return wrong(VALUE),
                    };
                }
            }
        }
    }

    fn word(&mut self, kind: Kind, at: usize, length: usize) -> usize {
        self.push(kind, at, at + length, false);
        at + length
    }

    fn number(&mut self, text: &[u8], start: usize) -> Result<usize, Wrong> {
        let digits = |mut at: usize| {
            let first = at;
            while text.get(at).is_some_and(u8::is_ascii_digit) {
                at += 1;
            }
            match at == first {
                true => Err(Wrong {
                    at,
                    what: "expected a digit",
                }),
                false => Ok(at),
            }
        };
        let first = start + usize::from(text[start] == b'-');
        let mut at = digits(first)?;
        if text[first] == b'0' && at > first + 1 {
            return Err(Wrong {
                at: first,
                what: "a number that starts with 0",
            });
        }
        if text.get(at) == Some(&b'.') {
            at = digits(at + 1)?;
        }
        if matches!(text.get(at), Some(b'e' | b'E')) {
            at += 1;
            at += usize::from(matches!(text.get(at), Some(b'+' | b'-')));
            at = digits(at)?;
        }
        self.push(Kind::Number, start, at, false);
        Ok(at)
    }

    /// `quote` is where the quote before the text is.
    fn text(&mut self, text: &[u8], quote: usize) -> Result<usize, Wrong> {
        let mut at = quote + 1;
        let mut escaped = false;
        loop {
            let wrong = |what| Err(Wrong { at, what });
            match text.get(at) {
                None => return wrong("the document ends in a text"),
                Some(b'"') => break,
                Some(b'\\') => {
                    escaped = true;
                    at += match text.get(at + 1) {
                        Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => 2,
                        Some(b'u') => match (code(text, at), code(text, at + 6)) {
                            (None, _) => return wrong("\\u without four digits"),
                            // Two of them are one character.
                            (Some(0xD800..=0xDBFF), Some(0xDC00..=0xDFFF)) => 12,
                            (Some(0xD800..=0xDFFF), _) => {
                                return wrong("half of a character (a lone surrogate)");
                            }
                            _ => 6,
                        },
                        _ => return wrong("a \\ before something else than JSON allows"),
                    };
                }
                Some(0..0x20) => return wrong("a line end or control character in a text"),
                Some(_) => at += 1,
            }
        }
        self.push(Kind::Text, quote + 1, at, escaped);
        Ok(at + 1)
    }
}

/// The number of `\u00e9`, if there is one here.
fn code(text: &[u8], at: usize) -> Option<u16> {
    let digits = text.get(at..at + 6)?.strip_prefix(b"\\u")?;
    let mut code = 0;
    for b in digits {
        code = code << 4 | (*b as char).to_digit(16)? as u16;
    }
    Some(code)
}

impl<'a> Values<'a> {
    pub fn root(self) -> Value<'a> {
        Value {
            values: self,
            at: 0,
        }
    }
}

impl<'a> Value<'a> {
    fn token(self) -> Token {
        self.values.tokens[self.at]
    }

    pub fn kind(self) -> Kind {
        self.token().kind
    }

    /// How many values an array has, or how many keys an object, each as often as it is there.
    pub fn len(self) -> usize {
        self.token().end as usize
    }

    /// A number, text or word as it is written.
    pub fn written(self) -> &'a str {
        let token = self.token();
        &self.values.text[token.start as usize..token.end as usize]
    }

    /// What a text says.
    pub fn text(self) -> Cow<'a, str> {
        let token = self.token();
        if !token.escaped {
            return Cow::Borrowed(self.written());
        }
        let quoted = &self.values.text[token.start as usize - 1..token.end as usize + 1];
        Cow::Owned(serde_json::from_str(quoted).expect("it was checked"))
    }

    fn at(self, at: u32) -> Value<'a> {
        Value {
            values: self.values,
            at: at as usize,
        }
    }

    /// The values of an array.
    pub fn items(self) -> impl Iterator<Item = Value<'a>> {
        let mut at = self.at as u32 + 1;
        (0..self.len()).map(move |_| {
            let item = self.at(at);
            at = item.token().next;
            item
        })
    }

    /// The keys and values of an object, in order. A key can come more than once.
    pub fn entries(self) -> impl Iterator<Item = (Value<'a>, Value<'a>)> {
        let mut at = self.at as u32 + 1;
        (0..self.len()).map(move |_| {
            let (key, value) = (self.at(at), self.at(at + 1));
            at = value.token().next;
            (key, value)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same as serde_json says, and written by it in the same way.
    fn again(value: Value) -> serde_json::Value {
        match value.kind() {
            Kind::Object => {
                let entries = value.entries();
                let entries = entries.map(|(key, value)| (key.text().into_owned(), again(value)));
                serde_json::Value::Object(entries.collect())
            }
            Kind::Array => value.items().map(again).collect(),
            Kind::Text => value.text().into(),
            _ => serde_json::from_str(value.written()).unwrap(),
        }
    }

    #[test]
    fn as_another_reader_has_it() {
        // Pieces of JSON in any order: most are wrong, and many are not.
        let pieces = [
            "{",
            "}",
            "[",
            "]",
            ",",
            ":",
            "\"a\"",
            "\"b\\n\"",
            "\"\\u00e9\"",
            "\"\\ud83d\\ude00\"",
            "\"\\ud83d\"",
            "\"é漢\"",
            "1",
            "-0",
            "01",
            "1.5",
            "2.",
            "1e5",
            "1E-2",
            "-",
            "null",
            "true",
            "false",
            "nul",
            " ",
            "\n",
            "\"",
            "\\",
            "\"\\x\"",
            "[1,{\"k\":[]}]",
            "{\"a\":1,\"a\":{}}",
            "\u{b}",
            "\"\t\"",
        ];
        let mut seed = 7u64;
        let mut next = |below: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % below
        };
        let mut document = Document::default();
        let mut valid = 0;
        for _ in 0..300_000 {
            let text: String = (0..1 + next(7))
                .map(|_| pieces[next(pieces.len())])
                .collect();
            let expected = serde_json::from_str::<serde_json::Value>(&text);
            match (document.read(&text), expected) {
                (Ok(values), Ok(expected)) => {
                    valid += 1;
                    assert_eq!(again(values.root()), expected, "{text}");
                }
                // Such as 1e501, which is JSON, but no number that it can hold.
                (Ok(_), Err(error)) if error.to_string().starts_with("number out of range") => {}
                (Err(wrong), Err(_)) => assert!(!wrong.in_words(&text).is_empty()),
                (read, expected) => panic!("{text:?}: {:?} and {expected:?}", read.err()),
            }
        }
        assert!(valid > 20_000, "{valid}");
    }

    #[test]
    fn deep_documents_and_reasons() {
        let mut document = Document::default();
        let deep = "[".repeat(200_000) + &"]".repeat(200_000);
        assert_eq!(document.read(&deep).unwrap().root().len(), 1);
        for (text, reason) in [
            ("", "character 1: the document ends too early"),
            ("{\"é\" 1}", "character 6: expected a colon"),
            ("{\"a\":1,}", "character 8: expected a key in quotes"),
            ("[1}", "character 3: expected a comma, or the other bracket"),
            ("{\"a\":NaN}", "character 6: expected a value"),
            ("{} {}", "character 4: there is more after the document"),
            (
                "\"\\ud800\"",
                "character 2: half of a character (a lone surrogate)",
            ),
        ] {
            let wrong = document.read(text).err().unwrap();
            assert_eq!(wrong.in_words(text), reason);
        }
    }
}
