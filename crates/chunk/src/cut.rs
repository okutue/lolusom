//! Where a text is cut.
//!
//! Of the good places within reach, the text just before each decides which one is taken, not how far it is. So
//! after a change the cuts are soon the same again, and the pieces after it are too.
//!
//! What is here decides the ids of all pieces, which people keep in their search index: any change of it makes
//! them embed everything again. That is also so for the tables of letters in Rust and in unicode-segmentation, so look
//! at the tests after an update of either.

use std::collections::VecDeque;
use std::iter::Enumerate;
use std::str::CharIndices;

use aws_lc_rs::digest::{Context, SHA256};
use unicode_segmentation::UnicodeSegmentation;

/// Of the places that are as good, so many characters before each and after it decide which is taken. Those after it
/// tell the lines of a log apart that all end alike, and those before it the rows of a table that all start alike.
const AROUND: (usize, usize) = (128, 64);
/// And if there is no difference in that, as in long records that are alike but for something in the middle.
const FAR_AROUND: (usize, usize) = (1024, 512);
/// A line with more characters was not cut to fit a page, so what ends it is the end of something.
const LONG_LINE: usize = 120;
/// So far back is looked for the end of a sentence.
const LAST_WORD: usize = 64;

/// Quotes, brackets and marks that can follow the end of a sentence.
const CLOSE: &str = "\"'`”’“‘»«›‹)]}」』）】》〉*_";
/// Those that close what is before them.
const AFTER: &str = "”’»›)]}」』）】》〉";
/// With `AFTER`, what belongs to the word before the space if it stands alone, as in French.
const LONE: &str = "!?;:…%‰";
/// These end a sentence, also without white space after them.
const ENDS_WIDE: &str = "。！？｡．";
/// And these if white space follows.
const ENDS: &str = "!?…؟۔։।॥།။‼⁇⁈⁉";

/// White space that keeps words together, such as in `12 345`.
fn is_fixed(c: char) -> bool {
    matches!(c, '\u{a0}' | '\u{2007}' | '\u{202f}')
}

/// How good it is to cut at a place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Good {
    /// In a number, or before a mark that belongs to the word before it.
    Poor,
    /// Between two words, or after a heading, which belongs to what follows.
    Word,
    Line,
    Sentence,
    LineAndSentence,
    /// An empty line after what may be a title, a question, or a line that ends in a colon.
    EmptyLine,
    /// An empty line after a sentence.
    Paragraph,
    /// Before a heading.
    Heading,
}

/// A place in a text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct At {
    byte: usize,
    /// How many characters are before it.
    char: usize,
}

/// A place to cut: where a piece ends, and where the next one starts. Between them is only white space.
#[derive(Debug, Clone, Copy)]
struct Place {
    end: At,
    next: At,
    good: Good,
}

/// A piece of a text: how many characters are before it, and where its bytes are.
#[derive(Debug, PartialEq, Eq)]
pub struct Piece {
    pub start: usize,
    pub bytes: std::ops::Range<usize>,
}

/// Cuts a text into pieces of at most `size` characters. None has white space at its ends.
pub fn cut(text: &str, size: usize) -> Vec<Piece> {
    let whole = text.trim();
    if whole.is_empty() {
        return Vec::new();
    }
    let first = text.len() - text.trim_start().len();
    let mut start = At {
        byte: first,
        char: text[..first].chars().count(),
    };
    // What is after the end does not matter, so it is as if it were not there.
    let text = &text[..first + whole.len()];
    let end = At {
        byte: text.len(),
        char: start.char + whole.chars().count(),
    };
    let mut pieces = Vec::new();
    let mut places = Places::new(text, start);
    // Those within reach.
    let mut near = VecDeque::new();
    while end.char - start.char > size {
        while near
            .back()
            .is_none_or(|place: &Place| place.end.char <= start.char + size)
            && let Some(place) = places.next()
        {
            near.push_back(place);
        }
        while near
            .front()
            .is_some_and(|place| place.end.char <= start.char)
        {
            near.pop_front();
        }
        let (stop, next) = choose(text, &near, start, end, size);
        pieces.push(Piece {
            start: start.char,
            bytes: start.byte..stop.byte,
        });
        start = next;
    }
    pieces.push(Piece {
        start: start.char,
        bytes: start.byte..end.byte,
    });
    pieces
}

/// Where the piece that starts here ends, and where the next one starts.
fn choose(text: &str, places: &VecDeque<Place>, start: At, end: At, size: usize) -> (At, At) {
    let least = size / 4;
    let (fewest, most) = (
        start.char + least,
        (start.char + size).min(end.char - least),
    );
    let from = places.partition_point(|place| place.end.char < fewest);
    let to = places.partition_point(|place| place.end.char <= most);
    // What is left must not be too short.
    let reach = places.range(from..to.max(from));
    let reach = reach.filter(|place| end.char - place.next.char >= least);
    if let Some(best) = reach.clone().map(|place| place.good).max() {
        let as_good = reach.filter(|place| place.good == best);
        let lots = as_good.map(|place| (lot(text, place, AROUND), place));
        let lots: Vec<_> = lots.collect();
        let highest = lots.iter().map(|(lot, _)| *lot).max();
        let alike = lots.iter().filter(|(lot, _)| Some(*lot) == highest);
        let place = match alike.clone().count() {
            1 => alike.map(|(_, place)| *place).next(),
            _ => {
                let alike = alike.map(|(_, place)| *place);
                alike.max_by_key(|place| (lot(text, place, FAR_AROUND), place.end.char))
            }
        };
        let place = place.expect("there is one");
        return (place.end, place.next);
    }
    let limit = start.char + size;
    let mut chosen = None;
    let mut last = None;
    let mut after_space = true;
    for (at, letter) in letters(text, start, size) {
        let is_space = letter.starts_with(char::is_whitespace);
        if (fewest..=most).contains(&at.char) && !is_space && !after_space {
            let place = Place {
                end: at,
                next: at,
                good: Good::Poor,
            };
            let lot = lot(text, &place, AROUND);
            if chosen.as_ref().is_none_or(|(best, _)| lot >= *best) {
                chosen = Some((lot, at));
            }
        }
        after_space = letter.ends_with(char::is_whitespace);
        if at.char > start.char && at.char <= limit {
            last = Some(at);
        }
    }
    if let Some((_, at)) = chosen {
        return (at, at);
    }
    // Very much white space, or a letter with no end of accents.
    let before = places.partition_point(|place| place.end.char <= limit);
    if let Some(place) = places.range(..before).next_back() {
        return (place.end, place.next);
    }
    let at = last.unwrap_or_else(|| At {
        byte: start.byte + bytes_of(&text[start.byte..], size),
        char: limit,
    });
    (at, at)
}

/// How many bytes so many characters have.
fn bytes_of(text: &str, chars: usize) -> usize {
    let at = text.char_indices().nth(chars);
    at.map_or(text.len(), |(byte, _)| byte)
}

/// The letters of a text as people see them, which can be several characters each, and where they start. As many as
/// start within so many characters: the last one may be cut off.
fn letters(text: &str, start: At, chars: usize) -> impl Iterator<Item = (At, &str)> {
    let mut char = start.char;
    let text = &text[start.byte..];
    // One more, to know whether a letter starts there. Not all of the text, or each piece would take as long.
    text[..bytes_of(text, chars + 1)]
        .grapheme_indices(true)
        .map(move |(byte, letter)| {
            let at = At {
                byte: start.byte + byte,
                char,
            };
            char += letter.chars().count();
            (at, letter)
        })
}

/// The same between the same characters, whatever is before and after them.
fn lot(text: &str, place: &Place, (before, behind): (usize, usize)) -> [u8; 8] {
    let (end, next) = (place.end.byte, place.next.byte);
    let start = text[..end].char_indices().rev().take(before).last();
    let start = start.map_or(end, |(byte, _)| byte);
    let mut hash = Context::new(&SHA256);
    hash.update(&text.as_bytes()[start..end]);
    hash.update(&[0]);
    hash.update(&text.as_bytes()[next..next + bytes_of(&text[next..], behind)]);
    *hash
        .finish()
        .as_ref()
        .first_chunk()
        .expect("it has 32 bytes")
}

/// Finds all white space, and the ends of sentences that need none, in order.
struct Places<'a> {
    text: &'a str,
    /// Of the text from here on.
    start: At,
    chars: Enumerate<CharIndices<'a>>,
    /// Where the line at hand starts.
    line: usize,
    space: Option<Space>,
    end: Option<WideEnd>,
    before: Option<char>,
}

/// White space.
#[derive(Clone, Copy)]
struct Space {
    start: At,
    lines: usize,
    /// It ends in a line end, so what follows starts at the margin.
    is_margin: bool,
    after_return: bool,
    /// All of it keeps words together.
    is_fixed: bool,
}

/// One or more of `ENDS_WIDE`, and the quotes after them.
struct WideEnd {
    count: usize,
    has_quotes: bool,
    /// It may be the point in a number.
    is_point: bool,
}

impl<'a> Places<'a> {
    fn new(text: &'a str, start: At) -> Places<'a> {
        Places {
            text,
            start,
            chars: text[start.byte..].char_indices().enumerate(),
            line: start.byte,
            space: None,
            end: None,
            before: None,
        }
    }

    /// Adds a character of white space.
    fn space(&mut self, at: At, c: char) {
        let space = self.space.get_or_insert(Space {
            start: at,
            lines: 0,
            is_margin: false,
            after_return: false,
            is_fixed: true,
        });
        space.is_fixed &= is_fixed(c);
        space.is_margin = matches!(c, '\n' | '\r');
        // Both characters of a Windows line end are one.
        space.lines += usize::from(c == '\r' || c == '\n' && !space.after_return);
        space.after_return = c == '\r';
    }

    /// Whether a sentence ends before this character, though there is no white space.
    fn ends_here(&mut self, c: char) -> bool {
        if let Some(end) = &mut self.end {
            if ENDS_WIDE.contains(c) && !end.has_quotes {
                end.count += 1;
                return false;
            }
            if matches!(c, '”' | '’') {
                end.has_quotes = true;
                return false;
            }
        }
        let ended = self.end.take();
        if ENDS_WIDE.contains(c) {
            self.end = Some(WideEnd {
                count: 1,
                has_quotes: false,
                is_point: c == '．' && self.before.is_some_and(char::is_numeric),
            });
        }
        ended.is_some_and(|end| {
            let is_one = end.count == 1 && !end.has_quotes;
            let in_number = is_one && end.is_point && c.is_numeric();
            !AFTER.contains(c) && !in_number
        })
    }
}

impl Iterator for Places<'_> {
    type Item = Place;

    fn next(&mut self) -> Option<Place> {
        loop {
            let (count, (byte, c)) = self.chars.next()?;
            let at = At {
                byte: self.start.byte + byte,
                char: self.start.char + count,
            };
            if c.is_whitespace() {
                self.space(at, c);
                self.end = None;
                self.before = Some(c);
                continue;
            }
            let space = self.space.take();
            let ends_here = self.ends_here(c);
            self.before = Some(c);
            if let Some(space) = space {
                let good = good(self.text, self.line, space, at.byte);
                if space.lines > 0 {
                    self.line = at.byte;
                }
                return Some(Place {
                    end: space.start,
                    next: at,
                    good,
                });
            }
            if ends_here {
                return Some(Place {
                    end: at,
                    next: at,
                    good: Good::Sentence,
                });
            }
        }
    }
}

/// How good it is to cut at white space. `next` is where it ends, and `line` where the text on the line before it
/// starts.
fn good(text: &str, line: usize, space: Space, next: usize) -> Good {
    let mut after = text[next..].chars();
    let first = after.next().unwrap_or(' ');
    let second = after.next();
    let before = &text[..space.start.byte];
    // Georgian letters are all small ones.
    let is_small = first.is_lowercase() && !('\u{10d0}'..='\u{10ff}').contains(&first);
    let is_end = !is_small && ends_sentence(before);
    if space.lines == 0 {
        let is_lone = AFTER.contains(first) || LONE.contains(first);
        let is_poor = space.is_fixed || is_lone && !second.is_some_and(char::is_alphanumeric);
        return match is_end && !first.is_numeric() {
            _ if is_poor => Good::Poor,
            true => Good::Sentence,
            false => Good::Word,
        };
    }
    let is_before = is_heading(&text[next..]);
    // Lines that start with # one after another are comments in code.
    if is_heading(&text[line..]) && !(is_before && space.lines == 1) {
        return Good::Word;
    }
    if space.lines > 1 {
        // A comment in code has the code right below it.
        if is_before && space.is_margin && (is_end || has_empty_line_below(&text[next..])) {
            return Good::Heading;
        }
        // An answer belongs to its question.
        return match is_end && space.is_margin && !is_question(before) {
            true => Good::Paragraph,
            false => Good::EmptyLine,
        };
    }
    let is_long = text[line..space.start.byte]
        .chars()
        .nth(LONG_LINE)
        .is_some();
    let is_record = is_long && !before.ends_with([':', '：']);
    // The first line of a table belongs to the one below it, which is `|---|`.
    let is_row = before.ends_with('|') && first == '|' && !matches!(second, None | Some('-' | ':'));
    match is_end || is_record || is_row {
        true => Good::LineAndSentence,
        false => Good::Line,
    }
}

/// Whether there is an empty line, or nothing, below the first line.
fn has_empty_line_below(text: &str) -> bool {
    let Some(end) = text.find(['\n', '\r']) else {
        return true;
    };
    let below = &text[end..];
    let below = below.strip_prefix("\r\n").unwrap_or(&below[1..]);
    let space = &below[..below.len() - below.trim_start().len()];
    space.contains(['\n', '\r'])
}

fn is_question(text: &str) -> bool {
    let mut last = text.chars().rev().take(8);
    let last = last.find(|c| !CLOSE.contains(*c));
    last.is_some_and(|c| matches!(c, '?' | '？' | '؟'))
}

/// One to six times `#`, and a space.
fn is_heading(line: &str) -> bool {
    let after = line.trim_start_matches('#');
    (1..=6).contains(&(line.len() - after.len())) && after.starts_with([' ', '\t'])
}

/// Not after `1.` or `Dr.` or `e.g.`: before a point must be a word of five letters or digits, or of two to four
/// that has no capital and no digit, or a number of three digits.
fn ends_sentence(text: &str) -> bool {
    let start = text.char_indices().rev().take(LAST_WORD).last();
    let mut text = &text[start.map_or(0, |(byte, _)| byte)..];
    loop {
        if let Some(before) = without_note(text) {
            text = before;
        } else if let Some(before) = text.strip_suffix(['»', '›']) {
            // In French there is a space before it.
            text = before.trim_end_matches(|c| c == ' ' || is_fixed(c));
        } else if let Some(before) = text.strip_suffix(|c| CLOSE.contains(c)) {
            text = before;
        } else {
            break;
        }
    }
    if text.ends_with(|c| ENDS.contains(c) || ENDS_WIDE.contains(c)) {
        return true;
    }
    let Some(text) = text.strip_suffix('.') else {
        return false;
    };
    if text.ends_with('.') {
        return true;
    }
    let inside = text.trim_end_matches(|c| CLOSE.contains(c));
    let is_closed = inside.len() < text.len();
    // Accents and vowel signs are part of the letter before them.
    let letters = inside.graphemes(true).rev();
    let letters = letters.map(|letter| letter.chars().next().unwrap_or(' '));
    let (mut length, mut digits, mut has_capital) = (0, 0, false);
    for c in letters.take_while(|c| c.is_alphanumeric()) {
        length += 1;
        digits += usize::from(c.is_numeric());
        has_capital |= c.is_uppercase();
    }
    match length {
        // Such as 50%. or an emoji.
        0 => inside.ends_with(|c: char| !c.is_whitespace()),
        5.. => true,
        _ if digits == length => length >= 3,
        1 => false,
        _ => is_closed || digits == 0 && !has_capital,
    }
}

/// The text before a note such as `[12]`.
fn without_note(text: &str) -> Option<&str> {
    let number = text.strip_suffix(']')?;
    let before = number.trim_end_matches(|c: char| c.is_ascii_digit());
    let digits = number.len() - before.len();
    before
        .strip_suffix('[')
        .filter(|_| (1..=3).contains(&digits))
}
