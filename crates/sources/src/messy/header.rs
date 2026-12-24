//! Finds the delimiter and the header in the first lines of a file.

use std::sync::LazyLock;

use regex::Regex;

use super::written::{casefold, is_date, is_number, is_space, strip};
use super::{NOTHING, filled};

struct Found {
    delimiter: u8,
    cells: usize,
    /// The line of the header.
    header: usize,
    /// Lines from the header on with another number of cells.
    odd: usize,
    /// Whether the header may be another line: this one is data, or none after it is.
    in_doubt: bool,
}

/// One of the first rows: its first line, that line's place, and its cells; none if it is blank.
struct Row<'a> {
    at: usize,
    line: &'a String,
    cells: Vec<String>,
}

/// The delimiter, and how many lines are before the header.
///
/// The delimiter is one that splits the first rows into the same number of cells. If none does, it is
/// one that does so below the first lines, which are titles then. Of several it is the one with the
/// most cells, unless another finds its header on an earlier line and fits the lines from there on
/// as well: `Time;Temperature` over `08:00;20,5` has as many `,` as `;` in its rows, but not in its
/// header. That is only so if its own header line is data, or nothing after it is: not for a title
/// with a comma over good names.
pub(super) fn find(lines: &[String], asked: Option<u8>) -> (u8, usize) {
    let delimiters = b",;\t|".iter().copied();
    let delimiters = delimiters.filter(|&d| asked.is_none_or(|asked| asked == d));
    let split: Vec<(u8, Vec<Row>)> = delimiters.map(|d| (d, first_rows(lines, d))).collect();
    let counts = |rows: &[Row]| -> Vec<usize> {
        let filled = rows.iter().filter(|row| !strip(row.line).is_empty());
        let mut counts: Vec<usize> = filled.map(|row| row.cells.len()).collect();
        counts.drain(..counts.len().saturating_sub(20));
        counts
    };
    let mut found: Vec<Found> = Vec::new();
    for (delimiter, rows) in &split {
        let counts = counts(rows);
        let (cells, times) = usual(&counts);
        if cells > 1 && times as f64 >= 0.8 * counts.len() as f64 {
            let header = header_line(rows, cells);
            found.push(Found::new(*delimiter, rows, cells, header, lines.len()));
        }
    }
    if found.is_empty() {
        for (delimiter, rows) in &split {
            let mut counts = counts(rows);
            counts.retain(|&cells| cells > 1);
            let (cells, _) = usual(&counts);
            if cells > 1
                && let Some(header) = below_titles(rows, cells)
            {
                found.push(Found::new(*delimiter, rows, cells, header, lines.len()));
            }
        }
    }
    let most = found.iter().map(|f| f.cells).max();
    let Some(best) = found.iter().find(|f| Some(f.cells) == most) else {
        let delimiter = asked.unwrap_or(b',');
        let alone = lines.iter().enumerate().map(|(at, line)| Row {
            at,
            line,
            cells: if strip(line).is_empty() {
                Vec::new()
            } else {
                cells_in(line, delimiter)
            },
        });
        return (delimiter, header_line(&alone.collect::<Vec<_>>(), 0));
    };
    let as_good = |f: &&Found| {
        let fits = best.in_doubt && f.header <= best.header && f.odd <= best.odd;
        fits || f.delimiter == best.delimiter
    };
    let first = |f: &&Found| (f.header, usize::MAX - f.cells);
    let best = found
        .iter()
        .filter(as_good)
        .min_by_key(first)
        .unwrap_or(best);
    (best.delimiter, best.header)
}

impl Found {
    /// For a header in this place among the rows, of a file with so many first lines.
    fn new(delimiter: u8, rows: &[Row], cells: usize, header: usize, lines: usize) -> Found {
        let odd = |row: &&Row| !row.cells.is_empty() && row.cells.len() != cells;
        let after = rows.iter().skip(header + 1).any(|row| is_data(&row.cells));
        let row = rows.get(header);
        Found {
            delimiter,
            cells,
            header: row.map_or(lines, |row| row.at),
            odd: rows.iter().skip(header).filter(odd).count(),
            in_doubt: row.is_none_or(|row| is_data(&row.cells)) || !after,
        }
    }
}

/// Where the header is, if a table of `n` columns starts below lines that are none of it.
///
/// For a few rows under several titles, where most lines are no rows. A list of one column has
/// commas too, `Berlin, DE`, so what looks like a header must have names, and with two columns there
/// must be numbers or dates below. Better a title left on top than rows taken for titles.
fn below_titles(rows: &[Row], n: usize) -> Option<usize> {
    let lines: Vec<&Vec<String>> = rows.iter().map(|row| &row.cells).collect();
    let is_empty = |cell: &String| strip(cell).is_empty();
    let mut with_n = lines.iter().filter(|cells| cells.len() == n);
    let ends_empty = n >= 3 && with_n.all(|cells| cells.last().is_none_or(is_empty));
    // The first line that is no comment, which may be the header itself, over uneven rows.
    let top = header_line(rows, 0);
    let least = (n - 1).max(if ends_empty { 2 } else { 3 });
    let is_header = |cells: &&Vec<String>| {
        let mut filled = cells
            .iter()
            .filter(|cell| !is_empty(cell) && !cell.starts_with(' '));
        cells.len() >= least && filled.by_ref().count() == cells.len() && has_names(cells)
    };
    let is_named = lines.get(top).is_some_and(is_header);
    let mut at = 0;
    while at < rows.len() {
        at += header_line(&rows[at..], n);
        let table = lines[at.min(lines.len())..].iter().copied();
        let table: Vec<_> = table.filter(|c| c.len() > 1 || filled(c) > 0).collect();
        let [header, first, ..] = table.as_slice() else {
            return None;
        };
        let fits = table[1..].iter().filter(|cells| cells.len() == n).count();
        if (header.len() == n || header.len() + 1 == n)
            && fits as f64 >= 0.8 * (table.len() - 1) as f64
            && first.len() == n
            && has_names(header)
            && !header[0].trim_start_matches(is_space).starts_with('{')
            && !is_prose(&table, &lines[..at])
            && (n > 2 || table[1..].iter().any(|cells| is_data(cells)))
        {
            return Some(if is_named {
                top
            } else {
                table_above(&lines, at, n)
            });
        }
        at += 1;
    }
    None
}

/// Whether the commas are those of text, `Portland, OR` or `Late, check again`: a space follows some
/// of them in the first line but not all; or all, and that is so in the lines above too, more than
/// half as many as the table has.
fn is_prose(table: &[&Vec<String>], above: &[&Vec<String>]) -> bool {
    let is_spaced = |cell: &String| cell.starts_with(' ');
    let is_text = |cells: &&&Vec<String>| cells.len() > 1 && cells[1..].iter().all(is_spaced);
    let first = &table[0][1..];
    let texts = above.iter().filter(is_text).count();
    first.iter().any(is_spaced) && (!first.iter().all(is_spaced) || 2 * texts >= table.len())
}

/// The line above `at` that is the header of a table itself, or `at` if there is none: then the lines
/// between are its rows, with labels, notes or a summary among them, and no titles.
fn table_above(lines: &[&Vec<String>], at: usize, n: usize) -> usize {
    let ends_empty = |cells: &[String]| cells.last().is_none_or(|cell| strip(cell).is_empty());
    let has_data_below = lines[at + 1..].iter().any(|cells| is_data(cells));
    let others = [&lines[..at], &lines[at + 1..]].concat();
    for (above, cells) in lines[..at].iter().enumerate() {
        let m = cells.len();
        if m < 3.max(n - 1)
            || filled(cells) < m
            || !has_names(cells)
            || cells[1..].iter().any(|cell| cell.starts_with(' '))
        {
            continue;
        }
        let is_like =
            |x: &&&Vec<String>| x.len() == m || (x.len() > m && (m == n || ends_empty(x)));
        let like: Vec<_> = lines[above + 1..at].iter().filter(is_like).collect();
        if m > n {
            // A wider table, with a summary at `at`; not `Client,Rossi,Currency,EUR`, of which there
            // are few.
            let is_typed_column = |i: usize| like.iter().all(|cells| is_typed(cells[i].as_str()));
            let is_table = !like.iter().any(|cells| is_data(cells)) || (0..m).any(is_typed_column);
            if like.len() > 1 && is_table {
                return above;
            }
        } else if !like.is_empty() || (m + 1 == n && lines[at].len() == n && ends_empty(lines[at]))
        {
            // `at` is one of its rows.
            let is_row = !has_data_below && comes_again(lines[at], &others);
            if filled(lines[at]) as f64 <= 0.5 * n as f64 || is_row {
                return above;
            }
        }
    }
    at
}

fn is_year(cell: &str) -> bool {
    static YEAR: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(?:19|20)\d\d$").expect("a pattern of our own"));
    YEAR.is_match(strip(cell))
}

/// Whether these can be the names of columns: no numbers or dates, but for years.
fn has_names(cells: &[String]) -> bool {
    !cells.iter().any(|cell| is_typed(cell) && !is_year(cell))
}

/// Whether every cell of a line is a name: none is empty or a text for nothing, and a year only if its
/// column does not hold years below.
fn all_named(row: &[String], later: &[&Vec<String>]) -> bool {
    let is_name = |(at, cell): (usize, &String)| {
        let below = || later.iter().filter_map(|cells| cells.get(at));
        let years = || below().filter(|cell| is_year(cell)).count();
        let folded = casefold(strip(cell));
        !folded.is_empty()
            && !NOTHING.contains(&folded.as_ref())
            && !(is_year(cell) && 2 * years() > below().count())
    };
    row.iter().enumerate().all(is_name) && has_names(row)
}

/// The first lines as rows.
fn first_rows(lines: &[String], delimiter: u8) -> Vec<Row<'_>> {
    let mut rows = Vec::new();
    let mut at = 0;
    while at < lines.len() {
        let end = row_end(lines, at, delimiter);
        let line = &lines[at];
        let cells = if strip(line).is_empty() {
            Vec::new()
        } else if end == at {
            cells_in(line, delimiter)
        } else {
            cells_in(&lines[at..=end].concat(), delimiter)
        };
        rows.push(Row { at, line, cells });
        at = end + 1;
    }
    rows
}

/// The line on which the row ends that starts on this one: a later one if a quoted cell has line
/// breaks in it. A quote that is not closed where its cell ends is taken as it stands, so then it is
/// this line.
fn row_end(lines: &[String], start: usize, delimiter: u8) -> usize {
    enum State {
        Start,
        Plain,
        Quoted,
        Quote,
    }
    let (mut state, mut is_long) = (State::Start, false);
    for (at, line) in lines.iter().enumerate().skip(start) {
        if !matches!(state, State::Quoted) && !line.contains('"') {
            return at;
        }
        for byte in line.bytes() {
            let is_end = matches!(byte, b'\n' | b'\r');
            state = match (state, byte) {
                (State::Quoted, b'"') => State::Quote,
                (State::Quoted, _) => {
                    is_long |= is_end;
                    State::Quoted
                }
                (State::Start, b'"') => {
                    is_long = false;
                    State::Quoted
                }
                (State::Quote, b'"') => State::Quoted,
                (_, byte) if byte == delimiter || is_end => State::Start,
                // Text after the closing quote: it is the opening one of another cell.
                (State::Quote, _) if is_long => return start,
                _ => State::Plain,
            };
        }
        if !matches!(state, State::Quoted) {
            return at;
        }
    }
    start
}

/// The most common number, and how often it comes; of two as common, the first.
fn usual(counts: &[usize]) -> (usize, usize) {
    let mut usual = (0, 0);
    for &n in counts {
        let times = counts.iter().filter(|&&m| m == n).count();
        if times > usual.1 {
            usual = (n, times);
        }
    }
    usual
}

/// Which of the first lines is the header, if a usual line has `n` cells: the first with so many,
/// but for
/// - a comment, such as `# made by`. The first name can be `#`, though, if there are more names or
///   numbers under it; or start with it, as `#id`: then the line has `n` cells, most of them
///   filled, none a date, and data comes right after it;
/// - a title padded with delimiters, `Sales report,,,,`, if names come later, and rows after that;
/// - a title that is a sentence with as many commas, `Region: North, South, West`, if the next line
///   has names.
///
/// A header can be one cell short, where all rows end in a delimiter and it does not, if most of it
/// is filled.
fn header_line(rows: &[Row], n: usize) -> usize {
    let split: Vec<&Vec<String>> = rows.iter().map(|row| &row.cells).collect();
    let mut with_n = split.iter().filter(|cells| cells.len() == n);
    let is_empty = |cell: &String| strip(cell).is_empty();
    let ends_empty = n >= 3 && with_n.all(|cells| cells.last().is_none_or(is_empty));
    let mut comment = None;
    for (at, &cells) in split.iter().enumerate() {
        if cells.len() <= 1 && filled(cells) == 0 {
            continue;
        }
        let after = split[at + 1..].iter().copied();
        let after: Vec<&Vec<String>> = after.filter(|c| c.len() > 1 || filled(c) > 0).collect();
        let first = strip(&cells[0]);
        let line = rows[at]
            .line
            .strip_prefix('\u{feff}')
            .unwrap_or(rows[at].line);
        let under = || after.first().is_some_and(|next| is_data(&next[..1]));
        let is_name = first == "#" && (filled(cells) > 1 || under());
        if line.trim_start_matches(is_space).starts_with('#') && !is_name {
            let has_names = cells.len() == n
                && filled(cells) as f64 > 0.5 * n as f64
                && is_marked_name(first)
                && !cells.iter().any(|cell| is_date(cell));
            comment = has_names.then_some(at);
            continue;
        }
        let next_is_row = || {
            let next = after.first().filter(|next| next.len() == n);
            let is_unit =
                |cell: &String| strip(cell).chars().count() <= 3 || *cell == cell.to_lowercase();
            next.is_some_and(|next| {
                // Or it is a row of units, over data.
                is_data(next)
                    || comes_again(next, &after[1..])
                    || (filled(cells) + 1 == n
                        && has_names(cells)
                        && after.iter().any(|cells| is_data(cells))
                        && next.iter().all(is_unit))
            })
        };
        let is_full = filled(cells) as f64 > 0.5 * n as f64;
        let is_short = ends_empty && cells.len() + 1 == n && is_full && next_is_row();
        if cells.len() < n && !is_short {
            comment = None;
            continue;
        }
        let full = filled(cells);
        if (full == 0 && after.iter().any(|cells| filled(cells) > 0))
            || is_sentence(cells, n, &after)
        {
            continue;
        }
        if n >= 3 && (full as f64) < 0.5 * n as f64 {
            let fuller = after.iter().position(|cells| filled(cells) >= 2 * full);
            let has_names = |at: usize| {
                let better = after[at].len() >= n && is_named(after[at], &after[at + 1..]);
                better && !is_first_row(cells, after[at], &after[at + 1..])
            };
            if fuller.is_some_and(has_names) {
                continue;
            }
        }
        return comment.filter(|_| is_data(cells)).unwrap_or(at);
    }
    rows.len()
}

/// Whether a value of this row is in its column further down too: the names of columns are not.
fn comes_again(row: &[String], later: &[&Vec<String>]) -> bool {
    row.iter().enumerate().any(|(at, cell)| {
        let cell = strip(cell);
        let same = |cells: &&Vec<String>| cells.get(at).is_some_and(|other| strip(other) == cell);
        !cell.is_empty() && later.iter().any(same)
    })
}

/// Whether a line has names over the rows below it, which have numbers or dates, or values that come
/// again.
fn is_named(row: &[String], later: &[&Vec<String>]) -> bool {
    if is_data(row) {
        return false;
    }
    let mut below = later.iter().enumerate();
    later.iter().any(|cells| is_data(cells))
        || (!comes_again(row, later) && below.any(|(at, row)| comes_again(row, &later[at + 1..])))
}

/// Whether this is a title with commas in it, `Region: North, South, West`, over the real header: a
/// space follows each comma, and none in the next line, which has names over numbers or dates.
fn is_sentence(cells: &[String], n: usize, after: &[&Vec<String>]) -> bool {
    let [next, later @ ..] = after else {
        return false;
    };
    n > 1
        && cells.len() == n
        && cells[1..].iter().all(|cell| cell.starts_with(' '))
        && next.len() == n
        && !next.iter().any(|cell| cell.starts_with(' '))
        && all_named(next, later)
        && later.iter().any(|cells| is_data(cells))
        && !comes_again(next, later)
}

/// Whether the fuller line under a header with few names, `Customer,Address,,,`, is its first row
/// and no better header: a column that has no name in either holds data further down.
fn is_first_row(header: &[String], row: &[String], later: &[&Vec<String>]) -> bool {
    if filled(header) < 2 || strip(&header[0]).is_empty() || is_data(header) {
        return false;
    }
    let is_empty = |cell: &String| strip(cell).is_empty();
    let nameless = |at: &usize| is_empty(&row[*at]) && header.get(*at).is_none_or(is_empty);
    let holds_data = |at| {
        later
            .iter()
            .any(|cells| cells.get(at).is_some_and(|cell: &String| is_typed(cell)))
    };
    (0..row.len()).filter(nameless).any(holds_data)
}

fn is_typed(cell: &str) -> bool {
    is_number(cell) || is_date(cell)
}

/// Whether a line has a number or a date in it, which the names of columns are not.
fn is_data(cells: &[String]) -> bool {
    cells.iter().any(|cell| is_typed(cell))
}

/// Whether this is a name with a `#` before it, such as `#id`.
fn is_marked_name(text: &str) -> bool {
    static NAME: LazyLock<Regex> = LazyLock::new(|| {
        let pattern = r"^#[\p{L}\p{N}_&&[^\d]][^\s\x1c-\x1f]*$";
        Regex::new(pattern).expect("a pattern of our own")
    });
    NAME.is_match(text)
}

fn cells_in(line: &str, delimiter: u8) -> Vec<String> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .has_headers(false)
        .flexible(true)
        .from_reader(line.as_bytes());
    let mut record = csv::StringRecord::new();
    match reader.read_record(&mut record) {
        Ok(true) => record.iter().map(str::to_string).collect(),
        _ => Vec::new(),
    }
}
