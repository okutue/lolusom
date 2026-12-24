//! Looks at two tables before reading them: how many rows does each have per day, and what do its
//! columns of numbers add up to?
//!
//! A database counts by itself, which is fast. For files, we read just those columns. Only the
//! days on which something differs then have to be read.

use std::collections::BTreeMap;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Date32Type, Float64Type, Int64Type};
use arrow::error::ArrowError;
use chrono::NaiveDate;

use crate::{BatchReader, SourceError, StorageOptions, file_days, has_own_time_zone, open_sql};

/// A query, and the ODBC connection string to run it with. This has no `Debug`, since that string
/// can hold a password.
#[derive(Clone, Copy)]
pub struct Query<'a> {
    pub sql: &'a str,
    pub connection: &'a str,
}

/// One side, before its days are counted.
#[derive(Clone, Copy)]
pub enum Table<'a> {
    Query(Query<'a>),
    /// Anything that [`open`](crate::open) takes.
    File {
        location: &'a str,
        options: &'a StorageOptions,
    },
}

/// How to read only some days of a side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    /// With this query instead.
    Query(String),
    /// By taking these from all rows.
    Days(Days),
}

/// The result of [`skip_equal_days`].
#[derive(Debug, PartialEq, Eq)]
pub struct DaysToRead {
    pub source: Part,
    pub target: Part,
    /// How many days are the same on both sides, as far as looked at, and are left out.
    pub equal_days: usize,
    /// How many rows those have, on each side.
    pub equal_rows: usize,
}

/// What a side has per day. `None` is for rows without a day.
pub(crate) type Counts = BTreeMap<Option<NaiveDate>, Day>;

#[derive(Debug, Clone)]
pub(crate) struct Day {
    pub(crate) rows: i64,
    /// One for each column to add up.
    pub(crate) totals: Vec<Total>,
    /// Some of these rows have a day, but not one that our calendar has, such as PostgreSQL's
    /// infinity.
    pub(crate) is_far: bool,
}

/// Adds what was found on a day. All days that are not in our calendar go with the rows that have
/// no day, and then there is no telling what they add up to.
pub(crate) fn add_day(counts: &mut Counts, number: Option<i32>, mut found: Day) {
    let day = number.and_then(Date32Type::to_naive_date_opt);
    found.is_far = number.is_some() && day.is_none();
    (counts.entry(day))
        .and_modify(|seen| {
            seen.rows += found.rows;
            seen.is_far |= found.is_far;
            seen.totals.iter_mut().for_each(|t| t.sum = Sum::Unknown);
        })
        .or_insert(found);
}

#[derive(Debug, Clone)]
pub(crate) struct Total {
    pub(crate) sum: Sum,
    /// How many rows have a value. A sum does not show that a 0 became empty.
    pub(crate) filled: i64,
}

#[derive(Debug, Clone)]
pub(crate) enum Sum {
    /// Of whole and decimal numbers, in the shortest way to write it.
    Exact(String),
    Float(f64),
    /// No row has a value.
    Nothing,
    /// Not a number, which is equal to nothing, not even itself.
    Unknown,
}

/// Floating-point numbers do not always add up to the same: the order matters. Sums this close,
/// as a part of the sum, are the same.
const FLOAT_TOLERANCE: f64 = 1e-12;

impl Day {
    pub(crate) fn is_same(&self, other: &Day) -> bool {
        let mut totals = self.totals.iter().zip(&other.totals);
        self.rows == other.rows
            && totals.all(|(a, b)| a.filled == b.filled && a.sum.is_same(&b.sum))
    }
}

impl Sum {
    fn is_same(&self, other: &Sum) -> bool {
        match (self, other) {
            (Sum::Nothing, Sum::Nothing) => true,
            (Sum::Exact(a), Sum::Exact(b)) => a == b,
            _ => self
                .number()
                .zip(other.number())
                .is_some_and(|(a, b)| (a - b).abs() <= FLOAT_TOLERANCE * a.abs().max(b.abs())),
        }
    }

    fn number(&self) -> Option<f64> {
        let number = match self {
            Sum::Exact(text) => text.parse().ok()?,
            Sum::Float(number) => *number,
            Sum::Nothing | Sum::Unknown => return None,
        };
        number.is_finite().then_some(number)
    }

    /// A column of sums, one per day.
    fn read(sums: &ArrayRef) -> Result<Vec<Sum>, ArrowError> {
        if sums.data_type().is_floating() {
            let sums = cast(sums, &DataType::Float64)?;
            let sums = sums.as_primitive::<Float64Type>().iter();
            return Ok(sums
                .map(|sum| sum.map_or(Sum::Nothing, Sum::Float))
                .collect());
        }
        let sums = cast(sums, &DataType::Utf8)?;
        let sums = sums.as_string::<i32>().iter();
        Ok(sums
            .map(|sum| sum.map_or(Sum::Nothing, Sum::exact))
            .collect())
    }

    /// `10.50` and `10.5` are the same number, and databases differ in which they give.
    pub(crate) fn exact(text: &str) -> Sum {
        let digits = text.strip_prefix('-').unwrap_or(text);
        let (whole, part) = digits.split_once('.').unwrap_or((digits, ""));
        if whole.is_empty() && part.is_empty()
            || !whole
                .bytes()
                .chain(part.bytes())
                .all(|b| b.is_ascii_digit())
        {
            return Sum::Unknown;
        }
        let whole = match whole.trim_start_matches('0') {
            "" => "0",
            whole => whole,
        };
        let part = part.trim_end_matches('0');
        let minus = if digits.len() < text.len() && (whole, part) != ("0", "") {
            "-"
        } else {
            ""
        };
        let point = if part.is_empty() { "" } else { "." };
        Sum::Exact(format!("{minus}{whole}{point}{part}"))
    }
}

/// More ranges of days than this are read as one: a long query is slow to plan, and some
/// databases refuse it.
const MOST_RANGES: usize = 100;

/// Counts the rows per day of `date` on both sides, and adds up the columns `totals`, which have
/// to be numbers. Then makes queries for the days on which something differs. A day with a row
/// too few and another too many is not noticed without totals, and with them only if that
/// changes a total.
///
/// The day of a time with a time zone is that in UTC, on both sides. A row that is on one day here
/// and on another there would look missing if only one of those days is read.
pub fn skip_equal_days(
    source: Table,
    target: Table,
    date: &str,
    totals: &[String],
) -> Result<DaysToRead, (Side, SourceError)> {
    let (ours, theirs) = std::thread::scope(|scope| {
        let ours = scope.spawn(|| count(source, date, totals));
        let theirs = count(target, date, totals);
        let ours = ours.join();
        let ours = ours.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        (ours, theirs)
    });
    let (ours, our_part) = ours.map_err(|e| (Side::Source, e))?;
    let (theirs, their_part) = theirs.map_err(|e| (Side::Target, e))?;
    let plan = plan(date, &ours, &theirs);
    Ok(DaysToRead {
        source: our_part.only(&plan.wanted),
        target: their_part.only(&plan.wanted),
        equal_days: plan.equal_days,
        equal_rows: plan.equal_rows,
    })
}

/// What is needed to read a side again, for only some days.
enum Again {
    Query { sql: String, day: String },
    File,
}

impl Again {
    fn only(&self, wanted: &Days) -> Part {
        match self {
            Again::Query { sql, day } => Part::Query(only_query(sql, day, wanted)),
            Again::File => Part::Days(wanted.clone()),
        }
    }
}

/// The side on which something went wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Source,
    Target,
}

fn count(table: Table, date: &str, totals: &[String]) -> Result<(Counts, Again), SourceError> {
    match table {
        Table::Query(query) => count_in_database(query, date, totals),
        Table::File { location, options } => {
            let mut columns = vec![date.to_string()];
            columns.extend_from_slice(totals);
            let reader = crate::open_only(location, options, Some(&columns))?;
            Ok((file_days::count(reader, date, totals)?, Again::File))
        }
    }
}

fn count_in_database(
    query: Query,
    date: &str,
    totals: &[String],
) -> Result<(Counts, Again), SourceError> {
    let count = || -> Result<(Counts, Again), SourceError> {
        let one = format!(
            "SELECT {} FROM {} WHERE 1 = 0",
            quoted(date),
            inner(query.sql)
        );
        let day = day_of(date, has_own_time_zone(&one, query.connection)?);
        let totals_as = match totals {
            [] => Vec::new(),
            _ => {
                let names: Vec<String> = totals.iter().map(|name| quoted(name)).collect();
                let names = names.join(", ");
                let none = format!("SELECT {names} FROM {} WHERE 1 = 0", inner(query.sql));
                let schema = open_sql(&none, query.connection)?.schema();
                let types = schema.fields().iter().map(|field| field.data_type());
                types.map(added_as).collect()
            }
        };
        let sql = count_query(query.sql, &day, totals, &totals_as);
        let mut counts = Counts::new();
        for batch in open_sql(&sql, query.connection)? {
            let batch = batch?;
            let days = cast(batch.column(0), &DataType::Date32)?;
            let whole = |i: usize| cast(batch.column(i), &DataType::Int64);
            let rows = whole(1)?;
            let rows = rows.as_primitive::<Int64Type>();
            let mut found: Vec<Day> = (rows.values().iter())
                .map(|&rows| Day {
                    rows,
                    totals: Vec::with_capacity(totals.len()),
                    is_far: false,
                })
                .collect();
            for i in 0..totals.len() {
                let filled = whole(2 + 2 * i)?;
                let filled = filled.as_primitive::<Int64Type>().values().iter();
                let sums = Sum::read(batch.column(3 + 2 * i))?;
                for ((day, &filled), sum) in found.iter_mut().zip(filled).zip(sums) {
                    day.totals.push(Total { sum, filled });
                }
            }
            for (day, found) in days.as_primitive::<Date32Type>().iter().zip(found) {
                add_day(&mut counts, day, found);
            }
        }
        let sql = query.sql.to_string();
        Ok((counts, Again::Query { sql, day }))
    };
    count().map_err(|e| match e {
        SourceError::Database(e) => SourceError::Database(format!("counting per day: {e}")),
        other => other,
    })
}

/// What goes before a column to add it up. Times 1.0 makes a decimal of a whole number: the sum of
/// an `int` has to fit in an `int` on SQL Server, which it soon does not. But a decimal that has
/// many digits already would lose the last of them there.
fn added_as(data_type: &DataType) -> &'static str {
    match data_type {
        DataType::Decimal128(digits, _) if *digits > 30 => "",
        DataType::Decimal256(..) => "",
        _ => "1.0 * ",
    }
}

fn count_query(sql: &str, day: &str, totals: &[String], added_as: &[&str]) -> String {
    let mut columns = format!("{day} AS lolusom_day, COUNT(*) AS lolusom_rows");
    for (i, (name, added_as)) in totals.iter().zip(added_as).enumerate() {
        let name = quoted(name);
        columns.push_str(&format!(
            ", COUNT({name}) AS lolusom_filled_{i}, SUM({added_as}{name}) AS lolusom_sum_{i}"
        ));
    }
    format!("SELECT {columns} FROM {} GROUP BY {day}", inner(sql))
}

/// Some days of a table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Days {
    /// The column with the date.
    pub(crate) date: String,
    /// From and up to, both included, in order.
    pub(crate) ranges: Vec<(NaiveDate, NaiveDate)>,
    /// Also the rows without a date.
    pub(crate) undated: bool,
    /// All rows, whatever their date.
    pub(crate) all: bool,
}

impl Days {
    /// Only the rows of these days.
    pub fn of(self, reader: BatchReader) -> Result<BatchReader, SourceError> {
        file_days::only(reader, self)
    }
}

struct Plan {
    wanted: Days,
    equal_days: usize,
    equal_rows: usize,
}

fn plan(date: &str, ours: &Counts, theirs: &Counts) -> Plan {
    // All days of both sides, in order, and whether each is to be read.
    let days = ours.keys().chain(theirs.keys());
    let mut days: BTreeMap<_, _> = days
        .map(|day| {
            let both = ours.get(day).zip(theirs.get(day));
            (*day, !both.is_some_and(|(a, b)| a.is_same(b)))
        })
        .collect();
    let undated = days.remove(&None);
    let is_far = |counts: &Counts| counts.get(&None).is_some_and(|day| day.is_far);
    if undated == Some(true) && (is_far(ours) || is_far(theirs)) {
        // No query can ask for these days on every database, so read everything.
        return Plan {
            equal_days: 0,
            equal_rows: 0,
            wanted: Days {
                date: date.to_string(),
                ranges: Vec::new(),
                undated: true,
                all: true,
            },
        };
    }

    let mut ranges: Vec<(NaiveDate, NaiveDate)> = Vec::new();
    let mut last_was_read = false;
    for (&day, &read) in &days {
        let day = day.expect("the one without a day was taken out");
        match ranges.last_mut() {
            // Whatever lies between has no rows, or it would be here.
            Some((_, end)) if read && last_was_read => *end = day,
            _ if read => ranges.push((day, day)),
            _ => {}
        }
        last_was_read = read;
    }
    if ranges.len() > MOST_RANGES {
        ranges = vec![(ranges[0].0, ranges[ranges.len() - 1].1)];
    }

    let in_range = |day: &NaiveDate| ranges.iter().any(|(a, b)| a <= day && day <= b);
    let mut equal: Vec<_> = days
        .keys()
        .filter(|d| !d.is_some_and(|d| in_range(&d)))
        .collect();
    if undated == Some(false) {
        equal.push(&None);
    }
    let rows = equal.iter().map(|day| ours[*day].rows).sum::<i64>();

    Plan {
        equal_days: equal.len(),
        equal_rows: usize::try_from(rows).unwrap_or(0),
        wanted: Days {
            date: date.to_string(),
            ranges,
            undated: undated == Some(true),
            all: false,
        },
    }
}

/// The query for only these days. `day` is the day of a row, in SQL.
fn only_query(sql: &str, day: &str, days: &Days) -> String {
    if days.all {
        return format!("SELECT * FROM {}", inner(sql));
    }
    let mut wanted: Vec<String> = (days.ranges)
        .iter()
        .map(|(a, b)| format!("{day} BETWEEN CAST('{a}' AS date) AND CAST('{b}' AS date)"))
        .collect();
    if days.undated {
        wanted.push(format!("{} IS NULL", quoted(&days.date)));
    }
    if wanted.is_empty() {
        // Still a query, since it is what says which columns there are.
        wanted.push("1 = 0".to_string());
    }
    let wanted = wanted.join(" OR ");
    format!("SELECT * FROM {} WHERE {wanted}", inner(sql))
}

/// The query as a table to select from. On a line of its own, in case it ends in a comment.
fn inner(sql: &str) -> String {
    let mut sql = sql.trim_end();
    // Without what may follow the query: a semicolon, and comments after it.
    loop {
        let (before, last) = sql.rsplit_once('\n').unwrap_or(("", sql));
        let shorter = match last.rsplit_once(';') {
            Some((_, rest)) if rest.trim().is_empty() || rest.trim().starts_with("--") => {
                &sql[..sql.len() - rest.len() - 1]
            }
            _ if last.trim().starts_with("--") => before,
            _ => break,
        };
        sql = shorter.trim_end();
    }
    format!("(\n{sql}\n) AS lolusom_query")
}

/// The day of a row, in SQL. SQL Server's times with a time zone of their own give the day in that
/// zone, so these are first put in UTC. PostgreSQL's are in that of the session, which is UTC.
fn day_of(date: &str, own_time_zone: bool) -> String {
    let date = quoted(date);
    match own_time_zone {
        true => format!("CAST(SWITCHOFFSET({date}, '+00:00') AS date)"),
        false => format!("CAST({date} AS date)"),
    }
}

fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(counts: &[(&str, i64)]) -> Counts {
        let day = |day: &str| (day != "-").then(|| day.parse().unwrap());
        counts.iter().map(|(d, n)| (day(d), rows(*n))).collect()
    }

    fn rows(rows: i64) -> Day {
        let totals = Vec::new();
        Day {
            rows,
            totals,
            is_far: false,
        }
    }

    #[test]
    fn sums_are_compared_as_numbers() {
        let exact = |text| Sum::exact(text);
        for (a, b) in [
            ("10.50", "10.5"),
            ("-0.0", "0"),
            (".5", "0.500"),
            ("7.", "007"),
        ] {
            assert!(exact(a).is_same(&exact(b)), "{a} {b}");
        }
        let long = "12345678901234567890.01";
        assert!(!exact(long).is_same(&exact("12345678901234567890.02")));
        assert!(!exact("5").is_same(&exact("-5")));
        // Added up in another order.
        let (a, b) = (0.1 + 0.2 + 0.3, 0.3 + 0.2 + 0.1);
        assert!(a != b && Sum::Float(a).is_same(&Sum::Float(b)));
        assert!(Sum::Float(a).is_same(&exact("0.6")));
        assert!(!Sum::Float(1_000_000.01).is_same(&exact("1000000.02")));
        // Nothing is not zero, and what is not a number is always looked into.
        assert!(Sum::Nothing.is_same(&Sum::Nothing) && !Sum::Nothing.is_same(&exact("0")));
        assert!(!exact("NaN").is_same(&exact("NaN")));
        assert!(!Sum::Float(f64::NAN).is_same(&Sum::Float(f64::NAN)));
        assert!(!Sum::Float(f64::INFINITY).is_same(&Sum::Float(f64::INFINITY)));
    }

    #[test]
    fn a_day_differs_if_a_total_or_its_empty_values_do() {
        let day = |sum: &str, filled| Day {
            rows: 9,
            totals: vec![Total {
                sum: Sum::exact(sum),
                filled,
            }],
            is_far: false,
        };
        assert!(day("5.0", 9).is_same(&day("5", 9)));
        assert!(!day("5", 9).is_same(&day("6", 9)));
        assert!(!day("5", 9).is_same(&day("5", 8)));
    }

    #[test]
    fn the_database_adds_up_the_columns() {
        assert_eq!(
            count_query(
                "SELECT 1",
                &day_of("d", false),
                &["a b".to_string()],
                &["1.0 * "]
            ),
            "SELECT CAST(\"d\" AS date) AS lolusom_day, COUNT(*) AS lolusom_rows, \
             COUNT(\"a b\") AS lolusom_filled_0, SUM(1.0 * \"a b\") AS lolusom_sum_0 \
             FROM (\nSELECT 1\n) AS lolusom_query GROUP BY CAST(\"d\" AS date)"
        );
    }

    fn wanted(plan: &Plan) -> String {
        let day = day_of(&plan.wanted.date, false);
        let query = only_query("a", &day, &plan.wanted);
        query.split_once(" WHERE ").unwrap().1.to_string()
    }

    #[test]
    fn a_time_with_its_own_zone_gives_the_day_in_utc() {
        assert_eq!(
            day_of("at", true),
            "CAST(SWITCHOFFSET(\"at\", '+00:00') AS date)"
        );
    }

    #[test]
    fn only_days_with_other_counts_are_read() {
        let ours = [
            ("2026-01-01", 5),
            ("2026-01-02", 5),
            ("2026-01-04", 1),
            ("2026-01-05", 7),
        ];
        let theirs = [
            ("2026-01-01", 5),
            ("2026-01-02", 4),
            ("2026-01-05", 7),
            ("2026-01-06", 1),
        ];
        let plan = plan("d\"", &counts(&ours), &counts(&theirs));
        let day = "CAST(\"d\"\"\" AS date)";
        let range = |a: &str, b: &str| {
            format!("{day} BETWEEN CAST('2026-01-{a}' AS date) AND CAST('2026-01-{b}' AS date)")
        };
        // Nobody has rows on the 3rd, so the 2nd to the 4th is one range.
        let expected = [range("02", "04"), range("06", "06")].join(" OR ");
        assert_eq!(wanted(&plan), expected);
        let only = |sql| only_query(sql, day, &plan.wanted);
        assert!(only("SELECT 1;\n").starts_with("SELECT * FROM (\nSELECT 1\n) AS"));
        assert!(only("SELECT 2 -- x").starts_with("SELECT * FROM (\nSELECT 2 -- x\n) AS"));
        assert_eq!((plan.equal_days, plan.equal_rows), (2, 12));
    }

    #[test]
    fn rows_without_a_day_count_as_a_day() {
        let (three, four) = (counts(&[("-", 3)]), counts(&[("-", 4)]));
        let same = plan("d", &three, &three);
        assert_eq!(
            (wanted(&same).as_str(), same.equal_days, same.equal_rows),
            ("1 = 0", 1, 3)
        );
        let other = plan("d", &three, &four);
        assert_eq!(
            (wanted(&other).as_str(), other.equal_days),
            ("\"d\" IS NULL", 0)
        );
    }

    #[test]
    fn days_outside_the_calendar_are_not_passed_over() {
        let sides = |far: i64, none: i64| {
            let mut counts = counts(&[("2026-01-01", 5)]);
            for (number, n) in [(Some(i32::MAX), far), (Some(i32::MIN), far), (None, none)] {
                if n > 0 {
                    add_day(&mut counts, number, rows(n));
                }
            }
            counts
        };
        // Whichever side has them, everything is read.
        for (ours, theirs) in [(sides(0, 0), sides(3, 0)), (sides(3, 4), sides(0, 4))] {
            let plan = plan("d", &ours, &theirs);
            assert!(plan.wanted.all);
            assert_eq!((plan.equal_days, plan.equal_rows), (0, 0));
            let query = only_query("a", "", &plan.wanted);
            assert_eq!(query, format!("SELECT * FROM {}", inner("a")));
        }
        let same = plan("d", &sides(3, 4), &sides(3, 4));
        assert_eq!((same.equal_days, same.equal_rows), (2, 15));
    }

    #[test]
    fn many_ranges_become_one() {
        let first: NaiveDate = "2020-01-01".parse().unwrap();
        let days = || first.iter_days().take(1001).enumerate();
        let ours: Counts = days().map(|(_, day)| (Some(day), rows(1))).collect();
        // The first day is equal, the second is not, and so on.
        let theirs: Counts = days()
            .map(|(i, day)| (Some(day), rows(1 + i as i64 % 2)))
            .collect();
        let plan = plan("d", &ours, &theirs);
        assert_eq!(wanted(&plan).matches("BETWEEN").count(), 1);
        // The first and the last day are outside the range.
        assert_eq!((plan.equal_days, plan.equal_rows), (2, 2));
    }
}
