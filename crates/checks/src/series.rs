//! Whether a table of time series is regular: one row for each series and period, with none missing.
//!
//! Each row is kept as a hash of its series and its time, 16 bytes, in groups by the series. Each group is
//! sorted, and gone through a few times: to find the [rhythm](crate::rhythm), to see on which day and time the
//! rows are, and to count what is missing.

use std::cmp::Reverse;
use std::hash::BuildHasher;
use std::io;
use std::sync::Mutex;

use arrow::array::timezone::Tz;
use arrow::array::{Array, ArrayRef, AsArray, Int64Array, RecordBatch, RecordBatchReader};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Int64Type, TimeUnit};
use chrono::{DateTime, NaiveDate, NaiveTime, Offset, TimeZone, Timelike};
use foldhash::fast::FixedState as FastState;
use foldhash::quality::FixedState;
use hashbrown::{HashMap, HashSet};
use lolusom_profile::key::prints;

use crate::groups::{self, GROUPS, Texts, for_groups};
use crate::names::Names;
use crate::rhythm::{Civil, Common, DAY, Measure, Moment, Multiples, Rhythm, Steps};
use crate::spill::{Piece, Spill};
use crate::{CheckError, places, plural};

/// How many of the largest gaps to show.
const SHOWN: usize = 5;

const WEEKDAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// What was found.
#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    pub rows: u64,
    /// Rows without a time, or without a part of the name of their series. They are left out of all else.
    pub empty: u64,
    pub series: u64,
    /// The first and the last time.
    pub start: Option<String>,
    pub end: Option<String>,
    /// Rows whose series and time another row before them has.
    pub duplicates: u64,
    /// The most common steps from one row of a series to the next, and what part of all they are.
    pub steps: Vec<(String, f64)>,
    /// None if the rows have no rhythm, or are too few to tell.
    pub regular: Option<Regular>,
}

/// What can be said if there is a rhythm.
#[derive(Debug, Clone, PartialEq)]
pub struct Regular {
    pub frequency: String,
    /// Weekdays on which there are hardly any rows. These are no gaps.
    pub closed: Vec<&'static str>,
    /// Periods without a row, between the first and the last row of a series.
    pub gaps: u64,
    pub series_with_gaps: u64,
    /// Periods in which no series has a row.
    pub empty_periods: u64,
    /// Rows that are on another day or time than the others.
    pub off_grid: u64,
    /// Series that end, and not because of a gap like those they had before.
    pub ended: u64,
    /// Series of which no two rows are one period apart: they may have a slower rhythm.
    pub slower: u64,
    /// For each series the periods from its first to its last row, in order.
    pub lengths: Vec<u64>,
    pub largest_gaps: Vec<Gap>,
}

/// Periods without a row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gap {
    pub series: Vec<String>,
    /// The rows before and after.
    pub from: String,
    pub to: String,
    pub missing: u64,
}

/// What may be before it is a problem.
#[derive(Debug, Clone, Copy, Default)]
pub struct Limits {
    pub gaps: u64,
    pub duplicates: u64,
    pub off_grid: u64,
    pub empty: u64,
    /// The periods that each series has to have.
    pub periods: u64,
    /// None if it does not matter.
    pub ended: Option<u64>,
}

impl Regular {
    /// Series that are shorter than this.
    pub fn shorter_than(&self, periods: u64) -> u64 {
        self.lengths.partition_point(|&length| length < periods) as u64
    }

    pub fn shortest(&self) -> u64 {
        self.lengths.first().copied().unwrap_or(0)
    }

    pub fn longest(&self) -> u64 {
        self.lengths.last().copied().unwrap_or(0)
    }

    pub fn median(&self) -> f64 {
        let half = self.lengths.len() / 2;
        match self.lengths.len() {
            0 => 0.0,
            n if n % 2 == 1 => self.lengths[half] as f64,
            _ => (self.lengths[half - 1] as f64 + self.lengths[half] as f64) / 2.0,
        }
    }

    fn gaps_text(&self) -> String {
        let periods = plural(self.gaps, "period has", "periods have");
        let mut text = format!("{periods} no row, in {} series", self.series_with_gaps);
        if let Some(gap) = self.largest_gaps.first() {
            let name = match gap.series.is_empty() {
                true => String::new(),
                false => format!("{}: ", gap.series.join(" + ")),
            };
            text += &format!(
                "; the most: {name}{} from {} to {}",
                gap.missing, gap.from, gap.to
            );
        }
        text
    }
}

/// `a`, `a and b`, `a, b and c`.
fn listed(names: &[&str]) -> String {
    match names {
        [first @ .., last] if !first.is_empty() => format!("{} and {last}", first.join(", ")),
        names => names.concat(),
    }
}

impl Series {
    fn steps_text(&self) -> String {
        let steps = self
            .steps
            .iter()
            .map(|(step, share)| format!("{step} ({:.0}%)", share * 100.0));
        steps.collect::<Vec<_>>().join(", ")
    }

    /// What is past the limits, in words.
    pub fn problems(&self, limits: &Limits) -> Vec<String> {
        if self.rows == 0 {
            return vec!["there are no rows, so nothing was checked".to_string()];
        }
        let mut problems = Vec::new();
        if self.empty > limits.empty {
            let rows = plural(self.empty, "row has", "rows have");
            problems.push(format!("{rows} no time or no complete series"));
        }
        if self.duplicates > limits.duplicates {
            let rows = plural(self.duplicates, "row has", "rows have");
            problems.push(format!("{rows} the series and time of another row"));
        }
        let Some(regular) = &self.regular else {
            problems.push(match self.steps.is_empty() {
                true => "there are too few rows to find a frequency: give it".to_string(),
                false => format!(
                    "no frequency fits, as the steps are {}: give it if there is one",
                    self.steps_text()
                ),
            });
            return problems;
        };
        if regular.gaps > limits.gaps {
            problems.push(regular.gaps_text());
        }
        if regular.off_grid > limits.off_grid {
            let rows = plural(regular.off_grid, "row is", "rows are");
            problems.push(format!("{rows} not on the usual day or time"));
        }
        if limits.ended.is_some_and(|most| regular.ended > most) {
            problems.push(format!("{} series ended before the others", regular.ended));
        }
        let short = regular.shorter_than(limits.periods);
        if short > 0 {
            problems.push(format!(
                "{short} series {} shorter than {}",
                if short == 1 { "is" } else { "are" },
                plural(limits.periods, "period", "periods")
            ));
        }
        problems
    }

    pub fn summary(&self) -> String {
        let mut lines = vec![format!(
            "{}, {} series",
            plural(self.rows, "row", "rows"),
            self.series
        )];
        if let (Some(start), Some(end)) = (&self.start, &self.end) {
            lines[0] += &format!(", from {start} to {end}");
        }
        if self.empty > 0 {
            let rows = plural(self.empty, "row has", "rows have");
            let are = if self.empty == 1 { "is" } else { "are" };
            lines.push(format!(
                "{rows} no time or no complete series, and {are} left out"
            ));
        }
        if self.duplicates > 0 {
            let rows = plural(self.duplicates, "row has", "rows have");
            lines.push(format!("{rows} the series and time of another row"));
        }
        let Some(regular) = &self.regular else {
            lines.push(match self.steps.is_empty() {
                true => "too few rows to find a frequency".to_string(),
                false => format!("no frequency fits: the steps are {}", self.steps_text()),
            });
            return lines.join("\n");
        };
        let mut every = format!("one row every {}", regular.frequency);
        if !regular.closed.is_empty() && regular.frequency != "weekday" {
            every += &format!(", but not on {}", listed(&regular.closed));
        }
        lines.push(every);
        lines.push(match regular.gaps {
            0 => "no gaps".to_string(),
            _ => regular.gaps_text(),
        });
        if regular.empty_periods > 0 {
            let periods = plural(regular.empty_periods, "period has", "periods have");
            lines.push(format!("{periods} no row in any series"));
        }
        if regular.off_grid > 0 {
            let rows = plural(regular.off_grid, "row is", "rows are");
            lines.push(format!("{rows} not on the usual day or time"));
        }
        lines.push(format!(
            "history: {} to {} periods, half of the series have {} or more",
            regular.shortest(),
            regular.longest(),
            regular.median()
        ));
        if regular.slower > 0 {
            lines.push(format!(
                "{} series may have a slower frequency",
                regular.slower
            ));
        }
        if regular.ended > 0 {
            lines.push(format!("{} series ended before the others", regular.ended));
        }
        lines.join("\n")
    }
}

/// The unit of a column of times, and its zone.
#[derive(Debug, Clone, Copy)]
struct Clock {
    per_second: i64,
    zone: Option<Tz>,
    /// There are only dates.
    is_date: bool,
}

impl Clock {
    fn of(data_type: &DataType, name: &str) -> Result<Self, CheckError> {
        let clock = |per_second, is_date| Clock {
            per_second,
            zone: None,
            is_date,
        };
        Ok(match data_type {
            DataType::Date32 => clock(1, true),
            DataType::Date64 => clock(1000, false),
            DataType::Timestamp(unit, zone) => {
                let per_second = match unit {
                    TimeUnit::Second => 1,
                    TimeUnit::Millisecond => 1000,
                    TimeUnit::Microsecond => 1_000_000,
                    TimeUnit::Nanosecond => 1_000_000_000,
                };
                let zone = zone.as_deref().map(str::parse).transpose()?;
                Clock {
                    zone,
                    ..clock(per_second, false)
                }
            }
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null => {
                clock(1_000_000, false)
            }
            DataType::Dictionary(_, values) => return Clock::of(values, name),
            other => {
                let message =
                    format!("column {name:?} has type {other}: use a date, a time or text");
                return Err(CheckError::Other(message));
            }
        })
    }

    /// The time on the wall there.
    fn wall(&self, time: i64) -> i64 {
        let Some(zone) = self.zone else {
            return time;
        };
        let utc = DateTime::from_timestamp(time.div_euclid(self.per_second), 0);
        let offset = utc.map(|utc| zone.offset_from_utc_datetime(&utc.naive_utc()).fix());
        let offset = offset.map_or(0, |offset| i64::from(offset.local_minus_utc()));
        time.saturating_add(offset * self.per_second)
    }

    fn moment(&self, time: i64) -> Moment {
        let wall = self.wall(time);
        Moment {
            time,
            wall,
            civil: Civil::new(wall, self.per_second),
        }
    }

    /// Whether a row is as near to this time of the day as can be: when the clocks change, that time may not
    /// exist, and the row is an hour later.
    fn is_moved(&self, row: &Moment, time_of_day: i64) -> bool {
        let Some(zone) = self.zone else {
            return false;
        };
        let per_day = DAY * self.per_second;
        // At the ends of what a number can hold, there is no such day.
        let midnight = row.wall.checked_sub(row.civil.time);
        let Some(wanted) = midnight.and_then(|midnight| midnight.checked_add(time_of_day)) else {
            return false;
        };
        let there = DateTime::from_timestamp(wanted.div_euclid(self.per_second), 0);
        let is_missing = there.is_some_and(|there| {
            zone.offset_from_local_datetime(&there.naive_utc())
                .latest()
                .is_none()
        });
        // By the clock of the day before.
        let before = row.time.saturating_sub(per_day);
        is_missing && row.time == wanted - (self.wall(before) - before)
    }

    fn text(&self, time: i64) -> String {
        let wall = self.wall(time);
        let (seconds, rest) = (
            wall.div_euclid(self.per_second),
            wall.rem_euclid(self.per_second),
        );
        let nanoseconds = rest * (1_000_000_000 / self.per_second);
        let Some(moment) = DateTime::from_timestamp(seconds, nanoseconds as u32) else {
            return format!("{seconds} seconds after 1970");
        };
        let moment = moment.naive_utc();
        match self.is_date || moment.num_seconds_from_midnight() == 0 && nanoseconds == 0 {
            true => moment.format("%Y-%m-%d").to_string(),
            false => moment.format("%Y-%m-%d %H:%M:%S%.f").to_string(),
        }
    }

    /// The times of a column, as numbers of its unit.
    fn times(&self, array: &ArrayRef, name: &str) -> Result<Int64Array, CheckError> {
        match array.data_type() {
            DataType::Date32 => {
                let days = cast(&cast(array, &DataType::Int32)?, &DataType::Int64)?;
                Ok(days.as_primitive::<Int64Type>().unary(|day| day * DAY))
            }
            DataType::Date64 | DataType::Timestamp(..) => Ok(cast(array, &DataType::Int64)?
                .as_primitive::<Int64Type>()
                .clone()),
            DataType::Null => Ok(Int64Array::new_null(array.len())),
            DataType::Dictionary(_, values) => self.times(&cast(array, values)?, name),
            _ => {
                let texts = cast(array, &DataType::LargeUtf8)?;
                let texts = texts.as_string::<i64>().iter();
                let times = texts.map(|text| match text {
                    None | Some("") => Ok(None),
                    Some(text) => time_in(text).map(Some).ok_or_else(|| {
                        let message = "which does not start with a YYYY-MM-DD date, or has something else after it than a time";
                        CheckError::Other(format!("column {name:?} has {text:?}, {message}"))
                    }),
                });
                times.collect()
            }
        }
    }
}

/// Microseconds since 1970 of `2026-01-31` or `2026-01-31T09:30:00`, as written: a zone after it does not count.
fn time_in(text: &str) -> Option<i64> {
    let date: NaiveDate = text.get(..10)?.parse().ok()?;
    let rest = &text[10..];
    let time = match rest.strip_prefix(['T', ' ']) {
        None if rest.is_empty() => NaiveTime::MIN,
        None => return None,
        Some(time) => {
            let time = time.strip_suffix(['Z', 'z']).unwrap_or(time);
            let time = match time.rfind(['+', '-']) {
                Some(at) => {
                    let zone = &time[at + 1..];
                    let is_zone =
                        zone.bytes().all(|b| b.is_ascii_digit() || b == b':') && zone.len() >= 2;
                    is_zone.then_some(&time[..at])?
                }
                None => time,
            };
            let time = time.trim_end();
            NaiveTime::parse_from_str(time, "%H:%M:%S%.f")
                .or_else(|_| NaiveTime::parse_from_str(time, "%H:%M"))
                .ok()?
        }
    };
    Some(date.and_time(time).and_utc().timestamp_micros())
}

/// A hash of the series, and the time.
type Row = (u64, i64);

#[derive(Default)]
struct Group {
    rows: Vec<Row>,
    /// Series with their name in `names`, since the last time that was put away.
    known: HashSet<u64, FixedState>,
    names: Names,
    spilled: Vec<Piece>,
}

const ROW: usize = size_of::<Row>();

impl groups::Group for Group {
    fn size(&self) -> usize {
        self.rows.len() * ROW + self.known.len() * 16 + self.names.size()
    }

    fn spill(&mut self, spill: &mut Spill) -> io::Result<()> {
        if !self.rows.is_empty() {
            let bytes = self.rows.iter().flat_map(|(series, time)| {
                let mut row = [0; ROW];
                row[..8].copy_from_slice(&series.to_le_bytes());
                row[8..].copy_from_slice(&time.to_le_bytes());
                row
            });
            self.spilled.push(spill.write(&bytes.collect::<Vec<_>>())?);
            self.rows = Vec::new();
        }
        self.known = HashSet::default();
        self.names.spill(spill)
    }
}

/// The rows of a group in order, and each once.
struct Sorted {
    rows: Vec<Row>,
    duplicates: u64,
}

fn sorted(mut rows: Vec<Row>) -> Sorted {
    rows.sort_unstable();
    let all = rows.len();
    rows.dedup();
    Sorted {
        duplicates: (all - rows.len()) as u64,
        rows,
    }
}

/// All rows, by group. Those in the file are read and sorted for each use.
struct Rows {
    here: Vec<Sorted>,
    spilled: Vec<Vec<Piece>>,
    spill: Spill,
}

impl Rows {
    /// Calls `work` with the rows of each group, on several threads. The results are in order.
    fn each<T: Send>(&self, work: impl Fn(&Sorted) -> T + Sync) -> Result<Vec<T>, CheckError> {
        for_groups(|group| {
            if self.spilled[group].is_empty() {
                return Ok(work(&self.here[group]));
            }
            let mut rows = self.here[group].rows.clone();
            for &piece in &self.spilled[group] {
                let bytes = self.spill.read(piece)?;
                rows.extend(bytes.as_chunks::<ROW>().0.iter().map(|row| {
                    let (series, time) = row.split_first_chunk::<8>().expect("16 bytes");
                    let time = time.try_into().expect("16 bytes");
                    (u64::from_le_bytes(*series), i64::from_le_bytes(time))
                }));
            }
            let mut all = sorted(rows);
            all.duplicates += self.here[group].duplicates;
            Ok(work(&all))
        })
    }
}

/// Looks through all rows. Without `series`, all rows are of one. `frequency` is in words, such as `day`, or
/// is found. About `budget` bytes are kept in memory.
pub fn check(
    mut reader: impl RecordBatchReader,
    time: &str,
    series: &[String],
    frequency: Option<&str>,
    budget: usize,
) -> Result<Series, CheckError> {
    let schema = reader.schema();
    let time_at = places(&schema, &[time.to_string()], "time")?[0];
    let series = places(&schema, series, "series")?;
    if series.contains(&time_at) {
        let message = format!("column {time:?} is the time, and cannot be in series too");
        return Err(CheckError::Other(message));
    }
    let clock = Clock::of(schema.field(time_at).data_type(), time)?;
    let given = frequency.map(|words| {
        Rhythm::parse(words, clock.per_second).ok_or_else(|| {
            CheckError::Other(format!(
                "frequency {words:?} is not known, or too long: use 'day', 'weekday', 'week', 'month', 'quarter', 'year', \
                 'hour', 'minute' or 'second', or a number of them such as '15 minutes'"
            ))
        })
    });
    let given = given.transpose()?;
    let make = |batch| Ready::new(batch, (time_at, time), &series, clock);
    let groups::Read {
        rows,
        empty,
        mut groups,
        spill,
    } = groups::read(&mut reader, 1, budget, make)?;

    let here = groups
        .iter_mut()
        .map(|group| Mutex::new(std::mem::take(&mut group.rows)));
    let here: Vec<_> = here.collect();
    let here = for_groups(|group| {
        Ok(sorted(std::mem::take(
            &mut *here[group].lock().expect("no thread panicked"),
        )))
    })?;
    let all = Rows {
        here,
        spilled: groups
            .iter_mut()
            .map(|group| std::mem::take(&mut group.spilled))
            .collect(),
        spill,
    };

    let mut found = Series {
        rows,
        empty,
        series: 0,
        start: None,
        end: None,
        duplicates: 0,
        steps: Vec::new(),
        regular: None,
    };
    let (mut steps, mut ends) = (Steps::default(), None);
    for (more, series, duplicates, times) in all.each(|group| first_look(group, clock))? {
        steps.merge(more);
        found.series += series;
        found.duplicates += duplicates;
        ends = joined_ends(ends, times);
    }
    let Some((first, last)) = ends else {
        return Ok(found);
    };
    (found.start, found.end) = (Some(clock.text(first)), Some(clock.text(last)));
    let named = |step: i64| match step % (DAY * clock.per_second) {
        0 => Rhythm::Days(step / (DAY * clock.per_second)).name(1),
        _ => Rhythm::Time(step).name(clock.per_second),
    };
    let top = steps.top(3).into_iter();
    found.steps = top
        .map(|(step, count)| (named(step), count as f64 / steps.count as f64))
        .collect();
    let rhythm = match given {
        Some(rhythm) => rhythm,
        None => {
            let multiples = multiples(&all, &steps, clock)?;
            let Some(rhythm) = steps.find(&multiples, clock.per_second) else {
                return Ok(found);
            };
            rhythm
        }
    };
    let grid = grid(&all, rhythm, given.is_some(), clock)?;
    found.regular = Some(measure(&all, &grid, clock, &groups)?);
    Ok(found)
}

fn joined_ends(a: Option<(i64, i64)>, b: Option<(i64, i64)>) -> Option<(i64, i64)> {
    match (a, b) {
        (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
        (a, b) => a.or(b),
    }
}

/// The rows of each series of a group.
fn each_series(rows: &[Row]) -> impl Iterator<Item = &[Row]> {
    rows.chunk_by(|a, b| a.0 == b.0)
}

type FirstLook = (Steps, u64, u64, Option<(i64, i64)>);

fn first_look(group: &Sorted, clock: Clock) -> FirstLook {
    let (mut steps, mut series, mut ends) = (Steps::default(), 0, None);
    for rows in each_series(&group.rows) {
        series += 1;
        ends = joined_ends(ends, Some((rows[0].1, rows[rows.len() - 1].1)));
        let mut before: Option<Moment> = None;
        for &(_, time) in rows {
            let row = clock.moment(time);
            if let Some(before) = &before {
                steps.add(before, &row, clock.per_second);
            }
            before = Some(row);
        }
    }
    (steps, series, group.duplicates, ends)
}

/// Counts the multiples of steps that could be the period, if not all steps were kept.
fn multiples(all: &Rows, steps: &Steps, clock: Clock) -> Result<Multiples, CheckError> {
    let wanted: Vec<(Measure, i64)> = steps.candidates();
    let mut counted = Multiples::new();
    if wanted.is_empty() {
        return Ok(counted);
    }
    let counts = all.each(|group| {
        let mut counts = vec![0; wanted.len()];
        for rows in each_series(&group.rows) {
            let mut before: Option<Moment> = None;
            for &(_, time) in rows {
                let row = clock.moment(time);
                if let Some(before) = &before {
                    for (count, &(measure, length)) in counts.iter_mut().zip(&wanted) {
                        let step = before.step(&row, measure);
                        *count +=
                            u64::from(step.is_some_and(|step| step > 0 && step % length == 0));
                    }
                }
                before = Some(row);
            }
        }
        counts
    })?;
    for counts in counts {
        for (count, &wanted) in counts.iter().zip(&wanted) {
            *counted.entry(wanted).or_default() += count;
        }
    }
    Ok(counted)
}

/// Where the rows of a period should be.
struct Grid {
    rhythm: Rhythm,
    /// What is counted to number the periods.
    unit: Unit,
    /// Of these in one period.
    length: i64,
    /// Where in the period.
    phase: i64,
    /// The time of the day.
    time: i64,
    /// The day of the month, if the period is one.
    day_of_month: u32,
    /// From Monday to Sunday.
    is_open: [bool; 7],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Unit {
    Month,
    Day,
    Utc,
    Wall,
}

fn place(row: &Moment, unit: Unit) -> i64 {
    match unit {
        Unit::Month => row.civil.month,
        Unit::Day => row.civil.day,
        Unit::Utc => row.time,
        Unit::Wall => row.wall,
    }
}

impl Grid {
    fn place(&self, row: &Moment) -> i64 {
        place(row, self.unit)
    }

    fn open_days(&self) -> i64 {
        self.is_open.iter().filter(|&&is_open| is_open).count() as i64
    }

    /// The number of the period.
    fn period(&self, place: i64) -> i64 {
        if self.open_days() < 7 {
            // Open days up to and with this one.
            let (week, weekday) = (
                (place + 3).div_euclid(7),
                (place + 3).rem_euclid(7) as usize,
            );
            let open = self.is_open[..=weekday]
                .iter()
                .filter(|&&is_open| is_open)
                .count();
            return week * self.open_days() + open as i64;
        }
        self.whole(i128::from(place) - i128::from(self.phase))
    }

    /// Of a length, the periods, rounded. From one end of a column to the other can be too far for 64 bits.
    fn whole(&self, length: i128) -> i64 {
        let half = i128::from(self.length / 2);
        let periods = (length + half).div_euclid(self.length.into());
        periods.clamp(i64::MIN.into(), i64::MAX.into()) as i64
    }

    /// How many periods lie between two rows of a series. One that is half a period or more late counts.
    fn distance(&self, from: i64, to: i64) -> i64 {
        match self.open_days() < 7 {
            true => self.period(to).saturating_sub(self.period(from)),
            false => self.whole(i128::from(to) - i128::from(from)),
        }
    }
}

fn weekday(day: i64) -> usize {
    (day + 3).rem_euclid(7) as usize
}

/// Finds on which day and time the rows are.
fn grid(all: &Rows, rhythm: Rhythm, is_given: bool, clock: Clock) -> Result<Grid, CheckError> {
    // Steps of some hours can be regular by either clock.
    let (unit, other, length) = match rhythm {
        Rhythm::Months(k) => (Unit::Month, None, k),
        Rhythm::Days(k) => (Unit::Day, None, k),
        Rhythm::Weekdays => (Unit::Day, None, 1),
        Rhythm::Time(k) if clock.zone.is_some() && k > 3600 * clock.per_second => {
            (Unit::Utc, Some(Unit::Wall), k)
        }
        Rhythm::Time(k) => (Unit::Utc, None, k),
    };
    #[derive(Default)]
    struct Places {
        phases: Common,
        other_phases: Common,
        times: Common,
        /// By the day of the month, and whether it is the last.
        days_of_month: [[u64; 2]; 32],
        weekdays: [u64; 7],
        days: Option<(i64, i64)>,
    }
    let found = all.each(|group| {
        let mut places = Places::default();
        for &(_, time) in &group.rows {
            let row = clock.moment(time);
            places.phases.add(place(&row, unit).rem_euclid(length));
            if let Some(other) = other {
                places
                    .other_phases
                    .add(place(&row, other).rem_euclid(length));
            }
            if matches!(unit, Unit::Month | Unit::Day) {
                let civil = row.civil;
                places.times.add(civil.time);
                let day = &mut places.days_of_month[civil.day_of_month as usize];
                day[usize::from(civil.is_last_of_month)] += 1;
                places.weekdays[weekday(civil.day)] += 1;
                places.days = joined_ends(places.days, Some((civil.day, civil.day)));
            }
        }
        places
    })?;
    let mut places = Places::default();
    for more in found {
        places.phases.merge(more.phases);
        places.other_phases.merge(more.other_phases);
        places.times.merge(more.times);
        let days = places.days_of_month.as_flattened_mut().iter_mut();
        days.zip(more.days_of_month.as_flattened())
            .for_each(|(all, more)| *all += more);
        places
            .weekdays
            .iter_mut()
            .zip(more.weekdays)
            .for_each(|(all, more)| *all += more);
        places.days = joined_ends(places.days, more.days);
    }
    let (phase, rows) = places.phases.most().unwrap_or_default();
    let (other_phase, other_rows) = places.other_phases.most().unwrap_or_default();
    let (unit, phase) = match other {
        Some(other) if other_rows > rows => (other, other_phase),
        _ => (unit, phase),
    };
    let mut is_open = [true; 7];
    if rhythm == Rhythm::Weekdays {
        is_open = std::array::from_fn(|day| day < 5);
    } else if rhythm == Rhythm::Days(1)
        && !is_given
        && let Some((first, last)) = places.days
    {
        is_open = open_days(places.weekdays, first, last);
    }
    Ok(Grid {
        rhythm,
        unit,
        length,
        phase,
        time: places.times.most().unwrap_or_default().0,
        day_of_month: usual_day(&places.days_of_month),
        is_open,
    })
}

/// The day of the month that most rows are on. In a month that does not have it, that is the last.
fn usual_day(rows: &[[u64; 2]; 32]) -> u32 {
    let mut shorter = 0;
    let mut best = (0, 1);
    for (day, [others, last]) in (0..).zip(rows).skip(1) {
        let fit = others + last + shorter;
        if fit > best.0 {
            best = (fit, day);
        }
        shorter += last;
    }
    best.1
}

/// The weekdays with rows. A closed one has less than a tenth of the rows of the busiest, though it came by
/// three times or more.
fn open_days(rows: [u64; 7], first: i64, last: i64) -> [bool; 7] {
    let busiest = rows.into_iter().max().unwrap_or(0);
    std::array::from_fn(|day| {
        let to_first = (day as i64 - weekday(first) as i64).rem_euclid(7);
        let times = (last - first - to_first).div_euclid(7) + 1;
        busiest < 10 || rows[day] * 10 >= busiest || times < 3
    })
}

/// Numbers of periods, most of which are next to each other: 64 in one.
#[derive(Default)]
struct Periods(HashMap<i64, u64, FastState>);

impl Periods {
    fn add(&mut self, period: i64) {
        *self.0.entry(period.div_euclid(64)).or_default() |= 1 << period.rem_euclid(64);
    }

    fn merge(&mut self, other: Periods) {
        for (part, more) in other.0 {
            *self.0.entry(part).or_default() |= more;
        }
    }

    fn count(&self) -> u64 {
        self.0
            .values()
            .map(|bits| u64::from(bits.count_ones()))
            .sum()
    }
}

/// A gap, with what is needed to sort it: the largest first, then the earliest.
type Found = (Reverse<i64>, i64, u64, i64);

#[derive(Default)]
struct Measured {
    gaps: u64,
    series_with_gaps: u64,
    slower: u64,
    lengths: Vec<u64>,
    /// For each series, the last period in which its end is no wonder.
    until: Vec<i64>,
    periods: Periods,
    ends: Option<(i64, i64)>,
    /// Rows on the last day of a month, or on the usual one, and those of them that are right in all else.
    on_last_day: [u64; 2],
    on_usual_day: [u64; 2],
    largest: Vec<Found>,
}

fn measure(all: &Rows, grid: &Grid, clock: Clock, groups: &[Group]) -> Result<Regular, CheckError> {
    let found = all.each(|group| measure_group(group, grid, clock))?;
    let mut total = Measured::default();
    let mut rows = 0;
    for (more, count) in found {
        rows += count;
        total.gaps = total.gaps.saturating_add(more.gaps);
        total.series_with_gaps += more.series_with_gaps;
        total.slower += more.slower;
        total.lengths.extend(more.lengths);
        total.until.extend(more.until);
        total.periods.merge(more.periods);
        total.ends = joined_ends(total.ends, more.ends);
        for i in 0..2 {
            total.on_last_day[i] += more.on_last_day[i];
            total.on_usual_day[i] += more.on_usual_day[i];
        }
        total.largest.extend(more.largest);
        total.largest.sort_unstable();
        total.largest.truncate(SHOWN);
    }
    total.lengths.sort_unstable();
    let (first, last) = total.ends.unwrap_or((0, 0));
    let on_grid = match total.on_last_day[0] > total.on_usual_day[0] {
        true => total.on_last_day[1],
        false => total.on_usual_day[1],
    };
    let mut largest_gaps = Vec::new();
    for (Reverse(missing), from, series, to) in total.largest {
        let names = &groups[group_of(series)].names;
        largest_gaps.push(Gap {
            series: names.find(&all.spill, series.into())?.unwrap_or_default(),
            from: clock.text(from),
            to: clock.text(to),
            missing: missing as u64,
        });
    }
    let closed = grid
        .is_open
        .iter()
        .zip(WEEKDAYS)
        .filter(|(is_open, _)| !**is_open);
    Ok(Regular {
        frequency: grid.rhythm.name(clock.per_second),
        closed: closed.map(|(_, day)| day).collect(),
        gaps: total.gaps,
        series_with_gaps: total.series_with_gaps,
        empty_periods: (last.abs_diff(first).saturating_add(1))
            .saturating_sub(total.periods.count()),
        off_grid: rows - on_grid,
        ended: total.until.iter().filter(|&&until| until < last).count() as u64,
        slower: total.slower,
        lengths: total.lengths,
        largest_gaps,
    })
}

fn measure_group(group: &Sorted, grid: &Grid, clock: Clock) -> (Measured, u64) {
    let mut found = Measured::default();
    for rows in each_series(&group.rows) {
        let mut before: Option<(i64, i64)> = None;
        let (mut length, mut gaps, mut longest, mut has_one) = (1i64, 0i64, 0, false);
        let mut last_period = 0;
        for &(series, time) in rows {
            let row = clock.moment(time);
            let (civil, place) = (row.civil, grid.place(&row));
            let is_right = place.rem_euclid(grid.length) == grid.phase
                && match grid.unit {
                    Unit::Month | Unit::Day => {
                        civil.time == grid.time || clock.is_moved(&row, grid.time)
                    }
                    Unit::Utc | Unit::Wall => true,
                }
                && (grid.unit != Unit::Day || grid.is_open[weekday(civil.day)]);
            // A month without the usual day has its last.
            let is_usual_day = grid.unit != Unit::Month
                || civil.day_of_month == grid.day_of_month
                || civil.is_last_of_month && civil.day_of_month < grid.day_of_month;
            let is_last_day = grid.unit == Unit::Month && civil.is_last_of_month;
            for (is_day, counts) in [
                (is_last_day, &mut found.on_last_day),
                (is_usual_day, &mut found.on_usual_day),
            ] {
                counts[0] += u64::from(is_day);
                counts[1] += u64::from(is_day && is_right);
            }
            last_period = grid.period(place);
            found.periods.add(last_period);
            found.ends = joined_ends(found.ends, Some((last_period, last_period)));
            if let Some((last_time, last_place)) = before {
                let distance = grid.distance(last_place, place);
                let missing = (distance - 1).max(0);
                length = length.saturating_add(distance);
                has_one |= distance == 1;
                longest = longest.max(missing);
                if missing > 0 {
                    gaps = gaps.saturating_add(missing);
                    let gap = (Reverse(missing), last_time, series, time);
                    if found.largest.len() < SHOWN || gap < found.largest[SHOWN - 1] {
                        let at = found.largest.partition_point(|other| *other < gap);
                        found.largest.insert(at, gap);
                        found.largest.truncate(SHOWN);
                    }
                }
            }
            before = Some((time, place));
        }
        found.gaps = found.gaps.saturating_add(gaps as u64);
        found.series_with_gaps += u64::from(gaps > 0);
        found.slower += u64::from(rows.len() > 3 && !has_one);
        found.lengths.push(length.max(1) as u64);
        found.until.push(last_period.saturating_add(longest));
    }
    (found, group.rows.len() as u64)
}

fn group_of(series: u64) -> usize {
    (series >> 40) as usize % GROUPS
}

/// Rows with their series and time.
struct Ready {
    rows: Vec<Option<Row>>,
    texts: Texts,
}

impl Ready {
    fn new(
        batch: RecordBatch,
        (time_at, name): (usize, &str),
        series: &[usize],
        clock: Clock,
    ) -> Result<Self, CheckError> {
        let times = clock.times(batch.column(time_at), name)?;
        let mut found = Vec::new();
        let parts: Vec<ArrayRef> = series.iter().map(|&at| batch.column(at).clone()).collect();
        prints(&parts, batch.num_rows(), &mut found)?;
        let hasher = FixedState::with_seed(5);
        let rows = found.iter().zip(&times);
        let rows = rows.map(|(series, time)| Some((hasher.hash_one((*series)?), time?)));
        Ok(Ready {
            rows: rows.collect(),
            texts: Texts::new(batch, series),
        })
    }
}

impl groups::Ready for Ready {
    type Group = Group;

    fn group(&self, row: usize) -> Option<usize> {
        self.rows[row].map(|(series, _)| group_of(series))
    }

    fn add(&self, row: usize, group: &mut Group) -> Result<(), String> {
        let Some((series, time)) = self.rows[row] else {
            return Ok(());
        };
        group.rows.push((series, time));
        if group.known.insert(series) {
            group.names.add(series.into(), self.texts.get()?, row);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Date32Array, RecordBatchIterator, StringArray, TimestampMicrosecondArray};

    use super::*;

    type Dates = Vec<(i64, NaiveDate)>;

    fn date(text: &str) -> NaiveDate {
        text.parse().unwrap()
    }

    /// Every day from one up to another, of series 0.
    fn days(from: &str, to: &str) -> Dates {
        let last = date(to);
        date(from)
            .iter_days()
            .take_while(|day| *day < last)
            .map(|day| (0, day))
            .collect()
    }

    fn only(rows: Dates, is: impl Fn(&NaiveDate) -> bool) -> Dates {
        rows.into_iter().filter(|(_, day)| is(day)).collect()
    }

    fn check_dates(rows: &Dates, frequency: Option<&str>, budget: usize) -> Series {
        let series: Int64Array = rows.iter().map(|row| Some(row.0)).collect();
        let from_1970 = |day: NaiveDate| (day - NaiveDate::default()).num_days() as i32;
        let days: Date32Array = rows.iter().map(|row| Some(from_1970(row.1))).collect();
        let columns: [(&str, ArrayRef); 2] = [("s", Arc::new(series)), ("day", Arc::new(days))];
        check_columns(columns, &["s"], frequency, budget).unwrap()
    }

    fn check_columns(
        columns: [(&str, ArrayRef); 2],
        series: &[&str],
        frequency: Option<&str>,
        budget: usize,
    ) -> Result<Series, CheckError> {
        let time = columns[1].0.to_string();
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let schema = batch.schema();
        let starts = (0..batch.num_rows()).step_by(100);
        let parts: Vec<_> = starts
            .map(|at| Ok(batch.slice(at, 100.min(batch.num_rows() - at))))
            .collect();
        let series: Vec<String> = series.iter().map(|name| name.to_string()).collect();
        check(
            RecordBatchIterator::new(parts, schema),
            &time,
            &series,
            frequency,
            budget,
        )
    }

    /// The frequency, the gaps, the empty periods, and the rows off the grid.
    fn found(rows: &Dates, frequency: Option<&str>) -> (String, [u64; 3]) {
        let found = check_dates(rows, frequency, usize::MAX);
        let back: Dates = rows.iter().rev().copied().collect();
        assert_eq!(found, check_dates(&back, frequency, 0));
        let regular = found.regular.expect("a frequency");
        let counts = [regular.gaps, regular.empty_periods, regular.off_grid];
        (regular.frequency, counts)
    }

    fn is(name: &str, counts: [u64; 3]) -> (String, [u64; 3]) {
        (name.to_string(), counts)
    }

    #[test]
    fn days_weeks_and_months_are_found() {
        use chrono::{Datelike, Weekday};
        let year = || days("2024-01-01", "2025-01-01");
        assert_eq!(found(&year(), None), is("day", [0, 0, 0]));
        let mut lost = year();
        lost.drain(58..61); // over 29 February
        assert_eq!(found(&lost, None), is("day", [3, 3, 0]));
        let mondays = only(year(), |day| day.weekday() == Weekday::Mon);
        assert_eq!(found(&mondays, None), is("week", [0, 0, 0]));
        let second = mondays.iter().step_by(2).copied().collect();
        assert_eq!(found(&second, None), is("2 weeks", [0, 0, 0]));
        for day in [1, 15, 30] {
            let months = only(days("2022-01-01", "2025-01-01"), |date| {
                let last = date.succ_opt().unwrap().day() == 1;
                date.day() == day || date.day() < day && last
            });
            assert_eq!(found(&months, None), is("month", [0, 0, 0]), "{day}");
        }
        let mut ends = only(days("2022-01-01", "2025-01-01"), |day| {
            day.succ_opt().unwrap().day() == 1
        });
        ends.remove(7);
        assert_eq!(found(&ends, None), is("month", [1, 1, 0]));
        let quarters: Dates = ends
            .iter()
            .filter(|(_, day)| day.month() % 3 == 0)
            .copied()
            .collect();
        assert_eq!(found(&quarters, None), is("quarter", [0, 0, 0]));
    }

    #[test]
    fn closed_days_are_no_gaps() {
        use chrono::Datelike;
        let is_workday = |day: &NaiveDate| day.weekday().num_days_from_monday() < 5;
        let mut work = only(days("2024-01-01", "2025-01-01"), is_workday);
        assert_eq!(found(&work, None), is("day", [0, 0, 0]));
        let regular = check_dates(&work, None, 0).regular.unwrap();
        assert_eq!(regular.closed, ["Saturday", "Sunday"]);
        work.remove(100);
        assert_eq!(found(&work, None), is("day", [1, 1, 0]));
        assert_eq!(found(&work, Some("weekday")), is("weekday", [1, 1, 0]));
        // If every day is asked for, weekends are gaps.
        assert_eq!(found(&work, Some("day")).1[0], 104 + 1);
        work.push((0, date("2024-03-02")));
        assert_eq!(found(&work, None), is("day", [1, 1, 1]));
    }

    #[test]
    fn a_gap_in_one_series_is_not_in_all() {
        let mut rows = days("2024-01-01", "2024-03-01");
        let other = |series| move |&(_, day): &(i64, NaiveDate)| (series, day);
        let mut second: Dates = rows.iter().map(other(1)).collect();
        second.drain(10..14);
        let ended: Dates = rows[..30].iter().map(other(2)).collect();
        rows.extend(second);
        rows.extend(ended);
        rows.push(rows[0]);
        let found = check_dates(&rows, None, 0);
        assert_eq!((found.rows, found.series, found.duplicates), (147, 3, 1));
        let regular = found.regular.as_ref().unwrap();
        assert_eq!(
            (
                regular.gaps,
                regular.series_with_gaps,
                regular.empty_periods
            ),
            (4, 1, 0)
        );
        assert_eq!((regular.ended, regular.slower), (1, 0));
        assert_eq!(
            (regular.shortest(), regular.median(), regular.longest()),
            (30, 60.0, 60)
        );
        let gap = Gap {
            series: vec!["1".into()],
            from: "2024-01-10".into(),
            to: "2024-01-15".into(),
            missing: 4,
        };
        assert_eq!(regular.largest_gaps, [gap]);
        let limits = Limits {
            periods: 40,
            ..Limits::default()
        };
        assert_eq!(
            found.problems(&limits),
            [
                "1 row has the series and time of another row",
                "4 periods have no row, in 1 series; the most: 1: 4 from 2024-01-10 to 2024-01-15",
                "1 series is shorter than 40 periods",
            ]
        );
    }

    #[test]
    fn without_a_rhythm_it_says_what_there_is() {
        let first = date("2022-01-01");
        let weeks = [4, 4, 5].iter().cycle().take(36).scan(0, |sum, weeks| {
            *sum += weeks * 7;
            Some((0, first + chrono::Duration::days(*sum)))
        });
        let found = check_dates(&weeks.collect(), None, 0);
        assert_eq!(found.regular, None);
        let steps: Vec<_> = found.steps.iter().map(|(step, _)| step.as_str()).collect();
        assert_eq!(steps, ["4 weeks", "5 weeks"]);
        let problems = found.problems(&Limits::default());
        assert!(
            problems[0].contains("the steps are 4 weeks (66%), 5 weeks (34%)"),
            "{problems:?}"
        );
        let few = check_dates(&vec![(0, first), (1, first)], None, 0);
        assert!(few.problems(&Limits::default())[0].contains("too few rows"));
        assert!(
            check_dates(&Vec::new(), None, 0).problems(&Limits::default())[0].contains("no rows")
        );
        let given = check_dates(&vec![(0, first), (1, first)], Some("day"), 0);
        assert_eq!(given.problems(&Limits::default()), [""; 0]);
    }

    #[test]
    fn a_zone_counts_as_on_the_wall() {
        // Every midnight in Oslo, over both changes of the clock.
        let zone: Tz = "Europe/Oslo".parse().unwrap();
        let midnights = days("2024-01-01", "2025-01-01")
            .into_iter()
            .map(|(_, day)| {
                let there = zone
                    .from_local_datetime(&day.and_time(NaiveTime::MIN))
                    .unwrap();
                there.timestamp_micros()
            });
        let times: Vec<i64> = midnights.collect();
        let of = |zone: Option<&str>| {
            let times = TimestampMicrosecondArray::from(times.clone());
            let times = times.with_timezone_opt(zone);
            let one: Int64Array = (0..366).map(|_| Some(1)).collect();
            let columns: [(&str, ArrayRef); 2] = [("s", Arc::new(one)), ("t", Arc::new(times))];
            check_columns(columns, &["s"], None, 0).unwrap()
        };
        let there = of(Some("Europe/Oslo"));
        assert_eq!(
            (there.start.as_deref(), there.end.as_deref()),
            (Some("2024-01-01"), Some("2024-12-31"))
        );
        let regular = there.regular.unwrap();
        assert_eq!(
            (regular.frequency.as_str(), regular.gaps, regular.off_grid),
            ("day", 0, 0)
        );
        // If the zone is forgotten, those in winter are at another time.
        assert_eq!(of(None).regular.unwrap().off_grid, 156);
    }

    #[test]
    fn times_are_read_from_text_as_written() {
        let minute = 60 * 1_000_000;
        for (text, minutes) in [
            ("1970-01-02", Some(1440)),
            ("1970-01-01T01:30", Some(90)),
            ("1970-01-01 01:30:00", Some(90)),
            ("1970-01-01T01:30:00.000+02:00", Some(90)),
            ("1970-01-01T01:30Z", Some(90)),
            ("1970-01-01T01:30:00 -0500", Some(90)),
            ("1970-01", None),
            ("01.02.1970", None),
            ("1970-01-01x", None),
            ("1970-01-01T", None),
            ("1970-01-01T25:00", None),
        ] {
            assert_eq!(
                time_in(text),
                minutes.map(|minutes| minutes * minute),
                "{text}"
            );
        }
        let texts: ArrayRef = Arc::new(StringArray::from(vec!["31.12.2025"]));
        let one: ArrayRef = Arc::new(Int64Array::from(vec![1]));
        let error = check_columns([("s", one.clone()), ("t", texts)], &["s"], None, 0).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("\"31.12.2025\", which does not start with")
        );
        let error = check_columns([("s", one.clone()), ("t", one)], &[], None, 0).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("has type Int64: use a date, a time or text")
        );
    }
}
