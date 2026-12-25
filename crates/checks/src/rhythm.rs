//! Finds how far apart the rows of time series are: a day, a week, a month.
//!
//! That is not the most common step. Shops that close on Sundays have steps of two days, items that hardly
//! sell have few steps of one day, and months do not have one length. So we look for a step that is common,
//! and of which nearly all others are multiples: first in calendar months, then in days, then in time.

use std::collections::BTreeMap;
use std::str::FromStr;

use foldhash::fast::FixedState;
use hashbrown::HashMap;

/// The part of all steps that has to be a whole number of periods.
const WHOLE: f64 = 0.90;
/// The part that has to be exactly one period.
const SEEN: f64 = 0.10;
/// The same if the days of the month, or the times of the day, do not agree.
const SEEN_LOOSELY: f64 = 0.50;
const WHOLE_LOOSELY: f64 = 0.98;

/// With fewer steps, nothing can be said.
const FEWEST: u64 = 2;
/// ... nor of rows that are not exactly on time.
const FEWEST_LOOSE: u64 = 5;
/// With fewer, only for usual lengths, and not for "3 days".
const FEWEST_UNUSUAL: u64 = 10;

/// Usual lengths in seconds.
const USUAL: [i64; 21] = [
    1, 2, 5, 10, 15, 20, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200, 10_800, 14_400,
    21_600, 28_800, 43_200,
];

pub const DAY: i64 = 86_400;

/// How far apart rows are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rhythm {
    Months(i64),
    Days(i64),
    /// From Monday to Friday. Only if it is given: closed days are found in other ways.
    Weekdays,
    /// In the unit of the column.
    Time(i64),
}

impl Rhythm {
    /// `day`, `2 weeks`, `15 minutes`. `per_second` is the unit of the column.
    pub fn name(self, per_second: i64) -> String {
        let named = |count: i64, unit: &str| match count {
            1 => unit.to_string(),
            count => format!("{count} {unit}s"),
        };
        match self {
            Rhythm::Months(k) if k % 12 == 0 => named(k / 12, "year"),
            Rhythm::Months(3) => "quarter".into(),
            Rhythm::Months(k) => named(k, "month"),
            Rhythm::Days(k) if k % 7 == 0 => named(k / 7, "week"),
            Rhythm::Days(k) => named(k, "day"),
            Rhythm::Weekdays => "weekday".into(),
            Rhythm::Time(k) => {
                let nanoseconds = i128::from(k) * 1_000_000_000 / i128::from(per_second);
                let units = [
                    (3_600_000_000_000, "hour"),
                    (60_000_000_000, "minute"),
                    (1_000_000_000, "second"),
                    (1_000_000, "millisecond"),
                    (1000, "microsecond"),
                    (1, "nanosecond"),
                ];
                let unit = units.iter().find(|(length, _)| nanoseconds % length == 0);
                let (length, unit) = unit.expect("a whole number of nanoseconds");
                named((nanoseconds / length) as i64, unit)
            }
        }
    }

    /// Given in the same words.
    pub fn parse(text: &str, per_second: i64) -> Option<Self> {
        let (count, unit) = match text.split_once(' ') {
            Some(("1", unit)) => (1, unit.strip_suffix('s').unwrap_or(unit)),
            Some((count, unit)) => {
                let count = i64::from_str(count).ok().filter(|&k| k > 0)?;
                (count, unit.strip_suffix('s')?)
            }
            None => (1, text),
        };
        let time = |seconds: i64| {
            count
                .checked_mul(seconds)?
                .checked_mul(per_second)
                .map(Rhythm::Time)
        };
        match unit {
            "year" => count.checked_mul(12).map(Rhythm::Months),
            "quarter" => count.checked_mul(3).map(Rhythm::Months),
            "month" => Some(Rhythm::Months(count)),
            "week" => count.checked_mul(7).map(Rhythm::Days),
            "day" => Some(Rhythm::Days(count)),
            "weekday" if count == 1 => Some(Rhythm::Weekdays),
            "hour" => time(3600),
            "minute" => time(60),
            "second" => time(1),
            _ => None,
        }
    }
}

/// A moment as people write it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Civil {
    /// Months since the year 0.
    pub month: i64,
    pub day_of_month: u32,
    pub is_last_of_month: bool,
    /// Days since 1970.
    pub day: i64,
    /// Since midnight.
    pub time: i64,
}

impl Civil {
    pub fn new(wall: i64, per_second: i64) -> Self {
        let per_day = DAY * per_second;
        let day = wall.div_euclid(per_day);
        let (month, day_of_month) = month_of(day);
        Civil {
            month,
            day_of_month,
            is_last_of_month: month_of(day + 1).1 == 1,
            day,
            time: wall.rem_euclid(per_day),
        }
    }
}

/// The month and the day of the month, also for days that `chrono` does not have, such as an `infinity`.
fn month_of(day: i64) -> (i64, u32) {
    // Counted from March, so that the leap day is the last of a year: see "chrono-Compatible Low-Level Date
    // Algorithms" by Howard Hinnant.
    let from_march = day + 719_468;
    let (era, day) = (
        from_march.div_euclid(146_097),
        from_march.rem_euclid(146_097),
    );
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let day_of_month = day - (153 * month + 2) / 5 + 1;
    ((era * 400 + year) * 12 + month + 2, day_of_month as u32)
}

/// How often numbers occur. If there are very many different ones, only the common ones are kept, with a
/// count that is a little too low.
#[derive(Debug, Clone)]
pub struct Common {
    counts: HashMap<i64, u64, FixedState>,
    is_exact: bool,
}

/// Far more than the numbers that can each be a tenth of all.
const KEPT: usize = 4096;

impl Default for Common {
    fn default() -> Self {
        Common {
            counts: HashMap::default(),
            is_exact: true,
        }
    }
}

impl Common {
    pub fn add(&mut self, number: i64) {
        *self.counts.entry(number).or_default() += 1;
        if self.counts.len() > KEPT * 2 {
            self.shrink();
        }
    }

    /// Takes off as much of each as makes half of them go: that leaves all that are common.
    fn shrink(&mut self) {
        let mut counts: Vec<u64> = self.counts.values().copied().collect();
        let (_, &mut least, _) = counts.select_nth_unstable_by(KEPT, |a, b| b.cmp(a));
        self.counts.retain(|_, count| {
            *count = count.saturating_sub(least);
            *count > 0
        });
        self.is_exact = false;
    }

    pub fn merge(&mut self, other: Common) {
        self.is_exact &= other.is_exact;
        for (number, count) in other.counts {
            *self.counts.entry(number).or_default() += count;
        }
        if self.counts.len() > KEPT * 2 {
            self.shrink();
        }
    }

    /// The most common, and the smallest of those that are as common, with its count.
    pub fn most(&self) -> Option<(i64, u64)> {
        self.top(1).first().copied()
    }

    pub fn top(&self, most: usize) -> Vec<(i64, u64)> {
        let mut all: Vec<_> = self
            .counts
            .iter()
            .map(|(&number, &count)| (number, count))
            .collect();
        all.sort_unstable_by_key(|&(number, count)| (std::cmp::Reverse(count), number));
        all.truncate(most);
        all
    }
}

/// The ways to measure a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Measure {
    Months,
    Days,
    /// In the unit of the column.
    Time,
    /// The same, by the clock on the wall.
    Wall,
}

const MEASURES: [Measure; 4] = [Measure::Months, Measure::Days, Measure::Time, Measure::Wall];

/// A row, for the step to the next.
#[derive(Debug, Clone, Copy)]
pub struct Moment {
    pub time: i64,
    pub wall: i64,
    pub civil: Civil,
}

impl Moment {
    /// How long a step is, or None if it is no whole number of months or days.
    pub fn step(&self, next: &Moment, measure: Measure) -> Option<i64> {
        let (from, to) = (self.civil, next.civil);
        let is_same_clock = from.time == to.time;
        match measure {
            Measure::Months => {
                let smaller = if from.day_of_month < to.day_of_month {
                    from
                } else {
                    to
                };
                let is_same_day = from.day_of_month == to.day_of_month || smaller.is_last_of_month;
                Some(to.month - from.month)
                    .filter(|&months| is_same_clock && months > 0 && is_same_day)
            }
            Measure::Days => Some(to.day - from.day).filter(|&days| is_same_clock && days > 0),
            // Too long for a number: as long as can be.
            Measure::Time => Some(next.time.saturating_sub(self.time)),
            Measure::Wall => Some(next.wall.saturating_sub(self.wall)),
        }
    }
}

/// What is counted of the steps from each row of a series to the next.
#[derive(Debug, Clone, Default)]
pub struct Steps {
    pub count: u64,
    /// For each measure, the steps that it can tell, and how many those are.
    lengths: [Common; 4],
    known: [u64; 4],
    /// For the loose lengths below: steps of exactly one, and of a whole number.
    loose: [[u64; 2]; LOOSE.len()],
    jitter: [[u64; 2]; USUAL.len()],
}

/// One row in each year, quarter, month, week or day, whenever that is.
const LOOSE: [Rhythm; 5] = [
    Rhythm::Months(12),
    Rhythm::Months(3),
    Rhythm::Months(1),
    Rhythm::Days(7),
    Rhythm::Days(1),
];

/// For each length that could be the period, the steps that are a multiple.
pub type Multiples = BTreeMap<(Measure, i64), u64>;

impl Steps {
    pub fn add(&mut self, from: &Moment, to: &Moment, per_second: i64) {
        self.count += 1;
        for (at, &measure) in MEASURES.iter().enumerate() {
            if let Some(step) = from.step(to, measure) {
                self.lengths[at].add(step);
                self.known[at] += 1;
            }
        }
        let (months, days) = (
            to.civil.month - from.civil.month,
            to.civil.day - from.civil.day,
        );
        for (rhythm, [one, whole]) in LOOSE.iter().zip(&mut self.loose) {
            let (step, k) = match *rhythm {
                Rhythm::Months(k) => (months, k),
                Rhythm::Days(k) => (days, k),
                _ => unreachable!("only months and days"),
            };
            *one += u64::from(step == k);
            *whole += u64::from(step > 0 && step % k == 0);
        }
        let time = to.time.saturating_sub(from.time);
        for (seconds, [one, whole]) in USUAL.iter().zip(&mut self.jitter) {
            let k = seconds * per_second;
            let periods = time.saturating_add(k / 2) / k;
            *one += u64::from(periods == 1);
            let is_near = periods > 0 && (time - periods * k).abs() <= k / 10;
            *whole += u64::from(is_near);
        }
    }

    pub fn merge(&mut self, other: Steps) {
        self.count += other.count;
        for (at, more) in other.lengths.into_iter().enumerate() {
            self.lengths[at].merge(more);
            self.known[at] += other.known[at];
        }
        let ours = self.loose.iter_mut().chain(&mut self.jitter);
        for (all, more) in ours.zip(other.loose.iter().chain(&other.jitter)) {
            all[0] += more[0];
            all[1] += more[1];
        }
    }

    /// The most common steps in time.
    pub fn top(&self, most: usize) -> Vec<(i64, u64)> {
        self.lengths[Measure::Time as usize].top(most)
    }

    fn share(&self, part: f64) -> f64 {
        part * self.count as f64
    }

    /// The lengths to count the multiples of, if not all steps are known here.
    pub fn candidates(&self) -> Vec<(Measure, i64)> {
        // A count can be too low by the part that was taken off.
        let least = self.share(SEEN / 2.0);
        let all = MEASURES
            .iter()
            .zip(&self.lengths)
            .filter(|(_, steps)| !steps.is_exact);
        let common = all.flat_map(|(&measure, steps)| {
            let common = steps
                .counts
                .iter()
                .filter(move |&(&step, &count)| step > 0 && count as f64 >= least);
            common.map(move |(&step, _)| (measure, step))
        });
        let mut common: Vec<_> = common.collect();
        common.sort_unstable();
        common
    }

    /// The largest length that is itself common, and of which nearly all steps are multiples.
    fn pick(&self, measure: Measure, usual: &[i64], multiples: &Multiples) -> Option<i64> {
        let steps = &self.lengths[measure as usize];
        let mut common: Vec<i64> = steps.counts.iter().map(|(&step, _)| step).collect();
        common.retain(|&step| step > 0 && steps.counts[&step] as f64 >= self.share(SEEN));
        common.sort_unstable_by(|a, b| b.cmp(a));
        let is_whole = |&step: &i64| {
            let multiples = multiples.get(&(measure, step)).copied().unwrap_or_else(|| {
                let multiples = steps
                    .counts
                    .iter()
                    .filter(|&(&other, _)| other > 0 && other % step == 0);
                multiples.map(|(_, count)| count).sum()
            });
            (self.count >= FEWEST_UNUSUAL || usual.contains(&step))
                && multiples as f64 >= self.share(WHOLE)
        };
        common.into_iter().find(is_whole)
    }

    pub fn find(&self, multiples: &Multiples, per_second: i64) -> Option<Rhythm> {
        if self.count < FEWEST {
            return None;
        }
        let is_known = |measure: Measure| self.known[measure as usize] as f64 >= self.share(WHOLE);
        if is_known(Measure::Months)
            && let Some(months) = self.pick(Measure::Months, &[1, 3, 12], multiples)
        {
            return Some(Rhythm::Months(months));
        }
        if is_known(Measure::Days)
            && let Some(days) = self.pick(Measure::Days, &[1, 7], multiples)
        {
            return Some(Rhythm::Days(days));
        }
        let usual = USUAL.map(|seconds| seconds * per_second);
        for measure in [Measure::Time, Measure::Wall] {
            // Whole days were not regular, or they would have been found.
            if let Some(step) = self.pick(measure, &usual, multiples)
                && step % (DAY * per_second) != 0
            {
                return Some(Rhythm::Time(step));
            }
        }
        if self.count < FEWEST_LOOSE {
            return None;
        }
        for (rhythm, [one, whole]) in LOOSE.iter().zip(self.loose) {
            if one as f64 >= self.share(SEEN_LOOSELY) && whole as f64 >= self.share(WHOLE_LOOSELY) {
                return Some(*rhythm);
            }
        }
        for (step, [one, whole]) in usual.iter().zip(self.jitter).rev() {
            if one as f64 >= self.share(SEEN_LOOSELY) && whole as f64 >= self.share(WHOLE) {
                return Some(Rhythm::Time(*step));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use chrono::{Datelike, NaiveDate};

    use super::*;

    #[test]
    fn names_can_be_given_back() {
        for (name, rhythm) in [
            ("year", Rhythm::Months(12)),
            ("2 years", Rhythm::Months(24)),
            ("quarter", Rhythm::Months(3)),
            ("6 months", Rhythm::Months(6)),
            ("week", Rhythm::Days(7)),
            ("10 days", Rhythm::Days(10)),
            ("weekday", Rhythm::Weekdays),
            ("hour", Rhythm::Time(3_600_000)),
            ("15 minutes", Rhythm::Time(900_000)),
            ("90 seconds", Rhythm::Time(90_000)),
        ] {
            assert_eq!(Rhythm::parse(name, 1000), Some(rhythm), "{name}");
            assert_eq!(rhythm.name(1000), name);
        }
        assert_eq!(Rhythm::Time(250).name(1000), "250 milliseconds");
        assert_eq!(Rhythm::parse("2 quarters", 1), Some(Rhythm::Months(6)));
        assert_eq!(Rhythm::parse("1 day", 1), Rhythm::parse("1 days", 1));
        assert_eq!(Rhythm::parse("9999999999 hours", 1_000_000_000), None);
        for wrong in [
            "",
            "days",
            "0 days",
            "-1 days",
            "2 day",
            "D",
            "fortnight",
            "2 weekdays",
        ] {
            assert_eq!(Rhythm::parse(wrong, 1), None, "{wrong}");
        }
    }

    #[test]
    fn what_is_common_is_always_kept() {
        let mut steps = Common::default();
        for i in 0..200_000i64 {
            steps.add(if i % 10 == 0 { 7 } else { 1000 + i });
        }
        assert!(!steps.is_exact && steps.counts.len() <= 2 * KEPT);
        let (number, count) = steps.top(1)[0];
        assert!(number == 7 && (19_000..=20_000).contains(&count), "{count}");
        assert_eq!(steps.most().unwrap().0, 7);
    }

    #[test]
    fn a_moment_is_as_on_the_wall() {
        let civil = Civil::new(1_709_164_800 + 3600, 1); // 2024-02-29 01:00
        assert_eq!(
            (civil.day_of_month, civil.is_last_of_month, civil.time),
            (29, true, 3600)
        );
        assert_eq!(civil.month, 2024 * 12 + 1);
        // As chrono has them, and also far outside.
        for day in (-800_000..3_000_000).step_by(97) {
            let date = NaiveDate::default() + chrono::Duration::days(day);
            let civil = Civil::new(day * DAY, 1);
            let month = i64::from(date.year()) * 12 + i64::from(date.month0());
            assert_eq!(
                (civil.month, civil.day_of_month),
                (month, date.day()),
                "{date}"
            );
            assert_eq!(civil.is_last_of_month, date.succ_opt().unwrap().day() == 1);
        }
        assert!(Civil::new(i64::MAX, 1_000_000).month > 290_000 * 12);
        let before = Civil::new(-1, 1);
        assert_eq!(
            (before.day, before.time, before.day_of_month),
            (-1, DAY - 1, 31)
        );
    }
}
