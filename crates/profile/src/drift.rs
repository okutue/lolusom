//! What changed between two profiles of the same table: whether a load looks like the one
//! before it, without keeping the data of the one before.

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, StringArray};
use arrow::compute::kernels::cast_utils::Parser;
use arrow::datatypes::{DataType, Date32Type, Field, Schema};

use crate::forms::{Shape, form_of, loosely, outline_of};
use crate::written::{
    Counter, any_month, any_words, is_day, is_day_in_any_year, is_month, is_month_name,
    is_usual_year, whole_number, written, written_in_any_year,
};
use crate::{ColumnProfile, NumberStats, Profile};

/// How far things may move. `None` leaves a check out.
#[derive(Debug, Clone)]
pub struct Limits {
    /// The number of rows, as a share of what it was.
    pub rows: Option<f64>,
    /// The share of rows that are null, and of texts that are empty.
    pub nulls: Option<f64>,
    /// The share of the values that one common value has. Only for a column of which both
    /// profiles have every value in `top`; new values and those that are gone are then told too.
    pub values: Option<f64>,
    /// The number of distinct values, as a share of what it was.
    pub distinct: Option<f64>,
    /// The average, in standard deviations of before.
    pub mean: Option<f64>,
    /// The standard deviation, as a share of what it was.
    pub spread: Option<f64>,
    /// By how much all the numbers of a column were multiplied, as a share: 0.05 for 1.05 times.
    pub scale: Option<f64>,
}

/// With fewer rows than this on either side, chance alone moves the values too much to say
/// anything about how they are spread.
const FEW_ROWS: u64 = 30;

/// How many standard errors a difference must be to be more than chance.
const ERRORS: f64 = 3.0;

impl Default for Limits {
    fn default() -> Self {
        Limits {
            rows: Some(0.5),
            nulls: Some(0.05),
            values: Some(0.1),
            distinct: Some(0.5),
            mean: Some(0.5),
            spread: Some(0.5),
            scale: Some(0.05),
        }
    }
}

/// One thing that moved further than its limit.
#[derive(Debug, Clone, PartialEq)]
pub struct Drift {
    /// `None` if it is about the whole table.
    pub column: Option<String>,
    pub what: &'static str,
    pub before: String,
    pub after: String,
}

impl Drift {
    /// In words.
    pub fn message(&self) -> String {
        let (before, after) = (&self.before, &self.after);
        let what = match self.what {
            "column gone" | "column new" => {
                let column = self.column.as_deref().unwrap_or_default();
                return format!("{column}: {}", self.what);
            }
            // Not new, but on more rows.
            "form" if before.ends_with('%') => {
                let share = before.rsplit(' ').next().unwrap_or_default();
                return self.about(format!("written as {after}, was {share}"));
            }
            "form" => {
                return self.about(format!(
                    "written in a new way: {after}, was mostly {before}"
                ));
            }
            "value new" => return self.about(format!("new value {after}")),
            "scale" => return self.about(format!("all numbers are about {after} times as large")),
            "value gone" => return self.about(format!("no longer has {before}")),
            what => what,
        };
        self.about(format!("{what} was {before}, now {after}"))
    }

    fn about(&self, text: String) -> String {
        match &self.column {
            None => text,
            Some(column) => format!("{column}: {text}"),
        }
    }
}

/// What [`compare`] found.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Found {
    pub changes: Vec<Drift>,
    /// What could not be looked at, and in which columns: an older version made one of the profiles,
    /// and did not keep it.
    pub not_checked: Vec<(&'static str, Vec<String>)>,
}

/// What a [`Drift`] of a column can be about.
pub const CHECKS: [&str; 26] = [
    "column gone",
    "column new",
    "type",
    "key",
    "nulls",
    "blank",
    "not finite",
    "negative",
    "value share",
    "value new",
    "value gone",
    "form",
    "letters",
    "quotes",
    "spaces",
    "capitals",
    "small letters",
    "small first letters",
    "double spaces",
    "cut off",
    "length",
    "distinct",
    "smallest",
    "mean",
    "std",
    "scale",
];

/// Everything that moved further than its limit: first the table, then the columns in the order
/// of `after`, and last those that are gone. `ignore` has columns to leave out, and `ignore_checks`
/// one of the [`CHECKS`] for a column.
pub fn compare(
    before: &Profile,
    after: &Profile,
    limits: &Limits,
    ignore: &[String],
    ignore_checks: &[(String, String)],
) -> Found {
    let mut found = Vec::new();
    let mut not_checked: Vec<(&'static str, Vec<String>)> = Vec::new();
    let (had, has) = (before.rows as f64, after.rows as f64);
    // From 3 rows to 5 is chance. To none is not, and a tight limit is for a table that should not
    // change.
    let is_tight = limits.rows < Limits::default().rows;
    let by_chance = !is_tight && after.rows > 0 && (had - has).abs() <= ERRORS * (had + has).sqrt();
    if over(limits.rows, share(had, has)) && !by_chance {
        found.push(Drift {
            column: None,
            what: "rows",
            before: before.rows.to_string(),
            after: after.rows.to_string(),
        });
    }
    for column in after.columns.iter().filter(|c| !ignore.contains(&c.name)) {
        let mut add = |what, before: String, after: String| {
            let column = Some(column.name.clone());
            found.push(Drift {
                column,
                what,
                before,
                after,
            });
        };
        // Of two columns with one name, the second goes with the second.
        let same_name = |profile: &'_ Profile, name: &str| {
            let columns = profile.columns.iter().enumerate();
            let same = columns.filter(|(_, c)| c.name == name).map(|(i, _)| i);
            same.collect::<Vec<_>>()
        };
        let place = same_name(after, &column.name);
        let place = place
            .iter()
            .position(|&i| std::ptr::eq(&after.columns[i], column));
        let old = same_name(before, &column.name)
            .get(place.unwrap_or(0))
            .copied();
        let Some(old) = old.map(|i| &before.columns[i]) else {
            add("column new", String::new(), column.data_type.clone());
            continue;
        };
        // What folders are named after is of the load, not of the data.
        if old.from_folder || column.from_folder {
            continue;
        }
        if are_other_types(old, column) {
            add("type", old.data_type.clone(), column.data_type.clone());
        }
        // Without rows on one side, there is nothing to compare the values with.
        if old.rows > 0 && column.rows > 0 {
            compare_columns(old, column, limits, &mut add);
            let is_ignored = |what: &str| {
                let mut ignored = ignore_checks.iter();
                ignored.any(|(name, check)| *name == column.name && check == what)
            };
            for what in not_known(old, column, limits, &is_ignored) {
                match not_checked.iter_mut().find(|(known, _)| *known == what) {
                    Some((_, columns)) => columns.push(column.name.clone()),
                    None => not_checked.push((what, vec![column.name.clone()])),
                }
            }
        }
    }
    for old in before.columns.iter().filter(|c| !ignore.contains(&c.name)) {
        if after.column(&old.name).is_none() {
            found.push(Drift {
                column: Some(old.name.clone()),
                what: "column gone",
                before: old.data_type.clone(),
                after: String::new(),
            });
        }
    }
    let is_ignored = |drift: &Drift| {
        let mut ignored = ignore_checks.iter();
        ignored.any(|(column, what)| drift.column.as_ref() == Some(column) && drift.what == what)
    };
    found.retain(|drift| !is_ignored(drift));
    Found {
        changes: found,
        not_checked,
    }
}

/// What an older version did not keep in one of the profiles, and matters for this column.
fn not_known(
    before: &ColumnProfile,
    after: &ColumnProfile,
    limits: &Limits,
    is_ignored: &dyn Fn(&str) -> bool,
) -> impl Iterator<Item = &'static str> {
    // White space has no shape. Of a large column, a few texts may just not have been looked at.
    let is_missing = |c: &ColumnProfile| {
        let filled = c.rows - c.nulls;
        let texts = c.blank.map_or(0, |blank| filled.saturating_sub(blank));
        let is_text = kind_of(&c.data_type) == "text";
        let is_there = texts > 0 && (c.rows <= 10_000 || texts * 20 > c.rows);
        // Only what was asked for can be missed.
        let shape = c.shape.as_ref();
        let has = |is_kept: fn(&Shape) -> bool| shape.is_some_and(is_kept);
        let by_share = [
            ("letters", has(|shape| shape.letters.is_some())),
            ("quotes", has(|shape| shape.quoted.is_some())),
            ("form", has(|shape| shape.outlines.is_some())),
            (
                "small first letters",
                has(|shape| shape.small_first.is_some()),
            ),
            ("double spaces", has(|shape| shape.doubled.is_some())),
            ("spaces", shape.is_some()),
            ("capitals", shape.is_some()),
            ("small letters", shape.is_some()),
            ("cut off", shape.is_some()),
        ];
        let is_missed = |(what, is_kept): &(&str, bool)| !is_kept && !is_ignored(what);
        let by_share = limits.values.is_some() && by_share.iter().any(is_missed);
        let by_length = limits.mean.is_some() && is_missed(&("length", shape.is_some()));
        is_text && is_there && (by_share || by_length)
    };
    let is_text = [before, after]
        .iter()
        .all(|c| kind_of(&c.data_type) == "text");
    let texts = is_text && (is_missing(before) || is_missing(after));

    let has_some = |c: &ColumnProfile| c.not_finite.is_some_and(|n| n > 0);
    let numbers = [(before, after), (after, before)].iter().any(|(c, other)| {
        let is_old = is_number_type(c) && c.not_finite.is_none() && c.nulls < c.rows;
        (is_old && has_some(other)) || (has_some(c) && c.finite.is_none())
    });
    let found = [
        (texts, "how text is written"),
        (numbers, "NaN and infinite numbers"),
    ];
    found
        .into_iter()
        .filter(|(is, _)| *is)
        .map(|(_, what)| what)
}

/// What to say if a column that could be a key now has a null or a repeat: any matters, however few.
fn key_change(before: &ColumnProfile, after: &ColumnProfile) -> Option<(String, String)> {
    let others = after.finite.as_ref().map(|finite| &finite.without);
    let (before, after) = (&before.only_finite(), &after.only_finite());
    // A repeat also if a few ids were missing before.
    let was_unique = before.unique() == Some(true) && before.nulls * 20 <= before.rows;
    let repeats = after.repeated && !is_unique_by_chance(before, after);
    // A phone number can be missing on one of 50 rows, and just not have been on the 50 before.
    let as_many = after.nulls as f64 / after.rows as f64 * before.rows as f64;
    let nulls = match before.nulls > 0 || (before.rows < 1000 && as_many < 7.0) {
        true => 0,
        false => after.nulls,
    };
    if !was_unique || !looks_like_key(before) || (nulls == 0 && !repeats) {
        return None;
    }
    let count = |n: u64, name: &str| format!("{n} {name}{}", if n == 1 { "" } else { "s" });
    let mut why = Vec::new();
    if repeats {
        // Rows with an id that another row has already. An estimate is not good enough for that.
        let repeats = (after.rows - after.nulls).saturating_sub(after.distinct);
        why.push(match after.distinct_exact {
            true => count(repeats, "repeat"),
            false => "repeats".to_string(),
        });
    }
    if nulls > 0 {
        let or_other = match others {
            None => "",
            Some(others) if others.iter().all(|(name, _)| name == "NaN") => " or NaN",
            Some(_) => ", NaN or infinite",
        };
        why.push(count(nulls, "null") + or_other);
    }
    let why = format!("with {}", why.join(" and "));
    let had_none = if before.nulls == 0 {
        ", without nulls"
    } else {
        ""
    };
    Some((format!("unique{had_none}"), why))
}

fn compare_columns(
    before: &ColumnProfile,
    after: &ColumnProfile,
    limits: &Limits,
    add: &mut impl FnMut(&'static str, String, String),
) {
    if let Some((was, now)) = key_change(before, after) {
        add("key", was, now);
    }

    let mut shares = |what, a: f64, b: f64| {
        let few = [(a, before.rows), (b, after.rows)];
        if over(limits.nulls, (a - b).abs()) && !is_chance(few) {
            add(what, percent(a), percent(b));
        }
    };
    let empty = |c: &ColumnProfile| 1.0 - c.fill_rate();
    shares("nulls", empty(before), empty(after));
    if let (Some(a), Some(b)) = (before.blank, after.blank) {
        let a = a as f64 / before.rows as f64;
        shares("blank", a, b as f64 / after.rows as f64);
    }

    if let Some(b) = after.not_finite {
        // An older profile does not say.
        let a = before.not_finite.unwrap_or(b) as f64 / before.rows as f64;
        shares("not finite", a, b as f64 / after.rows as f64);
    }
    // With none at all before, see below. And where many are, they are as good as the others.
    if let (Some(a @ 1..), Some(b)) = (before.negative, after.negative)
        && a * 10 < before.rows
        && b > a
    {
        let a = a as f64 / before.rows as f64;
        shares("negative", a, b as f64 / after.rows as f64);
    }
    // And none at all, where so many were that it is no chance: the minus signs may be lost.
    if let (Some(a @ 1..), Some(0)) = (before.negative, after.negative)
        && limits.nulls.is_some()
        && after.nulls < after.rows
        && !is_moved_up(before, after)
    {
        let share = a as f64 / before.rows as f64;
        if share * (after.rows - after.nulls) as f64 >= 20.0
            && !is_chance([(share, before.rows), (0.0, after.rows)])
        {
            add("negative", percent(share), percent(0.0));
        }
    }

    let filled = |c: &ColumnProfile| c.rows - c.nulls;
    if filled(before) == 0 || filled(after) == 0 {
        return; // The nulls say it all.
    }
    let few_rows = filled(before).min(filled(after)) < FEW_ROWS;

    // NaN and infinity, in any column of numbers. The rest is about the other numbers.
    let others = after.finite.iter().flat_map(|finite| &finite.without);
    if let Some(limit) = limits.values.filter(|_| !few_rows) {
        for (value, now) in others {
            let without = before.finite.iter().flat_map(|finite| &finite.without);
            let then = without.filter(|(name, _)| name == value).map(|(_, n)| *n);
            // An older profile only has it if it was common.
            let known = before.top.iter().find(|(name, _)| name == value);
            let then = then.sum::<u64>().max(known.map_or(0, |(_, n)| *n));
            let then = then as f64 / filled(before) as f64;
            let now = *now as f64 / filled(after) as f64;
            let few = [(then, filled(before)), (now, filled(after))];
            if now - then > limit && !is_chance(few) {
                let name = |share| format!("{value:?} {}", percent(share));
                add("value share", name(then), name(now));
            }
        }
    }
    let (all_before, all_after) = (before, after);
    let (before, after) = (&before.only_finite(), &after.only_finite());
    let (had, has) = (filled(before), filled(after));

    // The profile has every value of a column with only a few.
    let complete = |c: &ColumnProfile| c.top_exact && c.top.len() as u64 == c.distinct;
    // An id, a date or a measurement has new values in every load.
    let is_category = |c: &ColumnProfile| {
        let kind = kind_of(&c.data_type);
        c.unique() != Some(true) && kind != "time" && !has_decimals(&c.data_type)
    };
    let had_some_far =
        are_all_dates(before) && (have_usual_years(before) || have_usual_years(after));
    let were_dates = are_dates_as_numbers(before)
        || (had_some_far && limits_of(before).is_some() && kind_of(&before.data_type) != "time");
    let are_dates = were_dates && are_still_dates_as_numbers(after);
    let were_written = are_written_dates(before)
        || (had_some_far && !is_number_type(before) && !counts_up(before));
    let are_written = !are_dates && were_written && are_still_written_dates(after);
    // The same number can be `10` in one type and `10.0` in another.
    let other_type = is_number_type(before) && before.data_type != after.data_type;
    let same = |a: &str, b: &str| {
        let number = |text: &str| text.parse::<f64>().ok();
        a == b || (other_type && number(a).is_some_and(|a| number(b) == Some(a)))
    };
    // Of a column with many values, one that is suddenly common, such as 0 or "N/A".
    let is_moment = |c: &ColumnProfile| kind_of(&c.data_type) == "time";
    let is_open = !(complete(before) && is_category(before)) && !few_rows && !is_moment(before);
    if let Some(limit) = limits.values.filter(|_| is_open)
        && !are_dates
        && !are_written
        && !are_stamps(before, after)
        && !moves_on(before, after)
    {
        // The most that a value can have been which is not among the most common.
        let rest = match before.top_exact {
            true => before.top.last().map_or(0, |(_, count)| *count),
            // By how these are estimated, any with a tenth of the rows would be there.
            false => 0,
        };
        for (value, now) in &after.top {
            let then = before.top.iter().find(|(known, _)| same(known, value));
            let then = then.map_or(rest, |(_, count)| *count) as f64 / had as f64;
            let now = *now as f64 / has as f64;
            // An estimate can be half too low.
            let most = if before.top_exact { then } else { 2.0 * then };
            if now - most > limit && !is_chance([(most, had), (now, has)]) {
                let name = |share| format!("{value:?} {}", percent(share));
                add("value share", name(then), name(now));
            }
        }
    }
    if let Some(limit) = limits.values.filter(|_| !few_rows)
        && let Some((value, now)) = stand_in_date(before, after)
        && now > limit
    {
        add(
            "value share",
            format!("{value:?} 0.0%"),
            format!("{value:?} {}", percent(now)),
        );
    }
    let is_known = stand_in_date(before, after).is_some_and(|(_, now)| over(limits.values, now));
    if let Some(limit) = limits
        .values
        .filter(|_| (are_dates || are_written) && !few_rows && !is_known)
        && let Some((value, then, now)) = stand_in_year(before, after)
        && (now - then).abs() > limit
        && !is_chance([(then, had), (now, has)])
    {
        let name = |share| format!("{value} {}", percent(share));
        add("value share", name(then), name(now));
    }
    // Ids are new in each load, but not the way they are written.
    let new_form = new_form(before, after).filter(|(_, share)| over(limits.values, *share));
    if let Some((form, now)) = new_form.as_ref().filter(|_| !few_rows) {
        let old = before.forms.iter().flatten().next();
        let old = old.map(|(form, _)| format!("{form:?}")).unwrap_or_default();
        add("form", old, format!("{form:?} ({})", percent(*now)));
    }
    // Neither does the way that names and other texts are written change. The values of a column
    // with only a few are looked at below.
    let is_listed = complete(before) && is_category(before);
    if !is_listed && new_form.is_none() && !few_rows && !are_dates {
        // The same name on many rows says as much as on one. And of many rows, a part was looked at.
        let sure = |c: &ColumnProfile, rows: u64| rows.min(c.distinct).min(10_000);
        shape_changes(before, after, (are_written, false), &sure, limits, add);
    }
    let is_told = is_category(before)
        && new_form.is_none()
        && is_category(after)
        && !are_new_ids(before, after)
        && !few_rows
        && !are_dates
        && !are_written
        && !are_stamps(before, after)
        && !moves_on(before, after);
    let is_number = before.numbers.is_some();
    if let Some(limit) = limits.values.filter(|_| is_told) {
        let is_new = std::cell::Cell::new(false);
        let mut add = |what, was, now| {
            is_new.set(true);
            add(what, was, now);
        };
        // Each of many values has its own chance to be there in only one of two loads.
        let enough = 7.0 + (before.distinct as f64 / 9.0).log2().max(0.0);
        let count = |c: &ColumnProfile, value: &str| {
            let found = c.top.iter().find(|(v, _)| same(v, value));
            found.map(|(_, count)| *count)
        };
        for (value, now) in after.top.iter().filter(|_| complete(before)) {
            let now = *now as f64 / has as f64;
            match count(before, value) {
                // What is rare can be there without ever having been seen: any number, and in a
                // small table any value.
                None if (is_number || had < 1000) && now * (had as f64) < enough => {}
                None => add(
                    "value new",
                    String::new(),
                    format!("{value:?} ({})", percent(now)),
                ),
                Some(then) if complete(after) => {
                    let then = then as f64 / had as f64;
                    if (then - now).abs() > limit && !is_chance([(then, had), (now, has)]) {
                        let name = |share| format!("{value:?} {}", percent(share));
                        add("value share", name(then), name(now));
                    }
                }
                Some(_) => {}
            }
        }
        for (value, then) in before.top.iter().filter(|_| complete(after)) {
            // Of a column with many values, one of which was common, only if it was here.
            // A rare value can be missing by chance: there must have been several to expect.
            let then = *then as f64 / had as f64;
            let is_rare = then * (has as f64) < enough;
            if complete(before) && count(after, value).is_none() && !is_rare {
                add(
                    "value gone",
                    format!("{value:?} ({})", percent(then)),
                    String::new(),
                );
            }
        }
        // Some of each of many values in capitals: each is rare, and all of them are not.
        if is_listed && !is_new.get() {
            let sure = |_: &ColumnProfile, rows: u64| rows.min(10_000);
            shape_changes(before, after, (false, true), &sure, limits, &mut add);
        }
    }

    // More rows have more different ids, and as many different countries: both are as before.
    let per_row = |c: &ColumnProfile| c.distinct as f64 / filled(c) as f64;
    let is_known = complete(before) && complete(after); // Told by value, above.
    let change = share(all_before.distinct as f64, all_after.distinct as f64);
    let change_per_row = share(per_row(all_before), per_row(all_after));
    // One late row can bring a second day, or a third order.
    let (a, b) = (all_before.distinct as f64, all_after.distinct as f64);
    let by_chance = (a - b).abs() <= ERRORS * (a + b).sqrt();
    if over(limits.distinct, change.min(change_per_row))
        && !by_chance
        && !few_rows
        && !(is_known && is_told)
    {
        let name = |c: &ColumnProfile| {
            let about = if c.distinct_exact { "" } else { "about " };
            format!("{about}{}", c.distinct)
        };
        add("distinct", name(all_before), name(all_after));
    }
    if had == 0 || has == 0 {
        return;
    }

    let (Some(old), Some(new)) = (&before.numbers, &after.numbers) else {
        return;
    };
    let is_below_zero = |c: &ColumnProfile| {
        let min = c.min.as_deref().and_then(|min| min.parse::<f64>().ok());
        min.map(|min| min < 0.0)
    };
    let is_news = match (before.negative, after.negative) {
        // As many as now would have shown before: a few refunds may just not have been there.
        (Some(0), Some(now)) => !few_rows && now as f64 / has as f64 * had as f64 >= 7.0,
        (Some(_), Some(_)) => false,
        // A profile of an older version does not say how many.
        _ => {
            had >= 300
                && is_below_zero(before) == Some(false)
                && is_below_zero(after) == Some(true)
                && after
                    .negative
                    .is_none_or(|now| now as f64 / has as f64 * had as f64 >= 7.0)
        }
    };
    if limits.mean.is_some() && is_news {
        let min = |c: &ColumnProfile| c.min.clone().unwrap_or_default();
        add("smallest", min(before), min(after));
    }
    if few_rows
        || are_dates
        || are_ids_in_a_row(before, after)
        || are_stamps(before, after)
        || moves_on(before, after)
        || is_nearly_constant(before, after)
        || is_nearly_constant(after, before)
    {
        return;
    }
    let chance = (1.0 / had as f64 + 1.0 / has as f64).sqrt();
    let moved = (new.mean - old.mean).abs();
    let spread = old.std.unwrap_or(0.0);
    let is_far = match limits.mean {
        None => false,
        // All values were the same: then any other average is news, but not a rounding error.
        Some(_) if spread == 0.0 => moved > 1e-9 * old.mean.abs().max(1e-300),
        Some(limit) => {
            let error = spread * chance;
            moved > limit * spread && moved > ERRORS * error
        }
    };
    if is_far {
        add("mean", number(old.mean), number(new.mean));
    }
    // A few large values among many small ones make the spread move by chance. How many there are
    // shows in how much wider it is than that of the middle half.
    let middle = (old.q75 - old.q25) / 1.35;
    let tail = (spread / middle).clamp(1.0, 30.0);
    let tail = if tail.is_nan() { 1.0 } else { tail };
    if let (Some(a), Some(b)) = (old.std, new.std)
        && over(limits.spread, share(a, b))
        && (b / a).ln().abs() > 5.0 * chance * tail
    {
        add("std", number(a), number(b));
    } else if let Some(limit) = limits.scale
        && !is_far
        && let Some(times) = factor(old, new, chance)
        && (times - 1.0).abs() > limit
    {
        add("scale", "1".to_string(), format!("{times:.2}"));
    }
}

fn limits_of(column: &ColumnProfile) -> Option<(f64, f64)> {
    let limit = |text: &Option<String>| text.as_deref()?.parse::<f64>().ok();
    Some((limit(&column.min)?, limit(&column.max)?))
}

/// The type of the values, if they are in a dictionary.
fn values_type(data_type: &str) -> &str {
    let inner = data_type.strip_prefix("Dictionary(");
    let inner = inner.and_then(|inner| inner.strip_suffix(')')?.split_once(", "));
    inner.map_or(data_type, |(_, values)| values)
}

/// What a type is for, whatever the size and the way it is stored.
fn kind_of(data_type: &str) -> &str {
    let numbers = ["Int", "UInt", "Float", "Decimal"];
    let data_type = values_type(data_type);
    let starts = |names: &[&str]| names.iter().any(|name| data_type.starts_with(name));
    if starts(&numbers) {
        "number"
    } else if starts(&["Utf8", "LargeUtf8"]) {
        "text"
    } else if starts(&["Date", "Timestamp"]) {
        "time"
    } else if starts(&["Binary", "LargeBinary", "FixedSizeBinary"]) {
        "binary"
    } else {
        data_type
    }
}

/// Whether two types are for other things. A load of a CSV file can have `10` where the next has
/// `12.5`, and each tool has its own type for text. Without any value, some tools say it is text.
fn are_other_types(a: &ColumnProfile, b: &ColumnProfile) -> bool {
    let is_unknown = |c: &ColumnProfile| {
        let kind = kind_of(&c.data_type);
        c.data_type == "Null" || (kind == "text" && c.nulls == c.rows)
    };
    !is_unknown(a) && !is_unknown(b) && kind_of(&a.data_type) != kind_of(&b.data_type)
}

fn is_number_type(column: &ColumnProfile) -> bool {
    kind_of(&column.data_type) == "number"
}

/// Whether numbers are whole, also if the type has room for decimals.
fn is_whole(column: &ColumnProfile) -> bool {
    let quarter = |n: f64| (n * 4.0).fract() == 0.0;
    is_number_type(column)
        && limits_of(column).is_some_and(|(min, max)| min.fract() == 0.0 && max.fract() == 0.0)
        && (values_type(&column.data_type).contains("Int")
            || (column.top.iter()).all(|(n, _)| n.parse::<f64>().is_ok_and(|n| n.fract() == 0.0))
                && (column.numbers.as_ref())
                    .is_none_or(|n| quarter(n.q25) && quarter(n.median) && quarter(n.q75)))
}

/// Whether numbers go on where the others stopped: ids given out one after the other, of which
/// each can be on several rows, week numbers, or a meter.
fn moves_on(before: &ColumnProfile, after: &ColumnProfile) -> bool {
    let (Some((from, to)), Some((next, last))) = (limits_of(before), limits_of(after)) else {
        return false;
    };
    let (Some(old), Some(new)) = (&before.numbers, &after.numbers) else {
        return false;
    };
    // From all below zero to none: that is no counter, but minus signs that are lost.
    if from < 0.0 && to <= 0.0 && next >= 0.0 {
        return false;
    }
    let near = |a: f64, b: f64, times: f64| a <= times * b && b <= times * a;
    let (wide, wide_now) = (to - from, last - next);
    let rows = |c: &ColumnProfile| (c.rows - c.nulls) as f64;
    if !(is_whole(before) && is_whole(after)) {
        // As close as the numbers are to each other: a shift would leave a gap or overlap.
        let gap = next - to;
        return gap >= 0.0 && gap <= 20.0 * wide / rows(before) && near(wide, wide_now, 1.5);
    }
    // Many different ones, most of them above all of the last load: a few can be late.
    let many = |c: &ColumnProfile| c.distinct as f64 >= rows(c) / 10.0;
    if many(before) && many(after) {
        return new.q25 > to && near(old.q75 - old.q25, new.q75 - new.q25, 5.0);
    }
    // Weeks or batches: the very next number.
    let gap = next - to;
    (gap == 1.0 || (gap > 0.0 && gap <= 3.0 && near(wide, wide_now, 1.5)))
        && (near(wide, wide_now, 1.5) || (wide - wide_now).abs() <= 2.0)
}

/// Whether all numbers are now above most of those before, as with a counter that began below zero.
fn is_moved_up(before: &ColumnProfile, after: &ColumnProfile) -> bool {
    moves_on(&before.only_finite(), &after.only_finite())
}

/// Whether whole numbers are ids without large gaps, all different. Their average goes up by itself.
fn are_ids_in_a_row(before: &ColumnProfile, after: &ColumnProfile) -> bool {
    let in_a_row = |c: &ColumnProfile| {
        let close = |(min, max): (f64, f64)| max - min < 20.0 * c.rows as f64;
        is_whole(c) && c.unique() != Some(false) && limits_of(c).is_some_and(close)
    };
    in_a_row(before) && in_a_row(after)
}

/// Whether nearly all rows have one value, and the few others can be there or not by chance.
fn is_nearly_constant(one: &ColumnProfile, other: &ColumnProfile) -> bool {
    let rows = |c: &ColumnProfile| (c.rows - c.nulls) as f64;
    let [(value, _)] = &one.top[..] else {
        return false;
    };
    let number = |text: &str| text.parse::<f64>().ok();
    let same = other.top.iter().find(|(v, _)| number(v) == number(value));
    let others = rows(other) - same.map_or(0.0, |(_, count)| *count as f64);
    one.distinct == 1 && others / rows(other) * rows(one) < 7.0
}

/// Whether texts such as `SO-10023` are ids: written the same way, and nearly all new.
fn are_new_ids(before: &ColumnProfile, after: &ColumnProfile) -> bool {
    /// The text with `#` for each part that has a digit.
    fn shape(text: &str) -> Option<String> {
        let mut shape = String::new();
        let mut has_digit = false;
        for part in text.split_inclusive(|c: char| !c.is_alphanumeric()) {
            let word = part.trim_end_matches(|c: char| !c.is_alphanumeric());
            let digits = word.contains(|c: char| c.is_ascii_digit());
            has_digit |= digits;
            shape.push_str(if digits { "#" } else { word });
            shape.push_str(&part[word.len()..]);
        }
        has_digit.then_some(shape)
    }
    if kind_of(&before.data_type) != "text" || kind_of(&after.data_type) != "text" {
        return false;
    }
    let shapes = |c: &ColumnProfile| {
        let shapes = c.top.iter().map(|(value, _)| shape(value));
        shapes.collect::<Option<BTreeSet<String>>>()
    };
    let (Some(old), Some(new)) = (shapes(before), shapes(after)) else {
        return false;
    };
    let known = |value: &str| before.top.iter().any(|(v, _)| v == value);
    let known = after.top.iter().filter(|(value, _)| known(value)).count();
    new.is_subset(&old) && known * 2 < after.top.len()
}

/// What changed in how texts look: with letters, with spaces around them, in capitals, cut off, or of
/// another length. `sure` is how many different ones the rows of a column count for.
fn shape_changes(
    before: &ColumnProfile,
    after: &ColumnProfile,
    (are_dates, is_listed): (bool, bool),
    sure: &dyn Fn(&ColumnProfile, u64) -> u64,
    limits: &Limits,
    add: &mut impl FnMut(&'static str, String, String),
) {
    let (Some(old), Some(new)) = (&before.shape, &after.shape) else {
        return;
    };
    let moved = |a: (u64, u64), b: (u64, u64)| {
        let share = |(some, all): (u64, u64)| some as f64 / all.max(1) as f64;
        let few = [(share(a), sure(before, a.1)), (share(b), sure(after, b.1))];
        let is_far = over(limits.values, (share(a) - share(b)).abs());
        (is_far && few[0].1.min(few[1].1) > 0 && !is_chance(few)).then(|| (share(a), share(b)))
    };
    let (rows, rows_now) = (old.rows(), new.rows());
    // Notes where prices were, as when two columns are swapped. An older profile only knows the letters
    // that can be capitals.
    let letters = match (old.letters, new.letters) {
        (Some(a), Some(b)) => (a, b),
        _ => (old.cased, new.cased),
    };
    if let Some((a, b)) = moved((letters.0, rows), (letters.1, rows_now)) {
        add("letters", percent(a), percent(b));
    }
    if let (Some(a), Some(b)) = (old.quoted, new.quoted)
        && let Some((a, b)) = moved((a, rows), (b, rows_now))
    {
        add("quotes", percent(a), percent(b));
    }
    let is_other_kind = moved((letters.0, rows), (letters.1, rows_now)).is_some()
        || matches!((old.quoted, new.quoted), (Some(a), Some(b))
            if moved((a, rows), (b, rows_now)).is_some());
    // One value that is on more or fewer rows, such as `N/A`, is told as that.
    let told = |text: &dyn Fn(&str) -> Option<String>| -> Vec<(String, u64, u64)> {
        let count = |c: &ColumnProfile, value: &str| {
            let found = c.top.iter().find(|(known, _)| known == value);
            found.map_or(0, |(_, count)| *count)
        };
        let share = |count: u64, c: &ColumnProfile| count as f64 / (c.rows - c.nulls) as f64;
        let values = after.top.iter().map(|(value, _)| value);
        let values = values.map(|value| (value, count(before, value), count(after, value)));
        let far = values
            .filter(|(_, was, now)| over(limits.values, share(*now, after) - share(*was, before)));
        far.filter_map(|(value, was, now)| Some((text(value)?, was, now)))
            .collect()
    };
    if is_other_kind {
        // Told above.
    } else if !are_dates
        && let Some((was, form, now)) = new_outline(old, new, &told(&outline_of), &moved)
    {
        add(
            "form",
            format!("{was:?}"),
            format!("{form:?} ({})", percent(now)),
        );
    } else {
        // Or some were written in that way already, and now more are.
        let forms = match (&before.forms, &after.forms) {
            (Some(was), Some(now)) if !are_dates && !is_listed => {
                let is_random = was.iter().any(|(form, _)| form.contains('*'));
                let are_months = has_months(before) && has_months(after);
                let told = told(&|value| Some(form_of(value).unwrap_or_default()));
                (!is_random && !are_months)
                    .then(|| more_of_a_form(was, now, &told, &str::to_string, &moved))
                    .flatten()
            }
            _ => None,
        };
        let outlines = || {
            let (was, now) = (old.outlines.as_ref()?, new.outlines.as_ref()?);
            // `31 févr. 2026` and `31 mars 2026` are written in the same way.
            let plain = |outline: &str| match are_dates {
                true => outline.replace("A.", "A"),
                false => outline.to_string(),
            };
            more_of_a_form(was, now, &told(&outline_of), &plain, &moved)
        };
        if let Some((form, was, now)) = forms.or_else(outlines) {
            let name = |share| format!("{form:?} {}", percent(share));
            add("form", name(was), name(now));
        }
    }
    let shares = [
        ("spaces", (old.spaced, rows), (new.spaced, rows_now)),
        ("capitals", (old.upper, old.cased), (new.upper, new.cased)),
        (
            "small letters",
            (old.lower, old.cased),
            (new.lower, new.cased),
        ),
    ];
    for (what, a, b) in shares {
        if let Some((a, b)) = moved(a, b) {
            add(what, percent(a), percent(b));
            if what == "capitals" {
                break; // The small letters are the other side of it.
            }
        }
    }

    let is_told = |(was, now): (u64, u64)| moved((was, old.cased), (now, new.cased)).is_some();
    let is_other_case = is_told((old.upper, new.upper)) || is_told((old.lower, new.lower));
    if let (Some(a), Some(b)) = (old.small_first, new.small_first)
        && !is_other_case
        && let Some((a, b)) = moved((a, old.cased), (b, new.cased))
        // Random ids start with any letter, so this moves more by chance than the others.
        && !is_chance_of(4.0, [(a, sure(before, old.cased)), (b, sure(after, new.cased))])
    {
        add("small first letters", percent(a), percent(b));
    }
    // Some tools write `Jan  1`.
    if !are_dates
        && let (Some(a), Some(b)) = (old.doubled, new.doubled)
        && let Some((a, b)) = moved((a, rows), (b, rows_now))
    {
        add("double spaces", percent(a), percent(b));
    }

    // Numbers in codes get longer by themselves, and so do the names of months.
    let is_code = |c: &ColumnProfile| {
        let forms = c.forms.iter().flatten();
        let codes = forms.filter(|(form, _)| !form.is_empty());
        codes.map(|(_, count)| *count).sum::<u64>() * 2 > c.rows - c.nulls
    };
    if are_dates {
        return;
    }
    let ((mean, spread), (mean_now, spread_now)) = (old.length(), new.length());
    let far = (mean_now - mean).abs();
    let are_codes = is_code(before) || is_code(after);
    if are_codes && (far < 3.0 || mean.max(mean_now) < 1.5 * mean.min(mean_now)) {
        return;
    }
    // Cut off: many of one length, and none of the longer ones that there were.
    let Some(&(longest, now)) = new.lengths.last() else {
        return;
    };
    let count = |is_wanted: &dyn Fn(u32) -> bool| {
        let them = old.lengths.iter().filter(|(length, _)| is_wanted(*length));
        them.map(|(_, count)| count).sum::<u64>()
    };
    let then = count(&|length| length == longest);
    let longer = count(&|length| length > longest) as f64 / rows as f64;
    if !are_codes
        && longer * sure(after, rows_now) as f64 >= 7.0
        && let Some((a, b)) = moved((then, rows), (now, rows_now))
        && b > a
    {
        let name = |share| format!("{longest} letters long {}", percent(share));
        add("cut off", name(a), name(b));
        return;
    }
    // A few very long ones can be there by chance, and then show in the spread of either.
    let spread = spread.max(spread_now);
    let chance = 1.0 / sure(before, rows) as f64 + 1.0 / sure(after, rows_now) as f64;
    if limits.mean.is_some_and(|limit| far > limit * spread)
        && far > ERRORS * spread * chance.sqrt()
        && far >= 0.5
    {
        add("length", format!("{mean:.1}"), format!("{mean_now:.1}"));
    }
}

/// Whether two parts of the rows, before and now, differ by more than the limit and than chance. Gives
/// the two shares.
type Moved<'a> = &'a dyn Fn((u64, u64), (u64, u64)) -> Option<(f64, f64)>;

/// How most texts were built before, the most common way that is new, and the share of all new ways. For
/// what [`new_form`] cannot tell: texts that have too many forms, as postcodes and addresses do.
fn new_outline(
    old: &Shape,
    new: &Shape,
    told: &[(String, u64, u64)],
    moved: Moved,
) -> Option<(String, String, f64)> {
    let (was, now) = (old.outlines.as_ref()?, new.outlines.as_ref()?);
    let (rows, rows_now) = (old.rows(), new.rows());
    let is_named = |(outline, _): &&(String, u64)| !outline.is_empty();
    let others = |all: &[(String, u64)]| {
        let others = all.iter().filter(|(outline, _)| outline.is_empty());
        others.map(|(_, count)| count).sum::<u64>()
    };
    let most = was.iter().find(is_named)?.0.clone();
    // One that is not among those kept was at most as common as the last of them.
    let last = was.iter().rfind(is_named).map_or(0, |(_, count)| *count);
    let rest = others(was).min(last);
    let (mut all, mut all_now) = (0, 0);
    let mut first: Option<(&String, u64, u64)> = None;
    for (outline, count) in now.iter().filter(is_named) {
        let same = told.iter().filter(|(other, ..)| other == outline);
        let count = count.saturating_sub(same.map(|(_, _, now)| now).sum());
        let known = was.iter().find(|(known, _)| known == outline);
        let then = known.map_or(0, |(_, count)| *count);
        // Not news if there were some already, and more than one by mistake.
        if then as f64 / rows as f64 * 10.0 >= count as f64 / rows_now as f64 {
            continue;
        }
        (all, all_now) = (all + then, all_now + count);
        if first.is_none_or(|(_, _, most)| count > most) {
            first = Some((outline, if known.is_some() { then } else { rest }, count));
        }
    }
    let (form, then, count) = first?;
    // As many texts as were there once have others in their place in the next load. Of a large column, a
    // text that was looked at counts for 16 or 128. And what is now among all others may be a known one.
    let is_expected = |(outline, count): &&(String, u64)| {
        let is_lost = || others(now) > 0 && now.iter().all(|(other, _)| other != outline);
        [1, 16, 128].contains(count) || is_lost()
    };
    let expected = was.iter().filter(is_named).filter(is_expected);
    let expected: u64 = expected.map(|(_, count)| count).sum();
    let all = (all + expected + others(was)).min(rows);
    let of_all = moved((all, rows), (all_now + others(now), rows_now)).filter(|(a, b)| b > a);
    let of_one = moved((then, rows), (count, rows_now)).filter(|(a, b)| b > a);
    let share = of_all.or(of_one)?.1;
    Some((most, form.clone(), share))
}

/// The way of writing that most of the rows went over to, of those that were there before, with its share
/// then and now. `told` has what is told already, with how many rows had it and have it, and `plain` tells
/// which ways are the same.
fn more_of_a_form(
    was: &[(String, u64)],
    now: &[(String, u64)],
    told: &[(String, u64, u64)],
    plain: &dyn Fn(&str) -> String,
    moved: Moved,
) -> Option<(String, f64, f64)> {
    let all = |forms: &[(String, u64)]| forms.iter().map(|(_, count)| count).sum::<u64>();
    let known: BTreeSet<String> = was.iter().map(|(form, _)| plain(form)).collect();
    let found = known.into_iter().filter(|form| !form.is_empty());
    let found = found.filter_map(|form| {
        let count = |forms: &[(String, u64)]| {
            let same = forms.iter().filter(|(other, _)| plain(other) == form);
            same.map(|(_, count)| count).sum::<u64>()
        };
        let same = || told.iter().filter(|(other, ..)| plain(other) == form);
        let (then, much) = (same().map(|t| t.1).sum(), same().map(|t| t.2).sum());
        let then = count(was).saturating_sub(then);
        let much = count(now).saturating_sub(much);
        let (a, b) = moved((then, all(was)), (much, all(now)))?;
        (b > a).then_some((form, a, b))
    });
    found.max_by(|a, b| (a.2 - a.1).total_cmp(&(b.2 - b.1)))
}

/// The most common way that codes are written and were not before, with the share of the rows that
/// all such ways have. `None` if there is none, or it can be chance.
fn new_form(before: &ColumnProfile, after: &ColumnProfile) -> Option<(String, f64)> {
    let (old, new) = (before.forms.as_ref()?, after.forms.as_ref()?);
    let rows = |forms: &[(String, u64)]| forms.iter().map(|(_, count)| *count).sum::<u64>() as f64;
    // Text in which a number can be anywhere has no form.
    let codes = old.iter().filter(|(form, _)| !form.is_empty());
    let codes: u64 = codes.map(|(_, count)| count).sum();
    if old.len() > 10 || (codes as f64) < 0.9 * rows(old) {
        return None;
    }
    let is_random = old.iter().any(|(form, _)| form.contains('*'));
    // The names of days and months are others each time.
    let are_months = has_months(before) && has_months(after);
    let are_dates = are_written_dates(before) && are_written_dates(after);
    let same = |a: &str, b: &str| {
        a == b
            || (is_random && loosely(a) == loosely(b))
            || (are_months && any_month(a) == any_month(b))
            || (are_dates && any_words(a) == any_words(b))
    };
    let is_new = |(form, _): &&(String, u64)| {
        !form.is_empty() && old.iter().all(|(known, _)| !same(known, form))
    };
    let found: Vec<_> = new.iter().filter(is_new).cloned().collect();
    let share = rows(&found) / rows(new);
    // As many as now would have shown before.
    (share * rows(old) >= 7.0).then(|| (found[0].0.clone(), share))
}

/// A date that stands for none, such as 1900-01-01 or 9999-12-31: long before or after all others,
/// and with which share of the rows.
fn stand_in_date(before: &ColumnProfile, after: &ColumnProfile) -> Option<(String, f64)> {
    if kind_of(&before.data_type) != "time" || kind_of(&after.data_type) != "time" {
        return None;
    }
    let day = |text: &Option<String>| Date32Type::parse(text.as_deref()?.get(..10)?);
    let (first, last) = (day(&before.min)?, day(&before.max)?);
    let far = (last - first).max(0) / 2 + 366;
    let share = |value: &String| {
        let count = after.top.iter().find(|(v, _)| v == value)?.1;
        Some(count as f64 / (after.rows - after.nulls) as f64)
    };
    let ends = [
        (&after.min, first - day(&after.min)? > far),
        (&after.max, day(&after.max)? - last > far),
    ];
    let far = ends.into_iter().filter(|(_, is_far)| *is_far);
    let found = far.filter_map(|(value, _)| Some((value.clone()?, share(value.as_ref()?)?)));
    found.max_by(|(_, a), (_, b)| a.total_cmp(b))
}

/// Whether a column can be a key by what is in it, and not only be without repeats by chance:
/// not amounts, names or times.
fn looks_like_key(column: &ColumnProfile) -> bool {
    let ends = [&column.min, &column.max];
    match kind_of(&column.data_type) {
        // An id is stored as `5.0` by some tools, if one other is missing.
        // Not `20260131081500`.
        "number" => is_whole(column) && !are_dates_and_times(column),
        "text" if are_written_dates(column) => are_written_days(column),
        "text" => {
            let has_digit = |text: &str| text.contains(|c: char| c.is_ascii_digit());
            ends.iter().all(|end| end.as_deref().is_some_and(has_digit))
        }
        // One row for each day, or nearly. Some tools have only times, and give a day midnight.
        "time" => {
            let day = |text: &Option<String>| {
                let (day, time) = text.as_deref()?.split_at_checked(10)?;
                let time = time.split(['+', '-']).next()?; // Without the time zone.
                let is_midnight = !time.contains(|c: char| ('1'..='9').contains(&c));
                Date32Type::parse(day).filter(|_| is_midnight)
            };
            let are_days = column
                .top
                .iter()
                .all(|(v, _)| day(&Some(v.clone())).is_some());
            matches!(ends.map(day), [Some(a), Some(b)]
                if are_days && i64::from(b - a) < 3 * column.rows as i64)
        }
        _ => false,
    }
}

/// Whether dates that are written as text have no time in them, and are for at least one in three days:
/// as real ones, only then can they be a key.
fn are_written_days(column: &ColumnProfile) -> bool {
    let is_midnight = |text: &str| written(text).is_none_or(|date| !date.has_time);
    let day = |text: &Option<String>| Date32Type::parse(text.as_deref()?.get(..10)?);
    let days = match (day(&column.min), day(&column.max)) {
        (Some(first), Some(last)) => i64::from(last - first),
        // Not in order as text, such as `31/01/2026`: by the years of some.
        _ => usual_years(column, written_year, |_| false).map_or(0, |(from, to)| (to - from) * 365),
    };
    column.top.iter().all(|(value, _)| is_midnight(value)) && days < 3 * column.rows as i64
}

/// Whether a column may only have been unique because there were few rows. Then a repeat is no news.
fn is_unique_by_chance(before: &ColumnProfile, after: &ColumnProfile) -> bool {
    let rows = |c: &ColumnProfile| (c.rows - c.nulls) as f64;
    let (had, has) = (rows(before), rows(after));
    // Every value as often as the others, and not once: rows that all came twice. One order with
    // two lines is not enough.
    let times = has / after.distinct as f64;
    let is_even = after.top.iter().all(|(_, count)| *count as f64 == times);
    if had >= 3.0 && after.distinct >= 3 && !after.top.is_empty() && after.top_exact && is_even {
        return false;
    }
    // The same values as before, on more rows: a table that is loaded as a whole.
    let same_values = |a: &ColumnProfile, b: &ColumnProfile| {
        let ends = match (limits_of(a), limits_of(b)) {
            (Some(a), Some(b)) => a == b, // `5` and `5.0` are the same.
            _ => (&a.min, &a.max) == (&b.min, &b.max),
        };
        a.distinct == b.distinct && ends
    };
    if had >= 10.0 && after.distinct_exact && same_values(before, after) {
        return false;
    }
    // An order can have one line in all of a small load, and two in the next, and two of a few
    // people the same age. That there were no repeats only says something if as many as now would
    // have shown. An estimate can be too low.
    let known = after.distinct as f64
        + if after.distinct_exact {
            0.0
        } else {
            0.03 * has
        };
    let repeats = (has - known).max(1.0);
    let share = had / has;
    let is_many = repeats * share * share.min(1.0) >= 7.0 || (had >= 10.0 && repeats * 2.0 >= has);
    before.rows < 1000 && !is_many
}

/// Whether this is a type for numbers with decimals, such as an amount. Those can all be different
/// by chance, but are no key. A decimal without any digits after the point can be an id.
fn has_decimals(data_type: &str) -> bool {
    let data_type = values_type(data_type);
    let whole = data_type.ends_with(", 0)");
    data_type.starts_with("Float") || (data_type.starts_with("Decimal") && !whole)
}

/// By how much all numbers were multiplied, if they were: then the average and each quartile
/// moved by the same factor. `None` if not, or if it can be chance.
fn factor(old: &NumberStats, new: &NumberStats, chance: f64) -> Option<f64> {
    if old.mean == 0.0 {
        return None;
    }
    let times = new.mean / old.mean;
    let shift = (times - 1.0).abs();
    let error = old.std? / old.mean.abs() * chance;
    if shift <= ERRORS * error {
        return None;
    }
    // If something was added to all numbers instead, they are as far apart as before.
    let spread = new.std? / old.std?;
    if (spread - 1.0).abs() < (spread - times).abs() {
        return None;
    }
    let quartiles = [
        (old.q25, new.q25),
        (old.median, new.median),
        (old.q75, new.q75),
    ];
    // Zero stays zero.
    if quartiles.iter().any(|(a, b)| *a == 0.0 && *b != 0.0) {
        return None;
    }
    let ratios: Vec<f64> = quartiles
        .iter()
        .filter(|(a, _)| *a != 0.0)
        .map(|(a, b)| b / a)
        .collect();
    let near = shift / 5.0 + error;
    let agree = ratios.iter().all(|ratio| (ratio - times).abs() <= near);
    (ratios.len() >= 2 && agree).then_some(times)
}

/// Whether two shares, each of so many rows, can differ this much by chance.
fn is_chance(shares: [(f64, u64); 2]) -> bool {
    is_chance_of(ERRORS, shares)
}

fn is_chance_of(errors: f64, [(a, had), (b, has)]: [(f64, u64); 2]) -> bool {
    let (had, has) = (had as f64, has as f64);
    let both = (a * had + b * has) / (had + has);
    let error = (both * (1.0 - both) * (1.0 / had + 1.0 / has)).sqrt();
    (a - b).abs() <= errors * error
}

/// Whether a column has marks of the load itself, such as a run id or the name of a file: one
/// value with a digit in it for the whole load, or only values with many digits.
fn are_stamps(before: &ColumnProfile, after: &ColumnProfile) -> bool {
    let digits = |value: &str| value.bytes().filter(u8::is_ascii_digit).count();
    let one = |c: &ColumnProfile| c.distinct == 1 && c.top.iter().all(|(v, _)| digits(v) > 0);
    let long = |c: &ColumnProfile| !c.top.is_empty() && c.top.iter().all(|(v, _)| digits(v) >= 6);
    let are_texts = !is_number_type(before) && !is_number_type(after);
    (one(before) && one(after)) || (are_texts && long(before) && long(after))
}

/// Whether nearly all of the most common values have the name of a month as in a date: with only a day,
/// a year or a time next to it, such as `31 Jan 2026` or `Jan-26`, or with a year behind it, such as
/// `INV-MAR-26-1234`. Not `MAR-123`.
fn has_months(column: &ColumnProfile) -> bool {
    let is_date = |text: &str| {
        let words = text.split(|c: char| !c.is_alphanumeric());
        let words: Vec<_> = words.filter(|word| !word.is_empty()).collect();
        let is_part = |word: &&str| match word.len() {
            1 | 2 => word.bytes().all(|b| b.is_ascii_digit()),
            4 => word.parse().is_ok_and(is_usual_year),
            _ => false,
        };
        let mut names = (0..words.len()).filter(|&i| is_month_name(words[i]));
        let (Some(name), None) = (names.next(), names.next()) else {
            return false;
        };
        let others = || (0..words.len()).filter(|&i| i != name).map(|i| words[i]);
        let is_year = |word: &&str| word.len() > 1 && is_part(word);
        words.get(name + 1).is_some_and(is_year)
            || (others().count() > 0 && others().all(|word| is_part(&word)))
    };
    let count = |top: &mut dyn Iterator<Item = &(String, u64)>| top.map(|(_, n)| n).sum::<u64>();
    let all = count(&mut column.top.iter());
    if all == 0 {
        let ends = [&column.min, &column.max];
        return ends.iter().all(|end| end.as_deref().is_some_and(is_date));
    }
    count(&mut column.top.iter().filter(|(value, _)| is_date(value))) * 10 >= all * 9
}

fn written_year(text: &str) -> Option<i64> {
    written(text).map(|date| date.year)
}

/// Whether a column that had written dates still has them, in any year: `0026-03-17` is a date there,
/// and would be an id elsewhere.
fn are_still_written_dates(column: &ColumnProfile) -> bool {
    let count = |top: &mut dyn Iterator<Item = &(String, u64)>| top.map(|(_, n)| n).sum::<u64>();
    let all = count(&mut column.top.iter());
    let dates = count(&mut (column.top.iter()).filter(|(v, _)| written_in_any_year(v).is_some()));
    are_written_dates(column)
        || ((are_all_dates(column) || (all > 0 && dates * 10 >= all * 9))
            && matches!(kind_of(&column.data_type), "text" | "time")
            && !counts_up(column))
}

/// Whether a column has dates that are written as text, or real ones: nearly all of its most common
/// values are, or of none is known how common it is, its smallest and largest.
fn are_written_dates(column: &ColumnProfile) -> bool {
    matches!(kind_of(&column.data_type), "text" | "time") && are_dates_and_times(column)
}

/// The same, for a column of any type.
fn are_dates_and_times(column: &ColumnProfile) -> bool {
    if counts_up(column) {
        return false;
    }
    let mut ends = [&column.min, &column.max].into_iter().flatten();
    // Year 1 can be order 1 as well.
    let is_end = |text: &String| written(text).is_some_and(|date| date.year >= 1700);
    let are_ends = ends.clone().count() == 2 && ends.all(is_end);
    let count = |top: &mut dyn Iterator<Item = &(String, u64)>| top.map(|(_, n)| n).sum::<u64>();
    let all = count(&mut column.top.iter());
    // If all are different, the most common ones are only the smallest.
    if !are_ends && (all == 0 || column.unique() == Some(true)) {
        return false;
    }
    let is_date = |text: &str| written(text).is_some();
    count(&mut column.top.iter().filter(|(value, _)| is_date(value))) * 10 >= all * 9
}

/// Whether what looks like dates with times, such as `202601310042`, is a date with a number that counts
/// up. So many times would not all be different by chance.
fn counts_up(column: &ColumnProfile) -> bool {
    let counter = |text: &String| Some((leading_day(text), written(text)?.counter?));
    let ends = [&column.min, &column.max].into_iter().flatten();
    let ends: Vec<_> = ends.filter_map(counter).collect();
    let [first, last] = ends[..] else {
        return false;
    };
    let top: Vec<_> = column.top.iter().map(|(value, _)| counter(value)).collect();
    let hours = top.iter().flatten().chain(&ends);
    let mut hours = hours.map(|(_, time)| (time.at, time.at * 24 / time.per_day));
    // Order 42 of each day would be at 00:00:42.
    if hours.clone().any(|(at, _)| at > 0) && hours.clone().all(|(_, hour)| hour == 0) {
        return true;
    }
    if column.unique() != Some(true) || first.1.is_rounded || last.1.is_rounded {
        return false;
    }
    // Orders 1001 to 1010 of each day.
    let hour = first.1.at * 24 / first.1.per_day;
    if top.len() >= 10 && hours.all(|(_, other)| other == hour) {
        return true;
    }
    // How many pairs of so many times would be the same. If it is 4.6, there are none in one of 100
    // loads.
    let is_too_many = |rows: u64, (from, a): (Option<i32>, Counter), (to, b)| match (from, to) {
        (Some(from), Some(to)) => {
            let b: Counter = b;
            let moments = i64::from(to - from) * b.per_day + b.at - a.at + 1;
            (rows as f64).powi(2) / (2.0 * moments.max(1) as f64) > 4.6
        }
        // Not in order as text, so there is no way to tell. Then better an alarm too many.
        _ => true,
    };
    if is_too_many(column.rows - column.nulls, first, last) {
        return true;
    }
    // Here the most common ones are the smallest, and ids are next to each other, at least up to
    // the next store in `20260131020001`.
    [top.len(), top.len() / 2].into_iter().any(|smallest| {
        matches!(top[..smallest], [Some(first), .., Some(last)]
            if is_too_many(smallest as u64, first, last))
    })
}

/// The day that a text starts with, as `2026-01-31` or `20260131`.
fn leading_day(text: &str) -> Option<i32> {
    let digits = |from: usize, to: usize| {
        let part = text.get(from..to)?;
        part.bytes().all(|b| b.is_ascii_digit()).then_some(part)
    };
    if let Some(day) = digits(0, 8) {
        return Date32Type::parse(&format!("{}-{}-{}", &day[..4], &day[4..6], &day[6..]));
    }
    Date32Type::parse(text.get(..10)?)
}

/// The years that most dates of a column are in, the first and the last, without those of the value
/// `but`: that is the one to look at, and it may be on most of the rows already.
fn usual_years(
    column: &ColumnProfile,
    year: impl Fn(&str) -> Option<i64>,
    but: impl Fn(&str) -> bool,
) -> Option<(i64, i64)> {
    let others = column.top.iter().filter(|(value, _)| !but(value));
    // The middle half of the different ones, without the few that stand for none.
    let mut years: Vec<_> = others.filter_map(|(value, _)| year(value)).collect();
    years.sort_unstable();
    let last = years.len().checked_sub(1);
    let middle = last.map(|last| [years[(last + 1) / 4], years[last - (last + 1) / 4]]);
    // If the most common ones are only some of all, the ends say more, unless they are among those.
    let has_more = column.distinct > column.top.len() as u64;
    let ends = [&column.min, &column.max].into_iter().flatten();
    let ends = ends.filter(|end| !but(end));
    let ends = ends.filter(|end| has_more && column.top.iter().all(|(value, _)| value != *end));
    let ends = ends.filter_map(|end| year(end));
    let ends = ends.filter(|year| (1901..=2100).contains(year));
    let years: Vec<_> = middle.into_iter().flatten().chain(ends).collect();
    Some((*years.iter().min()?, *years.iter().max()?))
}

/// Dates that are far from the others, whatever they are stored as: 0, -1, one date, or many in a year
/// that is far off. With their share before, as these can have been there already.
fn stand_in_year(before: &ColumnProfile, after: &ColumnProfile) -> Option<(String, f64, f64)> {
    let limit = |text: &Option<String>| whole_number(text.as_deref()?);
    let are_days = [before, after]
        .iter()
        .any(|c| limit(&c.max).is_some_and(is_day));
    let year = |n: i64| match n {
        n if is_day(n) => Some(n / 10_000),
        n if are_days && is_day_in_any_year(n) => Some(n / 10_000),
        n if is_month(n) => Some(n / 100),
        _ => None,
    };
    let year_of = |text: &str| {
        let written = written_in_any_year(text).map(|date| date.year);
        written.or_else(|| year(whole_number(text)?))
    };
    let share = |count: u64, c: &ColumnProfile| (count as f64 / (c.rows - c.nulls) as f64).min(1.0);
    let is_far = |year: i64, (from, to): (i64, i64), least: i64| {
        let far = (to - from + 1).max(least);
        year < from - far || year > to + far
    };
    // Whether the values that are `it`, all of this year, are far from the others.
    let is_odd_one = |year: i64, it: &dyn Fn(&str) -> bool, (then, now): (f64, f64), least| {
        let (was, is) = (
            usual_years(before, year_of, it),
            usual_years(after, year_of, it),
        );
        // If all dates were wrong, some are right now.
        let Some(usual) = was.or(is) else {
            return false;
        };
        // If all others stand for no date, this is the year of the real ones.
        let is_real = |year: i64| (1901..2099).contains(&year);
        let is_right = is_real(year) && !(is_real(usual.0) && is_real(usual.1));
        // The day of a whole load is gone in the next, and others came close to it.
        let is_next = now < then && is.is_some_and(|usual| !is_far(year, usual, least));
        is_far(year, usual, least) && !is_right && !is_next
    };
    let count = |c: &ColumnProfile, same: &dyn Fn(&str) -> bool| {
        let found = c.top.iter().find(|(value, _)| same(value));
        found.map(|(_, count)| *count)
    };
    // One that is not among the most common has at most as many rows as the last of them.
    let last = |c: &ColumnProfile| match c.distinct > c.top.len() as u64 {
        true => c.top.last().map_or(0, |(_, count)| *count),
        false => 0,
    };
    let values: BTreeSet<&String> = [after, before]
        .into_iter()
        .flat_map(|c| c.top.iter().map(|(value, _)| value))
        .collect();
    let one = values.into_iter().filter_map(|value| {
        // Any other text, such as `N/A`, is told on its own.
        let year = year_of(value).or_else(|| whole_number(value).map(|_| i64::MIN))?;
        let number = whole_number(value);
        let same = |v: &str| v == value || (number.is_some() && whole_number(v) == number);
        let then = count(before, &same).unwrap_or(0);
        let now = count(after, &same).unwrap_or_else(|| last(after).min(then));
        let shares = (share(then, before), share(now, after));
        is_odd_one(year, &same, shares, 0).then(|| (format!("{value:?}"), shares.0, shares.1))
    });
    // The day can be right and the year not, as in `0026-03-17`: then each is rare, and all of them
    // are not. An order of some years ago is just late.
    let of_year = |c: &ColumnProfile, wanted: i64| {
        let top = c.top.iter().filter(|(v, _)| year_of(v) == Some(wanted));
        let top: u64 = top.map(|(_, count)| count).sum();
        let all = c.years.iter().flatten().find(|(year, _)| *year == wanted);
        top.max(all.map_or(0, |(_, count)| *count))
    };
    let years = [before, after].into_iter().flat_map(|c| {
        let top = c.top.iter().filter_map(|(value, _)| year_of(value));
        top.chain(c.years.iter().flatten().map(|(year, _)| *year))
            .collect::<Vec<_>>()
    });
    let years: BTreeSet<i64> = years.collect();
    let many = years.into_iter().filter_map(|year| {
        let is_it = |value: &str| year_of(value) == Some(year);
        let is_odd = !(1700..=2999).contains(&year) && !is_usual_year(year);
        let (then, now) = (of_year(before, year), of_year(after, year));
        let shares = (share(then, before), share(now, after));
        is_odd_one(year, &is_it, shares, if is_odd { 0 } else { 40 })
            .then(|| (format!("year {year}"), shares.0, shares.1))
    });
    let more = |(_, then, now): &(String, f64, f64)| (now - then).abs();
    // If one year went up as much as another went down, the one with fewer rows is the odd one.
    let most = |a: &(String, f64, f64), b: &(String, f64, f64)| match (more(a) - more(b)).abs() {
        0.0..0.02 => (b.1 + b.2).total_cmp(&(a.1 + a.2)),
        _ => more(a).total_cmp(&more(b)),
    };
    let (one, many) = (one.max_by(most), many.max_by(most));
    // One date says more than its year, if that is all there is. Many rows are only counted about.
    match (one, many) {
        (Some(one), Some(many)) if more(&many) > 1.1 * more(&one) => Some(many),
        (one, many) => one.or(many),
    }
}

/// Whether a column has dates of which many are in a usual year, and others can be in any.
fn have_usual_years(column: &ColumnProfile) -> bool {
    let years = column.years.iter().flatten();
    let usual = years.filter(|(year, _)| (1700..=2999).contains(year));
    let usual: u64 = usual.map(|(_, count)| count).sum();
    // In a column that is made for dates, all are.
    let least = match kind_of(&column.data_type) {
        "time" => 0.0,
        _ => 0.3 * (column.rows - column.nulls) as f64,
    };
    are_all_dates(column) && usual as f64 >= least
}

/// Whether hardly any value is something else than a date, in any year.
fn are_all_dates(column: &ColumnProfile) -> bool {
    let dates: u64 = column.years.iter().flatten().map(|(_, count)| count).sum();
    dates as f64 >= 0.99 * (column.rows - column.nulls) as f64
}

/// Whether a column that had dates as numbers still has them: most are, in any year.
fn are_still_dates_as_numbers(column: &ColumnProfile) -> bool {
    let is_date = |text: &str| {
        whole_number(text).is_some_and(|n| is_day(n) || is_month(n) || is_day_in_any_year(n))
    };
    let count = |top: &mut dyn Iterator<Item = &(String, u64)>| top.map(|(_, n)| n).sum::<u64>();
    let dates = count(&mut column.top.iter().filter(|(value, _)| is_date(value)));
    are_dates_as_numbers(column)
        || are_all_dates(column)
        || (is_number_type(column) && dates > 0 && dates * 2 >= count(&mut column.top.iter()))
}

/// Whether whole numbers are dates, as 20260131 or 202601. Zero and -1 stand for no date.
fn are_dates_as_numbers(column: &ColumnProfile) -> bool {
    // `20260131.0` too, as some tools store it if one is missing.
    let limit = |text: &Option<String>| whole_number(text.as_deref()?);
    let (Some(min), Some(max)) = (limit(&column.min), limit(&column.max)) else {
        return false;
    };
    // The first day that SQL Server and .NET have, too.
    let is_none = [0, -1, 17_530_101, 10_101].contains(&min);
    (is_month(max) && (is_month(min) || is_none)) || (is_day(max) && (is_day(min) || is_none))
}

fn over(limit: Option<f64>, change: f64) -> bool {
    limit.is_some_and(|limit| change > limit)
}

/// How far `after` is from `before`, as a share of `before`.
fn share(before: f64, after: f64) -> f64 {
    if before == after {
        0.0
    } else if before == 0.0 {
        f64::INFINITY
    } else {
        ((after - before) / before).abs()
    }
}

fn percent(share: f64) -> String {
    let percent = share * 100.0;
    if percent > 0.0 && percent < 0.1 {
        "under 0.1%".to_string()
    } else {
        format!("{percent:.1}%")
    }
}

/// With 6 digits.
fn number(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return value.to_string();
    }
    let digits = 5 - value.abs().log10().floor() as i32;
    if (0..=15).contains(&digits) {
        let text = format!("{value:.*}", digits as usize);
        match text.contains('.') {
            true => text.trim_end_matches('0').trim_end_matches('.').to_string(),
            false => text,
        }
    } else {
        format!("{value:.5e}")
    }
}

/// The changes as a table: `column`, `what`, `before`, `after`.
pub fn to_record_batch(changes: &[Drift]) -> RecordBatch {
    let text = |get: fn(&Drift) -> Option<&str>| -> ArrayRef {
        Arc::new(changes.iter().map(get).collect::<StringArray>())
    };
    let field = |name, nullable| Field::new(name, DataType::Utf8, nullable);
    let schema = Schema::new(vec![
        field("column", true),
        field("what", false),
        field("before", false),
        field("after", false),
    ]);
    let columns = vec![
        text(|d| d.column.as_deref()),
        text(|d| Some(d.what)),
        text(|d| Some(&d.before)),
        text(|d| Some(&d.after)),
    ];
    RecordBatch::try_new(Arc::new(schema), columns).expect("columns match the schema")
}
