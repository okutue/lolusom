//! A whole comparison in one call, and what to do with its result: check it, sum it up, put
//! it in one table, or write a report.

use std::collections::BTreeSet;
use std::fmt::Write;
use std::sync::Arc;

use arrow::array::{ArrayRef, Date32Array, LargeStringArray, RecordBatch, RecordBatchReader};
use arrow::compute::{CastOptions, cast, cast_with_options};
use arrow::datatypes::{DataType, Date32Type, Field, Schema};
use chrono::NaiveDate;

use crate::folders::{aligned, aligned_with};
use crate::key;
use crate::matching::{Look, Suspects, compare_by};
use crate::values::{self, DEFAULT_MAX_CHANGED, ValueDiff, ValueOptions};
use crate::{
    Columns, DEFAULT_BUDGET, Diff, Keep, Key, KeydiffError, Keys, Missing, Window, collect, compare,
};

/// Rows of each kind to list in a report. The table has them all.
const REPORT_ROWS: usize = 100;

/// Settings for [`run`].
#[derive(Debug, Clone)]
pub struct CompareOptions {
    pub columns: Columns,
    /// Compare the other columns too, not only the keys.
    pub values: Option<ValueOptions>,
    pub window: Window,
    /// Bytes to hold in memory, for both sides together.
    pub budget: usize,
    /// How many changed rows to keep in full. All are counted.
    pub max_changed: usize,
}

impl Default for CompareOptions {
    fn default() -> Self {
        CompareOptions {
            columns: Columns::default(),
            values: None,
            window: Window::default(),
            budget: 2 * DEFAULT_BUDGET,
            max_changed: DEFAULT_MAX_CHANGED,
        }
    }
}

/// Where something went wrong.
#[derive(Debug, thiserror::Error)]
pub enum CompareError {
    #[error("source: {0}")]
    Source(KeydiffError),
    #[error("target: {0}")]
    Target(KeydiffError),
    #[error(transparent)]
    Both(#[from] KeydiffError),
}

/// The result of [`run`].
#[derive(Debug)]
pub struct Comparison {
    pub diff: Diff,
    pub source_keys: Vec<String>,
    pub target_keys: Vec<String>,
    /// The types of the key columns in the source.
    key_types: Vec<DataType>,
    /// The date column, if there is one and it is not a part of the key.
    pub date: Option<String>,
    /// Days that were not read, because the databases have as many rows on each side, and the
    /// same totals if there are any.
    pub skipped: Option<Skipped>,
    window: Window,
    /// The date column was not to be compared, so another day is no difference.
    ignores_date: bool,
}

/// See [`Comparison::skipped`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skipped {
    pub days: usize,
    /// How many rows those days have, on each side.
    pub rows: usize,
    /// The columns that add up to the same on those days.
    pub totals: Vec<String>,
}

/// Opens a side once more, from the start. The error is in words.
pub type Reopen<'a> = &'a (dyn Fn() -> Result<Reader, String> + Sync);
pub type Reader = Box<dyn RecordBatchReader + Send>;

/// Reads both sides at the same time, and compares them.
///
/// Values take a lot of room, and nearly all of them are the same on both sides. If both sides
/// can be read `again`, the first time only a fingerprint of each row is kept, and the second
/// time only the rows that differ. If not, all the values are kept, in a temporary file if they
/// do not fit in memory. The data must not change between the two times.
pub fn run(
    source: Reader,
    target: Reader,
    again: Option<(Reopen, Reopen)>,
    options: &CompareOptions,
) -> Result<Comparison, CompareError> {
    let (ours, theirs) = (source.schema(), target.schema());
    let date = options.columns.date.as_deref();
    let (source, target) = aligned(source, target, date);
    let plan = match &options.values {
        None => values::Plan::default(),
        Some(wanted) => {
            let key = &options.columns.key;
            values::plan(&source.schema(), &target.schema(), key, wanted)?
        }
    };
    let again = again.filter(|_| options.values.is_some());
    let keep = match again {
        Some(_) => Keep::Fingerprint,
        None => Keep::Values,
    };
    let (source_keys, target_keys) = read(source, target, &plan, keep, options)?;
    let look = match again {
        Some(_) => Look::AtFingerprints,
        None => Look::AtValues(options.max_changed),
    };
    let (mut diff, suspects) = compare_by(&source_keys, &target_keys, options.window, look)?;
    // Only the names are needed from here on: make room for the second time.
    let Keys {
        columns: source_columns,
        date_column,
        ..
    } = source_keys;
    let target_columns = target_keys.columns;

    if let Some((source, target)) = again
        && suspects != Suspects::default()
    {
        let failed = |e| KeydiffError::ReadAgain(e);
        let source = source().map_err(|e| CompareError::Source(failed(e)))?;
        let target = target().map_err(|e| CompareError::Target(failed(e)))?;
        let source = aligned_with(source, &theirs, date);
        let target = aligned_with(target, &ours, date);
        let keep = match &suspects {
            Suspects::These(hashes) => Keep::ValuesOf(hashes),
            Suspects::TooMany => Keep::Values,
        };
        let (source, target) = read(source, target, &plan, keep, options)?;
        let found = compare(&source, &target, options.window, options.max_changed)?;
        let sizes = |diff: &Diff| [diff.source, diff.target].map(|side| (side.rows, side.empty));
        // With too many suspects, all keys were read again, and so counted again.
        let all_again = suspects == Suspects::TooMany;
        if sizes(&found) != sizes(&diff) || (all_again && found.both != diff.both) {
            let message = "the data changed while it was compared. Compare again";
            return Err(failed(message.to_string()).into());
        }
        diff.values = found.values;
        for (day, counts) in found.by_day {
            let same_day = diff.by_day.iter_mut().find(|(d, _)| *d == day);
            if let Some((_, total)) = same_day {
                total.changed = counts.changed;
            }
        }
    }
    if options.values.is_some() {
        // A table can have no other columns than its key.
        let values = diff.values.get_or_insert_default();
        values.only_source = plan.only_source;
        values.only_target = plan.only_target;
        values.from_folders = plan.from_folders;
    }
    let type_of = |name: &String| match ours.field_with_name(name) {
        Ok(field) => field.data_type().clone(),
        Err(_) => DataType::LargeUtf8,
    };
    let key_types = source_columns.iter().map(type_of).collect();
    let ignored = options.values.as_ref().map(|values| &values.ignore);
    let ignores_date = (options.columns.date.as_ref())
        .is_some_and(|date| ignored.is_some_and(|ignored| ignored.contains(date)));
    Ok(Comparison {
        diff,
        date: date_column.filter(|date| !source_columns.contains(date)),
        key_types,
        source_keys: source_columns,
        target_keys: target_columns,
        skipped: None,
        window: options.window,
        ignores_date,
    })
}

fn read(
    source: Reader,
    target: Reader,
    plan: &values::Plan,
    keep: Keep,
    options: &CompareOptions,
) -> Result<(Keys, Keys), CompareError> {
    // Half for each side.
    let budget = options.budget / 2;
    let collect = |reader| collect(reader, &options.columns, &plan.columns, keep, budget);
    std::thread::scope(|scope| {
        let source = scope.spawn(|| collect(source));
        let target = collect(target);
        let source = source.join();
        // If reading panicked, so do we, with the same message.
        let source = source.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        let source = source.map_err(CompareError::Source)?;
        Ok((source, target.map_err(CompareError::Target)?))
    })
}

/// A key, and its day in the source, or in the target if only that has it.
pub type Repair = (Key, Option<NaiveDate>);

/// See [`Comparison::repairs`].
#[derive(Debug, Clone, PartialEq)]
pub struct Repairs {
    /// The names of the key columns.
    pub key: Vec<String>,
    /// Keys that the target lacks.
    pub insert: Vec<Repair>,
    /// Keys whose other values differ, if those were compared.
    pub update: Vec<Repair>,
    /// Keys that only the target has.
    pub delete: Vec<Repair>,
    /// The days to load again, in order, with `None` for rows without a date last.
    pub days: Vec<Option<NaiveDate>>,
    /// The types of the key columns in the source.
    types: Vec<DataType>,
    has_days: bool,
}

impl Repairs {
    /// One row for each key: `action` (`insert`, `update` or `delete`), the key, and the `day`
    /// if there is a date column.
    pub fn to_record_batch(&self) -> RecordBatch {
        let actions = [
            ("insert", &self.insert),
            ("update", &self.update),
            ("delete", &self.delete),
        ];
        let rows: Vec<(&str, &Repair)> = actions
            .iter()
            .flat_map(|(action, keys)| keys.iter().map(|key| (*action, key)))
            .collect();
        let own = |name: &str| free_name(name, &self.key);
        let texts = |values: &mut dyn Iterator<Item = &str>| -> ArrayRef {
            Arc::new(LargeStringArray::from_iter_values(values))
        };
        let mut fields = vec![Field::new(own("action"), DataType::LargeUtf8, false)];
        let mut columns = vec![texts(&mut rows.iter().map(|(action, _)| *action))];
        for (i, name) in self.key.iter().enumerate() {
            let keys = texts(&mut rows.iter().map(|(_, (key, _))| key[i].as_str()));
            let keys = as_type(&keys, &self.types[i]).unwrap_or(keys);
            fields.push(Field::new(name, keys.data_type().clone(), false));
            columns.push(keys);
        }
        if self.has_days {
            let days = rows
                .iter()
                .map(|(_, (_, day))| day.map(Date32Type::from_naive_date));
            fields.push(Field::new(own("day"), DataType::Date32, true));
            columns.push(Arc::new(days.collect::<Date32Array>()));
        }
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
            .expect("columns match the schema")
    }
}

/// Keys in the type they have in the source, to join on. `None` if one would not be the same key.
fn as_type(keys: &ArrayRef, data_type: &DataType) -> Option<ArrayRef> {
    let strict = CastOptions {
        safe: false,
        ..Default::default()
    };
    let typed = match data_type {
        DataType::Dictionary(_, values) => return as_type(keys, values),
        // The text is in UTC.
        DataType::Timestamp(unit, Some(_)) => {
            let utc = DataType::Timestamp(*unit, Some("UTC".into()));
            cast(&cast_with_options(keys, &utc, &strict).ok()?, data_type)
        }
        other => cast_with_options(keys, other, &strict),
    };
    let typed = typed.ok()?;
    let again = cast(&key::text(&typed).ok()?, &DataType::LargeUtf8).ok()?;
    (again.to_data() == keys.to_data()).then_some(typed)
}

/// The names of our own columns give way to a key column with the same name.
fn free_name(name: &str, keys: &[String]) -> String {
    let mut name = name.to_string();
    while keys.contains(&name) {
        name.push('_');
    }
    name
}

/// How many of each kind of difference are acceptable. None, unless said otherwise.
#[derive(Debug, Clone, Copy, Default)]
pub struct Limits {
    pub only_source: usize,
    pub only_target: usize,
    pub changed: usize,
    /// Rows with a key that was seen before, on each side.
    pub duplicates: usize,
    /// Rows without a complete key, on each side.
    pub empty: usize,
}

impl Comparison {
    /// What is wrong, in words, one line for each. Empty if the two sides match.
    pub fn problems(&self, limits: &Limits) -> Vec<String> {
        let diff = &self.diff;
        let mut problems = Vec::new();
        let skipped_rows = self.skipped.as_ref().map_or(0, |skipped| skipped.rows);
        if diff.source.rows == 0 && diff.target.rows == 0 && skipped_rows == 0 {
            problems.push("both sides are empty, so nothing was compared".to_string());
        } else if self.is_window_empty() {
            let day = |day: chrono::NaiveDate| day.format("%Y-%m-%d");
            let days = match (self.window.since, self.window.until) {
                (Some(since), Some(until)) => format!("from {} until {}", day(since), day(until)),
                (Some(since), None) => format!("from {} on", day(since)),
                (None, Some(until)) => format!("until {}", day(until)),
                (None, None) => unreachable!("the window is not open"),
            };
            problems.push(format!("no rows {days}, so nothing was compared"));
        }
        for (missing, most, side) in [
            (&diff.only_source, limits.only_source, "source"),
            (&diff.only_target, limits.only_target, "target"),
        ] {
            if missing.len() > most {
                let count = plural(missing.len(), "key is", "keys are");
                let examples = examples(missing.iter().map(|m| &m.key), missing.len());
                problems.push(format!("{count} only in the {side}: {examples}"));
            }
        }
        if let Some(values) = &diff.values {
            if values.changed > limits.changed {
                let count = plural(values.changed, "row has", "rows have");
                let columns = changed_columns(values);
                problems.push(format!("{count} other values, in {columns}"));
            }
            let missing = values.only_source.iter();
            let missing: Vec<_> = missing
                .filter(|name| !values.from_folders.contains(name))
                .map(String::as_str)
                .collect();
            if !missing.is_empty() {
                let columns = missing.join(", ");
                problems.push(format!("columns only in the source: {columns}"));
            }
        }
        if diff.moved > limits.changed && self.date_at().is_none() && !self.ignores_date {
            let count = plural(diff.moved, "key has", "keys have");
            problems.push(format!("{count} another day in the target"));
        }
        let [ours, theirs] = diff.unmatched;
        for (side, counts) in [("source", ours), ("target", theirs)] {
            if counts.duplicates > limits.duplicates {
                let count = plural(counts.duplicates, "row repeats", "rows repeat");
                problems.push(format!("{side}: {count} a key"));
            }
            if counts.empty > limits.empty {
                let count = plural(counts.empty, "row has", "rows have");
                problems.push(format!("{side}: {count} no complete key"));
            }
        }
        problems
    }

    /// Whether there are rows, but none of the days that were asked for.
    fn is_window_empty(&self) -> bool {
        let diff = &self.diff;
        let found = !diff.by_day.is_empty();
        !self.window.is_open()
            && self.skipped.is_none()
            && diff.source.keys + diff.target.keys > 0
            && !found
    }

    /// Where the date column is among the compared ones, if it is.
    fn date_at(&self) -> Option<usize> {
        let date = self.date.as_ref()?;
        let columns = &self.diff.values.as_ref()?.columns;
        columns.iter().position(|(name, _)| name == date)
    }

    /// The result in a few lines of text.
    pub fn summary(&self) -> String {
        let diff = &self.diff;
        let mut text = String::new();
        let problems = self.problems(&Limits::default());
        if problems.is_empty() {
            line(&mut text, self.verdict());
            if let Some(values) = &diff.values
                && !values.only_target.is_empty()
            {
                let columns = values.only_target.join(", ");
                let new = format!("But the target has more columns, not compared: {columns}");
                line(&mut text, &new);
            }
        } else {
            line(&mut text, "The two sides differ:");
            for problem in &problems {
                line(&mut text, &format!("- {problem}"));
            }
        }
        line(&mut text, "");
        for (side, keys, n) in [
            ("source", &self.source_keys, diff.source),
            ("target", &self.target_keys, diff.target),
        ] {
            let key = keys.join(" + ");
            let (rows, distinct) = (plural(n.rows, "row", "rows"), plural(n.keys, "key", "keys"));
            line(&mut text, &format!("{side}: {rows}, {distinct} ({key})"));
        }
        if let Some(skipped) = self.skipped_text() {
            line(&mut text, &skipped);
        }
        if let Some(undated) = self.undated_text() {
            line(&mut text, &undated);
        }
        let both = plural(diff.both, "key", "keys");
        match &diff.values {
            None => line(&mut text, &format!("both:   {both}, values not compared")),
            Some(values) => {
                let same = diff.both.saturating_sub(values.changed);
                let changed = values.changed;
                line(
                    &mut text,
                    &format!("both:   {both}: {same} the same, {changed} changed"),
                );
                let columns: Vec<_> = values.columns.iter().map(|(n, _)| n.as_str()).collect();
                let columns = match columns.is_empty() {
                    true => "only the key, since there are no other columns".to_string(),
                    false => columns.join(", "),
                };
                line(&mut text, &format!("compared: {columns}"));
                if !values.from_folders.is_empty() {
                    let columns = values.from_folders.join(", ");
                    let found = format!("only in the names of the source's folders: {columns}");
                    line(&mut text, &found);
                }
                if !values.only_target.is_empty() && !problems.is_empty() {
                    let columns = values.only_target.join(", ");
                    line(&mut text, &format!("only in the target: {columns}"));
                }
            }
        }
        let days = self.days_that_differ();
        if !days.is_empty() {
            let shown: Vec<_> = days.iter().take(10).map(|day| day_name(*day)).collect();
            let more = more(days.len(), shown.len());
            line(
                &mut text,
                &format!(
                    "days that differ: {} of {}: {}{more}",
                    days.len(),
                    diff.by_day.len(),
                    shown.join(", ")
                ),
            );
        }
        text.truncate(text.trim_end().len());
        text
    }

    /// What was not looked at, in words.
    pub fn skipped_text(&self) -> Option<String> {
        self.skipped.as_ref().map(|skipped| {
            let days = plural(skipped.days, "day", "days");
            let rows = plural(skipped.rows, "row", "rows");
            let totals = match &skipped.totals[..] {
                [] => String::new(),
                totals => format!(" and equal totals of {}", totals.join(", ")),
            };
            format!("only counted, not read: {days} with equal counts{totals}, {rows} on each side")
        })
    }

    /// What was left out for having no date, in words.
    pub fn undated_text(&self) -> Option<String> {
        let undated = self.diff.undated;
        let mut parts = Vec::new();
        if undated.keys > 0 {
            let keys = plural(undated.keys, "key", "keys");
            parts.push(match undated.one_side {
                0 => keys,
                n => format!("{keys}, {n} of them only on one side"),
            });
        }
        if undated.empty > 0 {
            let rows = plural(undated.empty, "row", "rows");
            parts.push(format!("{rows} without a complete key"));
        }
        let parts = parts.join(", and ");
        (!parts.is_empty()).then(|| format!("not counted, without a date: {parts}"))
    }

    fn verdict(&self) -> &'static str {
        if let Some(skipped) = &self.skipped {
            if skipped.totals.is_empty() {
                "No difference found, but days with equal counts were not read."
            } else {
                "No difference found, but days with equal counts and totals were not read."
            }
        } else if self.diff.values.is_some() {
            "The two sides match."
        } else {
            "The keys of the two sides match. Their values were not compared."
        }
    }

    /// The days with a missing key or a changed row.
    pub fn days_that_differ(&self) -> Vec<Option<NaiveDate>> {
        let days = self.diff.by_day.iter();
        days.filter(|(_, n)| n.only_source + n.only_target + n.changed > 0)
            .map(|(day, _)| *day)
            .collect()
    }

    /// Every difference in one table: `status` (`only_source`, `only_target` or `changed`),
    /// the key, the day if there is a date column, and for each changed value its `column`
    /// and what it is in the `source` and the `target`.
    pub fn to_record_batch(&self) -> RecordBatch {
        // One line of the table: status, day, key, and the change if there is one.
        type Line<'a> = (
            &'static str,
            Option<NaiveDate>,
            &'a Key,
            Option<(&'a str, Option<&'a str>, Option<&'a str>)>,
        );
        let diff = &self.diff;
        let mut lines: Vec<Line> = Vec::new();
        let ours = diff.only_source.iter();
        lines.extend(ours.map(|m| ("only_source", m.day, &m.key, None)));
        let theirs = diff.only_target.iter();
        lines.extend(theirs.map(|m| ("only_target", m.day, &m.key, None)));
        if let Some(values) = &diff.values {
            for row in &values.rows {
                lines.extend(row.changes.iter().map(|c| {
                    let column = values.columns[c.column].0.as_str();
                    let change = (column, c.source.as_deref(), c.target.as_deref());
                    ("changed", row.day, &row.key, Some(change))
                }));
            }
        }

        let own = |name: &str| free_name(name, &self.source_keys);
        let text = |values: &mut dyn Iterator<Item = Option<&str>>| -> ArrayRef {
            Arc::new(values.collect::<LargeStringArray>())
        };
        let mut fields = vec![Field::new(own("status"), DataType::LargeUtf8, false)];
        let mut columns = vec![text(&mut lines.iter().map(|line| Some(line.0)))];
        for (i, name) in self.source_keys.iter().enumerate() {
            fields.push(Field::new(name, DataType::LargeUtf8, false));
            columns.push(text(&mut lines.iter().map(|line| Some(line.2[i].as_str()))));
        }
        if !diff.by_day.is_empty() || self.date.is_some() {
            let days = lines
                .iter()
                .map(|line| line.1.map(Date32Type::from_naive_date));
            fields.push(Field::new(own("day"), DataType::Date32, true));
            columns.push(Arc::new(days.collect::<Date32Array>()));
        }
        fields.push(Field::new(own("column"), DataType::LargeUtf8, true));
        columns.push(text(&mut lines.iter().map(|line| line.3.map(|c| c.0))));
        fields.push(Field::new(own("source"), DataType::LargeUtf8, true));
        columns.push(text(&mut lines.iter().map(|line| line.3.and_then(|c| c.1))));
        fields.push(Field::new(own("target"), DataType::LargeUtf8, true));
        columns.push(text(&mut lines.iter().map(|line| line.3.and_then(|c| c.2))));
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
            .expect("columns match the schema")
    }

    /// What to do to the target to make it like the source. An error, in words, if that is not
    /// all known. With `partial`, rows that repeat a key or have none are left out instead.
    pub fn repairs(&self, partial: bool) -> Result<Repairs, String> {
        let diff = &self.diff;
        let skipped_rows = self.skipped.as_ref().map_or(0, |skipped| skipped.rows);
        if diff.source.rows + diff.target.rows + skipped_rows == 0 {
            return Err("both sides are empty, so nothing was compared".to_string());
        }
        let mut not_known = Vec::new();
        let [ours, theirs] = diff.unmatched;
        for (side, counts) in [("source", ours), ("target", theirs)] {
            if counts.duplicates > 0 {
                let count = plural(counts.duplicates, "row repeats", "rows repeat");
                not_known.push(format!("{side}: {count} a key"));
            }
            if counts.empty > 0 {
                let count = plural(counts.empty, "row has", "rows have");
                not_known.push(format!("{side}: {count} no complete key"));
            }
        }
        if !partial && !not_known.is_empty() {
            return Err(format!(
                "these rows cannot be repaired by key, so the list would not be complete: {}. Load \
                 the table again, or use repairs(partial=True) for the other rows",
                not_known.join("; ")
            ));
        }
        if let Some(values) = &diff.values
            && !partial
        {
            let missing = values.only_source.iter();
            let missing: Vec<_> = missing
                .filter(|name| !values.from_folders.contains(name))
                .map(String::as_str)
                .collect();
            if !missing.is_empty() {
                return Err(format!(
                    "the target has no column {}, so its rows cannot be made right by key: add the \
                     column, name it in ignore, or use repairs(partial=True)",
                    missing.join(", ")
                ));
            }
        }
        if self.skipped.is_some() && !partial && diff.only_source.len() + diff.only_target.len() > 0
        {
            return Err(
                "days with equal counts were not read, and a key that seems to be missing may be \
                 there on such a day: compare without skip_equal_days, or use \
                 repairs(partial=True) for the list as it is"
                    .to_string(),
            );
        }
        let mut days = BTreeSet::new();
        let mut take = |missing: &[Missing]| -> Vec<Repair> {
            days.extend(missing.iter().map(|m| (m.day.is_none(), m.day)));
            missing.iter().map(|m| (m.key.clone(), m.day)).collect()
        };
        let insert = take(&diff.only_source);
        let delete = take(&diff.only_target);

        let date = self.date.as_deref();
        let values = diff.values.as_ref();
        if diff.moved > 0 && self.date_at().is_none() && !self.ignores_date {
            let rows = plural(diff.moved, "row has", "rows have");
            return Err(format!(
                "{rows} another day in the target, and which is not known: compare the values too, \
                 with the date column"
            ));
        }
        let mut update = Vec::new();
        if let Some(values) = values {
            if values.rows.len() < values.changed {
                return Err(format!(
                    "only {} of the {} changed rows were kept: raise max_changed",
                    values.rows.len(),
                    values.changed
                ));
            }
            for row in &values.rows {
                update.push((row.key.clone(), row.day));
                // If the target has the row on another day, that is wrong too.
                days.extend(row.days.map(|day| (day.is_none(), day)));
            }
        }
        // Without a date column, there are no days at all.
        let has_days = !diff.by_day.is_empty() || date.is_some();
        days.retain(|_| has_days);
        Ok(Repairs {
            key: self.source_keys.clone(),
            types: self.key_types.clone(),
            insert,
            update,
            delete,
            days: days.into_iter().map(|(_, day)| day).collect(),
            has_days,
        })
    }

    /// The result as a piece of HTML, with the first differences of each kind. Everything that
    /// comes from the data is escaped.
    pub fn html(&self) -> String {
        let diff = &self.diff;
        let problems = self.problems(&Limits::default());
        let mut out = String::from("<div class=\"lolusom\">");
        out.push_str(STYLE);
        if problems.is_empty() {
            element(&mut out, "p class=\"ok\"", self.verdict());
        } else {
            element(&mut out, "p class=\"bad\"", "The two sides differ");
            out.push_str("<ul>");
            problems.iter().for_each(|p| element(&mut out, "li", p));
            out.push_str("</ul>");
        }

        let mut rows = Vec::new();
        for (side, keys, n) in [
            ("source", &self.source_keys, diff.source),
            ("target", &self.target_keys, diff.target),
        ] {
            let counts = [n.rows, n.keys, n.duplicates, n.empty].map(|n| n.to_string());
            let mut row = vec![side.to_string(), keys.join(" + ")];
            row.extend(counts);
            rows.push(row);
        }
        let header = ["", "key", "rows", "distinct keys", "repeated", "no key"];
        table(&mut out, "Read", &header, &rows, rows.len());
        if let Some(skipped) = self.skipped_text() {
            element(&mut out, "p", &format!("Days {skipped}."));
        }
        if let Some(undated) = self.undated_text() {
            element(&mut out, "p", &format!("Rows {undated}."));
        }

        if let Some(values) = &diff.values {
            let rows: Vec<_> = values
                .columns
                .iter()
                .map(|(name, n)| vec![name.clone(), n.to_string()])
                .collect();
            table(
                &mut out,
                "Compared",
                &["column", "changed"],
                &rows,
                rows.len(),
            );
            if !values.only_target.is_empty() {
                let columns = values.only_target.join(", ");
                element(&mut out, "p", &format!("Only in the target: {columns}"));
            }
        }

        let days: Vec<_> = diff
            .by_day
            .iter()
            .filter(|(_, n)| n.only_source + n.only_target + n.changed > 0)
            .collect();
        let rows: Vec<_> = days
            .iter()
            .take(REPORT_ROWS)
            .map(|(day, n)| {
                let mut row = vec![day_name(*day)];
                let counts = [n.only_source, n.only_target, n.both, n.changed];
                row.extend(counts.map(|n| n.to_string()));
                row
            })
            .collect();
        let header = ["day", "only source", "only target", "both", "changed"];
        let header = &header[..if diff.values.is_some() { 5 } else { 4 }];
        table(&mut out, "Days that differ", header, &rows, days.len());

        for (title, missing) in [
            ("Only in the source", &diff.only_source),
            ("Only in the target", &diff.only_target),
        ] {
            let mut header: Vec<&str> = self.source_keys.iter().map(String::as_str).collect();
            header.extend(self.date.as_deref());
            let row = |m: &Missing| {
                let mut row = m.key.clone();
                row.extend(self.date.as_ref().map(|_| day_name(m.day)));
                row
            };
            let rows: Vec<_> = missing.iter().take(REPORT_ROWS).map(row).collect();
            table(&mut out, title, &header, &rows, missing.len());
        }
        if let Some(values) = &diff.values {
            let mut header: Vec<&str> = self.source_keys.iter().map(String::as_str).collect();
            header.extend(["column", "source", "target"]);
            let mut rows = Vec::new();
            for row in values.rows.iter().take(REPORT_ROWS) {
                for change in &row.changes {
                    let mut cells = row.key.clone();
                    cells.push(values.columns[change.column].0.clone());
                    cells.push(change.source.clone().unwrap_or_default());
                    cells.push(change.target.clone().unwrap_or_default());
                    rows.push(cells);
                }
            }
            let shown = values.rows.len().min(REPORT_ROWS);
            table(&mut out, "Changed", &header, &rows, rows.len());
            if values.changed > shown {
                let note = format!("The first {shown} of {} changed rows.", values.changed);
                element(&mut out, "p", &note);
            }
        }
        out.push_str("</div>");
        out
    }

    /// [`Comparison::html`] as a page of its own, that needs no other files.
    pub fn html_page(&self, title: &str) -> String {
        let mut out =
            String::from("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">");
        out.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">");
        element(&mut out, "title", title);
        out.push_str(
            "<style>body{font-family:system-ui,sans-serif;margin:2rem auto;max-width:60rem;padding:0 1rem}</style></head><body>",
        );
        element(&mut out, "h1", title);
        out.push_str(&self.html());
        out.push_str("</body></html>\n");
        out
    }
}

/// Only for what is inside our own `div`, since a notebook has other things on the page. The
/// colours follow those around it.
const STYLE: &str = "<style>\
.lolusom{font-family:system-ui,sans-serif;line-height:1.4}\
.lolusom .ok,.lolusom .bad{font-weight:600;border-left:.3rem solid;padding:.3rem .8rem}\
.lolusom .ok{border-color:#2e8b57}.lolusom .bad{border-color:#c0392b}\
.lolusom .scroll{overflow-x:auto}\
.lolusom table{border-collapse:collapse;font-size:.9rem}\
.lolusom caption{text-align:left;font-weight:600;padding:.8rem 0 .3rem}\
.lolusom th,.lolusom td{text-align:left;padding:.2rem .8rem .2rem 0;\
border-bottom:1px solid #8884;white-space:pre-wrap;overflow-wrap:anywhere}\
</style>";

/// `tag` can have attributes; its first word is the name.
fn element(out: &mut String, tag: &str, text: &str) {
    let name = tag.split(' ').next().expect("a tag has a name");
    write!(out, "<{tag}>").expect("writing to text works");
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    write!(out, "</{name}>").expect("writing to text works");
}

/// Nothing at all if there are no rows. `all` is how many there were before some were left out.
fn table(out: &mut String, title: &str, header: &[&str], rows: &[Vec<String>], all: usize) {
    if rows.is_empty() {
        return;
    }
    out.push_str("<div class=\"scroll\"><table>");
    let of = if all > rows.len() {
        format!("{title}: the first {} of {all}", rows.len())
    } else {
        title.to_string()
    };
    element(out, "caption", &of);
    out.push_str("<thead><tr>");
    header.iter().for_each(|name| element(out, "th", name));
    out.push_str("</tr></thead><tbody>");
    for row in rows {
        out.push_str("<tr>");
        row.iter().for_each(|cell| element(out, "td", cell));
        out.push_str("</tr>");
    }
    out.push_str("</tbody></table></div>");
}

fn line(text: &mut String, line: &str) {
    writeln!(text, "{line}").expect("writing to text works");
}

fn plural(count: usize, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

fn more(all: usize, shown: usize) -> String {
    if all > shown {
        format!(" and {} more", all - shown)
    } else {
        String::new()
    }
}

/// The first few keys.
fn examples<'a>(keys: impl Iterator<Item = &'a Key>, all: usize) -> String {
    let shown: Vec<_> = keys.take(3).map(|key| key.join(" + ")).collect();
    let more = more(all, shown.len());
    format!("{}{more}", shown.join(", "))
}

/// `amount (3), status (1)`, most changes first.
fn changed_columns(values: &ValueDiff) -> String {
    let mut columns: Vec<_> = values.columns.iter().filter(|(_, n)| *n > 0).collect();
    columns.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let shown = columns
        .iter()
        .take(5)
        .map(|(name, n)| format!("{name} ({n})"));
    let shown: Vec<_> = shown.collect();
    let more = more(columns.len(), shown.len());
    format!("{}{more}", shown.join(", "))
}

fn day_name(day: Option<NaiveDate>) -> String {
    day.map_or("(no date)".to_string(), |day| day.to_string())
}

#[cfg(test)]
mod tests {
    use arrow::array::{Array, AsArray, Int64Array, RecordBatchIterator, StringArray};

    use super::*;

    fn table_of(ids: &[i64], days: &[&str], notes: &[&str]) -> Reader {
        let columns: [(&str, ArrayRef); 3] = [
            ("status", Arc::new(Int64Array::from(ids.to_vec()))),
            ("day", Arc::new(StringArray::from(days.to_vec()))),
            ("note", Arc::new(StringArray::from(notes.to_vec()))),
        ];
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let schema = batch.schema();
        Box::new(RecordBatchIterator::new([Ok(batch)], schema))
    }

    fn compare_with(date: Option<&str>, values: bool) -> Comparison {
        let days = ["2026-01-01", "2026-01-02", "2026-01-02"];
        let source = || table_of(&[1, 2, 3], &days, &["a", "<b>", "c"]);
        let target = || table_of(&[2, 3, 3, 4], &["2026-01-02"; 4], &["b", "c", "c", "d"]);
        let options = CompareOptions {
            columns: Columns {
                date: date.map(str::to_string),
                ..Default::default()
            },
            values: values.then(ValueOptions::default),
            ..Default::default()
        };
        let once = run(source(), target(), None, &options).unwrap();
        let again: (Reopen, Reopen) = (&|| Ok(source()), &|| Ok(target()));
        let twice = run(source(), target(), Some(again), &options).unwrap();
        assert_eq!(once.diff, twice.diff);
        twice
    }

    #[test]
    fn data_that_changes_while_it_is_read_is_an_error() {
        let days = ["2026-01-01"; 3];
        let source = || table_of(&[1, 2], &days[..2], &["a", "b"]);
        let target = || table_of(&[1, 2], &days[..2], &["a", "c"]);
        let larger = || table_of(&[1, 2, 3], &days, &["a", "b", "c"]);
        let options = CompareOptions {
            values: Some(ValueOptions::default()),
            ..Default::default()
        };
        let again: (Reopen, Reopen) = (&|| Ok(larger()), &|| Ok(target()));
        let error = run(source(), target(), Some(again), &options).unwrap_err();
        assert!(error.to_string().contains("changed while"), "{error}");
    }

    #[test]
    fn problems_are_everything_past_the_limits() {
        let result = compare_with(None, true);
        assert_eq!(
            result.problems(&Limits::default()),
            [
                "1 key is only in the source: 1",
                "1 key is only in the target: 4",
                "1 row has other values, in note (1)",
                "target: 1 row repeats a key",
            ]
        );
        let limits = Limits {
            only_source: 1,
            only_target: 1,
            changed: 1,
            duplicates: 1,
            empty: 0,
        };
        assert_eq!(result.problems(&limits), [""; 0]);
    }

    #[test]
    fn nothing_against_nothing_is_not_a_match() {
        let nothing = || table_of(&[], &[], &[]);
        let mut result = run(nothing(), nothing(), None, &CompareOptions::default()).unwrap();
        assert!(result.problems(&Limits::default())[0].contains("both sides are empty"));
        // Unless there were rows, on days that did not need to be read.
        result.skipped = Some(Skipped {
            days: 2,
            rows: 9,
            totals: vec![],
        });
        assert_eq!(result.problems(&Limits::default()), [""; 0]);
        let summary = result.summary();
        assert!(
            summary.starts_with("No difference found, but days"),
            "{summary}"
        );
        assert!(summary.contains("2 days with equal counts, 9 rows on each side"));
        assert!(result.html().contains("2 days with equal counts"));
        result.skipped.as_mut().unwrap().totals = vec!["a".to_string(), "b".to_string()];
        let summary = result.summary();
        assert!(
            summary.contains("equal counts and equal totals of a, b, 9 rows on"),
            "{summary}"
        );
        assert!(summary.starts_with("No difference found, but days with equal counts and totals"));
    }

    #[test]
    fn one_table_has_every_difference() {
        let batch = compare_with(Some("day"), true).to_record_batch();
        let schema = batch.schema();
        let names: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        // The key column is called status here.
        assert_eq!(
            names,
            ["status_", "status", "day", "column", "source", "target"]
        );
        let text = |i: usize| -> Vec<_> {
            let column = batch.column(i).as_string::<i64>().iter();
            column.map(|v| v.unwrap_or("-").to_string()).collect()
        };
        assert_eq!(text(0), ["only_source", "only_target", "changed"]);
        assert_eq!(text(1), ["1", "4", "2"]);
        assert_eq!(text(3), ["-", "-", "note"]);
        assert_eq!((text(4)[2].as_str(), text(5)[2].as_str()), ("<b>", "b"));
        assert_eq!(batch.column(2).null_count(), 0);
        assert_eq!(compare_with(None, false).to_record_batch().num_columns(), 5);
    }

    #[test]
    fn summary_says_what_was_not_compared() {
        assert!(
            compare_with(None, false)
                .summary()
                .contains("values not compared")
        );
        let with_values = compare_with(Some("day"), true).summary();
        assert!(
            with_values.contains("both:   2 keys: 1 the same, 1 changed"),
            "{with_values}"
        );
        assert!(
            with_values.contains("days that differ: 2 of 2: 2026-01-01, 2026-01-02"),
            "{with_values}"
        );
        let same = || table_of(&[1], &["2026-01-01"], &["a"]);
        let keys = run(same(), same(), None, &CompareOptions::default()).unwrap();
        assert!(
            keys.summary()
                .starts_with("The keys of the two sides match. Their values were not")
        );
    }

    #[test]
    fn the_report_escapes_what_comes_from_the_data() {
        let page = compare_with(None, true).html_page("a < b");
        assert!(page.contains("<td>&lt;b&gt;</td>") && !page.contains("<b>"));
        assert!(page.contains("<title>a &lt; b</title>"));
    }
}
