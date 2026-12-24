use std::panic::catch_unwind;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, bail, ensure};
use chrono::NaiveDate;
use clap::{Parser, Subcommand};
use lolusom_keydiff::comparison::{
    self, CompareError, CompareOptions, Comparison, Limits, Reopen, Skipped,
};
use lolusom_keydiff::values::{DEFAULT_MAX_CHANGED, ValueOptions};
use lolusom_keydiff::vectors::{self, KeyedVectors, VectorStats};
use lolusom_keydiff::{Columns, DEFAULT_BUDGET, Diff, SideCounts, Window};
use lolusom_profile::key;
use lolusom_sources::{Api, BatchReader, StorageOptions, days, printable};

/// Compare a source and a target, and profile your data.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
    /// A cloud storage setting, such as aws_region=eu-west-1. Repeat for more. AWS_*, AZURE_*
    /// and GOOGLE_* environment variables are read too; prefer those for secrets.
    #[arg(long = "storage-option", value_name = "NAME=VALUE", value_parser = name_value, global = true)]
    storage_options: Vec<(String, String)>,
    /// The ODBC connection string for a source or target that is a query. It can hold a
    /// password, so the environment variable is safer than the option.
    #[arg(
        long,
        global = true,
        env = "LOLUSOM_CONNECTION",
        hide_env_values = true
    )]
    connection: Option<String>,
}

#[derive(Subcommand)]
enum Command {
    /// Compare the keys of a source and a target, and with --values the other columns too.
    ///
    /// Each is a CSV or Parquet file, a folder of them, or a Delta table: a local path or a
    /// URL (s3://, gs://, az://, abfss://, https://). Or it is a query on a database, written
    /// as "sql:SELECT ...", with --connection. Or it is a paged web API, written as
    /// api:orders.json, a file that says how to read it.
    Keydiff {
        /// Path or URL of the source, or sql:QUERY or api:FILE.
        source: String,
        /// Path or URL of the target, or sql:QUERY or api:FILE.
        target: String,
        /// A key column's name, the same in both. Repeat for a key of several columns:
        /// --key order_id --key line_no. Default: the first column.
        #[arg(long)]
        key: Vec<String>,
        /// A date, timestamp or text column, the same in both, to count results per day.
        #[arg(long)]
        date: Option<String>,
        /// Report only keys from this day on, as YYYY-MM-DD.
        #[arg(long, requires = "date")]
        since: Option<NaiveDate>,
        /// Report only keys up to and including this day, as YYYY-MM-DD.
        #[arg(long, requires = "date")]
        until: Option<NaiveDate>,
        /// Compare every column that both have, not only the keys.
        #[arg(long)]
        values: bool,
        /// Compare only this column besides the key. Repeat for more.
        #[arg(long = "value", value_name = "COLUMN", conflicts_with = "values")]
        value: Vec<String>,
        /// Leave this column out of --values, such as a load time. Repeat for more.
        #[arg(long, value_name = "COLUMN", requires = "values")]
        ignore: Vec<String>,
        /// How far apart numbers may be: 0.01 for all, or amount=0.01 for one column. Can be
        /// repeated.
        #[arg(long, value_name = "[COLUMN=]NUMBER", value_parser = tolerance)]
        tolerance: Vec<(Option<String>, f64)>,
        /// A column that has another name in the target. Use the source's name everywhere else.
        /// Can be repeated.
        #[arg(long, value_name = "SOURCE=TARGET", value_parser = name_value,
              conflicts_with = "skip_equal_days")]
        map: Vec<(String, String)>,
        /// How many changed rows to write out. All are counted.
        #[arg(long, value_name = "ROWS", default_value_t = DEFAULT_MAX_CHANGED)]
        max_changed: usize,
        /// For a sql: query, with --date: let the database count its rows per day first, and read
        /// only the days with another number of rows. The other side is a query too, or a file or
        /// Delta table, of which only the date is read to count. A day that has as many rows on
        /// both sides is taken to be the same. To compare values too, give a --day-total.
        #[arg(long, requires = "date")]
        skip_equal_days: bool,
        /// With --skip-equal-days: also add up this column of numbers per day, and read the days
        /// with another total. Repeat for more.
        #[arg(long, value_name = "COLUMN", requires = "skip_equal_days")]
        day_total: Vec<String>,
        /// End with exit code 1 if there is any difference, for use in a pipeline. An error
        /// is always 2.
        #[arg(long)]
        check: bool,
        /// Also write the result to this HTML file.
        #[arg(long, value_name = "FILE")]
        report: Option<PathBuf>,
        /// Memory for keys and values, in MiB. The rest goes to a temporary file, which is
        /// deleted at the end.
        #[arg(long, value_name = "MIB", default_value_t = 2 * DEFAULT_BUDGET >> 20)]
        memory: usize,
        /// The connection string for the target, if it is on another database than the source.
        #[arg(long, env = "LOLUSOM_TARGET_CONNECTION", hide_env_values = true)]
        target_connection: Option<String>,
        /// Folder for only_source.csv, only_target.csv, with --values changed.csv and, with
        /// --date, by_day.csv. Created if missing.
        #[arg(long, default_value = "keydiff-out")]
        out: PathBuf,
    },
    /// Compare the vectors, such as embeddings, of a source and a target by key.
    ///
    /// Without a target, only describe the source's vectors. Each is anything keydiff takes.
    Vectors {
        /// Path or URL of the source, or sql:QUERY or api:FILE.
        source: String,
        /// Path or URL of the target, or sql:QUERY or api:FILE.
        target: Option<String>,
        /// The column with the vectors, the same in both: lists of numbers, or text such as
        /// [0.1, 0.2].
        #[arg(long)]
        vector: String,
        /// A key column's name, the same in both. Repeat for a key of several columns.
        /// Default: the first column.
        #[arg(long)]
        key: Vec<String>,
        /// Vectors with a cosine similarity below this count as different.
        #[arg(long, default_value_t = 0.999)]
        threshold: f64,
        /// Memory for keys and vectors, in MiB. The rest goes to a temporary file.
        #[arg(long, value_name = "MIB", default_value_t = 2 * DEFAULT_BUDGET >> 20)]
        memory: usize,
        /// The connection string for the target, if it is on another database than the source.
        #[arg(long, env = "LOLUSOM_TARGET_CONNECTION", hide_env_values = true)]
        target_connection: Option<String>,
        /// Folder for only_source.csv, only_target.csv and different.csv. Created if missing.
        #[arg(long, default_value = "vectors-out")]
        out: PathBuf,
    },
    /// Report per-column statistics for one source.
    ///
    /// The source is a CSV or Parquet file, a folder of them, or a Delta table: a local path
    /// or a URL (s3://, gs://, az://, abfss://, https://). Or it is a query on a database,
    /// written as "sql:SELECT ...", with --connection. Or it is a paged web API, written as
    /// api:orders.json, a file that says how to read it.
    Profile {
        /// Path or URL of the source, or sql:QUERY or api:FILE.
        source: String,
        /// How many of the most common values to show per column.
        #[arg(long, default_value_t = 3)]
        top: usize,
        /// Look at only this column. Repeat for more. Default: all.
        #[arg(long)]
        column: Vec<String>,
        /// Count the distinct values of large columns too, instead of an estimate. Takes longer,
        /// and room on disk for temporary files.
        #[arg(long)]
        exact_distinct: bool,
    },
    /// Check whether a column, or several together, is a key: in every row, and never twice.
    ///
    /// Exact for any number of rows. The source is anything profile takes.
    CheckKey {
        /// Path or URL of the source, or sql:QUERY or api:FILE.
        source: String,
        /// The column. Repeat for a key of several columns.
        #[arg(long, required = true)]
        key: Vec<String>,
        /// End with exit code 1 if it is not a key. An error is always 2.
        #[arg(long)]
        check: bool,
        /// Memory in MiB. The rest goes to temporary files, which are deleted at the end.
        #[arg(long, value_name = "MIB", default_value_t = 1024)]
        memory: usize,
    },
}

fn main() -> ExitCode {
    // The libraries that read files can panic on a damaged one. That is said when it happens, and
    // is an error like any other to a pipeline, not the code 101 that Rust would give.
    match catch_unwind(run) {
        Ok(Ok(code)) => code,
        Ok(Err(error)) => {
            // Line by line, since each cause is on one of its own.
            let text = format!("{error:?}");
            let lines: Vec<String> = text.lines().map(printable).collect();
            eprintln!("Error: {}", lines.join("\n"));
            ExitCode::from(2)
        }
        Err(_) => {
            eprintln!("Error: the data cannot be read, and may be damaged");
            ExitCode::from(2)
        }
    }
}

fn run() -> anyhow::Result<ExitCode> {
    let cli = Cli::parse();
    let storage: StorageOptions = cli.storage_options.into_iter().collect();
    let place = |location, connection| Place {
        location,
        called: location,
        connection,
        storage: &storage,
        renamed: &[],
        days: None,
    };
    let connection = cli.connection.as_deref();
    match cli.command {
        Command::Keydiff {
            source,
            target,
            key,
            date,
            since,
            until,
            values,
            value,
            ignore,
            tolerance,
            map,
            max_changed,
            skip_equal_days,
            day_total,
            check,
            report,
            memory,
            target_connection,
            out,
        } => {
            let wanted = values || !value.is_empty();
            ensure!(
                wanted || tolerance.is_empty(),
                "--tolerance is for comparing values: add --values"
            );
            let mut options = ValueOptions {
                columns: value,
                ignore,
                ..Default::default()
            };
            for (column, number) in tolerance {
                match column {
                    Some(column) => drop(options.tolerances.insert(column, number)),
                    None => options.tolerance = number,
                }
            }
            let options = CompareOptions {
                columns: Columns { key, date },
                values: wanted.then_some(options),
                window: Window { since, until },
                budget: memory.saturating_mul(1 << 20),
                max_changed,
            };
            let source = place(&source, connection);
            let renamed: Vec<_> = map
                .into_iter()
                .map(|(ours, theirs)| (theirs, ours))
                .collect();
            let target = Place {
                renamed: &renamed,
                ..place(&target, target_connection.as_deref().or(connection))
            };
            let finish = Finish {
                out: &out,
                report: report.as_deref(),
                check,
            };
            if !skip_equal_days {
                return keydiff(source, target, &options, None, finish);
            }
            let (Some(a), Some(b)) = (source.table()?, target.table()?) else {
                bail!("--skip-equal-days cannot be used with an api:");
            };
            ensure!(
                source.query()?.is_some() || target.query()?.is_some(),
                "--skip-equal-days needs a sql: query on one side or both"
            );
            ensure!(
                options.values.is_none() || !day_total.is_empty(),
                "a day with as many rows can have other values: to compare values with \
                 --skip-equal-days, add --day-total COLUMN"
            );
            let date = options.columns.date.as_deref().expect("clap requires it");
            let days = days::skip_equal_days(a, b, date, &day_total).map_err(|(side, e)| {
                let place = if side == days::Side::Source {
                    source
                } else {
                    target
                };
                anyhow::Error::from(e).context(format!("reading {}", place.name()))
            })?;
            let skipped = Skipped {
                days: days.equal_days,
                rows: days.equal_rows,
                totals: day_total,
            };
            let (a, b) = (source.narrowed(days.source), target.narrowed(days.target));
            let source = Place {
                location: &a.0,
                days: a.1.as_ref(),
                ..source
            };
            let target = Place {
                location: &b.0,
                days: b.1.as_ref(),
                ..target
            };
            keydiff(source, target, &options, Some(skipped), finish)
        }
        Command::Vectors {
            source,
            target,
            vector,
            key,
            threshold,
            memory,
            target_connection,
            out,
        } => {
            let source = place(&source, connection);
            let Some(target) = target else {
                return profile_vectors(source, &vector).map(|()| ExitCode::SUCCESS);
            };
            let target = place(&target, target_connection.as_deref().or(connection));
            ensure!(
                (-1.0..=1.0).contains(&threshold),
                "--threshold must be from -1 to 1"
            );
            // Half for each side.
            let budget = memory.saturating_mul(1 << 20) / 2;
            let read = |place: Place| {
                vectors::collect_vectors(place.open()?, &key, &vector, budget)
                    .with_context(|| format!("reading {}", place.name()))
            };
            compare_vectors(source, target, read, threshold, &out).map(|()| ExitCode::SUCCESS)
        }
        Command::Profile {
            source,
            top,
            column,
            exact_distinct,
        } => profile(place(&source, connection), top, &column, exact_distinct)
            .map(|()| ExitCode::SUCCESS),
        Command::CheckKey {
            source,
            key,
            check,
            memory,
        } => check_key(place(&source, connection), &key, check, memory),
    }
}

/// Splits `name=value`, at the first `=` since values such as keys often contain more.
fn name_value(text: &str) -> Result<(String, String), String> {
    let (name, value) = text.split_once('=').ok_or("expected NAME=VALUE")?;
    Ok((name.to_string(), value.to_string()))
}

/// Splits `amount=0.01`. Without a name it is for every column.
fn tolerance(text: &str) -> Result<(Option<String>, f64), String> {
    let (column, number) = match text.rsplit_once('=') {
        Some((column, number)) => (Some(column.to_string()), number),
        None => (None, text),
    };
    match number.parse() {
        Ok(number) if number >= 0.0 => Ok((column, number)),
        _ => Err("expected a number of 0 or more, or COLUMN=NUMBER".to_string()),
    }
}

/// Where to read one side from.
#[derive(Clone, Copy)]
struct Place<'a> {
    location: &'a str,
    /// The location as it was given, also if another is read instead.
    called: &'a str,
    connection: Option<&'a str>,
    storage: &'a StorageOptions,
    /// Columns to give another name: the one there is, and the new one.
    renamed: &'a [(String, String)],
    /// Take only the rows of these days.
    days: Option<&'a days::Days>,
}

impl<'a> Place<'a> {
    /// What to call it where others can see it, such as in the report.
    fn name(&self) -> String {
        printable(&lolusom_sources::shown(self.called))
    }

    /// The query and the connection, if this is on a database.
    fn query(&self) -> anyhow::Result<Option<days::Query<'a>>> {
        let Some(sql) = self.location.strip_prefix("sql:") else {
            return Ok(None);
        };
        let connection = self
            .connection
            .context("a sql: query needs --connection, or LOLUSOM_CONNECTION")?;
        Ok(Some(days::Query { sql, connection }))
    }

    /// What can be counted per day: a query or a file.
    fn table(&self) -> anyhow::Result<Option<days::Table<'a>>> {
        if self.location.starts_with("api:") {
            return Ok(None);
        }
        Ok(Some(match self.query()? {
            Some(query) => days::Table::Query(query),
            None => days::Table::File {
                location: self.location,
                options: self.storage,
            },
        }))
    }

    /// The location for only some days, or the days to take from all rows.
    fn narrowed(&self, part: days::Part) -> (String, Option<days::Days>) {
        match part {
            days::Part::Query(query) => (format!("sql:{query}"), None),
            days::Part::Days(days) => (self.location.to_string(), Some(days)),
        }
    }

    fn is_local_file(&self) -> bool {
        let elsewhere = |prefix| self.location.starts_with(prefix);
        !["sql:", "api:"].iter().any(|p| elsewhere(*p)) && lolusom_sources::is_local(self.location)
    }

    fn open(&self) -> anyhow::Result<BatchReader> {
        self.open_only(None)
    }

    /// Needs no more than the columns in `only`, but may give more.
    fn open_only(&self, only: Option<&[String]>) -> anyhow::Result<BatchReader> {
        let location = self.location;
        if let Some(query) = self.query()? {
            lolusom_sources::open_sql(query.sql, query.connection)
        } else if let Some(file) = location.strip_prefix("api:") {
            let api = read_api(file).with_context(|| format!("reading {file}"))?;
            lolusom_sources::open_api(&api)
        } else {
            lolusom_sources::open_only(location, self.storage, only)
        }
        .and_then(|reader| match self.renamed {
            [] => Ok(reader),
            names => lolusom_sources::rename(reader, names),
        })
        .and_then(|reader| match self.days {
            None => Ok(reader),
            Some(days) => days.clone().of(reader),
        })
        .with_context(|| format!("opening {}", self.name()))
    }
}

/// Reads how to use an API from a JSON file. `${NAME}` in a header or parameter stands for that
/// environment variable, so that tokens need not be in the file.
fn read_api(file: &str) -> anyhow::Result<Api> {
    let mut api: Api = {
        let text = std::fs::read_to_string(file)?;
        // Windows tools may mark the file as UTF-8.
        serde_json::from_str(text.trim_start_matches('\u{feff}'))?
    };
    for value in api.headers.values_mut().chain(api.params.values_mut()) {
        *value = fill_in(value)?;
    }
    Ok(api)
}

fn fill_in(text: &str) -> anyhow::Result<String> {
    let mut filled = String::new();
    let mut rest = text;
    while let Some((before, after)) = rest.split_once("${") {
        let (name, after) = after.split_once('}').context("a ${ without its }")?;
        let value = std::env::var(name)
            .with_context(|| format!("environment variable {name} is not set"))?;
        filled.push_str(before);
        filled.push_str(&value);
        rest = after;
    }
    filled.push_str(rest);
    Ok(filled)
}

/// What to do with the result of a comparison.
struct Finish<'a> {
    out: &'a Path,
    report: Option<&'a Path>,
    check: bool,
}

fn keydiff(
    source: Place,
    target: Place,
    options: &CompareOptions,
    skipped: Option<Skipped>,
    Finish { out, report, check }: Finish,
) -> anyhow::Result<ExitCode> {
    if let (Some(since), Some(until)) = (options.window.since, options.window.until) {
        ensure!(since <= until, "--since {since} is after --until {until}");
    }
    let open_source = || source.open().map_err(|e| format!("{e:#}"));
    let open_target = || target.open().map_err(|e| format!("{e:#}"));
    let again: Option<(Reopen, Reopen)> =
        (source.is_local_file() && target.is_local_file()).then_some((&open_source, &open_target));
    let mut result =
        comparison::run(source.open()?, target.open()?, again, options).map_err(|e| match e {
            CompareError::Source(e) => {
                anyhow::Error::from(e).context(format!("reading {}", source.name()))
            }
            CompareError::Target(e) => {
                anyhow::Error::from(e).context(format!("reading {}", target.name()))
            }
            CompareError::Both(e) => e.into(),
        })?;
    result.skipped = skipped;
    let diff = &result.diff;

    describe("source", &source.name(), &result.source_keys, diff.source);
    describe("target", &target.name(), &result.target_keys, diff.target);

    if let Some(skipped) = result.skipped_text() {
        println!("{skipped}");
    }
    if let Some(undated) = result.undated_text() {
        println!("{undated}");
    }

    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let files =
        write_files(&result, out).with_context(|| format!("writing to {}", out.display()))?;

    println!();
    for (name, count, file) in files {
        println!("{name:<12} {count:>8}  -> {}", file.display());
    }
    println!("{:<12} {:>8}", "both:", diff.both);
    if diff.moved > 0 {
        println!("  with a different day on each side: {}", diff.moved);
    }
    if let Some(values) = &diff.values {
        let changed: Vec<_> = values.columns.iter().filter(|(_, n)| *n > 0).collect();
        for (column, count) in changed {
            println!("  other {}: {count}", printable(column));
        }
        if values.rows.len() < values.changed {
            println!("  changed.csv has the first {} rows", values.rows.len());
        }
        for (side, columns) in [
            ("source", &values.only_source),
            ("target", &values.only_target),
        ] {
            if !columns.is_empty() {
                println!(
                    "  not compared, only in the {side}: {}",
                    printable(&columns.join(", "))
                );
            }
        }
    }
    if options.columns.date.is_some() {
        println!(
            "per day:               -> {}",
            out.join("by_day.csv").display()
        );
        print_gaps(diff);
    }
    if let Some(path) = report {
        let title = format!("{} and {}", source.name(), target.name());
        std::fs::write(path, result.html_page(&title))
            .with_context(|| format!("writing {}", path.display()))?;
        println!();
        println!("report:                -> {}", path.display());
    }
    if !check {
        return Ok(ExitCode::SUCCESS);
    }
    let problems = result.problems(&Limits::default());
    println!();
    println!(
        "check: {}",
        if problems.is_empty() {
            "passed"
        } else {
            "failed"
        }
    );
    problems
        .iter()
        .for_each(|problem| println!("  {}", printable(problem)));
    Ok(ExitCode::from(u8::from(!problems.is_empty())))
}

/// Writes the CSV files, and says for each what is in it, how many, and where it is.
fn write_files(
    result: &Comparison,
    out: &Path,
) -> anyhow::Result<Vec<(&'static str, usize, PathBuf)>> {
    let (diff, date) = (&result.diff, result.date.as_deref());
    let mut files = Vec::new();
    for (name, file, keys, missing) in [
        (
            "only source:",
            "only_source.csv",
            &result.source_keys,
            &diff.only_source,
        ),
        (
            "only target:",
            "only_target.csv",
            &result.target_keys,
            &diff.only_target,
        ),
    ] {
        let path = out.join(file);
        lolusom_keydiff::write_missing(&path, keys, date, missing)?;
        files.push((name, missing.len(), path));
    }
    if let Some(values) = &diff.values {
        let path = out.join("changed.csv");
        lolusom_keydiff::write_changed(&path, &result.source_keys, date, values)?;
        files.push(("changed:", values.changed, path));
    } else {
        remove_old(&out.join("changed.csv"))?;
    }
    if !diff.by_day.is_empty() || date.is_some() {
        lolusom_keydiff::write_by_day(&out.join("by_day.csv"), diff)?;
    } else {
        remove_old(&out.join("by_day.csv"))?;
    }
    Ok(files)
}

/// Deletes what an earlier run wrote and this one does not, or it would seem to be of this one.
fn remove_old(file: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(file) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Prints the days that have missing keys, up to a screenful. by_day.csv has every day.
fn print_gaps(diff: &Diff) {
    const MAX: usize = 31;
    let gaps: Vec<[String; 5]> = diff
        .by_day
        .iter()
        .filter(|(_, n)| n.only_source + n.only_target + n.changed > 0)
        .map(|(day, n)| {
            [
                day.map_or("(no date)".to_string(), |d| d.to_string()),
                n.only_source.to_string(),
                n.only_target.to_string(),
                n.both.to_string(),
                diff.values
                    .as_ref()
                    .map_or(String::new(), |_| n.changed.to_string()),
            ]
        })
        .collect();
    println!();
    if gaps.is_empty() {
        println!("No days with gaps.");
        return;
    }
    println!("{} of {} days have gaps:", gaps.len(), diff.by_day.len());
    println!();
    let shown = &gaps[..gaps.len().min(MAX)];
    let changed = diff.values.as_ref().map_or("", |_| "changed");
    print_table(
        &["day", "only source", "only target", "both", changed],
        shown,
    );
    if gaps.len() > MAX {
        println!("... and {} more, in by_day.csv", gaps.len() - MAX);
    }
}

fn describe(side: &str, location: &str, keys: &[String], counts: SideCounts) {
    println!(
        "{side:<6}  {location}  key {}: {} rows, {} keys, {} duplicate, {} empty",
        keys.join(" + "),
        counts.rows,
        counts.keys,
        counts.duplicates,
        counts.empty,
    );
}

fn check_key(
    source: Place,
    columns: &[String],
    check: bool,
    memory: usize,
) -> anyhow::Result<ExitCode> {
    let name = source.name();
    let reader = lolusom_sources::pick(source.open_only(Some(columns))?, columns)
        .with_context(|| format!("reading {name}"))?;
    let found = key::check_key(reader, memory.saturating_mul(1 << 20))
        .with_context(|| format!("reading {name}"))?;
    println!(
        "{name}  key {}: {} rows, {} keys, {} duplicate, {} empty",
        columns.join(" + "),
        found.rows,
        found.keys,
        found.duplicates,
        found.empty
    );
    println!("{}", if found.is_key() { "a key" } else { "not a key" });
    Ok(ExitCode::from(u8::from(check && !found.is_key())))
}

fn profile(
    source: Place,
    top: usize,
    columns: &[String],
    exact_distinct: bool,
) -> anyhow::Result<()> {
    let reader = if columns.is_empty() {
        source.open()?
    } else {
        lolusom_sources::pick(source.open_only(Some(columns))?, columns)
            .with_context(|| format!("reading {}", source.name()))?
    };
    let local = source.is_local_file();
    let name = source.name();
    let source = source.location;
    let options = lolusom_profile::Options {
        top,
        rows: local.then(|| lolusom_sources::rows(source)).flatten(),
        exact_distinct: exact_distinct.then_some(512 << 20),
        ..Default::default()
    };
    let profile =
        lolusom_profile::profile(reader, &options).with_context(|| format!("reading {name}"))?;

    println!(
        "{name}: {} rows, {} columns",
        profile.rows,
        profile.columns.len()
    );
    println!();

    let header = [
        "column",
        "type",
        "fill",
        "blank",
        "distinct",
        "unique",
        "min",
        "max",
        "top values",
    ];
    let rows: Vec<[String; 9]> = profile
        .columns
        .iter()
        .map(|c| {
            [
                c.name.clone(),
                c.data_type.clone(),
                format!("{:.1}%", c.fill_rate() * 100.0),
                c.blank.map(|n| n.to_string()).unwrap_or_default(),
                // A ~ marks an estimate.
                if c.distinct_exact {
                    c.distinct.to_string()
                } else {
                    format!("~{}", c.distinct)
                },
                match c.unique() {
                    Some(true) => "yes",
                    Some(false) => "no",
                    None => "?",
                }
                .to_string(),
                short(c.min.as_deref().unwrap_or("")),
                short(c.max.as_deref().unwrap_or("")),
                c.top
                    .iter()
                    .map(|(value, count)| format!("{} ({count})", short(value)))
                    .collect::<Vec<_>>()
                    .join(", "),
            ]
        })
        .collect();
    print_table(&header, &rows);

    let header = ["numbers", "mean", "std", "25%", "median", "75%"];
    let rows: Vec<[String; 6]> = profile
        .columns
        .iter()
        .filter_map(|c| {
            let n = c.numbers?;
            // A ~ marks an estimate, as above.
            let quartile = |value| {
                let sign = if c.top_exact { "" } else { "~" };
                format!("{sign}{}", number(value))
            };
            Some([
                c.name.clone(),
                number(n.mean),
                n.std.map(number).unwrap_or_default(),
                quartile(n.q25),
                quartile(n.median),
                quartile(n.q75),
            ])
        })
        .collect();
    if !rows.is_empty() {
        println!();
        print_table(&header, &rows);
    }
    Ok(())
}

/// A number with up to four digits after the point, or more if it is small.
fn number(value: f64) -> String {
    if value != 0.0 && (value.abs() < 0.001 || value.abs() >= 1e15) {
        return format!("{value:.4e}");
    }
    let text = format!("{value:.4}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Cuts long values so the table stays readable.
fn short(value: &str) -> String {
    const MAX: usize = 24;
    if value.chars().count() > MAX {
        let cut: String = value.chars().take(MAX - 1).collect();
        format!("{cut}…")
    } else {
        value.to_string()
    }
}

/// Prints rows under a header, each column padded to its widest cell, up to 200 characters.
fn print_table<const N: usize>(header: &[&str; N], rows: &[[String; N]]) {
    let mut widths = header.map(|h| h.chars().count());
    let rows: Vec<_> = rows
        .iter()
        .map(|row| row.each_ref().map(|cell| printable(cell)))
        .collect();
    for row in &rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count().min(200));
        }
    }
    let line = |cells: Vec<&str>| {
        let padded: Vec<String> = cells
            .iter()
            .zip(widths)
            // Not with `{cell:<width$}`, which stops the program at a width above 65535.
            .map(|(cell, width)| {
                cell.to_string() + &" ".repeat(width.saturating_sub(cell.chars().count()))
            })
            .collect();
        println!("{}", padded.join("  ").trim_end());
    };
    line(header.to_vec());
    line(
        widths
            .iter()
            .map(|&w| "-".repeat(w))
            .collect::<Vec<_>>()
            .iter()
            .map(String::as_str)
            .collect(),
    );
    for row in &rows {
        line(row.iter().map(String::as_str).collect());
    }
}

fn profile_vectors(source: Place, vector: &str) -> anyhow::Result<()> {
    let (rows, stats) = vectors::profile_vectors(source.open()?, vector)
        .with_context(|| format!("reading {}", source.name()))?;
    println!("{}: {rows} rows", source.name());
    println!();
    print_vector_stats(&[("vectors", rows, &stats)]);
    Ok(())
}

fn compare_vectors(
    source: Place,
    target: Place,
    read: impl Fn(Place) -> anyhow::Result<KeyedVectors>,
    threshold: f64,
    out: &Path,
) -> anyhow::Result<()> {
    let (from, to) = (read(source)?, read(target)?);
    let diff = vectors::compare_vectors(&from, &to, threshold)?;

    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let path = |name: &str| out.join(name);
    vectors::write_keys(&path("only_source.csv"), &from.columns, &diff.only_source)
        .and_then(|()| {
            vectors::write_keys(&path("only_target.csv"), &to.columns, &diff.only_target)
        })
        .and_then(|()| {
            vectors::write_different(&path("different.csv"), &from.columns, &diff.different)
        })
        .with_context(|| format!("writing to {}", out.display()))?;

    print_vector_stats(&[
        ("source", from.rows, &from.stats),
        ("target", to.rows, &to.stats),
    ]);
    println!();
    let line = |name: &str, count: usize, file: &str| {
        println!("{name:<12} {count:>8}  -> {}", path(file).display());
    };
    line("only source:", diff.only_source.len(), "only_source.csv");
    line("only target:", diff.only_target.len(), "only_target.csv");
    line("different:", diff.different.len(), "different.csv");
    println!("{:<12} {:>8}", "both:", diff.both);
    println!("{:<12} {:>8}", "identical:", diff.identical);
    println!();
    let similarity = |value: Option<f64>| value.map_or("-".into(), |v| format!("{v:.4}"));
    println!(
        "average similarity:         {}",
        similarity(diff.mean_similarity)
    );
    println!(
        "similarity of the averages: {}",
        similarity(diff.centroid_similarity)
    );
    Ok(())
}

fn print_vector_stats(sides: &[(&str, usize, &VectorStats)]) {
    let rows: Vec<[String; 7]> = sides
        .iter()
        .map(|(name, rows, stats)| {
            let dimensions: Vec<String> = match stats.dimensions.len() {
                0 => vec!["-".into()],
                1 => stats.dimensions.keys().map(usize::to_string).collect(),
                _ => stats
                    .dimensions
                    .iter()
                    .map(|(dimensions, count)| format!("{dimensions} ({count})"))
                    .collect(),
            };
            [
                name.to_string(),
                rows.to_string(),
                dimensions.join(", "),
                stats.missing.to_string(),
                stats.zero.to_string(),
                stats.invalid.to_string(),
                stats.normalized.to_string(),
            ]
        })
        .collect();
    let header = [
        "",
        "rows",
        "dimensions",
        "missing",
        "zero",
        "invalid",
        "normalized",
    ];
    print_table(&header, &rows);
}
