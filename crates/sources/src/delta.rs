//! Delta tables, read with Delta Kernel, the Delta project's own Rust library.
//!
//! A Delta table is a folder of Parquet files plus `_delta_log`, a log of which files make up
//! each version. The kernel reads the log, so we get exactly the rows of the latest version:
//! files that were removed by an update or delete are skipped, and deleted rows are masked.

use std::sync::Arc;

use arrow::array::{RecordBatch, RecordBatchIterator};
use arrow::datatypes::Schema;
use arrow::error::ArrowError;
use chrono::DateTime;
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use delta_kernel::engine::arrow_data::ArrowEngineData;
use delta_kernel::history_manager::error::{LogHistoryError, NearestTimestamp};
use delta_kernel::history_manager::{HistoryCommitType, get_earliest_commit, latest_version_as_of};
use delta_kernel::{Engine, KernelError, Snapshot};
use delta_kernel_default_engine::DefaultEngine;
use url::Url;

use crate::{BatchReader, SourceError, remote};

/// Which version of a Delta table to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum At {
    #[default]
    Latest,
    /// This version. The first is 0.
    Version(u64),
    /// This many versions before the latest.
    Back(u64),
    /// The version that was the latest at this time, in milliseconds since 1970, UTC.
    Time(i64),
}

/// One version of the Delta table whose folder is `url`, and what reads it.
fn snapshot(
    url: &Url,
    options: &[(String, String)],
    at: At,
) -> Result<(Arc<dyn Engine>, Arc<Snapshot>), SourceError> {
    // The kernel wants the table's folder with a trailing slash.
    let mut root = url.clone();
    if !root.path().ends_with('/') {
        root.set_path(&format!("{}/", root.path()));
    }

    let (store, _) = remote::store(&root, options)?;
    // The store has it, and errors say the address.
    let (root, _) = remote::without_password(&root);
    let engine: Arc<dyn Engine> = Arc::new(DefaultEngine::builder(store).build());
    let latest = || Snapshot::builder_for(root.as_str()).build(engine.as_ref());
    // `name` is how it was asked for.
    let one = |version: u64, name: String| -> Result<Arc<Snapshot>, SourceError> {
        let builder = Snapshot::builder_for(root.as_str()).at_version(version);
        let error = match builder.build(engine.as_ref()) {
            Ok(snapshot) => return Ok(snapshot),
            Err(error) => error,
        };
        // The kernel only says that it is missing, not that there never was one.
        let Ok(latest) = latest().map(|latest| latest.version()) else {
            return Err(error.into());
        };
        if version > latest {
            let message = format!("{name}, the latest is {latest}");
            return Err(SourceError::NoVersion(message));
        }
        // The log of a version is cleaned up some time after it was written.
        let log = root.join("_delta_log/").expect("a folder in a folder");
        let kind = HistoryCommitType::Recreatable;
        Err(
            match get_earliest_commit(engine.as_ref(), &log, None, kind) {
                Ok(first) if version < first => SourceError::NoVersion(format!(
                    "{name} any more: its log was cleaned up. The first is {first}, the latest is {latest}"
                )),
                _ => error.into(),
            },
        )
    };
    if let At::Version(version) = at {
        let snapshot = one(version, format!("version {version}"))?;
        return Ok((engine, snapshot));
    }
    let latest = latest()?;
    let last = latest.version();
    let (version, name) = match at {
        At::Latest | At::Version(_) => return Ok((engine, latest)),
        At::Back(back) => match last.checked_sub(back) {
            Some(version) => (
                version,
                format!("version {version} ({back} before the latest)"),
            ),
            None => {
                let message = format!("version {back} before the latest, which is {last}");
                return Err(SourceError::NoVersion(message));
            }
        },
        At::Time(time) => {
            let kind = HistoryCommitType::Recreatable;
            let version = match latest_version_as_of(&latest, engine.as_ref(), time, kind) {
                Ok(commit) => commit.version,
                Err(error) => return Err(before_the_first(&error).unwrap_or(error.into())),
            };
            (version, format!("version {version}"))
        }
    };
    if version == last {
        return Ok((engine, latest));
    }
    let snapshot = one(version, name)?;
    Ok((engine, snapshot))
}

/// The error for a time before that of the first version, with dates that people can read.
fn before_the_first(error: &KernelError) -> Option<SourceError> {
    let KernelError::LogHistory(error) = error else {
        return None;
    };
    let LogHistoryError::TimestampOutOfRange {
        timestamp,
        nearest_timestamp: NearestTimestamp::Earliest(first),
        ..
    } = error.as_ref()
    else {
        return None;
    };
    let date = |time: i64| Some(DateTime::from_timestamp_millis(time)?.format("%Y-%m-%d %H:%M:%S"));
    Some(SourceError::NoVersion(format!(
        "version of {} UTC or before: the first that can be read is of {}",
        date(*timestamp)?,
        date(*first)?
    )))
}

/// The number of the version that `at` stands for now.
pub(crate) fn version(url: &Url, options: &[(String, String)], at: At) -> Result<u64, SourceError> {
    Ok(snapshot(url, options, at)?.1.version())
}

/// The rows that the log says are in the files of the latest version. An error if it does not
/// say so for each file.
pub(crate) fn rows(url: &Url) -> Result<u64, SourceError> {
    let (engine, snapshot) = snapshot(url, &[], At::Latest)?;
    let scan = snapshot.scan_builder().build()?;
    let mut rows = Some(0);
    for files in scan.scan_metadata(engine.as_ref())? {
        rows = files?.visit_scan_files(rows, |rows, file| {
            *rows = rows.and_then(|sum| Some(sum + file.stats?.num_records));
        })?;
    }
    rows.ok_or_else(|| SourceError::NoFiles(crate::shown(url.as_str())))
}

/// Opens one version of the Delta table whose folder is `url`.
pub(crate) fn open(
    url: &Url,
    options: &[(String, String)],
    only: Option<&[String]>,
    at: At,
) -> Result<BatchReader, SourceError> {
    let (engine, snapshot) = snapshot(url, options, at)?;
    let table = snapshot.schema();
    let only = only.map(|only| {
        // Each once, even if asked for twice.
        let names = table.fields().map(|field| field.name());
        let there = names.filter(|name| only.contains(name));
        there.collect::<Vec<_>>()
    });
    // A scan of no columns at all cannot be made: then read them all.
    let only = only.filter(|only| !only.is_empty());
    let only = only.map(|only| table.project(&only)).transpose()?;
    let scan = snapshot.scan_builder().with_schema_opt(only).build()?;
    let schema: Schema = scan.logical_schema().as_ref().try_into_arrow()?;

    let batches = scan
        .execute(engine)?
        .map(|data| -> Result<RecordBatch, ArrowError> {
            let data = data.map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
            let data = ArrowEngineData::try_from_engine_data(data)
                .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
            Ok(data.record_batch().clone())
        });
    Ok(Box::new(RecordBatchIterator::new(
        batches,
        Arc::new(schema),
    )))
}
