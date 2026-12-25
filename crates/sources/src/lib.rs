//! Readers: each opens an input as a stream of Arrow record batches.
//!
//! The engines only see [`BatchReader`]s, so they never need to know where the data came from.
//!
//! [`open`] takes a location and picks the reader:
//!
//! | Location | Read as |
//! |---|---|
//! | `orders.csv`, `orders.parquet` | one file, by extension |
//! | a folder with a `_delta_log` folder in it | a Delta table |
//! | any other folder | all its `.csv` or `.parquet` files, as one stream |
//! | `s3://`, `gs://`, `az://`, `abfss://` | the same three cases, in cloud storage |
//! | `https://` | one file on a web server |
//!
//! [`open_sql`] reads the result of a query on a database, and [`open_api`] a paged web API.

mod api;
mod certificates;
mod columns;
mod csv;
pub mod days;
mod delta;
mod file_days;
mod folder;
mod local;
mod messy;
mod multi;
mod records;
mod remote;
mod runtime;
mod split;
#[cfg(feature = "sql")]
mod sql;

use std::collections::HashMap;
use std::io::{Read, Seek};
use std::path::Path;

use arrow::array::RecordBatchReader;
use arrow::error::ArrowError;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::reader::ChunkReader;
use parquet::schema::types::SchemaDescriptor;
use url::Url;

pub use api::{Api, open_api};
pub use columns::{pick, rename};
pub use delta::At;
pub use messy::{How, Messy};
#[cfg(feature = "sql")]
use sql::has_own_time_zone;
#[cfg(feature = "sql")]
pub use sql::open_sql;

/// Stands in for the real one in a build without the `sql` feature.
#[cfg(not(feature = "sql"))]
pub fn open_sql(_query: &str, _connection: &str) -> Result<BatchReader, SourceError> {
    Err(SourceError::Database(
        "this build of lolusom has no support for SQL queries: build it with the sql feature"
            .into(),
    ))
}

#[cfg(not(feature = "sql"))]
fn has_own_time_zone(query: &str, connection: &str) -> Result<bool, SourceError> {
    open_sql(query, connection).map(|_| false)
}

/// A stream of Arrow record batches, all with the same columns.
pub type BatchReader = Box<dyn RecordBatchReader + Send>;

/// Settings for cloud storage, such as `aws_region` or `azure_storage_account_name`, passed
/// to the object store. `AWS_*`, `AZURE_*` and `GOOGLE_*` environment variables are read too;
/// options given here win over them.
pub type StorageOptions = HashMap<String, String>;

/// Rows per batch. Large enough to be fast, small enough to keep memory low.
const BATCH_SIZE: usize = 8192;

/// Rows per batch: fewer if there are very many columns. Room is made for all rows of a batch at
/// once, so a small file with 20 000 columns would take gigabytes.
fn batch_rows(columns: usize) -> usize {
    (4_000_000 / columns.max(1)).clamp(64, BATCH_SIZE)
}

/// About how much a batch may take. Several are on their way at a time.
const BATCH_BYTES: usize = 32 << 20;

/// The same, and fewer if the rows are large, such as those with whole documents.
fn batch_rows_of(columns: usize, row_bytes: usize) -> usize {
    (BATCH_BYTES / row_bytes.max(1)).clamp(1, batch_rows(columns))
}

/// About how many bytes a row has in the part of a Parquet file where they are the largest. `wanted` has the
/// places of the columns that are read.
fn row_bytes(parquet: &ParquetMetaData, wanted: impl Fn(usize) -> bool) -> usize {
    let schema = parquet.file_metadata().schema_descr();
    let groups = parquet.row_groups().iter().map(|group| {
        let columns = group.columns().iter().enumerate();
        let columns = columns.filter(|(leaf, _)| wanted(schema.get_column_root_idx(*leaf)));
        // A text that is in the file once can be on many rows.
        let bytes = columns.map(|(_, column)| {
            let texts = column.unencoded_byte_array_data_bytes().unwrap_or(0);
            column.uncompressed_size().max(texts)
        });
        bytes.sum::<i64>() / group.num_rows().max(1)
    });
    usize::try_from(groups.max().unwrap_or(0)).unwrap_or(0)
}

/// What can go wrong while opening or reading a source.
#[derive(Debug, thiserror::Error)]
pub enum SourceError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error(transparent)]
    Parquet(#[from] ParquetError),
    #[error("{}", to_the_cause(.0))]
    ObjectStore(#[from] object_store::Error),
    #[error("Delta table: {}", to_the_cause(.0))]
    Delta(#[from] delta_kernel::Error),
    #[error("Delta table: {}", to_the_cause(.0))]
    DeltaKernel(#[from] delta_kernel::KernelError),
    #[error("API: {0}")]
    Api(String),
    #[error("database: {0}")]
    Database(String),
    #[error("the query gave no table to read: it must be one SELECT")]
    NoResult,
    #[error("column {0:?} is not in the data")]
    MissingColumn(String),
    #[error("two columns have the name {0:?}")]
    TwoColumns(String),
    #[error(
        "an address with http:// is not safe: use https://, or the storage option allow_http=true"
    )]
    PlainHttp,
    #[error("CSV: {0}")]
    Csv(String),
    #[error("{0}: {1}")]
    InFile(String, Box<SourceError>),
    #[error("{0} is compressed as a whole, which cannot be read: unpack it first")]
    Compressed(String),
    #[error("{0} is a Delta table inside this folder: point at the table itself")]
    InnerDelta(String),
    #[error("the file has no header row")]
    NoHeader,
    #[error(
        "cannot tell the format of {0}: use a .csv or .parquet file, a folder of them, or a Delta table"
    )]
    UnknownFormat(String),
    #[error("Delta table: there is no {0}")]
    NoVersion(String),
    #[error("there is no Delta table at {0}")]
    NoDelta(String),
    #[error("{0}")]
    OtherColumns(String),
    #[error("no .csv or .parquet files, and no Delta table, at {0}")]
    NoFiles(String),
    #[error("{0} has both .csv and .parquet files: point at one kind")]
    MixedFormats(String),
}

/// A location as it can be shown to others: an address without the password in it, and without what
/// follows a `?`, such as the signature of a signed link.
pub fn shown(location: &str) -> String {
    let Some((scheme, rest)) = location.split_once("://").filter(|(s, _)| is_scheme(s)) else {
        return location.to_string();
    };
    if scheme.eq_ignore_ascii_case("file") {
        return location.to_string();
    }
    let kept = rest.split(['?', '#']).next().unwrap_or_default();
    let server = kept.split('/').next().unwrap_or_default();
    let user = server.rfind('@').map(|at| &server[..at]);
    // A password with a `/` or a `#` in it: `https://me:a/b@host`.
    let is_cut = user.is_none() && server.contains(':') && rest[server.len()..].contains('@');
    if is_cut || Url::parse(location).is_err() {
        // Then there is no telling which part is a password.
        return format!("{scheme}://...");
    }
    // In `abfss://container@account` it is no user, and there is no password.
    let is_web = ["http", "https"]
        .iter()
        .any(|s| scheme.eq_ignore_ascii_case(s));
    let start = match user {
        Some(user) if is_web || user.contains(':') => user.len() + 1,
        _ => 0,
    };
    format!("{scheme}://{}", &kept[start..])
}

/// Whether this can be the start of an address, and not that of a query.
fn is_scheme(text: &str) -> bool {
    let is_part = |c: char| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.');
    text.starts_with(|c: char| c.is_ascii_alphabetic()) && text.chars().all(is_part)
}

/// Text from elsewhere, to print. A terminal would take some characters as commands, such as to
/// clear the screen, so these are written out.
pub fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c.is_control() {
            true => out.extend(c.escape_default()),
            false => out.push(c),
        }
    }
    out
}

/// The message of an error, with those of its causes that it does not have yet. Without them, a
/// failed connection says only "error sending request", and not why.
pub(crate) fn to_the_cause(error: &dyn std::error::Error) -> String {
    let mut message = error.to_string();
    let mut cause = error.source();
    while let Some(error) = cause {
        let text = error.to_string();
        if !message.contains(&text) {
            message = format!("{message}: {text}");
        }
        cause = error.source();
    }
    message
}

/// The file formats this crate can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Csv,
    Parquet,
}

impl Format {
    /// Picks the format from the file extension.
    pub fn from_path(path: &Path) -> Result<Format, SourceError> {
        Format::from_name(&path.to_string_lossy())
    }

    /// Picks the format from the extension at the end of a name or object path.
    pub fn from_name(name: &str) -> Result<Format, SourceError> {
        let extension = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
        match extension.as_deref() {
            Some("csv") => Ok(Format::Csv),
            Some("parquet" | "pq") => Ok(Format::Parquet),
            _ => Err(SourceError::UnknownFormat(name.to_string())),
        }
    }
}

/// Whether this is on this computer, so that reading it more than once costs little.
pub fn is_local(location: &str) -> bool {
    remote::as_url(location).is_none_or(|url| url.scheme() == "file")
}

/// The path of a file on this computer, also if it is given as a `file://` address.
pub fn local_path(location: &str) -> Option<std::path::PathBuf> {
    match remote::as_url(location) {
        None => Some(location.into()),
        Some(url) if url.scheme() == "file" => url.to_file_path().ok(),
        Some(_) => None,
    }
}

/// About how many rows there are, if that can be told without reading them: for Parquet files
/// and Delta tables on this computer. Rows marked as deleted may be counted too.
pub fn rows(location: &str) -> Option<u64> {
    // Anything wrong shows when it is opened.
    match remote::as_url(location) {
        None => local::rows(Path::new(location)).ok(),
        Some(url) if url.scheme() == "file" => local::rows(&url.to_file_path().ok()?).ok(),
        Some(_) => None,
    }
}

/// Opens a location as a stream of record batches: a local path or a URL. See the module docs.
pub fn open(location: &str, options: &StorageOptions) -> Result<BatchReader, SourceError> {
    open_only(location, options, None)
}

/// Like [`open`], but if only some columns are needed, Parquet files and Delta tables read no
/// others. That is only to save time: the stream can still have more columns, and one that is
/// not in the data is not an error here. See [`pick`] for exactly these.
pub fn open_only(
    location: &str,
    options: &StorageOptions,
    only: Option<&[String]>,
) -> Result<BatchReader, SourceError> {
    let as_text = &[];
    open_wanted(location, options, Wanted { only, as_text })
}

/// What to read of a location.
#[derive(Debug, Clone, Copy, Default)]
pub struct Wanted<'a> {
    /// As in [`open_only`].
    pub only: Option<&'a [String]>,
    /// Columns of CSV files to give as text, exactly as they are written, whatever they look like.
    pub as_text: &'a [String],
}

/// Like [`open_only`], with more to choose.
pub fn open_wanted(
    location: &str,
    options: &StorageOptions,
    wanted: Wanted,
) -> Result<BatchReader, SourceError> {
    let Some(url) = remote::as_url(location) else {
        return local::open(Path::new(location), wanted);
    };
    if url.scheme() == "file" {
        let path = url
            .to_file_path()
            .map_err(|()| SourceError::NoFiles(location.to_string()))?;
        return local::open(&path, wanted);
    }
    remote::open(url, options, wanted)
}

/// If this is a Delta table on this computer, its latest version, to read that same one more than
/// once.
pub fn latest(location: &str) -> Result<Option<DeltaTable>, SourceError> {
    let path = match remote::as_url(location) {
        None => Path::new(location).to_path_buf(),
        Some(url) if url.scheme() == "file" => match url.to_file_path() {
            Ok(path) => path,
            Err(()) => return Ok(None),
        },
        Some(_) => return Ok(None),
    };
    if !local::is_delta(&path) {
        return Ok(None);
    }
    let table = DeltaTable {
        location: location.to_string(),
        at: At::Latest,
    };
    table.pinned(&StorageOptions::default()).map(Some)
}

/// One version of a Delta table: a local path or a URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaTable {
    pub location: String,
    pub at: At,
}

impl DeltaTable {
    /// As [`open_only`]. A version of which files were deleted since, by a vacuum, is an error,
    /// maybe only once its rows are read.
    pub fn open(
        &self,
        options: &StorageOptions,
        only: Option<&[String]>,
    ) -> Result<BatchReader, SourceError> {
        let (url, options) = self.find(options)?;
        delta::open(&url, &options, only, self.at)
    }

    /// The same version by its number, which stays the same when the table is written to.
    pub fn pinned(&self, options: &StorageOptions) -> Result<DeltaTable, SourceError> {
        let (url, options) = self.find(options)?;
        Ok(DeltaTable {
            location: self.location.clone(),
            at: At::Version(delta::version(&url, &options, self.at)?),
        })
    }

    fn find(&self, options: &StorageOptions) -> Result<(Url, Vec<(String, String)>), SourceError> {
        let not_there = || SourceError::NoDelta(shown(&self.location));
        let path = match remote::as_url(&self.location) {
            None => Path::new(&self.location).to_path_buf(),
            Some(url) if url.scheme() == "file" => url.to_file_path().map_err(|()| not_there())?,
            Some(url) => return Ok((url, remote::with_environment(options))),
        };
        if !local::is_delta(&path) {
            return Err(not_there());
        }
        Ok((local::url_of(&path)?, Vec::new()))
    }
}

/// Reads CSV with a header row, which takes two passes: the first finds the types of the columns.
/// A type keeps every value as it is written, so a late value such as `A12` in a column of
/// numbers makes it text rather than failing halfway. Empty values become nulls. `as_text` names columns to give
/// exactly as they are written.
pub fn open_csv<R>(mut input: R, as_text: &[String]) -> Result<BatchReader, SourceError>
where
    R: Read + Seek + Send + 'static,
{
    csv::Columns::find(&mut input)?
        .with_text(as_text)
        .open(input)
}

/// Reads Parquet. The schema comes from the file itself.
pub fn open_parquet<R>(input: R) -> Result<BatchReader, SourceError>
where
    R: ChunkReader + 'static,
{
    let builder = ParquetRecordBatchReaderBuilder::try_new(input)?;
    let rows = batch_rows_of(
        builder.schema().fields().len(),
        row_bytes(builder.metadata(), |_| true),
    );
    let reader = builder.with_batch_size(rows).build()?;
    Ok(Box::new(reader))
}

/// Those of the columns of a Parquet file that are needed.
fn mask(
    schema: &arrow::datatypes::Schema,
    parquet: &SchemaDescriptor,
    only: Option<&[String]>,
) -> ProjectionMask {
    let Some(only) = only else {
        return ProjectionMask::all();
    };
    let wanted = only.iter().filter_map(|name| schema.index_of(name).ok());
    ProjectionMask::roots(parquet, wanted)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::Arc;

    use arrow::array::{Array, AsArray, Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;

    use super::*;

    fn csv(text: &str) -> Result<BatchReader, SourceError> {
        open_csv(Cursor::new(text.as_bytes().to_vec()), &[])
    }

    fn all_batches(reader: BatchReader) -> Vec<RecordBatch> {
        reader.map(|batch| batch.unwrap()).collect()
    }

    #[test]
    fn csv_infers_types_and_reads_rows() {
        let reader = csv("id,name\n1,a\n2,b\n").unwrap();
        let schema = reader.schema();
        assert_eq!(schema.field(0).name(), "id");
        assert_eq!(schema.field(0).data_type(), &DataType::Int64);
        assert_eq!(schema.field(1).data_type(), &DataType::Utf8);
        let batches = all_batches(reader);
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    }

    #[test]
    fn csv_late_text_value_makes_the_column_text() {
        let reader = csv("id\n1\n2\nA3\n").unwrap();
        assert_eq!(reader.schema().field(0).data_type(), &DataType::Utf8);
    }

    #[test]
    fn csv_empty_value_is_null() {
        let batches = all_batches(csv("id,x\n1,a\n,b\n").unwrap());
        assert_eq!(batches[0].column(0).null_count(), 1);
    }

    #[test]
    fn csv_byte_order_mark_is_skipped() {
        let reader = csv("\u{feff}id\n1\n").unwrap();
        assert_eq!(reader.schema().field(0).name(), "id");
    }

    #[test]
    fn empty_csv_is_an_error() {
        assert!(matches!(csv(""), Err(SourceError::NoHeader)));
    }

    #[test]
    fn parquet_round_trip() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
            ],
        )
        .unwrap();

        // Write Parquet into memory, then read it back through our reader.
        let mut bytes = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut bytes, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let batches = all_batches(open_parquet(bytes::Bytes::from(bytes)).unwrap());
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].column(1).as_string::<i32>().value(2), "c");
        assert_eq!(batches[0].column(1).null_count(), 1);
    }

    #[test]
    fn secrets_in_an_address_are_not_shown() {
        for (location, expected) in [
            (
                "https://me:secret@host/a.csv?sig=secret#secret",
                "https://host/a.csv",
            ),
            ("HTTPS://token@host:81/a.csv", "HTTPS://host:81/a.csv"),
            ("https://host/users/@me", "https://host/users/@me"),
            ("https://me:sec/ret@host/a.csv", "https://..."),
            ("https://me:12/ret@host/a.csv", "https://..."),
            ("https://me:12#ret@host/a.csv", "https://..."),
            ("ftp://me:secret@host/a.csv", "ftp://host/a.csv"),
            ("s3://key:secret@bucket/a.csv", "s3://bucket/a.csv"),
            ("az://box/a.csv?sv=1&sig=secret", "az://box/a.csv"),
            ("sql:SELECT 'https://x?y'", "sql:SELECT 'https://x?y'"),
            ("file:///C:/a%20b.csv", "file:///C:/a%20b.csv"),
            (
                "abfss://box@account.dfs.core.windows.net/a",
                "abfss://box@account.dfs.core.windows.net/a",
            ),
            ("C:\\data\\a?.csv", "C:\\data\\a?.csv"),
            ("sql:SELECT '?'", "sql:SELECT '?'"),
        ] {
            assert_eq!(shown(location), expected);
        }
    }

    #[test]
    fn a_batch_has_fewer_rows_if_there_are_very_many_columns() {
        assert_eq!(
            [1, 488, 20_000, 1_000_000].map(batch_rows),
            [8192, 8192, 200, 64]
        );
        let columns = 20_000;
        let line = |text: &str| vec![text; columns].join(",") + "\n";
        let names: Vec<String> = (0..columns).map(|i| format!("c{i}")).collect();
        let file = names.join(",") + "\n" + &line("1").repeat(300);
        let batches = open_csv(std::io::Cursor::new(file), &[]).unwrap();
        let rows: Vec<usize> = batches.map(|batch| batch.unwrap().num_rows()).collect();
        assert_eq!(rows, [200, 100]);
    }

    #[test]
    fn commands_for_a_terminal_are_written_out() {
        assert_eq!(printable("a\u{1b}[31mé\u{9b}\n"), "a\\u{1b}[31mé\\u{9b}\\n");
    }

    #[test]
    fn format_from_extension() {
        assert_eq!(Format::from_path(Path::new("a.CSV")).unwrap(), Format::Csv);
        assert_eq!(
            Format::from_path(Path::new("a.parquet")).unwrap(),
            Format::Parquet
        );
        assert!(matches!(
            Format::from_path(Path::new("a.txt")),
            Err(SourceError::UnknownFormat(_))
        ));
    }
}
