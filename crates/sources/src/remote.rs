//! URLs: files, folders and Delta tables in cloud storage, through the `object_store` crate.
//!
//! One code path serves S3 (`s3://`), Google Cloud Storage (`gs://`), Azure (`az://`,
//! `abfss://`) and plain web servers (`https://`, single files only).

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{RecordBatch, RecordBatchReader};
use arrow::datatypes::{Field, SchemaRef};
use arrow::error::ArrowError;
use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryFutureExt, TryStreamExt};
use object_store::aws::AmazonS3Builder;
use object_store::azure::MicrosoftAzureBuilder;
use object_store::gcp::GoogleCloudStorageBuilder;
use object_store::http::HttpBuilder;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, ObjectStoreScheme};
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::errors::ParquetError;
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};
use percent_encoding::percent_decode_str;
use reqwest::header::HeaderValue;
use rustls::ClientConfig;
use url::Url;

use crate::certificates::Connector;
use crate::csv::{Columns, in_file};
use crate::folder::{self, check_name, is_hidden};
use crate::multi::{self, Opener};
use crate::runtime::{self, BlockingReader};
use crate::{
    BatchReader, Format, SourceError, StorageOptions, Wanted, api, batch_rows_of, certificates,
    delta, mask, open_csv, open_parquet, row_bytes, shown,
};

/// How many files of a folder to ask for their columns at the same time.
const MOST_AT_ONCE: usize = 32;

/// The location as a URL, if it is one. `C:\data\x.csv` parses as a URL with scheme `c`,
/// so a one-letter scheme counts as a Windows drive, not a URL.
pub(crate) fn as_url(location: &str) -> Option<Url> {
    Url::parse(location)
        .ok()
        .filter(|url| url.scheme().len() > 1)
}

/// Settings for the store: environment variables first, then the caller's options, which win
/// because the store applies them in order. Each store ignores names it does not know.
pub(crate) fn with_environment(options: &StorageOptions) -> Vec<(String, String)> {
    let environment = std::env::vars_os().filter_map(|(name, value)| {
        let name = name.into_string().ok()?.to_ascii_lowercase();
        let known = ["aws_", "azure_", "google_"]
            .iter()
            .any(|prefix| name.starts_with(prefix));
        known.then_some((name, value.into_string().ok()?))
    });
    environment
        .chain(options.iter().map(|(k, v)| (k.clone(), v.clone())))
        .collect()
}

/// A web address without its user and password, and the header that sends these. Errors say the
/// address, so it must not have them.
pub(crate) fn without_password(url: &Url) -> (Url, Option<HeaderValue>) {
    let mut clean = url.clone();
    let is_web = matches!(url.scheme(), "http" | "https");
    let (user, password) = (url.username(), url.password().unwrap_or_default());
    if !is_web || user.is_empty() && password.is_empty() {
        return (clean, None);
    }
    let mut both: Vec<u8> = percent_decode_str(user).collect();
    both.push(b':');
    both.extend(percent_decode_str(password));
    let header = HeaderValue::from_str(&format!("Basic {}", BASE64_STANDARD.encode(both)));
    let mut header = header.expect("base64 has only plain letters");
    header.set_sensitive(true);
    clean.set_username("").expect("it has a server");
    clean.set_password(None).expect("it has a server");
    (clean, Some(header))
}

/// The store that `url` is in, and the path there. As `object_store::parse_url_opts`, but it also
/// works where the usual way to check certificates does not.
pub(crate) fn store(
    url: &Url,
    options: &[(String, String)],
) -> Result<(Arc<dyn ObjectStore>, ObjectPath), object_store::Error> {
    store_with(url, options, certificates::config())
}

fn store_with(
    url: &Url,
    options: &[(String, String)],
    config: Option<ClientConfig>,
) -> Result<(Arc<dyn ObjectStore>, ObjectPath), object_store::Error> {
    if ObjectStoreScheme::parse(url).is_err() {
        // The error of the library has the whole address in it.
        let message = format!("cannot read an address such as {}", shown(url.as_str()));
        return Err(object_store::Error::Generic {
            store: "address",
            source: message.into(),
        });
    }
    let (url, password) = &without_password(url);
    if config.is_none() && password.is_none() {
        let (store, path) = object_store::parse_url_opts(url, options.iter().cloned())?;
        return Ok((Arc::from(store), path));
    }
    let connector = Connector {
        config,
        password: password.clone(),
    };
    macro_rules! build {
        ($builder:ty, $url:expr) => {{
            let builder = <$builder>::new()
                .with_http_connector(connector)
                .with_url($url);
            let builder = options.iter().fold(builder, |builder, (key, value)| {
                match key.to_ascii_lowercase().parse() {
                    Ok(key) => builder.with_config(key, value),
                    Err(_) => builder,
                }
            });
            Arc::new(builder.build()?)
        }};
    }
    let (scheme, path) = ObjectStoreScheme::parse(url)?;
    let store: Arc<dyn ObjectStore> = match scheme {
        ObjectStoreScheme::AmazonS3 => build!(AmazonS3Builder, url.as_str()),
        ObjectStoreScheme::GoogleCloudStorage => build!(GoogleCloudStorageBuilder, url.as_str()),
        ObjectStoreScheme::MicrosoftAzure => build!(MicrosoftAzureBuilder, url.as_str()),
        ObjectStoreScheme::Http => build!(HttpBuilder, &url[..url::Position::BeforePath]),
        // On this computer, so without connections.
        _ => Arc::from(object_store::parse_url_opts(url, options.iter().cloned())?.0),
    };
    Ok((store, path))
}

/// What a URL points at, found by looking in the store.
enum Target {
    File(ObjectMeta),
    Delta,
    Folder(Vec<ObjectMeta>),
}

pub(crate) fn open(
    url: Url,
    options: &StorageOptions,
    wanted: Wanted,
) -> Result<BatchReader, SourceError> {
    let options = with_environment(options);
    if url.query().is_some() && matches!(url.scheme(), "http" | "https") {
        return open_with_query(&url, &options, wanted.as_text);
    }
    let (store, path) = store(&url, &options)?;

    // A plain web server cannot list its files, so there a URL is always one file.
    if let Ok((ObjectStoreScheme::Http, _)) = ObjectStoreScheme::parse(&url) {
        let is_allowed = |(name, value): &(String, String)| {
            name.eq_ignore_ascii_case("allow_http") && value.eq_ignore_ascii_case("true")
        };
        if url.scheme() == "http" && !options.iter().any(is_allowed) {
            return Err(SourceError::PlainHttp);
        }
        let file = runtime::block_on(store.head(&path))?;
        return open_object(store, file, wanted);
    }

    let files = match runtime::block_on(find_target(&store, &path))? {
        Target::File(file) => return open_object(store, file, wanted),
        Target::Delta => return delta::open(&url, &options, wanted.only, delta::At::Latest),
        Target::Folder(files) => files,
    };

    let Some(first) = files.first() else {
        return Err(SourceError::NoFiles(shown(url.as_str())));
    };
    let format = Format::from_name(first.location.as_ref())?;
    if files
        .iter()
        .any(|f| Format::from_name(f.location.as_ref()).ok() != Some(format))
    {
        return Err(SourceError::MixedFormats(shown(url.as_str())));
    }
    let folders: Vec<Vec<String>> = files
        .iter()
        .map(|file| {
            let inside = file.location.prefix_match(&path).into_iter().flatten();
            let mut names: Vec<String> = inside.map(|part| part.as_ref().to_string()).collect();
            names.pop();
            names
        })
        .collect();
    let mut added =
        folder::columns_of(folders.iter().map(|names| names.iter().map(String::as_str)))?;
    if format == Format::Csv {
        return open_csv_files(&store, &files, added, wanted.as_text);
    }
    let fields = runtime::block_on(fields_of_all(&store, &files))?;
    let name_of = |i: usize| files[i].location.to_string();
    let some = folder::only_in_some(&fields, &added, wanted.only, name_of)?;
    for added in &mut added {
        added.extend_from_slice(&some);
    }
    let parts = files
        .into_iter()
        .zip(added)
        .map(|(file, added)| {
            let name = file.location.to_string();
            let store = store.clone();
            let only = wanted.only.map(<[String]>::to_vec);
            let open: Opener = Box::new(move || {
                let only = only.as_deref();
                let reader = open_object(store, file, Wanted { only, as_text: &[] })?;
                Ok(folder::with_columns(reader, &added))
            });
            (name, open)
        })
        .collect();
    multi::chain(parts)
}

/// The columns of each Parquet file. Only the end of each is read, and many at the same time.
async fn fields_of_all(
    store: &Arc<dyn ObjectStore>,
    files: &[ObjectMeta],
) -> Result<Vec<Vec<Field>>, SourceError> {
    let fields = files.iter().cloned().map(|file| {
        let store = store.clone();
        async move {
            let name = file.location.to_string();
            let reader = ObjectReader { store, file };
            let builder = ParquetRecordBatchStreamBuilder::new(reader).await;
            let builder = builder.map_err(|e| in_file(&name, e.into()))?;
            Ok(folder::fields_of(builder.schema()))
        }
    });
    futures::stream::iter(fields)
        .buffered(MOST_AT_ONCE)
        .try_collect()
        .await
}

async fn find_target(
    store: &Arc<dyn ObjectStore>,
    path: &ObjectPath,
) -> Result<Target, SourceError> {
    // An object at exactly this path is a file. Some stores keep an empty object as a marker
    // for a folder, so an empty one does not count. The root of a bucket is never a file.
    if !path.as_ref().is_empty() {
        match store.head(path).await {
            Ok(file) if file.size > 0 => return Ok(Target::File(file)),
            Ok(_) | Err(object_store::Error::NotFound { .. }) => {}
            Err(e) => return Err(e.into()),
        }
    }

    // Otherwise it is a prefix, like a folder. A `_delta_log` under it makes it a Delta table.
    let mut log = store.list(Some(&path.clone().join("_delta_log")));
    if log.next().await.transpose()?.is_some() {
        return Ok(Target::Delta);
    }

    let mut files: Vec<ObjectMeta> = store.list(Some(path)).try_collect().await?;
    for file in &files {
        let mut parts = file.location.prefix_match(path).into_iter().flatten();
        if parts.any(|part| part.as_ref() == "_delta_log") {
            let location = file.location.as_ref();
            let table = location.split("/_delta_log").next().unwrap_or(location);
            return Err(SourceError::InnerDelta(table.to_string()));
        }
    }
    files.retain(|file| {
        let visible = file
            .location
            .prefix_match(path)
            .is_some_and(|mut parts| !parts.any(|part| is_hidden(part.as_ref())));
        visible && file.size > 0
    });
    for file in &files {
        check_name(file.location.as_ref())?;
    }
    files.retain(|file| Format::from_name(file.location.as_ref()).is_ok());
    files.sort_by(|a, b| a.location.cmp(&b.location));
    Ok(Target::Folder(files))
}

fn open_object(
    store: Arc<dyn ObjectStore>,
    file: ObjectMeta,
    wanted: Wanted,
) -> Result<BatchReader, SourceError> {
    match Format::from_name(file.location.as_ref())? {
        Format::Parquet => open_remote_parquet(store, file, wanted.only),
        Format::Csv => open_remote_csv(store, &file.location, wanted.as_text),
    }
}

/// Parquet is read in place: only the footer, then the row groups as they are needed.
fn open_remote_parquet(
    store: Arc<dyn ObjectStore>,
    file: ObjectMeta,
    only: Option<&[String]>,
) -> Result<BatchReader, SourceError> {
    let reader = ObjectReader { store, file };
    let stream = runtime::block_on(async {
        let builder = ParquetRecordBatchStreamBuilder::new(reader).await?;
        let mask = mask(builder.schema(), builder.parquet_schema(), only);
        let schema = builder.schema();
        let wanted = |at: usize| only.is_none_or(|only| only.contains(schema.field(at).name()));
        let rows = batch_rows_of(schema.fields().len(), row_bytes(builder.metadata(), wanted));
        builder.with_projection(mask).with_batch_size(rows).build()
    })?;
    let schema = stream.schema().clone();
    let batches = stream.map_err(ArrowError::from).boxed();
    Ok(Box::new(BlockingReader::new(schema, batches)))
}

/// Lets the Parquet reader fetch just the byte ranges it needs from an object.
struct ObjectReader {
    store: Arc<dyn ObjectStore>,
    file: ObjectMeta,
}

impl AsyncFileReader for ObjectReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ParquetError>> {
        self.store
            .get_range(&self.file.location, range)
            .map_err(external)
            .boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ParquetError>> {
        async move {
            self.store
                .get_ranges(&self.file.location, &ranges)
                .await
                .map_err(external)
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, Result<Arc<ParquetMetaData>, ParquetError>> {
        async move {
            // The footer is at the end of the file. We know the size, so we ask for an exact
            // range: Azure cannot answer "the last N bytes".
            let size = self.file.size;
            let metadata = ParquetMetaDataReader::new()
                .with_arrow_reader_options(options)
                .load_and_finish(self, size)
                .await?;
            Ok(Arc::new(metadata))
        }
        .boxed()
    }
}

fn external(e: object_store::Error) -> ParquetError {
    ParquetError::External(Box::new(e))
}

/// CSV is downloaded to a temporary file first: finding the column types reads the whole
/// file, and reading it twice from a local copy is cheaper than downloading it twice. The
/// file is deleted when the reader is dropped.
fn open_remote_csv(
    store: Arc<dyn ObjectStore>,
    path: &ObjectPath,
    as_text: &[String],
) -> Result<BatchReader, SourceError> {
    let mut file = tempfile::tempfile()?;
    download(&store, path, &mut file)?;
    open_csv(file, as_text)
}

fn download(
    store: &Arc<dyn ObjectStore>,
    path: &ObjectPath,
    file: &mut File,
) -> Result<(), SourceError> {
    runtime::block_on(async {
        let mut chunks = store.get(path).await?.into_stream();
        while let Some(chunk) = chunks.next().await {
            file.write_all(&chunk?)?;
        }
        Ok::<_, SourceError>(())
    })?;
    file.seek(SeekFrom::Start(0))?;
    Ok(())
}

/// The CSV files of a folder. They are all downloaded first, since the types of the columns
/// depend on all of them, and each is deleted once it is read.
fn open_csv_files(
    store: &Arc<dyn ObjectStore>,
    files: &[ObjectMeta],
    mut added: Vec<Vec<folder::Constant>>,
    as_text: &[String],
) -> Result<BatchReader, SourceError> {
    let mut columns = Vec::new();
    let mut copies = Vec::new();
    for file in files {
        let mut copy = tempfile::NamedTempFile::new()?;
        download(store, &file.location, copy.as_file_mut())?;
        let found = Columns::find(copy.as_file_mut());
        columns.push(found.map_err(|e| in_file(&file.location, e))?);
        // Closed, so that a folder of a thousand files does not hold them all open.
        copies.push(copy.into_temp_path());
    }
    Columns::agree(&mut columns);
    let columns: Vec<Columns> = columns
        .into_iter()
        .map(|found: Columns| found.with_text(as_text))
        .collect();
    let fields: Vec<_> = columns.iter().map(Columns::fields).collect();
    let name_of = |i: usize| files[i].location.to_string();
    let some = folder::only_in_some(&fields, &added, None, name_of)?;
    for added in &mut added {
        added.extend_from_slice(&some);
    }
    let parts = files
        .iter()
        .zip(columns)
        .zip(copies)
        .zip(added)
        .map(|(((file, columns), copy), added)| {
            let open: Opener = Box::new(move || {
                let reader = columns.open(File::open(&copy)?)?;
                let reader = Box::new(Copied {
                    reader,
                    _copy: copy,
                });
                Ok(folder::with_columns(reader, &added))
            });
            (file.location.to_string(), open)
        })
        .collect();
    multi::chain(parts)
}

/// Reads a temporary file, which is deleted afterwards: the fields are dropped in this order.
struct Copied {
    reader: BatchReader,
    _copy: tempfile::TempPath,
}

impl Iterator for Copied {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.reader.next()
    }
}

impl RecordBatchReader for Copied {
    fn schema(&self) -> SchemaRef {
        self.reader.schema()
    }
}

/// A file on a web server at an address with a `?`, such as a signed link. The store drops that
/// part, and would read another file.
fn open_with_query(
    url: &Url,
    options: &[(String, String)],
    as_text: &[String],
) -> Result<BatchReader, SourceError> {
    let format = Format::from_name(url.path())?;
    let is_allowed = options.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("allow_http") && value.eq_ignore_ascii_case("true")
    });
    if url.scheme() == "http" && !is_allowed {
        return Err(SourceError::PlainHttp);
    }
    let mut file = tempfile::tempfile()?;
    runtime::block_on(api::download(url, &mut file))?;
    file.seek(SeekFrom::Start(0))?;
    match format {
        Format::Csv => open_csv(file, as_text),
        Format::Parquet => open_parquet(file),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_password_is_taken_out_of_an_address() {
        let split = |url: &str| {
            let (url, header) = without_password(&url.parse().unwrap());
            (
                url.to_string(),
                header.map(|h| h.to_str().unwrap().to_string()),
            )
        };
        let (url, header) = split("https://me:p%40ss@host:81/a%20b.csv");
        assert_eq!(url, "https://host:81/a%20b.csv");
        // me:p@ss
        assert_eq!(header.as_deref(), Some("Basic bWU6cEBzcw=="));
        // In Azure, this is the name of a container.
        let azure = "abfss://box@account.dfs.core.windows.net/a";
        assert_eq!(split(azure), (azure.to_string(), None));
        assert_eq!(split("https://host/a").1, None);
    }

    #[test]
    fn a_failed_connection_says_why() {
        #[derive(Debug, thiserror::Error)]
        #[error("error sending request")]
        struct Sending(#[source] std::io::Error);

        let error = SourceError::from(object_store::Error::Generic {
            store: "S3",
            source: Box::new(Sending(std::io::Error::other("unknown issuer"))),
        });
        assert_eq!(
            error.to_string(),
            "Generic S3 error: error sending request: unknown issuer"
        );
    }

    #[test]
    fn stores_are_the_same_with_connections_of_our_own() {
        let options = [
            ("aws_region", "eu-west-1"),
            ("aws_access_key_id", "a"),
            ("aws_secret_access_key", "b"),
            ("bearer_token", "c"),
            ("use_fabric_endpoint", "true"),
        ];
        let options = options.map(|(key, value)| (key.to_string(), value.to_string()));
        for url in [
            "s3://bucket/a/b",
            "abfss://space@onelake.dfs.fabric.microsoft.com/lake/Tables/a",
            "https://example.com/a/b.parquet",
            "file:///a/b",
        ] {
            let url = Url::parse(url).unwrap();
            let (usual, usual_path) = store_with(&url, &options, None).unwrap();
            let (ours, path) = store_with(&url, &options, Some(certificates::mozilla())).unwrap();
            assert_eq!((ours.to_string(), path), (usual.to_string(), usual_path));
        }
    }
}
