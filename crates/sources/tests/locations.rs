//! `open` on folders, Delta tables and `file://` URLs. Cloud storage is tested from Python,
//! in `crates/python/tests/test_sources.py`, against a fake S3 server.

use std::path::{Path, PathBuf};

use arrow::array::{AsArray, RecordBatchReader};
use lolusom_sources::{BatchReader, SourceError, StorageOptions, open};
use url::Url;

fn samples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/data")
}

fn open_path(path: &Path) -> Result<BatchReader, SourceError> {
    open(path.to_str().unwrap(), &StorageOptions::new())
}

fn open_url(path: &Path) -> Result<BatchReader, SourceError> {
    let absolute = std::path::absolute(path).unwrap();
    let url = Url::from_file_path(absolute).unwrap();
    open(url.as_str(), &StorageOptions::new())
}

/// The text values of the first column, sorted.
fn first_column(reader: BatchReader) -> Vec<String> {
    let mut values = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        let column = batch.column(0).as_string::<i32>();
        values.extend(column.iter().flatten().map(str::to_string));
    }
    values.sort();
    values
}

const TARGET_KEYS: [&str; 5] = ["C002", "C003", "C005", "C006", "C007"];

#[test]
fn files_by_url() {
    for name in ["target.csv", "target.parquet"] {
        let reader = open_url(&samples().join(name)).unwrap();
        assert_eq!(reader.schema().field(0).name(), "customer_id");
        assert_eq!(first_column(reader), TARGET_KEYS, "{name}");
    }
}

#[test]
fn delta_table_has_only_the_latest_rows() {
    // The sample's log also adds C999 and then deletes it.
    let table = samples().join("target_delta");
    assert_eq!(first_column(open_path(&table).unwrap()), TARGET_KEYS);
    assert_eq!(first_column(open_url(&table).unwrap()), TARGET_KEYS);
}

#[test]
fn rows_are_known_beforehand_for_parquet_and_delta() {
    let rows = |path: &Path| lolusom_sources::rows(path.to_str().unwrap());
    assert_eq!(rows(&samples().join("target.parquet")), Some(5));
    assert_eq!(rows(&samples().join("target_delta")), Some(5));
    let folder = tempfile::tempdir().unwrap();
    for name in ["a.parquet", "b.parquet"] {
        std::fs::copy(samples().join("target.parquet"), folder.path().join(name)).unwrap();
    }
    assert_eq!(rows(folder.path()), Some(10));
    assert_eq!(rows(&samples().join("source.csv")), None);
    assert_eq!(rows(&samples().join("nothing.parquet")), None);
    assert_eq!(lolusom_sources::rows("s3://bucket/a.parquet"), None);
}

#[test]
fn folder_reads_every_visible_file_as_one() {
    let folder = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| {
        let path = folder.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write("a.csv", "id\nA1\nA2\n");
    write("day=2/b.csv", "id\nB1\n");
    write("_SUCCESS", "");
    write("_temporary/half-written.csv", "id\nBAD\n");
    write(".hidden.csv", "id\nBAD\n");
    write("notes.txt", "not data");

    let expected = ["A1", "A2", "B1"];
    assert_eq!(first_column(open_path(folder.path()).unwrap()), expected);
    assert_eq!(first_column(open_url(folder.path()).unwrap()), expected);
}

#[test]
fn folder_with_different_columns_fails_instead_of_mixing_them() {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("a.csv"), "id\nA1\n").unwrap();
    std::fs::write(folder.path().join("b.csv"), "other\nB1\n").unwrap();

    // Before any row is read.
    let message = open_path(folder.path()).err().unwrap().to_string();
    assert!(message.contains("b.csv has other columns"), "{message}");
}

#[test]
fn empty_and_mixed_folders_are_errors() {
    for open_it in [open_path, open_url] {
        let folder = tempfile::tempdir().unwrap();
        assert!(matches!(
            open_it(folder.path()),
            Err(SourceError::NoFiles(_))
        ));
        std::fs::write(folder.path().join("a.csv"), "id\n1\n").unwrap();
        std::fs::write(folder.path().join("b.parquet"), "").unwrap();
        assert!(matches!(
            open_it(folder.path()),
            Err(SourceError::MixedFormats(_))
        ));
    }
}
