//! Local paths: a file, a folder of files, or a Delta table.

use std::fs::File;
use std::path::{Path, PathBuf};

use parquet::arrow::arrow_reader::ArrowReaderMetadata;
use url::Url;

use crate::csv::{Columns, in_file};
use crate::folder::{self, check_name, fields_of, is_hidden};
use crate::multi::{self, Opener};
use crate::split::open_parquet_file;
use crate::{BatchReader, Format, SourceError, Wanted, delta, open_csv};

pub(crate) fn open(path: &Path, wanted: Wanted) -> Result<BatchReader, SourceError> {
    if !path.is_dir() {
        return open_file(path, wanted);
    }
    if is_delta(path) {
        return delta::open(&url_of(path)?, &[], wanted.only, delta::At::Latest);
    }
    open_folder(path, wanted)
}

/// As [`crate::rows`].
pub(crate) fn rows(path: &Path) -> Result<u64, SourceError> {
    if path.is_dir() && is_delta(path) {
        return delta::rows(&url_of(path)?);
    }
    let files = if path.is_dir() {
        files_in(path)?
    } else {
        vec![path.to_path_buf()]
    };
    files.iter().try_fold(0, |sum, file| {
        if Format::from_path(file)? != Format::Parquet {
            return Err(SourceError::UnknownFormat(file.display().to_string()));
        }
        let metadata = ArrowReaderMetadata::load(&File::open(file)?, Default::default())?;
        let rows = metadata.metadata().file_metadata().num_rows();
        Ok(sum + u64::try_from(rows).unwrap_or(0))
    })
}

pub(crate) fn is_delta(folder: &Path) -> bool {
    folder.join("_delta_log").is_dir()
}

pub(crate) fn url_of(folder: &Path) -> Result<Url, SourceError> {
    // Without any `..` in it, which a URL to a table cannot have.
    let absolute = std::fs::canonicalize(folder)?;
    Url::from_directory_path(&absolute)
        .map_err(|()| SourceError::UnknownFormat(folder.display().to_string()))
}

fn open_file(path: &Path, wanted: Wanted) -> Result<BatchReader, SourceError> {
    let file = File::open(path)?;
    match Format::from_path(path)? {
        Format::Csv => open_csv(file, wanted.as_text),
        Format::Parquet => open_parquet_file(file, path, wanted.only),
    }
}

fn open_folder(folder: &Path, wanted: Wanted) -> Result<BatchReader, SourceError> {
    let files = files_in(folder)?;
    let folders: Vec<Vec<String>> = files
        .iter()
        .map(|file| {
            let inside = file.strip_prefix(folder).unwrap_or(file).parent();
            let names = inside.into_iter().flat_map(Path::components);
            names
                .map(|name| name.as_os_str().to_string_lossy().into_owned())
                .collect()
        })
        .collect();
    let mut added =
        folder::columns_of(folders.iter().map(|names| names.iter().map(String::as_str)))?;

    // One file may have only empty values where another has text.
    let mut columns = Vec::new();
    let mut fields = Vec::new();
    let format = Format::from_path(&files[0])?;
    for file in &files {
        let mut open = File::open(file)?;
        let name = file.display();
        match format {
            Format::Csv => {
                columns.push(Columns::find(&mut open).map_err(|e| in_file(&name, e))?);
            }
            Format::Parquet => {
                let metadata = ArrowReaderMetadata::load(&open, Default::default());
                let metadata = metadata.map_err(|e| in_file(&name, e.into()))?;
                fields.push(fields_of(metadata.schema()));
            }
        }
    }
    if format == Format::Csv {
        Columns::agree(&mut columns);
        let as_text = |found: Columns| found.with_text(wanted.as_text);
        columns = columns.into_iter().map(as_text).collect();
        fields = columns.iter().map(Columns::fields).collect();
    }
    let only = wanted.only.filter(|_| format == Format::Parquet);
    let name_of = |i: usize| files[i].display().to_string();
    let some = folder::only_in_some(&fields, &added, only, name_of)?;
    for added in &mut added {
        added.extend_from_slice(&some);
    }
    let mut columns = columns.into_iter();
    let parts = files
        .into_iter()
        .zip(added)
        .map(|(file, added)| {
            let name = file.display().to_string();
            let only = wanted.only.map(<[String]>::to_vec);
            let columns = columns.next();
            let open: Opener = Box::new(move || {
                let reader = match columns {
                    Some(columns) => columns.open(File::open(&file)?)?,
                    None => {
                        let only = only.as_deref();
                        open_file(&file, Wanted { only, as_text: &[] })?
                    }
                };
                Ok(folder::with_columns(reader, &added))
            });
            (name, open)
        })
        .collect();
    multi::chain(parts)
}

/// All `.csv` or `.parquet` files in a folder and its subfolders, in name order.
fn files_in(folder: &Path) -> Result<Vec<PathBuf>, SourceError> {
    let mut files = Vec::new();
    collect_files(folder, &mut files)?;
    files.sort();

    files.retain(|f| Format::from_path(f).is_ok());
    let formats: Vec<Format> = files.iter().flat_map(|f| Format::from_path(f)).collect();
    if files.is_empty() {
        return Err(SourceError::NoFiles(folder.display().to_string()));
    }
    if formats.iter().any(|f| *f != formats[0]) {
        return Err(SourceError::MixedFormats(folder.display().to_string()));
    }
    Ok(files)
}

fn collect_files(folder: &Path, files: &mut Vec<PathBuf>) -> Result<(), SourceError> {
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        if is_hidden(&entry.file_name().to_string_lossy()) {
            continue;
        }
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            if is_delta(&path) {
                return Err(SourceError::InnerDelta(path.display().to_string()));
            }
            collect_files(&path, files)?;
        } else {
            check_name(&path.to_string_lossy())?;
            files.push(path);
        }
    }
    Ok(())
}
