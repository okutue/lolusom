//! A large local Parquet file, with its columns decoded on several threads.
//!
//! Each thread reads its own share of the columns, and the pieces are put side by side again
//! into the same batches, in the same order, as one thread would give. Only a few batches
//! wait at a time, so it takes little more memory.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, sync_channel};

use arrow::array::{ArrayRef, RecordBatch, RecordBatchReader};
use arrow::datatypes::SchemaRef;
use arrow::error::ArrowError;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};

use crate::{BatchReader, SourceError, batch_rows_of, row_bytes};

/// Below this many rows, one thread is as fast.
const FEW_ROWS: i64 = 100_000;
const MAX_THREADS: usize = 8;
/// Batches each thread may be ahead.
const AHEAD: usize = 4;

/// `file` is the file at `path`, already open.
pub(crate) fn open_parquet_file(
    file: File,
    path: &Path,
    only: Option<&[String]>,
) -> Result<BatchReader, SourceError> {
    let metadata = ArrowReaderMetadata::load(&file, Default::default())?;
    let schema = metadata.schema();
    let wanted: Vec<usize> = match only {
        None => (0..schema.fields().len()).collect(),
        Some(only) => {
            let there = |name: &String| only.contains(name);
            let names = schema.fields().iter().map(|field| field.name());
            let there = names.enumerate().filter(|(_, name)| there(name));
            there.map(|(i, _)| i).collect()
        }
    };
    let batch_rows = batch_rows_of(
        wanted.len(),
        row_bytes(metadata.metadata(), |at| wanted.contains(&at)),
    );
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = cores.min(MAX_THREADS).min(wanted.len());
    if threads < 2 || metadata.metadata().file_metadata().num_rows() < FEW_ROWS {
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata.clone())
            .with_projection(ProjectionMask::roots(metadata.parquet_schema(), wanted))
            .with_batch_size(batch_rows)
            .build()?;
        return Ok(Box::new(reader));
    }

    let rows = metadata.metadata().file_metadata().num_rows();
    let mut parts = Vec::new();
    let sizes = column_sizes(&metadata);
    let sizes: Vec<i64> = wanted.iter().map(|&column| sizes[column]).collect();
    for columns in share(&sizes, threads) {
        // Opened again for each thread: copies of one open file share their place in it.
        let builder =
            ParquetRecordBatchReaderBuilder::new_with_metadata(File::open(path)?, metadata.clone());
        let mask =
            ProjectionMask::roots(builder.parquet_schema(), columns.iter().map(|&i| wanted[i]));
        let reader = builder
            .with_projection(mask)
            .with_batch_size(batch_rows)
            .build()?;
        let (sender, batches) = sync_channel(AHEAD);
        std::thread::Builder::new()
            .name("parquet".into())
            .spawn(move || {
                for batch in reader {
                    // Nobody listens any more: the reader was dropped.
                    if sender.send(batch).is_err() {
                        return;
                    }
                }
            })?;
        parts.push(Part { columns, batches });
    }
    Ok(Box::new(SplitReader {
        schema: Arc::new(schema.project(&wanted)?),
        parts,
        rows_left: usize::try_from(rows).unwrap_or(0),
    }))
}

/// Bytes of each column once decompressed, over the whole file. A nested column is the sum
/// of its parts.
fn column_sizes(metadata: &ArrowReaderMetadata) -> Vec<i64> {
    let mut sizes = vec![0; metadata.schema().fields().len()];
    for group in metadata.metadata().row_groups() {
        for (leaf, column) in group.columns().iter().enumerate() {
            sizes[metadata.parquet_schema().get_column_root_idx(leaf)] +=
                column.uncompressed_size();
        }
    }
    sizes
}

/// Deals the columns out in shares of about the same size: the largest first, each to the
/// share that is smallest so far. Columns within a share are in order.
fn share(sizes: &[i64], shares: usize) -> Vec<Vec<usize>> {
    let mut largest_first: Vec<usize> = (0..sizes.len()).collect();
    largest_first.sort_by_key(|&column| std::cmp::Reverse(sizes[column]));
    let mut dealt = vec![(0, Vec::new()); shares];
    for column in largest_first {
        let smallest = dealt
            .iter_mut()
            .min_by_key(|(size, columns)| (*size, columns.len()))
            .expect("at least one share");
        smallest.0 += sizes[column];
        smallest.1.push(column);
    }
    let mut shares: Vec<Vec<usize>> = dealt.into_iter().map(|(_, columns)| columns).collect();
    shares.retain(|columns| !columns.is_empty());
    shares
        .iter_mut()
        .for_each(|columns| columns.sort_unstable());
    shares
}

struct Part {
    /// Where this part's columns go in the whole.
    columns: Vec<usize>,
    batches: Receiver<Result<RecordBatch, ArrowError>>,
}

struct SplitReader {
    schema: SchemaRef,
    /// Emptied at the end of the file, or after an error.
    parts: Vec<Part>,
    /// How many rows are still to come, by what the file says.
    rows_left: usize,
}

impl SplitReader {
    fn next_batch(&self) -> Result<Option<RecordBatch>, ArrowError> {
        let mut columns: Vec<Option<ArrayRef>> = vec![None; self.schema.fields().len()];
        let mut ended = 0;
        for part in &self.parts {
            // No more batches, or the thread panicked, which the others' batches then show.
            let Ok(batch) = part.batches.recv() else {
                ended += 1;
                continue;
            };
            for (&column, array) in part.columns.iter().zip(batch?.columns()) {
                columns[column] = Some(array.clone());
            }
        }
        if ended == self.parts.len() {
            // A thread that panics over a damaged file seems to be at its end.
            if self.rows_left > 0 {
                let message = format!(
                    "the file is damaged: {} rows cannot be read",
                    self.rows_left
                );
                return Err(ArrowError::ParquetError(message));
            }
            return Ok(None);
        }
        if ended > 0 {
            return Err(ArrowError::ParquetError(
                "some columns end before others".into(),
            ));
        }
        let columns = columns.into_iter().flatten().collect();
        RecordBatch::try_new(self.schema.clone(), columns).map(Some)
    }
}

impl Iterator for SplitReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.parts.is_empty() {
            return None;
        }
        let batch = self.next_batch().transpose();
        if let Some(Ok(batch)) = &batch {
            self.rows_left = self.rows_left.saturating_sub(batch.num_rows());
        }
        if !matches!(batch, Some(Ok(_))) {
            self.parts.clear();
        }
        batch
    }
}

impl RecordBatchReader for SplitReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{Int64Array, StringArray, StructArray};
    use arrow::datatypes::{DataType, Field};
    use parquet::arrow::ArrowWriter;

    use super::*;
    use crate::open_parquet;

    #[test]
    fn shares_are_about_equal_and_none_is_empty() {
        assert_eq!(share(&[10, 1, 2, 9, 3], 2), [vec![0, 1, 2], vec![3, 4]]);
        assert_eq!(share(&[0, 0, 0], 3), [vec![0], vec![1], vec![2]]);
    }

    #[test]
    fn gives_the_same_batches_as_one_thread() {
        let rows = 2 * FEW_ROWS;
        let numbers: ArrayRef = Arc::new(
            (0..rows)
                .map(|i| (i % 7 > 0).then_some(i))
                .collect::<Int64Array>(),
        );
        let texts: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..rows).map(|i| format!("t{i}")),
        ));
        let nested: ArrayRef = Arc::new(StructArray::from(vec![
            (
                Arc::new(Field::new("a", DataType::Utf8, false)),
                texts.clone(),
            ),
            (
                Arc::new(Field::new("b", DataType::Int64, true)),
                numbers.clone(),
            ),
        ]));
        let batch = RecordBatch::try_from_iter([
            ("number", numbers.clone()),
            ("nested", nested),
            ("text", texts),
            ("again", numbers),
        ])
        .unwrap();
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("large.parquet");
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let open = || open_parquet_file(File::open(&path).unwrap(), &path, None).unwrap();
        let split = open();
        let single = open_parquet(File::open(&path).unwrap()).unwrap();
        assert_eq!(split.schema(), single.schema());
        let split: Vec<_> = split.map(Result::unwrap).collect();
        let single: Vec<_> = single.map(Result::unwrap).collect();
        assert_eq!(split, single);

        // Only some of the columns, asked for in another order.
        let some = ["text", "number", "nothing"].map(String::from);
        let some = open_parquet_file(File::open(&path).unwrap(), &path, Some(&some)).unwrap();
        let some: Vec<_> = some.map(Result::unwrap).collect();
        assert_eq!(some.len(), split.len());
        for (some, all) in some.iter().zip(&split) {
            assert_eq!(some, &all.project(&[0, 2]).unwrap());
        }

        // Letting go early stops the threads, and does not hang.
        let mut early = open();
        early.next().unwrap().unwrap();
        drop(early);
    }
}
