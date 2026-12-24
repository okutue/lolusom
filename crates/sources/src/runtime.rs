//! A bridge from async to plain blocking code.
//!
//! Cloud storage libraries are async: a request returns a future that finishes later. The
//! engines want a plain iterator of batches. A Tokio runtime, started once on first use, runs
//! the async work, and [`block_on`] waits for each result.

use std::future::Future;
use std::sync::LazyLock;

use arrow::array::{RecordBatch, RecordBatchReader};
use arrow::datatypes::SchemaRef;
use arrow::error::ArrowError;
use futures::StreamExt;
use futures::stream::BoxStream;
use tokio::runtime::Runtime;

static RUNTIME: LazyLock<Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("start the async runtime")
});

/// Runs a future to completion and returns its result.
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    RUNTIME.block_on(future)
}

/// A batch reader over an async stream of batches: each `next` waits for the next batch.
pub(crate) struct BlockingReader {
    schema: SchemaRef,
    stream: BoxStream<'static, Result<RecordBatch, ArrowError>>,
}

impl BlockingReader {
    pub(crate) fn new(
        schema: SchemaRef,
        stream: BoxStream<'static, Result<RecordBatch, ArrowError>>,
    ) -> Self {
        BlockingReader { schema, stream }
    }
}

impl Iterator for BlockingReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        block_on(self.stream.next())
    }
}

impl RecordBatchReader for BlockingReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}
