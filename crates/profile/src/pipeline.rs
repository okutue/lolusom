//! Spreads the columns over threads.
//!
//! One thread reads; the others each take a column that has data waiting and work through
//! it. A column is only ever with one thread at a time and sees its data in order, so the
//! result is the same on any number of threads, and nothing is kept twice.
//!
//! A text column with many different values is far more work than the others, so it can ask
//! to be split. Its arrays then go to [`PARTS`] parts in turn, each a slot of its own, and the
//! parts are put together at the end. Which array goes to which part depends only on the
//! data, never on the threads.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};

use arrow::array::{Array, ArrayRef, RecordBatch};
use arrow::error::ArrowError;

use crate::column::Column;

/// Arrays that may wait for one column, and bytes that may be on their way in all, before
/// the reader has to wait.
const MOST_WAITING: usize = 16;
const MOST_BYTES: usize = 64 << 20;

/// Parts of a column that asks to be split. Always the same, or the estimates would depend on
/// the computer. With more, reading the data is what takes the time.
pub const PARTS: usize = 4;

/// Rows to hand over at once. Larger batches, such as a whole table from pandas, are cut up.
pub const ROWS: usize = 8192;

struct Queue {
    state: Mutex<State>,
    /// There is something to do, or there never will be again.
    work: Condvar,
    /// The reader may go on.
    room: Condvar,
}

struct State {
    /// For each column of the data, where its arrays go.
    routes: Vec<Route>,
    /// One for each column, in order, and then the added parts.
    slots: Vec<Slot>,
    /// Bytes waiting or being worked on.
    bytes: usize,
    /// No more data will come.
    closed: bool,
    /// What went wrong in a thread. Everyone stops.
    failed: Option<ArrowError>,
    panicked: bool,
}

struct Slot {
    /// Which column of the data this is, or is a part of.
    source: usize,
    waiting: VecDeque<Waiting>,
    /// `None` while a thread has it.
    column: Option<Box<dyn Column>>,
}

struct Waiting {
    array: ArrayRef,
    bytes: usize,
}

/// The slots that take a column's arrays in turn: only its own, until it is split.
struct Route {
    slots: Vec<usize>,
    next: usize,
}

/// Feeds every batch to the columns. Gives them back with the number of rows.
pub fn run(
    batches: impl Iterator<Item = Result<RecordBatch, ArrowError>>,
    columns: Vec<Box<dyn Column>>,
) -> Result<(Vec<Box<dyn Column>>, u64), ArrowError> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = cores.min(columns.len() * PARTS);
    let routes = (0..columns.len()).map(|slot| Route {
        slots: vec![slot],
        next: 0,
    });
    let slots = columns
        .into_iter()
        .enumerate()
        .map(|(source, column)| Slot {
            source,
            waiting: VecDeque::new(),
            column: Some(column),
        });
    let queue = Queue {
        state: Mutex::new(State {
            routes: routes.collect(),
            slots: slots.collect(),
            bytes: 0,
            closed: false,
            failed: None,
            panicked: false,
        }),
        work: Condvar::new(),
        room: Condvar::new(),
    };

    let rows = std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| queue.work());
        }
        // Closes the queue however this ends, or the threads would wait forever.
        let _close = Close(&queue);
        let mut rows = 0;
        for batch in batches {
            let batch = batch?;
            rows += batch.num_rows() as u64;
            for start in (0..batch.num_rows()).step_by(ROWS) {
                let length = ROWS.min(batch.num_rows() - start);
                if !queue.push(&batch.slice(start, length)) {
                    return Ok(rows);
                }
            }
        }
        Ok::<_, ArrowError>(rows)
    })?;

    let state = queue.state.into_inner().expect("the lock is not poisoned");
    if let Some(error) = state.failed {
        return Err(error);
    }
    let mut columns: Vec<Box<dyn Column>> = Vec::new();
    for slot in state.slots {
        let column = slot.column.expect("no thread has it");
        match columns.get_mut(slot.source) {
            // The columns themselves come first, so this is a part.
            Some(whole) => whole.merge(column)?,
            None => columns.push(column),
        }
    }
    Ok((columns, rows))
}

struct Close<'a>(&'a Queue);

impl Drop for Close<'_> {
    fn drop(&mut self) {
        self.0.lock().closed = true;
        self.0.work.notify_all();
    }
}

/// Tells the others if this thread panics, so that none waits for it.
struct Alarm<'a>(&'a Queue);

impl Drop for Alarm<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.lock().panicked = true;
            self.0.work.notify_all();
            self.0.room.notify_all();
        }
    }
}

impl State {
    fn stopped(&self) -> bool {
        self.failed.is_some() || self.panicked
    }

    fn is_full(&self) -> bool {
        self.bytes > MOST_BYTES || self.slots.iter().any(|s| s.waiting.len() >= MOST_WAITING)
    }

    /// Hands an array to the slot of this column whose turn it is.
    fn send(&mut self, source: usize, waiting: Waiting) {
        let route = &mut self.routes[source];
        let slot = route.slots[route.next];
        route.next = (route.next + 1) % route.slots.len();
        self.slots[slot].waiting.push_back(waiting);
    }

    /// Adds the parts of a column. The arrays it has not done yet, in order, are dealt out
    /// again, so that the parts get the same ones however far the reader is ahead.
    fn split(&mut self, index: usize, parts: Vec<Box<dyn Column>>, mut left: VecDeque<Waiting>) {
        let source = self.slots[index].source;
        for part in parts {
            self.routes[source].slots.push(self.slots.len());
            self.slots.push(Slot {
                source,
                waiting: VecDeque::new(),
                column: Some(part),
            });
        }
        left.append(&mut self.slots[index].waiting);
        for waiting in left {
            self.send(source, waiting);
        }
    }

    /// The column with the most waiting, of those no thread has.
    fn next(&self) -> Option<usize> {
        (0..self.slots.len())
            .filter(|&i| self.slots[i].column.is_some() && !self.slots[i].waiting.is_empty())
            .max_by_key(|&i| self.slots[i].waiting.len())
    }
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, State> {
        // Nothing that can panic runs while the lock is held.
        self.state.lock().expect("the lock is not poisoned")
    }

    /// Hands a batch to the columns, once there is room. False if a thread failed.
    fn push(&self, batch: &RecordBatch) -> bool {
        let sizes: Vec<usize> = batch.columns().iter().map(size_of_array).collect();
        let mut state = self
            .room
            .wait_while(self.lock(), |state| state.is_full() && !state.stopped())
            .expect("the lock is not poisoned");
        if state.stopped() {
            return false;
        }
        state.bytes += sizes.iter().sum::<usize>();
        for (source, (array, bytes)) in batch.columns().iter().zip(sizes).enumerate() {
            let array = array.clone();
            state.send(source, Waiting { array, bytes });
        }
        drop(state);
        self.work.notify_all();
        true
    }

    /// Works on whatever is waiting until there will be no more.
    fn work(&self) {
        let _alarm = Alarm(self);
        let mut state = self.lock();
        loop {
            if state.stopped() {
                return;
            }
            let Some(index) = state.next() else {
                if state.closed {
                    return;
                }
                state = self.work.wait(state).expect("the lock is not poisoned");
                continue;
            };
            let slot = &mut state.slots[index];
            let mut column = slot.column.take().expect("no thread has it");
            let mut arrays = std::mem::take(&mut slot.waiting);
            let source = slot.source;
            // Only a whole column can be split, and only once.
            let whole = state.routes[source].slots.len() == 1;
            drop(state);
            self.room.notify_one();

            let mut done = 0;
            let mut parts = Vec::new();
            let mut result = Ok(());
            while let Some(Waiting { array, bytes }) = arrays.pop_front() {
                result = column.update(&array);
                done += bytes;
                if whole && result.is_ok() {
                    parts = (1..PARTS).map_while(|_| column.part()).collect();
                }
                if result.is_err() || !parts.is_empty() {
                    break;
                }
            }

            state = self.lock();
            state.slots[index].column = Some(column);
            state.bytes -= done;
            if let Err(error) = result {
                state.failed.get_or_insert(error);
                self.work.notify_all();
            } else if !parts.is_empty() {
                state.split(index, parts, arrays);
                self.work.notify_all();
            }
            self.room.notify_one();
        }
    }
}

/// Bytes of the part of the buffers that this array uses, or 0 for a type that cannot tell.
fn size_of_array(array: &ArrayRef) -> usize {
    array.to_data().get_slice_memory_size().unwrap_or(0)
}
