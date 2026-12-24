//! Writes a large source and target with known gaps, for tests and benchmarks.
//!
//! ```sh
//! cargo run --release -p lolusom-sources --example generate_keys -- 1000000 data/1m
//! ```
//!
//! The source has orders 0 to N, in order. The target has the same orders shuffled, without
//! every order whose number ends in 007, and with N / 1000 orders the source does not have.
//! So for N a multiple of 1000, each side has exactly N / 1000 keys the other lacks.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, Date32Array, Float64Array, RecordBatch, StringArray};
use parquet::arrow::ArrowWriter;

const BATCH: u64 = 65_536;
/// 2026-01-01, as days since 1970-01-01.
const FIRST_DAY: i32 = 20_454;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(n), Some(folder)) = (args.next(), args.next()) else {
        return Err("usage: generate_keys <N> <FOLDER>".into());
    };
    let n: u64 = n.replace('_', "").parse()?;
    if n == 0 || !n.is_multiple_of(1000) {
        return Err("N must be a multiple of 1000".into());
    }
    let folder = Path::new(&folder);
    std::fs::create_dir_all(folder)?;

    write(&folder.join("source.parquet"), n, 0..n)?;

    // Stepping by a number that shares no factor with the total visits each number once, in
    // an order that looks random.
    let total = n + n / 1000;
    let step = (total / 7 * 3..).find(|&s| gcd(s, total) == 1).unwrap_or(1);
    let shuffled =
        (0..total).map(|i| (u128::from(i) * u128::from(step) % u128::from(total)) as u64);
    write(
        &folder.join("target.parquet"),
        n,
        shuffled.filter(|&id| id >= n || id % 1000 != 7),
    )?;

    println!(
        "{n} keys each; only source: {0}, only target: {0}",
        n / 1000
    );
    Ok(())
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn write(
    path: &Path,
    n: u64,
    mut ids: impl Iterator<Item = u64>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut writer: Option<ArrowWriter<File>> = None;
    loop {
        let batch: Vec<u64> = ids.by_ref().take(BATCH as usize).collect();
        if batch.is_empty() {
            break;
        }
        let keys = batch.iter().map(|id| format!("ORD-{id:010}"));
        // A year of orders, each day's together, as an orders table usually has them.
        let days = batch.iter().map(|id| FIRST_DAY + (id * 365 / n) as i32);
        let amounts = batch.iter().map(|id| (id % 9973) as f64 / 100.0);
        let columns: [(&str, ArrayRef); 3] = [
            ("order_id", Arc::new(StringArray::from_iter_values(keys))),
            ("order_date", Arc::new(Date32Array::from_iter_values(days))),
            ("amount", Arc::new(Float64Array::from_iter_values(amounts))),
        ];
        let batch = RecordBatch::try_from_iter(columns)?;
        let writer = match &mut writer {
            Some(writer) => writer,
            None => writer.insert(ArrowWriter::try_new(
                File::create(path)?,
                batch.schema(),
                None,
            )?),
        };
        writer.write(&batch)?;
    }
    if let Some(writer) = writer {
        writer.close()?;
    }
    Ok(())
}
