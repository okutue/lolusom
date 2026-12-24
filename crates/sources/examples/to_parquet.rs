//! Converts any file this crate can read into Parquet.
//!
//! ```sh
//! cargo run -p lolusom-sources --example to_parquet -- examples/data/target.csv examples/data/target.parquet
//! ```

use std::fs::File;

use parquet::arrow::ArrowWriter;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(input), Some(output)) = (args.next(), args.next()) else {
        return Err("usage: to_parquet <INPUT> <OUTPUT.parquet>".into());
    };

    let reader = lolusom_sources::open(&input, &Default::default())?;
    let mut writer = ArrowWriter::try_new(File::create(&output)?, reader.schema(), None)?;
    for batch in reader {
        writer.write(&batch?)?;
    }
    writer.close()?;
    println!("wrote {output}");
    Ok(())
}
