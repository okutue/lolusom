# lolusom

**Did all my data arrive, and is it right?** lolusom compares a source with a target and gives you the exact rows that
are missing, extra or changed. It also profiles tables and checks keys. A Python library with a Rust core, for data
engineering.

```sh
pip install lolusom
```

```python
import lolusom

result = lolusom.compare(
    "lake/silver/orders",                                    # a Delta table
    lolusom.sql("SELECT * FROM dbo.orders", connection),     # a database
    key="order_id", values=True, ignore="loaded_at",
)
result.only_source          # ['1004', '1007']: never arrived
result.changed[0]           # ChangedRow(key='1002', values={'amount': ('30', '33')})
result.assert_match()       # stops the pipeline if anything differs
```

> This is an alpha: it is tested well, but by few people so far, and names may still change. Please
> [report](https://github.com/okutue/lolusom/issues) anything that looks wrong.

## Why lolusom

- **Rows, not only counts.** Equal row counts can hide a missing row and an extra one. You get the keys to reload, per
  day if you like, and the old and new value of every change.
- **Any source with any target.** Files, Delta tables, cloud storage, databases, web APIs, and DataFrames. A number, a
  date or an amount is compared by what it is, not by how each side stores it.
- **Bounded memory, on one machine.** No cluster, and no need to load both tables into a DataFrame.
- **Made to be a check.** `assert_match()` in Python, or an exit code on the command line (a separate program), and a report to share. It only
  reads, and two empty sides never pass.
- **Embeddings too.** Cuts documents into pieces that stay the same when little changes, and finds the records that were never embedded, or
  whose vectors have changed.

Counting the keys in both of two Parquet files and listing the missing ones, on a laptop with 16 GB:

| | 10 million keys a side | Peak memory | 50 million | Peak memory |
|---|---|---|---|---|
| lolusom | 1.6 s | 495 MiB | 11 s | 600 MiB |
| DuckDB | 2.1 s | 1.4 GiB | 12 s | 6.1 GiB |
| Polars | 3.9 s | 2.1 GiB | 25 s | 6.8 GiB |
| pandas | 15.9 s | 4.7 GiB | not tried | |

Measured by lolusom's author, on generated data that was already in the disk cache. From a cold disk, DuckDB and Polars
were faster at 50 million. [How it was measured, and more timings](https://github.com/okutue/lolusom/blob/main/docs/reference.md#large-data).

**When something else fits better:** to query or transform data, use DuckDB, Polars or Spark. When both tables are in the
same database, a join there needs no data to move. For tables too large to read on one machine, use your cluster.

## What it does

```python
lolusom.compare(source, target, key=["order_id", "line_no"], date="order_date").by_day    # which days to reload
lolusom.check_details("orders.parquet", "customer_id", columns="city").assert_match()     # one city per customer
lolusom.check_series("sales.parquet", "day", series="store").summary()                    # one row every day, 3 gaps...
lolusom.check_key("orders.parquet", "order_id").is_key                                    # exact, at any size
lolusom.profile(lolusom.messy("export.csv"))                                              # no subtotals, N/A is null
lolusom.relate("orders.parquet").decides                                                  # customer_id decides name...
lolusom.profile_json("events.parquet", "payload").summary()                                # fields, types, kinds of events
lolusom.chunk("documents.parquet", text="body", key="document_id")                        # pieces for AI search
lolusom.mask("orders.parquet", key=secret)                                                # same structure, other values
lolusom.profile("orders.parquet")["amount"]                                               # nulls, distinct, quartiles...
lolusom.compare_profiles(last_week, today).summary()                                      # email: nulls was 1%, now 34%
lolusom.compare_schemas(source, target).assert_match()                                    # columns and types
lolusom.compare(lolusom.delta(table, version=-1), table, "order_id").only_target          # what the last load added
result.repairs().days                                                                     # what to load again
lolusom.compare_vectors("chunks.parquet", export, vector="embedding", key="chunk_id").different
```

| It reads | |
|---|---|
| Files | CSV and Parquet, one or a folder of them |
| Tables | Delta, any version |
| Cloud storage | `s3://`, `gs://`, `az://`, `abfss://`, also Microsoft Fabric's OneLake, and `https://` |
| Databases | Any with an ODBC driver, with `lolusom.sql` |
| Web APIs | JSON records, page by page, with `lolusom.api` |
| Python | pandas, Polars, pyarrow, DuckDB, and Spark 4 through `toArrow()` |

- [A guided tour](https://github.com/okutue/lolusom/blob/main/examples/tour.ipynb), in a notebook
- [Using lolusom in a data framework](https://github.com/okutue/lolusom/blob/main/docs/usage.md): what to put after a load, on Windows, Linux and Fabric
- [Reference](https://github.com/okutue/lolusom/blob/main/docs/reference.md): every option, and the command line

## What to know first

| | Tested on |
|---|---|
| Systems | Windows and Linux, 64-bit Intel or AMD, and Macs with a chip of Apple (on GitHub; built for macOS 11 and later), with Python 3.11 or later. **Not Macs with Intel, nor Windows or Linux on ARM.** |
| Databases | SQL Server and PostgreSQL. Other ODBC drivers may work: check a few values first. |
| Cloud storage | OneLake for real, S3 on a stand-in for it. **Google Cloud Storage and other Azure storage are not tested yet.** |

- **The packages for Linux and macOS have no `lolusom.sql`.** For that,
  [build it](https://github.com/okutue/lolusom/blob/main/CONTRIBUTING.md#build) with unixODBC, or read the table with another library and pass in the result.
- Keys and values that do not fit in memory go to a temporary file, unencrypted, which is deleted at the end.
- Keys are compared as text, with their case. A null equals an empty text.
- Results and reports hold real values from your data. Share them by the same rules. More on
  [security](https://github.com/okutue/lolusom/blob/main/SECURITY.md).

## Licence

Licensed under either of [Apache License, Version 2.0](https://github.com/okutue/lolusom/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/okutue/lolusom/blob/main/LICENSE-MIT) at your
option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
