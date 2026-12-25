# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

- An install file for macOS, for Macs with a chip of Apple. It was added to 0.3.0 afterwards.

## [0.3.0] - 2026-12-25

- `check_details`: whether the other columns stay the same on all rows of a key, such as the city of a customer.
- `check_series`: whether a table of time series has one row for each series and period, as forecasting needs. It finds the frequency, with closed weekdays, month ends
  and time zones, and counts gaps, duplicates and rows on another day or time.
- `profile_json`: what is in a column of JSON documents: every field, its types, on which share of the rows it has a value, how long the
  lists are, and which kinds of documents there are, such as the types of events.
- `chunk`: pieces of long texts for AI search, with ids that stay the same as long as the text of the piece does. After a small change
  of a document, only a few pieces have to be embedded again.
- Tables with very long texts take far less memory: `mask` took 2.4 GB for 12 000 texts of 100 000 characters, and now takes 260 MB. Files are
  read with fewer rows at a time if the rows are large.
- `check_key` has `matches` and `assert_match`, as the other checks have.
- The guide has recipes for [the other checks of a table](docs/usage.md#checks-of-one-table): rows without a parent, totals that
  add up, and changes over time.
- `mask` also takes plain Python lists, and gives its rows as lists with `to_lists()`, so it needs no Arrow library.

## [0.2.0] - 2026-12-25

- `mask`: a table with other values of the same shape, to show its structure and not its values. Equal values stay equal and
  different values stay different, also between tables with the same key, so keys, joins and dependencies stay. It is not
  anonymous: [what it does not hide](docs/usage.md#what-mask-does-not-hide).

## [0.1.0] - 2026-12-24

The first release.

- `compare`: the keys that only the source has, only the target, and both, for keys of one or several columns. With
  `values`, also the values that changed, with columns to `ignore` and a `tolerance` for numbers. `column_map` is for
  columns with another name in the target, and `loose_names` finds names that are only written differently, such as `OrderID` and
  `order_id`.
- Results per day of a `date` column, and `since` and `until`.
- `assert_match`, `summary`, tables for Polars and pandas, a view in notebooks, and a report as an HTML page.
- `skip_equal_days`: databases count their rows per day, and add up `day_totals`, and only the days that differ are read.
  One side can also be a file or a Delta table.
- `check_key`: whether a column, or several together, is a key. Exact for any number of rows.
- `messy`: a CSV export with more in it than a header and rows. Leaves out lines before the header, the header again, a
  row of units, subtotals and trailers; makes `N/A` and the like null and `2.434,10` `2434.10`; and tells all it did. In any
  size, with little memory, and in the encodings that web browsers read.
- `relate`: relationships between the columns of one source, on every row: columns that decide others, with the rows that
  break it; pairs of columns that are a key together; and columns filled on the same rows.
- `profile`: per column nulls, empty texts, distinct values, whether it is unique, the smallest and largest, the most
  common values, and for numbers the average, spread and quartiles.
  `exact_distinct` makes the distinct counts of large columns exact too.
- `compare_profiles`: what moved between two profiles, with limits, to check whether a load looks like the last one: rows, nulls,
  repeats in a key, common values, averages, text that is written in another way, and dates in a year that is far off. Profiles
  can be saved with `to_json`. `ignore` leaves out a column, or one check of it. `not_checked` says what an older profile
  lacks, and `not_found` which names in `ignore` are in neither.
- `compare_schemas`: columns that are missing, or of another or narrower type. With `strict`, new and wider ones too.
- `delta`: any version of a Delta table, by number, counted back from the latest, or by time.
- `repairs`: the keys to insert, update and delete, and the days to load again. An error if the list would not be complete, unless
  you ask for a `partial` one.
- `compare_vectors` and `profile_vectors`, for embeddings: missing and changed vectors by key, and a shift of the whole
  set.
- Sources: CSV and Parquet files and folders, Delta tables, S3, Google Cloud Storage, Azure and OneLake, single files over
  `https://`, databases through ODBC (`sql`), paged web APIs (`api`), and anything in Python that gives Arrow data.
- Folder names such as `day=2026-01-31` become columns. Data that would be left out or changed without a word, such as a
  compressed file in a folder or an unclosed quote in a CSV file, is an error.
- Passwords, tokens and the signatures of signed links are left out of messages, reports and `repr`, and are not sent on to another server.
  No address may lead from `https://` to `http://`. See `SECURITY.md`.
- Limited memory: what does not fit goes to a temporary file.
- The `lolusom` command line, with `keydiff`, `profile`, `check-key` and `vectors`. `--check` sets the exit code.
