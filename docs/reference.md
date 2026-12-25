# Reference

Everything lolusom can do, in detail. For a start, see the [README](../README.md); for adding it to a pipeline, see
[Using lolusom in a data framework](usage.md).

- [Compare and profile](#compare-and-profile): [changed values](#changed-values),
  [checks](#a-check-in-a-pipeline), [several keys and days](#several-key-columns-and-results-per-day),
  [other column names](#other-column-names-in-the-target), [versions and repairs](#versions-and-repairs),
  [did the columns change](#did-the-columns-change), [two profiles](#two-profiles), [vectors](#vectors)
- [Every option and result](#every-option-and-result), in tables
- [Sources](#sources): [DuckDB and Spark](#duckdb-and-spark), [databases](#databases), [web APIs](#web-apis), [messy exports](usage.md#a-messy-export)
- [Large data](#large-data), with timings
- [Command line](#command-line)

## Compare and profile

For a guided tour, open [examples/tour.ipynb](../examples/tour.ipynb).

```python
import lolusom
import polars as pl

result = lolusom.compare("examples/data/source.csv", pl.read_parquet("examples/data/target.parquet"))
result                 # CompareResult(only_source=2, only_target=2, both=3)
result.only_source     # ['C001', 'C004']
result.only_target     # ['C006', 'C007']
result.source          # SideStats(columns=["customer_id"], rows=7, keys=5, duplicates=1, empty=1)
```

`source` and `target` are each a path or URL (see [Sources](#sources)) or any object that exports Arrow data: a pandas or
Polars DataFrame, a pyarrow Table, a DuckDB result. `key="..."` names the key column; by default, the first column.
Keys are compared as text, so the number `1` on one side matches the text `"1"` on the other, and so
does `1.0`, which is what pandas makes of whole numbers when one is missing. Times are
compared in UTC: one with a time zone is converted, and one without is taken to be UTC. A
time of exactly midnight counts as its date, which is how pandas stores dates. Errors in the data
raise `lolusom.LolusomError`, a `ValueError`. Needs Python 3.11 or later.

Decimal keys are compared without the zeros at the end, so `1.00` is the key `1`. Bytes are compared as hexadecimal text,
and lists and structs as JSON.

```python
profile = lolusom.profile("examples/data/source.csv")
profile["customer_id"]  # ColumnProfile(name="customer_id", data_type="Utf8", fill_rate=0.857, distinct=5, unique=False)
profile.to_polars()     # one row per column: column, type, rows, nulls, fill_rate, distinct, distinct_exact, unique, min,
                        # max, mean, std, q25, median, q75, top_values, top_exact, blank, empty, samples, not_finite,
                        # negative
```

`profile` takes the same inputs as `compare`. The result is also an Arrow table, so `pyarrow.table(profile)`,
`polars.DataFrame(profile)` and DuckDB read it directly. Distinct values are counted exactly up to 100 000, or
64 MiB, per column; past that, the count is a HyperLogLog estimate (mostly within 0.5% and rarely more than 1.5% off), and
only values that clearly stand out are listed as top values, so a column of timestamps may list none.

`unique` says whether a column has no repeats, which is what a key needs. It is told for columns of up to 32 million
values, estimates or not, and then the distinct count of a unique column is exact too. This takes 8 bytes per value, only
for columns where no repeat has turned up. Values that come in order, such as 1, 2, 3 or `ORD-0001`, `ORD-0002`, take next
to nothing, and there may be far more of them; the order may start over from file to file. Past the limit, `unique` is
`None`, unless a repeat was found. So it is for a column without any values. Values are told apart
by a 64-bit fingerprint, so there is a tiny chance (about 1 in 36 000 at 32 million values) that a unique column is said
not to be.

For a certain answer at any size, or for several columns together, `lolusom.check_key(source, key)` reads only those
columns and counts the repeats. On 50 million rows it took 1 s for whole numbers, 2 s for two of them together and 6 s
for long texts, with 24 MiB to 1 GiB of memory; DuckDB's `GROUP BY` took 2 to 6 s and 1.3 to 3.7 GiB. With `memory=100`
it took 165 MiB at most, and about as long. On the command line it is `lolusom check-key SOURCE --key COLUMN`.

`columns=[...]` profiles only those columns, and `samples=5` also gives the first five different values of each.

`empty` counts the texts that are empty, and `blank` those that are empty or only white space. Neither are
nulls. Bytes that are not text are shown in hexadecimal, such as `0xff00`.

Columns of numbers also have an average (`mean`), a spread (`std`, the sample standard deviation) and quartiles
(`q25`, `median`, `q75`), all without NaN and infinite values. The average and spread always cover every value. The
quartiles are exact as long as all distinct values are counted (`top_exact`); past that they are estimates, at most about 0.3% of the rows out
of place.

### Changed values

By default only the keys are compared. `values=True` compares all the other columns too:

```python
r = lolusom.compare("orders.csv", warehouse_orders, key="order_id", values=True,
                    ignore="loaded_at", tolerance={"amount": 0.01})
r.changed_by_column    # {'customer_id': 0, 'amount': 12, 'status': 3}
r.changed[0]           # ChangedRow(key='1002', values={'amount': ('30', '33')}): the source, then the target
print(r.summary())     # all of it in a few lines
r.to_polars()          # one row for every difference; also to_pandas()
r.save_report("report.html")   # a page to share. A notebook shows the same if you just write r
```

- Name columns to compare only those: `values=["amount", "status"]`.
- Values are compared by what they mean, not how they are stored: `10.50` equals `10.5`, as a decimal, a floating-point
  number or text in a CSV file. Text has to be the same letter for letter, so `007` is not `7`.
- `True` and `False` equal 1 and 0, and no other number. A whole number is compared with a floating-point one digit by
  digit, so one that was rounded on the way is a difference.
- A null equals an empty text, since a CSV file cannot tell them apart.
- `tolerance` is how far apart numbers may be, for all columns or by column.
- Columns are matched by name. One that only the source has is reported as a difference; `ignore` it if that is right.
- If a key is repeated, its first row counts, and `result.source.duplicates` says that there are some.
- All changed rows are counted, and the first 100 000 are listed; `max_changed` sets another limit.

### A check in a pipeline

`assert_match` raises `lolusom.MismatchError`, an `AssertionError`, if there are more differences than you allow:

```python
r.assert_match()                                   # nothing may differ
r.assert_match(max_only_source=10, max_changed=0)  # some rows may still be on their way
# MismatchError: 12 keys are only in the source: 1004, 1007, 1009 and 9 more
```

On the command line, `--check` ends with exit code 0 if both sides match, 1 if not, and 2 if something went wrong.
Two empty sides do not pass, since that usually means that nothing was read.

### Exact distinct counts

`lolusom.profile(source, exact_distinct=True)`, or `--exact-distinct` on the command line, counts every column exactly. On a
laptop, 10 million rows with 6 columns, of which 4 have more than 100 000 different values:

| | Time | Peak memory |
|---|---|---|
| lolusom, a profile with estimates | 1.0 s | 59 MiB |
| lolusom, a profile with exact counts | 1.6 s | 403 MiB |
| DuckDB, `SUMMARIZE`, with estimates | 2.7 s | 360 MiB |
| DuckDB, only `COUNT(DISTINCT ...)` of all columns at once | 2.5 s | 1.2 GiB |
| DuckDB, the same a column at a time | 1.4 s | not measured |

With 60 million rows and two columns that are nearly all different, it went from 5 s and 65 MiB to 10 s and 640 MiB, with the
rest in temporary files.

### Several key columns, and results per day

```python
result = lolusom.compare(
    "examples/data/order_lines_source.csv",
    "examples/data/order_lines_target.csv",
    key=["order_id", "line_no"],
    date="order_date",
    since="2026-01-01",      # optional; since and until are both included
)
result.only_source           # [('1002', '2'), ('1003', '1')]
[d.day for d in result.by_day if d.only_source]   # [datetime.date(2026, 1, 5)]: reload this day
```

- A key with any part missing counts as empty, as in a SQL join.
- With `values`, a row that moved to another day is a difference, unless the date column is in `ignore`.
- A row is within `since` and `until` if its day on either side is. If no row is, the check does not pass.
- Keys are matched whatever their day. A row whose date was changed on one side is counted in `result.moved`, not
  reported as missing.
- The date column can hold dates, timestamps (the day in their own time zone) or text starting with `YYYY-MM-DD`.
  Times in a CSV file that have an offset, such as `+02:00`, are read as UTC, so they count on their UTC day.
  Keys without a date are always reported, with `None` as their day.

### Other column names in the target

In Python, `column_map={"order_id": "OrderKey"}` gives the target's name for a column of the source. If the names differ only
in how they are written, `loose_names=True` finds them: capitals, `_`, spaces and other signs do not count, but for a
sign between two digits.

```python
source = pl.DataFrame({"OrderID": [1, 2], "Net Amount": [30, 40]})
target = pl.DataFrame({"order_id": [1, 2], "net_amount": [30, 41]})
r = lolusom.compare(source, target, "OrderID", values=True, loose_names=True)
r.column_map           # {'OrderID': 'order_id', 'Net Amount': 'net_amount'}
r.changed_by_column    # {'Net Amount': 1}
```

- Everywhere else, and in the result, use the source's names.
- Both work for `compare` and `compare_schemas`, and together: a name in `column_map` goes first, then the very same name.
- Two columns of one side that are alike, such as `OrderID` and `order_id`, are an error if any of them is compared.
- Neither goes with `skip_equal_days`: rename the columns in the query, with `AS`.
- On the command line, `--map order_id=OrderKey` is the same as `column_map`.

[More in the guide](usage.md#other-column-names-in-the-target).

### Versions and repairs

In Python only. `lolusom.delta` gives one version of a Delta table, wherever a source or target goes, and `repairs` lists what to do
to the target:

```python
lolusom.delta("lake/orders", version=12)                   # or -1: the one before the latest
lolusom.delta("lake/orders", as_of="2026-01-31 08:00")     # the latest at that time, in UTC

repairs = result.repairs()
repairs.insert, repairs.update, repairs.delete             # keys
repairs.days                                               # or load these days again
```

If the list would not be complete, `repairs()` raises an error that says why. With `partial=True`, it leaves out what it
cannot tell. More in the guide: [versions](usage.md#what-did-a-load-change), [repairs](usage.md#repair-the-target).

### Did the columns change?

In Python only. `lolusom.compare_schemas(source, target)` compares the names and types of the columns, not the rows:

| `change` of a column in `changed` | Means | Fails |
|---|---|---|
| `kind` | Another kind of data, such as text for a number | Yes |
| `narrower` | The target cannot hold every value of the source | Yes |
| `wider` | It can, and more | Only with `assert_match(strict=True)` |
| `time zone` | Only one side has a time zone | Only with `strict=True` |

A column that the target lacks fails too, and a new one only with `strict=True`. [More in the
guide](usage.md#did-the-columns-change).

### Two profiles

In Python only. `lolusom.compare_profiles(before, after)` tells whether a load looks like the one before it, from two profiles.
Each limit is for some checks, and `None` leaves them out:

| Limit | Checks: the `what` of a change |
|---|---|
| Always | `column new`, `column gone`, `type`, `key` (repeats or nulls in what could be a key) |
| `rows=0.5` | `rows` |
| `nulls=0.05` | `nulls`, `blank`, `not finite`, `negative` |
| `values=0.1` | `value new`, `value gone`, `value share` (of one value, or of a year that is far off), `form` (another way of writing), `letters`, `quotes`, `spaces`, `double spaces`, `capitals`, `small letters`, `small first letters`, `cut off` |
| `distinct=0.5` | `distinct` |
| `mean=0.5` | `mean`, `smallest`, `length` (of text) |
| `spread=0.5` | `std` |
| `scale=0.05` | `scale` |

```python
now = lolusom.profile("examples/data/source.csv", top=50)
before = lolusom.ProfileResult.from_json(now.to_json())    # as it was saved after the last load
drift = lolusom.compare_profiles(before, now, ignore=["name", ("customer_id", "nulls")])
drift.matches          # True
drift.summary()        # 'Nothing moved further than its limit.'
```

- `ignore` has whole columns, and pairs of a column and a check from the table.
- `not_found` has the names in `ignore` that neither profile has, as they may be misspelled.
- `not_checked` says what could not be checked, and in which columns, because an older version of lolusom made one of the
  profiles. Of the checks you left out, it says nothing. It is also a `UserWarning`, and in `summary()`. `matches` is only about what
  was checked, so save a new profile of a load that was right.

What each check looks at, what can be chance, and what it cannot see is [in the
guide](usage.md#does-this-load-look-like-the-last-one).

### Vectors

Embeddings get out of step with their source: rows are added without one, text is edited and not embedded again, or
part of a table comes from another model. `compare_vectors` finds these, by key:

```python
r = lolusom.compare_vectors("chunks.parquet", vector_store_export, vector="embedding", key="chunk_id")
r.only_source                   # never embedded
r.different[:3]                 # those that changed, the least alike first
# [VectorDifference(key='17', reason='missing', similarity=None),
#  VectorDifference(key='42', reason='changed', similarity=0.127400), ...]
r.centroid_similarity           # well below 1: the whole set has shifted, as after a change of model
lolusom.profile_vectors("chunks.parquet", "embedding")
# VectorStats(rows=200000, missing=0, dimensions={1024: 200000}, zero=0, invalid=0, normalized=200000)
```

- Vectors are lists of numbers, or text such as `[0.1, 0.2]`, as in CSV files, JSON, and SQL Server's `vector` type.
- Two vectors count as different when their cosine similarity is below `threshold`, 0.999 by default. Lower it if one
  side is stored with less precision. The cosine ignores length: a vector and its double are the same.
- `reason` is `missing` (only one side has a vector), `dimensions`, `invalid` (all zeros on one side, or not numbers) or `changed`.
- Memory is limited as for `compare`. 200 000 vectors of 1024 numbers a side, 1.6 GB in all, took 16 s.
- To read a vector store, export it to a file or a DataFrame first; there are no readers for them yet.

On the command line: `lolusom vectors SOURCE TARGET --vector embedding --key chunk_id`. Leave out the target to only
describe the source.

## Every option and result

In Python. Every result has a short text when printed. Those marked **table** are also an Arrow table, with
`to_polars()` and `to_pandas()`.

### `compare(source, target, key)`

| Option | Default | |
|---|---|---|
| `key` | the first column | One name, or a list for a key of several columns |
| `date` | none | A column to give results per day |
| `since`, `until` | none | Report only these days, both included. Needs `date` |
| `values` | `False` | `True` compares all other columns too, or name some |
| `ignore` | none | Columns to leave out of `values=True` |
| `tolerance` | 0 | How far apart numbers may be: one for all, or by column |
| `max_changed` | 100 000 | How many changed rows to list. All are counted |
| `skip_equal_days`, `day_totals` | `False`, none | [Let the database count per day first](#skipping-equal-days) |
| `column_map`, `loose_names` | none, `False` | [Other names in the target](#other-column-names-in-the-target) |
| `memory` | 1024 | MiB for keys and values, before a temporary file is used |
| `storage_options` | none | [Cloud settings](#sources), for both sides |

It gives a `CompareResult` (**table**: one row for every difference):

| | |
|---|---|
| `matches`, `assert_match(...)` | Whether the sides are the same, and an error if not. Limits: `max_only_source`, `max_only_target`, `max_changed`, `max_duplicates`, `max_empty` |
| `only_source`, `only_target`, `both` | Keys on one side only, and how many are on both |
| `changed`, `changed_count`, `changed_by_column` | With `values`: the first changed rows as `ChangedRow` (`key`, `day`, `values`), how many there are, and how many per column |
| `columns_only_source`, `columns_only_target` | With `values`: columns that only one side has |
| `source`, `target` | A `SideStats` for each: `columns` (of the key), `rows`, `keys`, `duplicates`, `empty` |
| `by_day`, `moved`, `undated` | With `date`: a `DayResult` per day (`day`, `only_source`, `only_target`, `both`, `changed_count`), keys with another day on each side, and keys without a day that `since` and `until` left out |
| `days_skipped` | How many days `skip_equal_days` did not read |
| `column_map` | The names that were matched to others |
| `repairs(partial=False)` | A `Repairs` (**table**): `insert`, `update`, `delete`, `days` |
| `summary()`, `save_report(path, title="Comparison")` | A few lines of text, and an HTML page |

### `profile(source)`

| Option | Default | |
|---|---|---|
| `top` | 5 | How many of the most common values to keep. Use 50 for `compare_profiles` |
| `columns` | all | The columns to look at |
| `samples` | 0 | How many of the first different values to keep |
| `exact_distinct` | `False` | [Count every column exactly](#exact-distinct-counts) |
| `storage_options` | none | Cloud settings |

It gives a `ProfileResult` (**table**: one row per column) with `rows`, `columns`, `result["name"]`, and `to_json()` and
`from_json(text)` to keep it. Each column is a `ColumnProfile`:

| | |
|---|---|
| `name`, `data_type`, `rows` | |
| `nulls`, `fill_rate` | How many nulls, and the share of rows that are not null |
| `empty`, `blank` | Texts that are empty, and those that are empty or only white space |
| `not_finite`, `negative` | Numbers that are NaN or infinite, and numbers below zero |
| `distinct`, `distinct_exact`, `unique` | Different values, whether that is exact, and whether none comes twice |
| `min`, `max`, `top`, `top_exact`, `samples` | The smallest, largest, most common and first values, as text |
| `mean`, `std`, `q25`, `median`, `q75` | For numbers |

### `check_details(source, key)`

Whether the other columns stay the same on all rows of a key. See
[Do the details stay the same?](usage.md#do-the-details-stay-the-same)

| Option | Default | |
|---|---|---|
| `columns` | all but the key | The columns to check |
| `ignore` | none | Columns to leave out |
| `memory` | 1024 | MiB to use before going to a temporary file |
| `storage_options` | none | Cloud settings |

It gives a `DetailsCheck`:

| | |
|---|---|
| `key`, `rows`, `empty` | `empty` are rows without a complete key, which are left out of the rest |
| `keys`, `repeated` | Different keys, and those on more than one row |
| `columns`, `check["city"]` | A `ColumnDetail` for each column |
| `matches`, `summary()` | |
| `assert_match()` | `max_varying=0` and `max_partly_empty=None` for each column, and `max_empty=0` |

A `ColumnDetail` counts keys:

| | |
|---|---|
| `name` | |
| `compared` | Keys with a value on two rows or more |
| `varying`, `examples` | Keys with more than one value, and at most 5 of them |
| `partly_empty` | Keys with a value on one row and none on another |

### `check_series(source, time)`

Whether a table of time series has one row for each series and period. See
[Is a time series complete?](usage.md#is-a-time-series-complete)

| Option | Default | |
|---|---|---|
| `series` | all rows are one | The column, or several, that tells the series apart |
| `frequency` | found | `"day"`, `"weekday"`, `"week"`, `"month"`, `"quarter"`, `"year"`, `"hour"`, `"minute"`, `"second"`, or `"15 minutes"` |
| `memory` | 1024 | MiB to use before going to a temporary file |
| `storage_options` | none | Cloud settings |

It gives a `SeriesCheck`. From `frequency` on, all is None if no frequency fits:

| | |
|---|---|
| `rows`, `empty`, `series` | Rows, those without a time or a complete series, and how many series |
| `start`, `end` | The first and last time |
| `duplicates` | Rows with the series and time of another row |
| `steps` | The most common steps from row to row, and their share: `[("4 weeks", 0.66), ("5 weeks", 0.34)]` |
| `frequency`, `closed` | How far apart the rows are, and the weekdays that hardly have any |
| `gaps`, `series_with_gaps` | Periods without a row between the first and last of a series, and in how many series |
| `largest_gaps` | The 5 largest, each a `SeriesGap`: `series`, `after`, `before`, `missing` |
| `empty_periods` | Periods in which no series has a row |
| `off_grid` | Rows that are not on the usual day or time |
| `shortest`, `median`, `longest` | Periods from the first to the last row of a series |
| `ended` | Series that stop before the end of the table, for longer than any gap they had |
| `slower` | Series that may have a slower frequency, such as months in a table of days |
| `matches`, `summary()` | |
| `assert_match()` | `max_gaps=0`, `max_duplicates=0`, `max_off_grid=0`, `max_empty=0`, `min_periods=0`, `max_ended=None` |

### `relate(source)`

How the columns of one source belong together, counted on every row, for up to 4000 columns. See
[Which columns belong together?](usage.md#which-columns-belong-together)

| Option | Default | |
|---|---|---|
| `max_broken` | 0.05 | The share of rows that may break "a decides b" |
| `min_support` | 0.3 | The share that must share their value of `a` with another row |
| `normalize` | `"words"` | Case and extra spaces do not count. `"none"` compares as written |
| `decided` | the source | The same columns and rows, with other values to compare `b` by |
| `partly` | 0.005 | A column is partly filled if more than this share has a value, and more than this has none |
| `same_rows` | 0.95 | Columns are in one group if, of the rows either is filled on, this share has both |
| `max_pairs` | 5 | How many `pair_keys` to look for, those with the fewest values first |
| `threads` | 0 | How many to use. 0 is one per processor, up to 16 |
| `storage_options` | none | Cloud settings |

It gives a `RelateResult`:

| | |
|---|---|
| `rows`, `columns` | |
| `distinct`, `filled` | Different values, and rows with a value, per column in the order of `columns` |
| `unique` | Columns filled on every row, with no value twice |
| `decides` | `(a, b, rows, repeated, broken)`: each value of `a` goes with one of `b`, but for `broken` of the `rows` that have both |
| `pair_keys` | If there is no `unique` column: two columns that are unique together |
| `filled_groups`, `apart` | Partly filled columns, grouped by the rows they are filled on, and the groups that never have a row in common |

A CSV of 1.44 GB, 5 million rows of 24 columns, took 20 s and 1.3 GB of memory.

### `profile_json(source, column)`

What is in a column of JSON documents. See [What is in a column of JSON?](usage.md#what-is-in-a-column-of-json)

| Option | Default | |
|---|---|---|
| `column` | | A column of text, or of bytes that are text |
| `maps` | none | Paths of objects whose keys are data, such as `"$.prices"` or `["$.prices", "$.lines[*].taxes"]` |
| `storage_options` | none | Cloud settings |

It gives a `JsonProfile` (**table**: one row per path) with `summary()`, `to_polars()` and `to_pandas()`, and `result["$.lines"]` for one path:

| | |
|---|---|
| `rows` | All rows. Of those, `nulls`, `empty` (no text, or only white space) and `invalid` have no document |
| `invalid_examples` | The first 5: `(row, reason)`, with the row from 0. Never the text itself |
| `repeated_keys`, `too_deep` | Documents with a key twice in one object, and with more than 20 levels, below which nothing is counted |
| `paths` | A `JsonPath` for each path, those of one table together |
| `kinds`, `sampled` | A `JsonKind` for each kind of documents, or of items in an array, and how many rows were looked at for that |
| `not_found` | Paths of `maps` that are not there: see below |

| `JsonPath` | |
|---|---|
| `path` | Such as `$.lines[*].sku`: `[*]` is the items of an array, `.*` the values of an object whose keys are data. Other names than letters, digits and `_` are in quotes: `$."order id"` |
| `table`, `rows` | What each value would be a row of: `$`, or the last `[*]` or `.*` in the path. And how many rows that has |
| `missing`, `nulls`, `fill_rate` | Rows without this path, rows with null, and the share of the rows that have a value, from 0.0 to 1.0. Empty text, `{}` and `[]` are values |
| `types` | How many values of each type, the most common first: see below. With `missing`, they add up to `rows` |
| `mixed` | Whether there are types that do not go in one column. An integer goes with a number, all kinds of text go together, and null and empty text go with any |
| `rounded` | Numbers with more digits than a 64-bit float holds, such as an id of 19 digits |
| `lengths` | Of arrays: the fewest items, the median, what 99% do not exceed, and the most. From 32 on, the middle two are rounded down by up to 1 in 16. In the table they are `shortest`, `median`, `p99` and `longest` |

The types are `boolean`, `integer` (whole, and fits in 64 bits), `number`, `text`, `number text` (`"12.50"`), `json text` (`"[1]"`), `date`
(`"2026-01-31"`), `time` (a date with a time), `object`, `array`, `null`, `empty text`, `empty object` and `empty array`.

| `JsonKind` | |
|---|---|
| `path`, `value` | The path that tells the kind, such as `$.type`, and its value: **a real one, from your data** |
| `table`, `share` | The table that these rows are in, and the share of its rows, from 0.0 to 1.0 |
| `paths` | Every path that these rows have, and the share of them that has it |
| `decided` | The paths that most of these rows have, and rows of some other kinds have not |

`not_found` has the paths of `maps` where no document has an object. A path with `.*` at its end is the values, not the object: write
`"$.prices"`, not `"$.prices.*"`. If all keys of an object become `.*`, what `maps` says of one of them holds for all.

More than 100 000 different paths are an error, as they are all in memory. That can also happen with a few hundred ids as keys and very many
fields under each: name that object in `maps`.

### `messy(path)`

A CSV export with more in it than a header and rows. See [A messy export](usage.md#a-messy-export).

| Option | Default | |
|---|---|---|
| `encoding` | UTF-8 | Such as `"windows-1252"`. UTF-16 is found if the file starts with its mark |
| `delimiter` | found | A comma, a semicolon, a tab or a vertical bar |
| `nulls` | `N/A`, `NULL`, `-` and the like | The texts that stand for nothing |
| `decimal_comma` | `True` | Whether to make `2.434,10` `2434.10` |

It gives a `MessyFile`, to pass as a source or target, or to anything that takes Arrow data:

| | |
|---|---|
| `path`, `columns`, `rows`, `delimiter` | |
| `before`, `units` | The lines before the header, and the row of units under it |
| `left_out`, `totals` | How many rows are no data, by kind, and the first 20 subtotals and trailers |
| `nulls`, `decimal_commas`, `decimal_comma_rows` | Cells made null, and cells and rows with a decimal comma |
| `too_long_rows` | Rows with more cells than there are columns. What is over is cut off |
| `to_lists()` | All rows as lists of text |

### `mask(source)`

The source with other values of the same shape. See
[Show the structure, not the values](usage.md#show-the-structure-not-the-values), and above all
[what it does not hide](usage.md#what-mask-does-not-hide).

| Option | Default | |
|---|---|---|
| `key` | a new one, forgotten after | A secret of at least 16 bytes: `secrets.token_hex(32)`. Tables that must join need the same |
| `how` | by type | What to do with a column: see below |
| `same` | none | `{"id": "customer_id"}` masks `id` as if it were called `customer_id`, so that the two join |
| `storage_options` | none | Cloud settings |

| `how` | For | Becomes |
|---|---|---|
| `"token"` | Text, numbers, bytes: the default | Other letters and digits in the same places. See [the rules](usage.md#what-becomes-of-a-value) |
| `"rare"` | Text | The same, but `~rare~` for a value on fewer than 5 rows. The source is read twice, one after the other, and may have 10 million different values |
| `"scale"` | Numbers | Times one factor per column, from 1.25 to 4. **This can be worked out from the result** |
| `"shift"` | Dates and times: the default | 1 to 30 days later, as many for all tables with this key |
| `"keep"` | All but lists and structs. The default for true/false | The real value |
| `"drop"` | All | The column is left out |

Lists, structs, times of day, durations and decimals of more than 38 digits have no default: they are an error until `how` says
what to do.

It gives a `MaskedData`, to pass as a source or target, or to anything that takes Arrow data. Its rows can be read once:

| | |
|---|---|
| `how` | What is done with each column, also with those you did not name. Look at it before you hand anything over |
| `to_lists()` | All rows as lists of text, with `None` for a null |

Whole numbers come out as `Int64` (or `UInt64`), text as large text, floats as `Float64`. A dictionary or category becomes a
plain column. The rest of the schema, such as metadata, is left out, as it can hold values.

### `chunk(source, text, key)`

Pieces of long texts for a search index. See [Pieces of text for AI search](usage.md#pieces-of-text-for-ai-search).

| Option | Default | |
|---|---|---|
| `text` | | The column with the texts. Bytes must be made text first |
| `key` | | The column that tells the documents apart, or a list of them. Their order counts for the ids |
| `size` | 1500 | The most characters in a piece, at least 100 |
| `keep` | none | Columns to repeat for each piece |
| `storage_options` | none | Cloud settings |

It gives `Chunks`, to pass as a source or target, or to anything that takes Arrow data. Its rows can be read once:

| | |
|---|---|
| `columns` | The names of its columns: the key, `chunk`, `chunk_id`, `start`, `text`, and those in `keep` |
| `to_lists()` | All rows as lists of text, with `None` for a null |

| Column | |
|---|---|
| `chunk` | The number of the piece in its document, from 0 |
| `chunk_id` | 32 hexadecimal digits, made with SHA-256 from the key, the text of the piece, and how often the document had the same piece before |
| `start` | How many characters (Unicode code points) are before it. JavaScript and SQL Server count some, such as emoji, as two |
| `text` | The piece, without white space at its ends |

### The others

| Function | Options | Result |
|---|---|---|
| `check_key(source, key)` | `memory=1024`, `storage_options` | `KeyCheck`: `is_key`, `columns`, `rows`, `keys`, `duplicates`, `empty`, `matches`, `assert_match(max_duplicates=0, max_empty=0)` |
| `compare_schemas(source, target)` | `ignore`, `column_map`, `loose_names`, `storage_options` | `SchemaResult`: `matches`, `assert_match(strict=False)`, `only_source`, `only_target`, `changed` (each a `ColumnChange`: `column`, `source`, `target`, `change`), `same` (how many), `not_found`, `column_map` |
| `compare_profiles(before, after)` | `ignore`, and [the limits](#two-profiles) | `DriftResult` (**table**): `matches`, `assert_match()`, `summary()`, `changes` (each a `ProfileChange`: `column`, `what`, `before`, `after`), `not_checked`, `not_found` |
| `compare_vectors(source, target, vector, key)` | `threshold=0.999`, `memory`, `storage_options` | `VectorResult`: `only_source`, `only_target`, `both`, `identical`, `different` (each a `VectorDifference`: `key`, `reason`, `similarity`), `mean_similarity`, `centroid_similarity`, `source`, `target`, `source_vectors`, `target_vectors` |
| `profile_vectors(source, vector)` | `storage_options` | `VectorStats`: `rows`, `missing`, `dimensions`, `zero`, `invalid`, `normalized` |
| `delta(table, version)` | `as_of` | A `DeltaTable`, to pass as a source or target |
| `sql(query, connection)` | | An `SqlQuery`, to pass as a source or target |
| `api(url)` | [see below](#web-apis) | An `Api`, to pass as a source or target |

`LolusomError`, a `ValueError`, means that the data could not be read or compared. `MismatchError`, an `AssertionError`,
only comes from an `assert_match`. A file that is not there is a `FileNotFoundError`.

## Sources

The same locations work in Python and on the command line, and the two sides of a compare can differ:

| Location | Read as |
|---|---|
| `orders.csv`, `orders.parquet`, `orders.pq` | One file |
| A folder with a `_delta_log` in it | A Delta table, latest version. In Python, `lolusom.delta` gives [another](usage.md#what-did-a-load-change) |
| Any other folder | All its CSV or Parquet files, subfolders included, as one table. The columns can be in any order, and some files may have more than others: those are null for the rest. A column that is gone while another is new is an error, as it may be renamed. In Parquet files, the type in the first file that has a column must hold every value of the others. The columns of each Parquet file are read first, which is one small request per file in cloud storage. A folder name such as `day=2026-01-31` becomes a column, which the other side need not have |
| `s3://`, `gs://`, `az://`, `abfss://` | The same three cases, in cloud storage |
| `https://` | One file on a web server. A user and password can be in the address: `https://user:password@host/orders.csv` |
| A SQL query | Its result, from a database: see [below](#databases) |
| A web API | Its records, page by page: see [below](#web-apis) |

Cloud settings and credentials come from `AWS_*`, `AZURE_*` and `GOOGLE_*` environment variables, or are given directly,
which wins:

```python
lolusom.compare("orders.csv", "s3://bucket/orders/", storage_options={"aws_region": "eu-west-1"})
```

```sh
lolusom keydiff orders.csv s3://bucket/orders/ --storage-option aws_region=eu-west-1
```

Keep secrets in environment variables: command-line arguments end up in shell history. lolusom leaves passwords, and what follows
a `?` in a web address, out of its messages and reports. A file at `http://` is an error, unless you give the storage
option `allow_http=true`, and an address with `https://` may not lead to `http://`. See [SECURITY.md](../SECURITY.md). Remote CSV files are first
downloaded to a temporary file; Parquet is read in place.

What would leave out data without a word is an error: a compressed file in a folder, a Delta table inside one, a damaged
Parquet file, a quote in a CSV file that is never closed.

A CSV file has to be UTF-8 with commas; [`lolusom.messy`](usage.md#a-messy-export) reads others. It is read twice, first to find the types, over all of its rows. A column becomes
numbers only if each keeps all its digits: `007`, or a number too long for its type, makes the column text. So does
a date that does not exist. In a folder, all files together decide.

### DuckDB and Spark

Both hand over their data as Arrow, from Python:

```python
con = duckdb.connect("shop.duckdb")
lolusom.compare(
    con.cursor().sql("SELECT * FROM orders"), con.cursor().sql("SELECT * FROM orders_copy"), key="order_id"
)

lolusom.compare(spark.table("orders").toArrow(), "orders.parquet", key="order_id")
```

- A result that can only be read once, such as a pyarrow `RecordBatchReader`, is empty the second time.
- DuckDB can only have one open result on a connection, so give each side its own `cursor()`.
- Spark needs version 4 for `toArrow()`, which brings the whole result into the memory of the driver. For a large
  table, select only the columns you need, or point lolusom at the files or Delta table behind it.

### Databases

Either side can be a query, on any database with an ODBC driver. SQL Server and PostgreSQL are tested. Others can be
tried, but check a few values first: each driver has its own ways.

```python
orders = lolusom.sql(
    "SELECT order_id, order_date FROM sales.orders",
    "Driver={ODBC Driver 18 for SQL Server};Server=myserver;Database=shop;Trusted_Connection=yes",
)
lolusom.compare(orders, "s3://bucket/orders/", key="order_id", date="order_date")
```

On the command line, put the connection string in an environment variable, since it can hold a password, and write
the query after `sql:`. Set `LOLUSOM_TARGET_CONNECTION` too if the target is on another database:

```sh
export LOLUSOM_CONNECTION="Driver={ODBC Driver 18 for SQL Server};Server=..."
lolusom keydiff "sql:SELECT order_id FROM sales.orders" s3://bucket/orders/
```

- The result is read a part at a time, so it can be larger than memory: two queries of 5 million rows each took 16 s
  and 300 MiB. Select only the columns you need.
- A query is one SELECT. If it gives a second table, that is an error.
- The query runs as written, with whatever rights the connection has. Use an account that can only read.
- Two large tables can be compared [without reading most of them](#skipping-equal-days).
- `datetimeoffset` is read as UTC, `datetime2` to the microsecond, and `char` without its padding.
- A `uniqueidentifier` comes in capitals, as SQL Server writes it. If the other side has small letters, use
  `LOWER(CONVERT(char(36), id))`.
- A value longer than 65 536 characters is an error, not cut short.
- PostgreSQL needs [its own driver](https://odbc.postgresql.org/), with a connection string such as
  `Driver={PostgreSQL Unicode(x64)};Server=myserver;Port=5432;Database=shop;Uid=me;Pwd=...`. Times with a time zone are
  read as UTC, so the query runs with its time zone set to UTC. The driver does not say that they have one, so
  `compare_schemas` calls that a changed time zone, while the values are compared as they should be. A `numeric` without
  a size, and so also a `sum()` of any, is read as text to keep every digit: cast it, as in `amount::numeric(12, 2)`, for
  an average and quartiles. A time of `infinity` comes as the year 9999, which is how the driver gives it. It also gives wrong years for dates before
  the year 1 and after 9999: cast those to text. A `numeric` with a negative scale is an error.
- Windows has ODBC built in. On Linux and macOS, install unixODBC, and on each the driver for your database.

#### Skipping equal days

For a query with a `date` column, the database can count its own rows per day first. Then only the days that differ are
read. The other side is a query too, or a path or URL, such as a Delta table. Of that, only the date (and the totals) is
read to count:

```python
lolusom.compare(orders, orders_copy, key="order_id", date="order_date", skip_equal_days=True)

lolusom.compare(orders, orders_copy, key="order_id", date="order_date", skip_equal_days=True,
                values=True, day_totals=["amount", "quantity"])
```

Two PostgreSQL tables of 5 million rows, with rows missing on 2 of 730 days and one cent more in 5 other rows:

| | Time | Missing rows found | Changed rows found |
|---|---|---|---|
| Read everything, compare values | 31 to 34 s | 2740 | 5 |
| `skip_equal_days` | 2 s | 2740 | not looked for |
| `skip_equal_days`, with values and `day_totals="amount"` | 3.4 s | 2740 | 5 |

**It is a quick check, not a full one.** The result's summary says how many days were not read.

- Without totals, a day with one row missing and another too many looks equal. So `values` needs `day_totals`.
- With totals, a day also differs if a column adds up to another number, or has another number of empty values. What is
  still missed is a change in a column you did not name, and changes that cancel out, such as one more here and one
  less there. Now and then, compare everything.
- Totals are for columns of numbers. Whole and decimal numbers are added up exactly, and floating-point ones are compared
  to about 12 digits.
- A day is that in UTC for times with a time zone, on both sides.
- The query is used inside another one, so on SQL Server it cannot have `ORDER BY` or start with `WITH`.
- On the command line: `--skip-equal-days --day-total amount`.

### Web APIs

Either side can be a web API that gives JSON records a page at a time:

```python
orders = lolusom.api(
    "https://api.example.com/v1/orders",
    params={"created_from": "2026-01-01", "limit": 500},
    headers={"Authorization": f"Bearer {token}"},
    records="data.orders",       # where the list is; can be left out if it is the only one
    next="paging.next",          # where the next page's URL is
)
lolusom.compare(orders, "s3://bucket/orders/", key="id", date="created_at")
```

Give the one way the API uses to get the next page. With none, the `Link` header is followed, as GitHub's API needs:

| Setting | For an API that |
|---|---|
| `next="paging.next"` | gives the next page's URL in the answer |
| `cursor="next_cursor", cursor_param="cursor"` | gives a value to send back |
| `page_param="page"` | takes a page number, from `first_page` (1) |
| `offset_param="offset"` | takes how many records to skip |

**A missed page would look like missing keys**, so lolusom stops with an error when it cannot be sure it has them
all: a page that fails five times, the same page twice, or an answer that hints at more pages than were read. If the
answer has the total number of records, give it too, as in `total="meta.total"`, and it is checked. An API that cuts
off its answer without any hint cannot be caught, so do check the paging settings against its documentation. An API that
ignores the page number and gives a slightly different answer each time would be read without end, unless it has a `total`.

On the command line, put the same settings in a JSON file. `${NAME}` in a header or parameter is filled in from that
environment variable, so the token need not be in the file:

```json
{
  "url": "https://api.example.com/v1/orders",
  "headers": {"Authorization": "Bearer ${ORDERS_TOKEN}"},
  "records": "data.orders",
  "next": "paging.next"
}
```

```sh
lolusom keydiff api:orders.json s3://bucket/orders/ --key id --date created_at
```

- A column with a number that is too long to keep all its digits becomes text.
- Nested objects become columns such as `customer.id`. Lists stay as JSON text.
- Dates and times are recognised, and times are read as UTC.
- A busy server is asked again after the wait it asks for, up to two minutes.
- Headers are never sent to another server, even if the API points there, and neither are the `params`.
- An API at `https://` that gives a link with `http://` for the next page is an error. Use `page_param` or `offset_param` if it has these.
- Only `GET` requests, so no GraphQL.

## Large data

`compare` holds up to 1 GiB of keys in memory, and puts the rest in a temporary file that is deleted at the end.
Change the limit with `memory=` in Python or `--memory` on the command line, in MiB. Timings for two Parquet files of
text keys, with 0.1% missing on each side, on a laptop (Intel i5-1155G7, 8 threads, 16 GB):

| Keys per side | Default: time | Peak memory | `--memory 100`: time | Peak memory |
|---|---|---|---|---|
| 1 million | under 1 s | 70 MiB | | |
| 10 million | 2 s | 490 MiB | 2 s | 95 MiB |
| 50 million | 15 to 34 s | 590 MiB | 24 s | 220 MiB |

Single runs at 50 million vary up to twofold. In the comparison below, the middle of five runs was 11 s, with the files in the
disk cache.

The keys found on one side only are the result, and always stay in memory: about 130 bytes each. So 10 million
missing keys need about 1.3 GB, whatever the limit. The temporary file holds your keys, unencrypted, in the system's
temporary folder; set `TMPDIR` (`TMP` on Windows) to use another.

Comparing values takes longer, as there is more to read. Two local Parquet files of 10 million rows and 12 columns, about
275 MB each, with 10 000 rows missing and 1200 changed:

| | Time | Peak memory |
|---|---|---|
| lolusom, `memory=200` | 4.5 to 5.7 s | 290 MiB |
| lolusom, default | 5.9 to 7.1 s | 845 MiB |
| DuckDB, a full join | 3.5 to 4.6 s | 1.9 GiB |

DuckDB only counted here, and lolusom also listed the changes. One run of lolusom, right after other heavy work, took 22
s. Local files are read twice: first for a fingerprint of each row, then for the values of the rows that differ. So they
must not change in the meantime: if they have another number of rows the second time, that is an error. Anything else is read once, and its values go to the temporary file if they do not fit
in memory. That is only as fast as your disk, and so is a comparison in which nearly every row differs: that took 34 to
58 s here.

**Compared with other tools.** The same job, counting the keys in both and listing the missing ones in order, in
Python on the same laptop, with DuckDB 2.0, Polars 2.2, pandas 3.1 and DataComPy 1.3:

| | 10 million keys a side | Peak memory | 50 million | Peak memory |
|---|---|---|---|---|
| lolusom | 1.6 s | 495 MiB | 11 s | 600 MiB |
| DuckDB | 2.1 s | 1.4 GiB | 12 s | 6.1 GiB |
| Polars | 3.9 s | 2.1 GiB | 25 s | 6.8 GiB |
| pandas | 15.9 s | 4.7 GiB | not tried | |
| DataComPy | 16.3 s | 4.8 GiB | not tried | |

These are the middle times of three runs (10 million) and five runs (50 million) with the files already in the disk
cache. Single runs at 50 million varied up to twofold. When the files had to come from disk, lolusom took 24 to 49 s
there, DuckDB 17 to 27 s and Polars 21 to 25 s. DuckDB and Polars use the memory they are given: held to 1 GB, DuckDB
used 1.1 GiB and took 38 s. They are general tools that do far more than this. The data is generated, and this was
measured by lolusom's own author, so try it on yours.

For `profile`, against DuckDB's `SUMMARIZE` and Polars' `describe()` with `approx_n_unique()`, on Parquet files, the
middle times of five runs from the disk cache:

| | 10 million rows, 12 columns | Peak memory | 50 million rows, 3 columns | Peak memory |
|---|---|---|---|---|
| lolusom | 2.8 s | 133 MiB | 4.7 s | 69 MiB |
| DuckDB | 6.3 s | 397 MiB | 5.4 s | 189 MiB |
| Polars | 2.3 s | 1.3 GiB | 3.4 s | 1.7 GiB |

The three do not do quite the same: only lolusom also finds the most common values and tells whether a column is unique,
and only Polars has exact quartiles at any size. The check for unique columns is most of lolusom's memory in the first
test; in the second, one column is in order, and the other is past the limit. Times move by a few tenths of a second from one round to the next, so the first test is close between
lolusom and Polars. A text column with more distinct values than are counted exactly, as in the second test, is
shared by four threads; any other column is worked on by one at a time.

To repeat the first table:

```sh
cargo build --release --workspace --bins --examples
cargo run --release -p lolusom-sources --example generate_keys -- 10_000_000 data/10m
python scripts/bench.py target/release/lolusom keydiff data/10m/source.parquet data/10m/target.parquet
```

## Command line

This is a separate program, which `pip install lolusom` does not bring. Build it with `cargo build --release`: see
[Contributing](../CONTRIBUTING.md#build).

```sh
lolusom keydiff examples/data/source.csv examples/data/target.parquet
```

```text
source  examples/data/source.csv  key customer_id: 7 rows, 5 keys, 1 duplicate, 1 empty
target  examples/data/target.parquet  key customer_id: 5 rows, 5 keys, 0 duplicate, 0 empty

only source:        2  -> keydiff-out/only_source.csv
only target:        2  -> keydiff-out/only_target.csv
both:               3
```

Options:
`--key <COLUMN>` picks the key column (default: the first), and `--out <DIR>` sets the output folder (default:
`keydiff-out`).

`--values` compares the other columns too, and writes `changed.csv`, with one line per changed value. `--ignore`,
`--value COLUMN` and `--tolerance amount=0.01` work as in Python. `--report FILE.html` writes a page to share, and
`--check` sets the exit code:

```sh
lolusom keydiff orders.csv "sql:SELECT * FROM orders" --key order_id --values --ignore loaded_at --check
```

For several key columns, repeat `--key`. `--date` adds counts per day, and `by_day.csv` in the output folder;
`--since` and `--until` limit the days:

```sh
lolusom keydiff examples/data/order_lines_source.csv examples/data/order_lines_target.csv \
    --key order_id --key line_no --date order_date
```

```text
2 of 4 days have gaps:

day         only source  only target  both
----------  -----------  -----------  ----
2026-01-05  2            0            1
2026-01-07  0            1            1
```

```sh
lolusom profile examples/data/source.csv
```

```text
examples/data/source.csv: 7 rows, 3 columns

column       type    fill    blank  distinct  unique  min         max         top values
-----------  ------  ------  -----  --------  ------  ----------  ----------  ----------------------------------------------
customer_id  Utf8    85.7%   0      5         no      C001        C005        C004 (2), C001 (1), C002 (1)
name         Utf8    100.0%  0      6         no      Ada         Unknown     Dev (2), Ada (1), Ben (1)
signup_date  Date32  100.0%         3         no      2026-01-04  2026-01-06  2026-01-05 (3), 2026-01-04 (2), 2026-01-06 (2)
```

Columns of numbers, which this file has none of, get a second table with their average, spread and quartiles.

`--top <N>` sets how many common values to show (default: 3). `--column NAME` profiles only that column; repeat it for
more. A `~` before a number marks an estimate.

Also there:

| Option | Of | |
|---|---|---|
| `--connection`, `--target-connection` | all, and `keydiff` and `vectors` | The connection string for a `sql:` query, and for that of the target if it is another. The environment variables `LOLUSOM_CONNECTION` and `LOLUSOM_TARGET_CONNECTION` are safer |
| `--storage-option NAME=VALUE` | all | A cloud setting; repeat it for more |
| `--map SOURCE=TARGET` | `keydiff` | A column with another name in the target; repeat it for more |
| `--max-changed ROWS` | `keydiff` | How many changed rows to write to `changed.csv` |
| `--threshold NUMBER` | `vectors` | The similarity below which vectors differ (default: 0.999) |
| `--memory MIB` | all but `profile` | Memory before a temporary file is used |

`lolusom COMMAND --help` lists them all. An error always gives exit code 2.
