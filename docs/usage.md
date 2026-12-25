# Using lolusom in a data framework

For the people and AI assistants who add lolusom 0.3.0 to a pipeline. It covers Delta tables, Parquet and SQL Server, on
Windows, Linux and Microsoft Fabric. Use only the names in this guide: anything else may not exist.

lolusom answers two questions after a load: **did every row arrive, and are the values right?** It compares a source and
a target by key, and gives the exact rows that are missing or changed. It only reads. It never writes to your tables.

## Install

```sh
pip install lolusom
```

| System | SQL queries |
|---|---|
| Windows | Yes |
| Linux and Fabric | No: see [below](#sql-server-from-linux) |

- Python 3.11 or later, 64-bit. It needs no other packages. `to_polars()` needs Polars; `to_pandas()` needs pandas and
  pyarrow.
- Everything else works the same on both. Linux needs glibc 2.28 or later, as in Red Hat 8 or Ubuntu 20.04.

## The check to put after a load

```python
import lolusom

result = lolusom.compare(
    "C:/lake/silver/orders",        # the source: the folder of a Delta table
    "C:/lake/gold/orders",          # the target
    key="order_id",                 # or several: ["order_id", "line_no"]
    values=True,                    # compare the other columns too, not only the keys
    ignore=["loaded_at"],           # columns that are meant to differ
    date="order_date",              # optional: also say which days differ
)
result.assert_match()               # raises lolusom.MismatchError if anything differs
```

Always give `key`. Without it, the first column is used.

### Against SQL Server

```python
target = lolusom.sql(
    "SELECT * FROM dbo.orders",
    "Driver={ODBC Driver 18 for SQL Server};Server=myserver;Database=sales;Trusted_Connection=yes",
)
result = lolusom.compare("C:/lake/silver/orders", target, key="order_id", values=True, ignore=["loaded_at"])
```

- Read the connection string from a secret store or an environment variable. Never write a password in code or in a log.
- Use a login that can only read, and name the columns you need instead of `*` for a wide table.
- The Microsoft ODBC driver has to be installed.
- Only a connection string can be given, not an access token.
- **A `uniqueidentifier` comes in capitals**, and keys and values are compared with their case. If the other side has
  small letters, every row differs. Select it as `LOWER(CONVERT(char(36), order_guid)) AS order_guid`.
- A query is one SELECT. A second one is an error.

### SQL Server from Linux

The Linux file raises a `LolusomError` for `lolusom.sql`. Read the table with a library you have there, and pass in the
result. It has to fit in memory:

```text
frame = pandas.read_sql("SELECT order_id, order_date, amount FROM dbo.orders", connection)
result = lolusom.compare("/lake/silver/orders", frame, key="order_id", values=["order_date", "amount"])
```

### Other column names in the target

```python
result = lolusom.compare(
    "C:/lake/silver/orders", "C:/lake/gold/order_facts", key="order_id", values=True, ignore=["loaded_at"],
    column_map={"order_id": "OrderKey", "amount": "NetAmount"},     # the source's name, then the target's
)
```

Use the source's names in `key`, `values`, `ignore`, `tolerance` and `date`. The result has them too. Without `values`, only
the names of the key and the date are looked at.

A pandas table with an index of its own brings a column `__index_level_0__`, which the target then lacks: use
`frame.reset_index(drop=True)`.

If the names differ only in how they are written, such as `OrderID` and `order_id`, or `Net Amount` and `NetAmount`, use
`loose_names=True` in place of the list. Then capitals, `_`, spaces and other signs do not count, but for a sign between two
digits: `col_1_2` is not `col_12`. So `discount` and `discount_%` are taken for one column if each side has one of them.
`result.column_map` has the names that were matched, for your log:

```python
result = lolusom.compare("C:/lake/bronze/orders", "C:/lake/silver/orders", key="OrderID", values=True, loose_names=True)
lolusom.compare_schemas("C:/lake/bronze/orders", "C:/lake/silver/orders", loose_names=True).assert_match()
```

A column with the very same name goes first, and so does one in `column_map`: use both if some names are really different.
If two columns of one side are alike, such as `OrderID` and `order_id`, it is an error if any of them is compared, and
`column_map` can tell them apart. It does not go with `skip_equal_days`.

## A wrapper for a framework

```python
def check_copy(source, target, key, *, ignore=(), date=None, tolerance=None, column_map=None, report=None):
    """Compares two tables. Returns what to log, and does not raise if they differ."""
    result = lolusom.compare(
        source, target, key, values=True, ignore=list(ignore), date=date, tolerance=tolerance, column_map=column_map
    )
    if report and not result.matches:
        result.save_report(report)
    return {
        "matches": result.matches,
        "source_rows": result.source.rows,
        "target_rows": result.target.rows,
        "missing_in_target": len(result.only_source),
        "extra_in_target": len(result.only_target),
        "changed_rows": result.changed_count,
        "changed_by_column": {name: n for name, n in result.changed_by_column.items() if n},
        "repeated_keys": {"source": result.source.duplicates, "target": result.target.duplicates},
        "rows_without_key": {"source": result.source.empty, "target": result.target.empty},
        "days_to_reload": [
            str(d.day) for d in result.by_day if d.only_source or d.only_target or d.changed_count
        ],                                  # result.repairs().days also has the old day of a row that moved
        "summary": result.summary(),
    }
```

The caller decides whether to stop. Two kinds of errors, to treat differently:

| Error | Means | Do |
|---|---|---|
| `lolusom.MismatchError` (an `AssertionError`), only from an `assert_match` | The data differs | Report it, or reload |
| `lolusom.LolusomError` (a `ValueError`), `FileNotFoundError` | The check itself could not run | Fix the setup. Never count it as a pass |

## Reading the result

| | |
|---|---|
| `result.matches` | `True` if `assert_match()` would pass |
| `result.only_source`, `result.only_target` | Keys on one side only, as text. For several key columns, tuples of text |
| `result.both` | How many keys are on both sides |
| `result.changed` | Rows with `.key`, `.day` and `.values`: `{"amount": ("30", "33")}`, the source first. The first 100 000 |
| `result.changed_count`, `result.changed_by_column` | All changed rows, and how many per column |
| `result.columns_only_source`, `result.columns_only_target` | Columns that could not be compared |
| `result.source`, `result.target` | Each with `.rows`, `.keys`, `.duplicates` and `.empty` |
| `result.by_day` | With `date`: `.day`, `.only_source`, `.only_target`, `.both`, `.changed_count` for each day |
| `result.repairs()` | The keys to insert, update and delete, and the days to reload: see [below](#repair-the-target) |
| `result.summary()` | The result in a few lines of text, good for a log |
| `result.to_polars()`, `result.to_pandas()` | One row for every difference |
| `result.save_report("report.html")` | A page to share |

`changed`, `changed_count`, `changed_by_column` and `columns_only_...` raise an error without `values`.

Allow some differences like this:

```python
result.assert_match(max_only_source=10, max_only_target=0, max_changed=0, max_duplicates=0, max_empty=0)
```

## Rules to know

- **Give the folder of a Delta table, never the Parquet files in it.** Old files stay there after a delete or an update,
  so reading them brings back rows that are gone. The folder is read at its latest version. Rows that are only marked as
  deleted (deletion vectors) are left out.
- **A plain folder of Parquet or CSV files**, without a `_delta_log`, is read as one table, subfolders included. The
  columns can be in any order. In Parquet files, types may differ, such as Int32 and Int64, if the type in the first file that
  has the column can hold every value. If not, the error says which column. Files and folders that start with `_` or `.`
  are left out. A compressed file, or a Delta table inside the folder, is an error.
- **A file with more columns than the others** is fine, in CSV and Parquet folders: a column that came later is null for the
  rows of the files without it. If a file lacks a column and has a new one instead, that is an error which names both, since
  the column may have a new name.
- **Folder names** such as `day=2026-01-31` or `store=001` become columns: a date if all are written like that one, else
  text just as written. If the other side has numbers in that column, `04` equals 4. If the target lacks the column, that
  is mentioned but is no difference: it is in `columns_only_source`, and `matches` can still be `True`. So if the target
  must have it, compare the columns too, with `compare_schemas(...).assert_match(strict=True)`.
  A file that is next to such folders, and not in one, gets null there.
- **A comma at the end of the header** of a CSV file, as in `id,name,`, gives one more column, with an empty name.
- **In a CSV file**, a column is only read as numbers if none loses anything by it. One value such as `007`, a number that
  is too long, or a date such as `2026-02-30` makes the whole column text. If the other side has the column as text, it is
  compared exactly as the file has it: `1.10` is not `1.1` then.
- **For an older version of a Delta table**, use `lolusom.delta`: see [below](#what-did-a-load-change).
- **Do not write to files while they are compared.** Local files are read twice. A Delta table may be written to: one
  version is read from start to end.
- **Values are compared by meaning.** `10.50` equals `10.5`, a decimal equals the same floating-point number, and a date
  equals midnight on that day. Times are compared in UTC, and one without a time zone is taken to be UTC. `True` equals 1,
  but not 5. A whole number that lost digits on its way through floating point is another number.
- **Null equals empty text.** Any other text has to be the same letter for letter, and spaces count.
- **Columns are matched by name.** If the target lacks a column of the source, that is a difference: name it in
  `ignore` if it is right. Extra columns in the target are only mentioned.
- **A number loses digits in a small type.** Against a `real` or Float32 column, only the digits that such a column can
  hold are compared, so use `compare_schemas` too: it calls that column narrower.
- **For rounding**, use `tolerance=0.01`, or per column `tolerance={"amount": 0.01}`.
- **A row whose day differs between the two sides is a difference**, also if you do not compare the `date` column. Name that
  column in `ignore` if it is right.
- **Two columns with the same name** are an error, if either is needed.
- **For repeated keys**, the first row counts, and `assert_match` fails unless `max_duplicates` allows it. The values of the other rows are not
  compared, so for a table that keeps history, make the start date part of the key. With `since` and `until`, only repeats
  on those days count.
- **Two empty sides do not pass**, since that usually means that nothing was read.

## An incremental load

`since` and `until`, both included, limit what is reported. Both sides are still read in full. A row counts if its day on
either side is within them. If there is none at all, the check does not pass. A row without a date on both sides, or on the
only side that has it, does not count: `result.undated` and `summary()` say how many keys that leaves out. Compare without `since`
and `until` now and then to look at those too.

```python
result = lolusom.compare(
    "C:/lake/silver/orders", "C:/lake/gold/orders", key="order_id", date="order_date",
    since="2026-01-03", until="2026-01-04", values=True, ignore=["loaded_at"],
)
```

To read less, pass in only the rows you want, from anything that speaks Arrow (Polars, pandas, pyarrow, DuckDB):

```python
import polars as pl

def january(path):
    return (
        pl.scan_delta(path)
        .filter(pl.col("order_date").is_between(pl.date(2026, 1, 1), pl.date(2026, 1, 31)))
        .collect()
    )

result = lolusom.compare(
    january("C:/lake/silver/orders"), january("C:/lake/gold/orders"), key="order_id", values=True, ignore=["loaded_at"]
)
```

If one side is a SQL query, and the other a query too or a path or URL such as a Delta table, add
`skip_equal_days=True, day_totals=["amount"]` with a `date`: both sides are first counted and added up per day, and only
the days that differ are read from the database. It is a quick check that can miss changes in other columns, so also run
a full one now and then.

```python
result = lolusom.compare(
    lolusom.sql("SELECT * FROM sales.orders", connection), "C:/lake/gold/orders", key="order_id", date="order_date",
    values=True, skip_equal_days=True, day_totals=["amount"],
)
result.days_skipped
```

## What did a load change?

`lolusom.delta` gives one version of a Delta table, wherever a source or target goes:

```python
result = lolusom.compare(
    lolusom.delta("C:/lake/gold/orders", version=-1),      # the version before the latest
    "C:/lake/gold/orders",                                 # the latest
    key="order_id", values=True,
)
result.only_source      # rows that the last write removed
result.only_target      # rows that it added
result.changed          # rows that it changed: the value before, and after

lolusom.delta("C:/lake/gold/orders", version=12)
lolusom.delta("C:/lake/gold/orders", as_of="2026-01-31 08:00")      # UTC, or a datetime with a time zone
```

- Every write makes a version, also one that only tidies up files, such as `OPTIMIZE`. If a load writes more than once,
  note the version number before it starts, and use that.
- A vacuum deletes the files of old versions, by default those of more than 7 days ago. Reading such a version is an
  error, not an empty table.
- `as_of` goes by the time of the files in the log. In a table that was copied, those are the times of the copy: use
  `version` there.
- It does not go with `skip_equal_days`.

## Repair the target

```python
result = lolusom.compare(source, target, key="order_id", date="order_date", values=True)
repairs = result.repairs()
repairs.insert, repairs.update, repairs.delete      # keys, as text
repairs.days            # or load these days again: [datetime.date(2026, 1, 3), ...]
repairs.to_polars()     # one row per key: action, order_id, day, with the key in the type the source has
```

lolusom changes nothing itself. Join the table from `to_polars` or `to_pandas` with the source on the key. The
lists such as `repairs.insert` hold the keys as text.

- `delete` lists all that only the target has. Check that this is not history that the source no longer keeps.
- `days` has both days of a row whose date changed. `None` in it stands for rows without a date.
- Without `values`, `update` is empty, since changes were not looked for.
- If the list would not be complete, `repairs()` is an error that says why, never a short or empty list. That includes rows
  that repeat a key or have none, on either side. `repairs(partial=True)` leaves only those out and lists the rest: then
  `result.source` and `result.target` say how many there are, in `.duplicates` and `.empty`.
- It is also an error if the target lacks a column, since loading rows again does not add it: name it in `ignore`, or use
  `partial=True`.
- It is also an error if keys are missing after `skip_equal_days`, since a key can be on a day that was not read. Compare
  without it, or use `partial=True`.
- What `since` or `until` left out is not in the list. So compare again after a repair.

## Did the columns change?

```python
schemas = lolusom.compare_schemas("C:/lake/silver/orders", "C:/lake/gold/orders", ignore=["loaded_at"])
schemas.assert_match()              # lolusom.MismatchError: amount: Decimal128(12, 2) in the source, ...
schemas.only_source, schemas.only_target
schemas.changed                     # [ColumnChange(column="amount", source=..., target=..., change="narrower")]
```

It fails if the target lacks a column, or has one of another kind (`"kind"`) or that cannot hold every value of the source
(`"narrower"`). New columns, `"wider"` ones, and times of which one side has a time zone (`"time zone"`) are listed, and fail
only with `assert_match(strict=True)`. Types that hold the same are the same, whatever each system calls them, so a SQL
Server table can be compared with its copy in Delta. The types of a CSV file are only a guess, so there only another kind counts. Of a query, only the columns matter: add `WHERE 1 = 0`.

Compare with `lolusom.delta(table, version=-1)` to see what a load did to the columns.

## Does this load look like the last one?

Values can all be copied right, and still be wrong at the source. This compares two profiles of a table, without the data
of the one before:

```python
from pathlib import Path

saved = Path("C:/lake/profiles/orders.json")
now = lolusom.profile("C:/lake/gold/orders", top=50)
if saved.exists():
    before = lolusom.ProfileResult.from_json(saved.read_text(encoding="utf-8"))
    drift = lolusom.compare_profiles(before, now, ignore=["loaded_at"])
    print(drift.summary())          # email: nulls was 1.2%, now 34.0%
    drift.changes                   # each with .column, .what, .before and .after
    drift.assert_match()            # raises lolusom.MismatchError if anything moved too far
saved.write_text(now.to_json(), encoding="utf-8")       # only a load that looked right becomes the new "before"
```

These always count: a new or missing column, another kind of type (text for a number, not Int32 for Int64), and
nulls or repeats in a column that could be a key. That is one of these kinds, in which all values were different in the last
load. Nulls count if it had none, and repeats also if up to 1 in 20 was null. NaN and infinite numbers
count as null here, since numpy has NaN for a number that is missing:

- whole numbers, also if they are stored as decimals, as pandas does with ids of which one is missing;
- text of which the smallest and largest value have a digit in them, such as `SO-10023`;
- days with a row for each, or at least for one in three. Days stored as times at midnight are fine.

Not in amounts with decimals, times of events, or days with large gaps such as birth dates: those can all be different and
still be no key.

The message says how many repeats there are: the rows with a value that another row has already, so 1 for a value that comes
twice. In a column with too many different values to count exactly, it only says "repeats": profile with
`exact_distinct=True` to have the number there too.

From a load of 1,000 rows on, one repeat is enough. A column that is no key can be unique there by chance too, such as the
customer number on 1,000 orders of a shop with a million customers: put `("customer_id", "key")` in `ignore`, which leaves
out only this check.

After a load of under 1,000 rows, a few nulls or repeats can be chance: an order number can be unique in 250 rows and come
twice in the next 250. So nulls count there only if as many would have shown in the last load too, and repeats if one of
these is true:

- as many would have shown in the last load too;
- every row came twice, or three times, in a load of at least 3 rows;
- the column has the same values as in the last load, by their number, smallest and largest, on more rows. That is a table
  loaded as a whole, of at least 10 rows, in which one row came twice.

Use [`check_key`](#is-it-a-key) for what must be a key in each load.

The rest has limits, given here as they are by default. `None` leaves a check out.

| Limit | Fails when |
|---|---|
| `rows=0.5` | There are over 50% more or fewer rows. In small loads, what can be chance is left out, such as 40 rows after 20. A limit below 0.5 is exact: `rows=0` allows no change at all |
| `nulls=0.05` | The share of nulls, empty texts, or numbers that are NaN or infinite moves by over 5 points, such as from 1% to 7%, or numbers below 0 go from a few to over 5 points more, or from at least 20 to none |
| `values=0.1` | One value's share moves by over 10 points, such as many zeros, `N/A`, NaN or 1900-01-01. In a column with few values, also if one is new or gone |
| `distinct=0.5` | The number of different values moves by over 50%, and not along with the rows |
| `mean=0.5` | The average moves by over half a standard deviation, or numbers below 0 appear, and more than a few |
| `spread=0.5` | The standard deviation moves by over 50% |
| `scale=0.05` | All numbers of a column are multiplied by one factor of over 5%: see below for how many rows that needs |

- In names, addresses and other text, `values` is also for how it is written: the share of the rows with any letter in them
  ("letters"), as when notes and prices were swapped, in quotes ("quotes"), with spaces before or
  after the text ("spaces") or twice in a row inside it ("double spaces"), all in capitals or all in small letters, starting
  with a small letter ("small first letters"), and with the same greatest length where there were longer ones before
  ("cut off"). `mean` is also for how long the text is on average ("length"). In a large column, this looks at a part of the
  rows.
- New and gone values are for categories, such as a status: not for dates, decimals, or a column in which every value is
  different.
  "Few values" is as many as `top`, so use `top=50` for columns with up to 50 different ones. Use the same `top` each time.
- The defaults are a start. A table that is loaded per day moves more than one that only grows: try them on some loads
  that were right, then set your own.
- What can be chance does not count. With fewer than 30 rows, only rows, columns, types, keys and nulls are checked. In 100 rows
  with 24 different values, a value that is gone only shows if about 9 were to be expected.
- **Amounts with a few very large ones** make "std" or "mean" move by themselves: use `spread=None`, or put the two in `ignore`.
- **Prices that are all 10% too high** only show in enough rows. In a test with prices from about 1 to 400, that was found
  in 13 of 20 loads of 5,000 rows and in all of 50,000, but hardly ever in 300. Numbers that lie close together, such as
  weights, needed 300.
- Names that belong to a load are new each time, such as a month, a weekday or a file name. Put those columns in `ignore`.
- **To leave out one check of one column**, put the two in `ignore`, next to whole columns. The name of the check is the
  `what` of the change: `ignore=["loaded_at", ("amount", "negative"), ("amount", "smallest"), ("customer_id", "key")]`.
  `key` stands for repeats and for a few nulls in what was a key; many nulls are "nulls".
  From a settings file in JSON or YAML, a list of the two works too: `["amount", "negative"]`.
- **A name in `ignore` that neither profile has** may be misspelled. It is in `drift.not_found`, and in the messages if anything
  is reported. One list can be for many tables, so only a pair also gives a `UserWarning`. `compare_schemas` has `not_found`
  too. `compare` is strict: there, a column that the source does not have is an error.
- Columns from folder names are only checked for being there.
- Numbers that go on where the last load stopped are fine, such as ids, week numbers or a meter, also with some late rows.
  So are new ids in text, if they are written like the old ones: `SO-10045` after `SO-10023`.
- Ids that are written in a new way are reported, such as `X15000` after `SO-10023`, if over 10% of the rows have them (the
  limit is `values`): `written in a new way: "X#" (100.0%), was mostly "SO-#"`. `#` stands for digits, and `*` for letters
  and digits mixed. Only the letters and signs count, not how many digits.
- If some rows were written that way already, it is reported once their share moves by over 10 points too, and so are dates
  in another style: `written as "A, A" 90.0%, was 30.0%`.
- Text with too many forms for that, such as postcodes, names and notes, is told by how it is built: `"*" (100.0%), was mostly
  "# A"` if an IBAN came where `1234 AB` was. There, `A` is for one or more words, whatever the letters, and `W` for those of an
  alphabet without capitals, such as Chinese. This is "form" too, and finds other quotes such as `“Ann”`, and `Last, First` for
  `First Last`. Two codes that are built the same way, such as `SO-1234` and `AB-9876`, are not told apart if there are more
  than 20 kinds of letters in front.
- "length" is for codes too, such as 9 digits for 8 behind many kinds of letters. With 20 forms or fewer, numbers may get longer by
  themselves, and only codes of at least 3 letters and one and a half times longer or shorter are reported.
- In text with few different values on many rows, such as 60 names on 1,000 rows, only the different ones count: a share
  has to move by some 25 points there.
- In dates such as `Sat 31 Jan 2026` or `Jan-26`, any month or day is as good as another. So a code of a
  month's letters and up to two digits, such as `MAR-12`, is taken for a date too, and `INV-APR-26-1234` is as good as `INV-MAR-26-1234`.
  Other codes with a month in them, such as `17-APR-0042` after `17-MAR-0042`, are reported when a new month starts: put
  `("id", "form")` in `ignore`, and repeats are still found. Zeros put in front, such as `SO-0012345`, are not reported.
- **Not every bad load shows.** The same load twice looks perfectly fine, and so do two columns that were swapped but hold
  the same kind of values. A little more each day stays under the limits: compare with a profile of a month ago too.
- **Refunds that are booked in batches** are reported each time they start or stop: as "smallest" if a load has numbers below
  zero after one without, and as "negative" if at least 20 were to be expected and there are none. Two profiles cannot tell
  this from minus signs that were lost. Compare with the last load that had a batch, or leave these two checks out for
  that column, as above. Ids that count up through zero, from -5000 to -1 and then from 0, are "negative" too.
- **If weekends differ from weekdays**, keep a profile per weekday and compare with the same one of last week.
- **Rows that belong together**, such as 8 lines per order with one status, make shares jump in small loads. Set `values`
  higher there, or profile one row per order.
- **When a new value is right**, such as a new country, save that load's profile by hand as the new "before". Until then
  each load is reported against the old one.
- In a CSV file, a column can be numbers in one load and text in the next, if one code has a letter in it. Load it as text
  into a table and profile that.
- Marks of the load itself are left out of the checks on values and numbers: a column with one value for the whole load that
  has a digit in it, such as a run id, or with only values of 6 digits or more. Whole numbers such as 20260131 are taken to
  be dates.
- It cannot see everything, since it only has the profiles. Use `compare` with the source for these:
  - a few wrong prices, which hardly move the average, or amounts above and below zero that all changed sign;
  - some amounts below zero that lost their minus sign, while others still have it;
  - text of which only the last letter is gone, or the first one if it was no capital, as in email addresses;
  - text without the spaces between its words, with a tab or a line break for a space, or with its words in another order
    and no other signs, such as `Smith Ann`;
  - text in which some letters came out wrong, such as `Ã©` for `é`;
  - dates that are all shifted, or not recent. Dates are checked for type, nulls, number of different values, one date
    far from the others on many rows, such as 1900-01-01, and many dates in one year that is far off, such as 0026, or 1926
    after 2026 (over 40 years, so not birth dates or late orders), if their share moves by over 10 points, up or down. Years are counted over all days, and in a large column over a part of the rows. That works for dates as text too, with or without a time or
    the day of the week: `2026-01-31`, `31/01/2026`, `Sat 31 Jan 2026`, `31 januari 2026`, `31-JAN-26` or `20260131081500`. The
    year needs four digits, but for `31-JAN-26`. Of dates as numbers, such as 20260131, 0 and -1 count too. A year with the
    number of the day, such as `2026-031`, is not known as a date;
  - a few repeats in ids of a date, a store from 00 to 23 and a number, such as `20260131050042`, in loads of up to some
    thousands of rows: all of these can be times, which are no key. Use `check_key` for them;
  - rows that all came twice in a table in which no column is a key, unless `rows` tells;
  - the same load a second time.
- After an update of lolusom, a saved profile can still be read, but may lack what the new version keeps more of. What could
  not be checked for that reason, of what you asked for, is in `drift.not_checked` and `drift.summary()`, and comes as a `UserWarning`, which is an
  error where Python runs with warnings as errors, as in some test suites. `matches`
  is only about what was checked. Save a new profile of a load that was right, and all is checked from then on.
- The saved text has values from your data in it: the smallest, largest and most common ones.

## A messy export

```python
export = lolusom.messy("C:/in/ledger.csv")      # encoding="windows-1252", if it is not UTF-8
export.columns, export.before                   # the header, and the lines before it
export.left_out, export.totals                  # {"header repeated": 3, "subtotal/trailer": 12}, and the first 20 of those 12
export.units                                    # the row of units: {"amount": "EUR", ...}
export.nulls                                    # {"city": 40}: cells with N/A, - and the like
export.decimal_commas                           # {"amount": 310}: cells with 2.434,10, now 2434.10
if export.too_long_rows:
    print("some rows have more cells than the header: what is over is cut off")

lolusom.compare(export, "C:/lake/silver/ledger", "entry_id")
duckdb.sql("CREATE TABLE ledger AS SELECT * FROM export")     # or pl.DataFrame(export), pa.table(export)
```

It leaves out what is not data, and says what it did. It is for exports and reports; for a clean CSV file, pass the path.

**Look at the report the first time you read a kind of file**, as these are rules, and your data can be an exception:

- `before`: if the header is in it, the header was not recognised. If `columns` are odd, pass the `delimiter`.
- `totals`: a row is a subtotal or trailer if a cell has a word such as `Total`, `Subtotal`, `End of report` or `Page 2 of 9`, and
  at most 6 of 10 cells are filled that are in a usual row. A full row about `Total Ltd` stays. But in a file with several
  kinds of rows, a payment at `TOTAL` with few cells filled goes.
- `decimal_commas`: a row has them if one of its cells can be nothing else, such as `12,5`, `2.434,10` or `1 234,56`. Then all
  numbers of that row are read so: `2.410` is `2410`, and `45,000` is `45.000`. An address such as `192.168.178.100` stays as
  it is, and so does the rare amount that looks like one, `1.250.100.200`. A list such as `1,2` looks the same. If columns are
  in it that have no such numbers, pass `decimal_comma=False`.
- `nulls`: if `-` or `None` means something in your data, pass `nulls=[...]` with only the texts for nothing.
- `units`: a row of units is the first row, if it has at least 3 cells and most are words over columns of numbers and dates, in a
  file of over 20 rows.

All columns are text, and null where there is nothing. In the cells, letters are written one way: `é` is one character, not an `e`
and an accent; the names of columns stay as they are. An encoding is never guessed, as a wrong guess gives wrong letters
without a word. A quote that is never closed is an error, as it takes all rows after it as one cell.

The file is read twice, a part at a time. 5 million rows of 24 columns, 0.9 GB, took 20 s and under 60 MB of memory.

## Checks of one table

| Question | Use |
|---|---|
| Does every row have a key, and none twice? | [`check_key`](#is-it-a-key) |
| Has a customer one city on all its rows? | [`check_details`](#do-the-details-stay-the-same) |
| Is there a row for every day, and no day twice? | [`check_series`](#is-a-time-series-complete) |
| Has every order a customer that exists? | [`compare`, on the key](#has-every-row-a-parent) |
| Do the rows add up to the totals? | [`compare`, after a sum](#do-the-totals-add-up) |

All but the parents can stop a pipeline with `assert_match()`, and all say in words what they found.

### Is it a key?

```python
check = lolusom.check_key("C:/lake/silver/orders", "order_id")      # or several: ["order_id", "line_no"]
check.is_key                                                        # every row has one, and none comes twice
check.rows, check.keys, check.duplicates, check.empty
```

This is exact for any number of rows, and reads only the key columns. `duplicates` counts the rows whose key another row
before them has. `empty` counts the rows where a part of the key is null, empty, NaN or infinite. Use it before a compare, and instead
of comparing a table with itself.

An empty text, NaN or an infinite number is no key here, as in `compare`, which reports such rows as "no complete key". For `unique` in a profile it is a value like any other, so a column with
one empty text can be `unique`, and still not a key.

In a pipeline, `check.assert_match()` raises a `MismatchError` that says what is wrong.

### Do the details stay the same?

```python
check = lolusom.check_details("C:/lake/silver/orders", "customer_id", columns=["name", "city"])
print(check.summary())
# 5000000 rows, 90211 keys, 88105 on more than one row
# city: 409 of 88105 keys have more than one value (0.5%)
# the same for each key: name
check["city"].examples                     # ['1004', '1032', ...]: customers with more than one city
check.assert_match(max_varying=500)        # for a pipeline: at most so many keys, for each column
```

Without `columns`, all columns but the key are checked: that shows which of them describe the customer, and which the order.

- All counts are of keys. One guest customer with a million orders counts once.
- Case and spaces count: `Oslo` and `oslo ` are two values. A null or an empty text is no value: see `partly_empty`.
- **"The same" is only what the rows show.** A source that overwrites the city has today's city on all rows. And a key on one row
  cannot vary: `compared` says how many keys had two values to compare. Name a column in `columns`, and it is an error if that is 0.
- **It does not say why a value varies.** With two rows per customer, nobody can tell a move from a mistake. For a column that varies,
  look at the changes over time, such as with DuckDB:

```sql
WITH steps AS (
    SELECT customer_id, ordered_at, city,
           lag(city) OVER (PARTITION BY customer_id ORDER BY ordered_at) AS before
    FROM orders WHERE city <> '' AND customer_id IS NOT NULL
), keys AS (
    SELECT customer_id, count(DISTINCT city) AS cities, count_if(city <> before) AS changes FROM steps GROUP BY ALL
)
SELECT count_if(cities > 1) AS customers,                        -- with more than one city
       count_if(changes >= cities) AS back,                      -- who went back to one they had: often a mistake, or a detail of the order
       max(changes) AS most
FROM keys
```

If hardly anyone goes back, the value changes slowly, and is one to keep the history of. Two values at one and the same time have no
order: look for those with `GROUP BY customer_id, ordered_at HAVING count(DISTINCT city) > 1`.

### Is a time series complete?

Forecasting tools need one row for each series and period, at one frequency, with no gaps and enough history.

```python
check = lolusom.check_series("C:/lake/gold/sales", "day", series=["store", "item"])
print(check.summary())
# 309927 rows, 500 series, from 2024-01-01 to 2025-12-31
# one row every day, but not on Sunday
# 3036 periods have no row, in 500 series; the most: 7 + 1032: 41 from 2024-03-02 to 2024-04-20
# 6 periods have no row in any series
# history: 90 to 627 periods, half of the series have 627 or more

assert (check.frequency, check.closed) == ("day", ["Sunday"])       # in a pipeline, say what you expect
check.assert_match(max_gaps=3500, max_ended=0, min_periods=60)
```

The frequency is found from the rows: days, weeks, months, quarters, hours or any other step, with month ends and leap years. If hardly any
rows are on a weekday, that is a closed day, and no gap: this takes three weeks of data. If it finds no frequency, `steps` shows what
there is, and `frequency="week"` says what there should be.

- **In a pipeline, say what you expect.** If only the Mondays of a daily table arrive, the frequency found is a week, without gaps. So
  check what was found, as above, or give `frequency="day"` if there are no closed days.
- **Gaps are counted between the first and the last row of a series.** One that starts late or stops early has none there. `ended`
  counts those that stopped: `max_ended=0` makes that an error. Whether the last load is in it, `check.end` says.
- **A missing row can mean "none sold" or "not known".** Only you know which. Fill it with 0 in the first case, and with null in the
  second. Many gaps in items that sell slowly are normal: allow them with `max_gaps`.
- `empty_periods` are gaps in all series at once: holidays, or a load that failed. They are in `gaps` too, once for
  each series that has rows before and after. If they are right, allow them: `max_gaps=check.empty_periods * check.series`.
- `off_grid` are rows that are not on the usual day or time. If a zone was lost, local midnights are at 22:00 and 23:00, and many are off
  the grid: give the column its zone. Sensors that are some seconds late, or month ends moved to a workday, are off the grid too, though
  none is missing: allow them with `max_off_grid`.
- There is one frequency for the table. If some series are monthly and the others daily, the monthly ones show as gaps, and in `slower`.
  Check them apart. The same goes for closed days if only some of the stores have them.
- A zone in text, such as `+02:00`, is not used: the time counts as written.
- Hours without a zone have one hour twice and one missing each year, when the clock changes.
- A date such as 9999-12-31 makes one very large gap: see `largest_gaps`.
- Null and zero in the value itself are in [`profile`](#look-at-a-table-first).

### Has every row a parent?

```python
result = lolusom.compare("orders.parquet", "customers.parquet", key="customer_id")
if result.only_source:                     # customers in the orders that are not in the customers
    raise ValueError(f"unknown customers: {result.only_source[:5]}")
result.source.empty                        # orders without a customer
```

If the column has another name in the customers, add `column_map={"customer_id": "id"}`: the name in the orders, then
the one in the customers. Do not use `assert_match()` here: a customer
with two orders is a repeated key to it, and one without orders a missing row.

### Do the totals add up?

Add up the rows, and compare that with the totals: a summary table against its fact, or regions against their stores.

```python
import duckdb

added = duckdb.sql("""
    SELECT coalesce(region, '(none)') AS region, day, sum(amount)::DECIMAL(18, 2) AS amount
    FROM 'sales.parquet' GROUP BY ALL
""")
lolusom.compare(added, "sales_by_region.parquet", key=["region", "day"], values=["amount"]).assert_match()
```

- Make floats decimals on both sides, or pass `tolerance=0.01`: 0.1 + 0.2 is not 0.3 in a float.
- A null region would be a row without a key: `coalesce` gives it a name. Do the same in the totals.
- If the table has its own total rows, such as a region `All`, leave them out, or everything counts twice.
- Averages, distinct counts and stock levels do not add up.

## Which columns belong together?

```python
found = lolusom.relate("C:/lake/silver/orders")
found.decides           # [("customer_id", "customer_name", 5000, 4990, 3), ...]: 3 of 5000 rows break it
found.unique            # columns filled on every row, with no value twice
found.pair_keys         # if there are none: two columns that are unique together, at most 5 (max_pairs)
found.filled_groups     # columns filled on the same rows, such as those of one kind of record
```

`a` decides `b` if each value of `a` goes with one value of `b`, as a customer number does with a name. By default 5% of the
rows may break it (`max_broken`), and at least 30% of the rows must share their value of `a` with another row
(`min_support`), as a column that is nearly unique would decide everything.

`relate` also takes plain Python lists of text, `lolusom.relate({"id": ["1", "1"], "name": ["Ann", None]})`, without an Arrow
library installed.

This is what the data shows, not what must be so: in a small table, two columns can go together by chance.

Case and extra spaces do not count: `AB1` and `ab1` are one value, unless you pass `normalize="none"`. So before you use a
column as a key, ask [`check_key`](#is-it-a-key). NaN and infinite numbers are empty, as they are there.

**Memory:** every value takes 4 bytes, each thread 4 bytes per row, and each different value 60 to 100 bytes. So 10 million
rows of 50 columns take about 2.6 GB on 14 processors, and 0.6 to 1 GB more for each column that is nearly unique. `threads=1` takes
the least. For larger tables, pass a part of the rows.

## What is in a column of JSON?

Before you make columns of JSON documents, such as events or orders from a web API: which fields are there, of what type, and
how often?

```python
found = lolusom.profile_json("C:/lake/bronze/events", "payload", maps="$.prices")
print(found.summary())
# 100001 rows: 0 null, 0 empty, 1 not JSON
#   row 100000: character 2: expected a key in quotes
# $: 100000 rows
#   $                   100%  object
#   $.at                100%  time
#   $.customer          100%  object
#   $.customer.id       100%  integer; 99458 have too many digits for a float
#   $.customer.vat     11.9%  text
#   $.lines            60.1%  array; 1 to 27 items, median 2, 99% up to 10
#   $.prices           60.1%  object
#   $.reason           10.0%  text 6721, empty text 3315
#   $.type              100%  text
# $.lines[*]: 153471 rows
#   $.lines[*]          100%  object
#   $.lines[*].price    100%  number 153323, text 148; mixed types
#   $.lines[*].sku      100%  text
# $.prices.*: 120132 rows
#   $.prices.*          100%  integer
# kind $.type = "order", 60.0% of $: $.lines, $.prices
# kind $.type = "visit", 30.3% of $: none of its own
# kind $.type = "refund", 9.7% of $: $.reason
```

What it tells you here:

- **Two or three tables:** one with a row for each document (`$`), one with a row for each line (`$.lines[*]`), and one for the
  prices. A path belongs to the `table` of which its value would be a row.
- **Which columns can be empty.** The share is that of the rows of that table. `$.customer.vat` is there for 11.9% of all documents,
  also if every customer object that has the field fills it. `missing` and `nulls` are counted apart.
- **What would go wrong.** 148 prices are text, and the customer's id must not become a float.
- **Three kinds of events** in one column, and which fields belong to each. It looks for a field whose value tells which others are
  there.

```python
found["$.lines[*].price"].types             # {'number': 153323, 'text': 148}
found.to_polars().filter("mixed")           # one row for each path
found.kinds[2].decided                      # ['$.reason']
```

The paths work in DuckDB: `json_extract(payload, '$.customer.id')`. Only `.*` is wider there, as DuckDB takes all keys of the object, and
it cannot find keys that are empty or have a line end or tab in them.

**Keys that are data.** In `{"2026-01-31": 5, "2026-02-01": 7}` the keys are no fields. Keys that are numbers, dates, long ids,
e-mail addresses or longer than 200 characters become one path, `$.sales.*`, and so do all keys of an object with more than 1000 different ones. It cannot tell
currencies or country codes from fields: name those objects in `maps`.

**From files.** For JSON lines, or files with one array, let DuckDB read them. For lists and structs, write them as JSON first:

```python
lolusom.profile_json(duckdb.sql("SELECT json FROM read_ndjson_objects('events/*.jsonl')"), "json")
lolusom.profile_json(duckdb.sql("SELECT json FROM read_json_objects('orders.json', format='array')"), "json")
lolusom.profile_json(duckdb.sql("SELECT to_json(lines) AS lines FROM 'orders.parquet'"), "lines")
```

Good to know:

- Text that is a number in quotes (`"12.50"`), or JSON itself (`"{\"a\": 1}"`), has a type of its own. `007`, `+31` and `1e5` are just text.
- `kinds` comes from 10 000 different documents, or fewer if they are large: up to 64 MB, without any of over 1 MB. It finds nothing if no field
  tells the kind, if there are fewer than 10 rows for each kind, or more than 100 kinds. With very few customers, a customer can look like a kind.
- `NaN`, a comma too many, and half of a character (`"\ud800"`) are not JSON here, though some programs write and read them. The mark that some
  programs put before a text (a byte order mark) is left out.
- If a key comes twice in one object, the last one counts, as in Python. DuckDB takes the first. `repeated_keys` counts these documents.

All rows are read. 5 million small documents took 0.5 s, and a million orders of 300 characters as long, with about 100 MB of memory. A single
very large document takes more: 10 to 45 times its size.

## Show the structure, not the values

To let a language model or a colleague look at a table without its real values. This is new in 0.2.0.

```python
import secrets

key = secrets.token_hex(32)    # once per hand-over, and the same for tables that must join

orders = lolusom.mask("orders.parquet", key=key, how={"status": "keep", "note": "drop"})
customers = lolusom.mask("customers.parquet", key=key, same={"id": "customer_id"}, how={"city": "rare"})

orders.how                     # {"order_id": "token", "status": "keep", ...}: look at this first
pl.DataFrame(orders).write_parquet("orders_masked.parquet")
```

`mask` also takes plain Python lists of text, `lolusom.mask({"id": ["1", "2"], "name": ["Ann", None]})`, and `to_lists()` gives
the rows as lists. Together these need no Arrow library.

Equal values stay equal and different values stay different. So counts, keys, joins, and which column decides which, are those
of the real data: `check_key` and `relate` say the same of both.

### What becomes of a value

| Value | Becomes | |
|---|---|---|
| `Acme Ltd`, `ACME  LTD` | `Chiy Ccr`, `CHIY  CCR` | Letters and digits change, by class. Capitals, spaces and punctuation stay |
| `1234`, as a number or as text | `4054` | As many digits. Zero, the sign and zeros in front stay |
| `10.50` as a number | `19.40` | As many digits, also after the point. It is no longer more or less than another |
| `2026-01-31`, `2026-01-31T09:30:00Z` | `2026-02-21`, `2026-02-21T09:30:00Z` | The same 1 to 30 days later for all, in dates, times, and text that is one |
| Text of 6 words or more or over 200 characters, without a letter or digit (`-`), or with a character that is not common in European languages, such as `ễ`, `½`, Greek or Chinese | `<28 chars, 7 words, #88e4...>` | Only its length, and whether two are the same |

A year or a quantity no longer means anything as a token. If it must, use `"keep"`. A date such as `31.12.2024` that is text
becomes other digits: cast it first. If the file is a messy export, pass `lolusom.messy(path)`, so that `N/A` is null.

`relate` also sees texts that differ only in capitals or spaces as one, and so do the tokens, but not those that are only a
length. A text is a date if it is all of `2026-01-31`, with or without a time, in the years 1800 to 2199.

### What mask does not hide

**Masked data is not anonymous.** It keeps the structure of your data, and structure says something. Treat it as
confidential, and do not publish it.

- **Scaled numbers can be read back.** `"scale"` keeps the spread, but the factor can be worked out from the masked column alone:
  in a test, 300 prices came back exactly. Only use it for numbers that may be seen.
- **Dates can be read back.** All move by the same number of days, and weekends, month ends, a date such as 1900-01-01, or the newest
  date show how many. The time of day does not change. Drop dates of birth if they are secret.
- **Not masked:** the names of columns, true/false columns, columns with `"keep"`, zeros, nulls and empty text, punctuation and
  signs such as `€`, the letters ß, ı and İ, NaN and infinity, the smallest `Int64`, and dates outside the years 1 to 8999, or in
  nanoseconds outside 1678 to 2261. Drop a yes/no column that is itself sensitive.
- **A code that looks like a date**, such as `2026-10-05`, is taken for one, and moves only some days.
- **Errors of the source** are passed on as they are, and can have a real value in them, also of a column that is dropped.
- **Length and shape stay:** capitals, spaces, punctuation, and how many digits an amount has. In a known list, such as countries or
  illnesses, that is often enough to recognise a value, and so it is for an unusual name.
- **How often a value occurs** stays. In a column with few different values, the commonest is easy to guess.
- **The order of the rows** stays. In a table sorted by a number that runs 1, 2, 3, the row is the number. Shuffle it first.
- **Combinations stay.** Somebody who knows a few facts about one row may find it, and then knows its tokens everywhere.
- **Rare values** are only hidden in columns with `"rare"`, which counts rows, not persons. It sees `Acme` and `ACME ` as one.
- **The key opens everything.** With it, tokens can be turned back. Never make it from words, keep it as you keep a password, never send
  it along, and use a new one for each hand-over. Without `key` a random one is used and forgotten: the safest, if no other table
  has to join.
- A short token can by chance be a real value, even its own. That says nothing about the row.

### Joins and types

- Two tables join only with the same key and the same column name, to the letter. For other names, use `same`.
- An id has one token as an integer, a decimal, a float (as pandas makes it if one is missing) and as text. A number with places,
  such as `10.50`, has one in every type of number, but as text it is a text.
- `"rare"` breaks keys, joins and dependencies of that column. Net plus tax is no longer gross.
- Up to 27 letters, 38 digits or 15 bytes, two values never get the same token. For longer ones it is as good as impossible.
  A float holds 15 digits: with more, two can get the same token, or another than the same number as a decimal. Whole numbers are
  exact up to 9007199254740992.
- Times with a zone move by whole days in UTC, so across a clock change the local time moves an hour.
- Tokens stay the same between versions of lolusom, unless the changelog says otherwise.

## Pieces of text for AI search

Search with a language model works on pieces of documents, each with its embedding. `chunk` makes the pieces, and sees to it that a
small change of a document changes few of them, as every new piece costs an embedding.

```python
chunks = lolusom.chunk("C:/lake/silver/documents", text="body", key="document_id", keep="title")
pl.DataFrame(chunks).write_parquet("chunks.parquet")
```

It has a row for each piece: `document_id`, `chunk` (its number, from 0), `chunk_id`, `start`, `text`, and `title`.

- A piece ends before a Markdown heading or at the end of a paragraph if there is one within reach. If not, then at another empty line, a
  row of a table or record, a sentence, a line or a word.
- Titles, with or without `#`, stay with the text below them, questions with their answer, and a line that ends in `:` with its list.
- `size` is the most characters a piece has, 1500 by default. The average is about two thirds of that. A piece has at least a quarter of
  it, unless the document is shorter or has very much white space there.
- `chunk_id` is made of the key and the text of the piece. So it stays the same if the piece moves, or if you change `size` and
  the same piece comes out. It does not change between versions of lolusom, unless the changelog says so.
- Anything that changes the text or the key gives new ids: other line ends (`\r\n` for `\n`), accents written in another way, or another order of
  the columns in `key`. Numbers are the same in any type: `1`, `1.0` and `"1"`.
- In a CSV file, keys are taken as they are written. So `1.0` is not `1` there, and pandas writes `1.0` for all if one key is missing: use
  Parquet, or make the column `Int64` first. UUIDs have other ids as bytes than as text.
- Each piece is exactly `document[start : start + len(text)]`, in characters. In SQL that is `substring(body, start + 1, length(text))`.

**Why not always cut at 1500?** Then one sentence more at the start moves all that follows, and everything is embedded again. Here the
text itself decides where to cut. In 300 tests with one sentence added to a document of 40 000 characters, which makes about 40 pieces, 1.2
pieces were new on average and 4 at most. With pieces of one length it is half of them on average, and at worst all. Logs, tables, code
and Chinese do as well: 1 to 3 on average.

### Every day

```python
lolusom.check_key(documents, "document_id").assert_match()
today = pl.DataFrame(lolusom.chunk(documents, "body", "document_id", keep="title")).with_columns(model=pl.lit("model-1"))
assert today.height                       # nothing today would empty the whole index

repairs = lolusom.compare(today, index, key="chunk_id", values=["title", "model"]).repairs()
new = today.filter(pl.col("chunk_id").is_in(repairs.insert))
# embed new["text"] and add those rows, take out repairs.delete, and replace the title of repairs.update
```

`index` is what is in your index now: an export of it with the columns that you compare, or a table that you keep next to it.

- **Pass all documents.** Those that are not there count as deleted. If you only have the documents that changed, limit `index` to
  those too.
- With another `model`, all pieces are in `repairs.update`: embed those again. If you embed the title with the text, do so for those
  with another title as well.
- `chunk` and `start` move when something before the piece changes. Compare them only if you keep them in the index.
- After that, [`compare_vectors`](reference.md#vectors) tells whether any embedding is missing or out of date.

### Good to know

- **Size is in characters, not tokens.** English has about 4 characters per token, code 3, and Chinese about 1. Many models leave
  out what is too long and say nothing. So count the tokens of a few pieces with your model's own tokenizer, and take a smaller
  `size` for Chinese or Japanese, or for a model with room for 256 tokens.
- Pieces do not overlap: that costs more embeddings, and more change with each edit. To show more around a piece you found, take the
  ones with the `chunk` before and after it.
- Get the text out of HTML and PDF first. To `chunk`, tags are words.
- A table that is cut in two does not repeat its header. Thai has no spaces between words, so words can be cut.
- The result can be read once, like that of `mask`. DuckDB needs `pa.RecordBatchReader.from_stream(chunks)`.
- Documents that are null or blank have no pieces. A text without a key is an error.

Rows are read, cut and passed on a part at a time: 750 MB of text took 2 s, and 280 MB of memory. Long texts without any spaces, such as
base64, take 3 s for every 10 MB.

## Look at a table first

```python
profile = lolusom.profile("C:/lake/silver/orders", samples=5)       # or only some: columns=["order_id", "amount"]
key = profile["order_id"]
if key.nulls or key.unique is False:
    print("order_id is not a key by itself")
profile.to_polars()     # one row per column: nulls, empty, blank, distinct, unique, min, max, mean, quartiles, ...
```

- **Pass the path of a file or table, not a table that is already loaded.** Reading it in parts is what keeps memory low,
  and with `columns`, the others are not read from Parquet and Delta.
- `unique` is `None` if there are no values at all, or too many to tell: past 32 million, unless a repeat was found, or
  the values are in order. Then use `check_key`.
- `distinct` is exact up to 100 000 values, and for a unique column. Otherwise it is an estimate, mostly within 0.5%:
  `distinct_exact` says which. **Never test `distinct == rows` to find a key**: an estimate can equal the row count although
  a value comes twice. Use `unique`, or `check_key`.
- **For exact numbers in every column**, use `lolusom.profile(table, exact_distinct=True)`. Then `unique` is never `None`
  for a column with values, either. It takes longer, and up to about 512 MiB more memory and temporary disk space: 8 bytes
  per value for numbers, dates and times, 16 for text and decimals. Columns with up to 100 000 values cost nothing extra.
  The most common values and quartiles of large columns are still estimates.
- `empty` counts empty texts, and `blank` those that are empty or only white space, so `blank - empty` are the ones with
  only white space. Both are `None` for columns that are not text.
- `samples` are the first different values in the order of the rows, as text. There can be fewer than asked for.
- `min` and `max` are given as text, but compared as what they are: 30119 is more than 99.

## Large tables

- Memory stays limited: 1 GiB for keys and values by default, or `memory=200` for 200 MiB, which is often as fast. The
  rest goes to a temporary file, deleted at the end. Keys on one side only always stay in memory.
- Two local Parquet files of 10 million rows and 12 columns took about 5 seconds and 290 MiB with `memory=200`, on a
  laptop.
- **Give paths, not DataFrames, for large tables.** What can only be read once has its values written to the temporary file if
  they do not fit in memory. Two sides of 10 million rows with long texts then took 8 to 16 seconds instead of 3 to 5, since
  that waits for the disk.
- It is slow if nearly every row differs. Then look at a column like a load time first: it may belong in `ignore`.
- It runs on one machine. In Spark, that is the driver.

## Microsoft Fabric

Tested in PySpark notebooks on Runtime 1.3 (Spark 3.5, Python 3.11) and the newer one with Spark 4.1 and Python 3.13, on
Delta tables of a million rows in the lakehouse folder, also with deletion vectors and column mapping. Reading by OneLake
address is tested there with Parquet folders, and with Delta tables only on a copy of Fabric's connection.

- In a notebook:

  ```text
  %pip install lolusom
  ```

  Without a way to the internet, download the file with `manylinux` in its name from
  [PyPI](https://pypi.org/project/lolusom/#files), upload it to the lakehouse, and give `%pip install` its path, such as
  `/lakehouse/default/Files/` and the name of the file.
- For pipelines, add it to a Fabric **environment** instead: `%pip` is off by default in notebooks that a pipeline runs.
- With a default lakehouse attached, use its folders: `/lakehouse/default/Tables/orders`, or
  `/lakehouse/default/Tables/dbo/orders` if the lakehouse has schemas.
- For a table in another lakehouse, use its OneLake address:

  ```text
  token = notebookutils.credentials.getToken("storage")
  lolusom.check_key(
      "abfss://WORKSPACE_ID@onelake.dfs.fabric.microsoft.com/LAKEHOUSE_ID/Tables/orders", "order_id",
      storage_options={"bearer_token": token, "use_fabric_endpoint": "true"},
  )
  ```

- For anything else that Spark can read, such as a Warehouse table, pass in the result. Select only the columns you need, since it
  has to fit in the memory of the driver:

  ```text
  Runtime 2.0 (Spark 4):    lolusom.compare(spark.table("silver.orders").toArrow(), ...)
  Runtime 1.3 (Spark 3.5):  lolusom.compare(spark.table("silver.orders").toPandas(), ...)
  ```

  A Spark DataFrame itself is not accepted.
- `lolusom.sql` does not work there. Read a Warehouse or SQL Server table with Spark, and pass that in.

## Handle with care

Reports, `to_polars()`, `summary()` and `result.changed` hold real keys or values from your data, and so does the
temporary file. Store and share them by the same rules as the tables. `profile_json` shows the names of fields, which can be personal if
they are data, and the values that tell the kinds.

## Not there yet

Install files for Macs with Intel and for ARM on Windows and Linux, access tokens for SQL, and Spark DataFrames as input.

## Command line

There is also a separate program, `lolusom`, which is not part of the Python file:
[build it](../CONTRIBUTING.md#build) with Rust. `lolusom keydiff SOURCE TARGET --key
order_id --values --check` ends with 0 if both sides match, 1 if they differ, and 2 if it could not run. It does not have
the versions, repairs, schemas and drift above yet, nor `check_details`,
`check_series`, `profile_json`, `chunk`, `relate` and `mask`.
