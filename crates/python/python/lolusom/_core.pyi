"""Type hints for the Rust extension module."""

import os
from collections.abc import Sequence
from datetime import date as Date
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, final

if TYPE_CHECKING:
    import pandas
    import polars

__version__: str

class _ArrowStream(Protocol):
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...

class _ArrowArray(Protocol):
    def __arrow_c_array__(self, requested_schema: Any = None) -> Any: ...

@final
class SqlQuery:
    """A query on a database, to pass as a source or target. Made by `sql`."""

    @property
    def query(self) -> str: ...

def sql(query: str, connection: str) -> SqlQuery:
    """A query on a database with an ODBC driver, such as SQL Server.

    `connection` is an ODBC connection string. It is never shown, since it can hold a
    password. The query must be one SELECT. It runs when it is compared or profiled, and its
    result is read a part at a time, so it does not need to fit in memory.

    Text and binary values longer than 65 536 are an error. Shorten them in the query.
    """

@final
class Api:
    """A paged web API, to pass as a source or target. Made by `api`."""

def api(
    url: str,
    *,
    records: str | None = None,
    params: dict[str, str | int | bool] | None = None,
    headers: dict[str, str] | None = None,
    next: str | None = None,
    cursor: str | None = None,
    cursor_param: str | None = None,
    page_param: str | None = None,
    first_page: int | None = None,
    offset_param: str | None = None,
    total: str | None = None,
) -> Api:
    """Records from a web API that gives JSON, a page at a time.

    `records`, `next`, `cursor` and `total` are paths in the answer, with dots for nested
    fields: `"data.items"`. `records` is where the list of records is; by default, the answer
    itself or the only list in it. `params` are added to the URL and `headers` sent with every
    request; neither is ever shown, since they can hold a token.

    Give one way to get the next page, or none if the API uses the `Link` header, as GitHub's:

    - `next`: the answer has the next page's URL
    - `cursor` and `cursor_param`: the answer has a value to send as this parameter
    - `page_param`: a parameter with the page number, from `first_page` (1) until a page is empty
    - `offset_param`: a parameter with how many records to skip, until a page is empty

    `total` is where the answer says how many records there are, to check that all came.

    It is read when it is compared or profiled. If it is not certain that every page was read,
    that is an error, since the records of a missed page would look like missing keys. Nested
    objects become columns such as `customer.id`.
    """

@final
class DeltaTable:
    """One version of a Delta table, to pass as a source or target. Made by `delta`."""

def delta(
    table: str | os.PathLike[str],
    version: int | None = None,
    *,
    as_of: datetime | Date | str | None = None,
) -> DeltaTable:
    """One version of a Delta table, by its path or URL.

    `version` is its number, or below zero to count back from the latest: -1 is the one before
    it. Every write makes a version, also one that only tidies up the files. `as_of` gives the
    version that was the latest at that time; without a time zone, it is UTC. With neither, it is
    the latest. The time of a version is that of its file in the log, unless the table keeps the
    time itself, so after copying a table use `version`.

    An old version can only be read while its files are there. A vacuum deletes them, by default
    after 7 days. Reading it then is an error.
    """

Input = str | os.PathLike[str] | DeltaTable | SqlQuery | Api | _ArrowStream | _ArrowArray
"""A path or URL, a version made by `delta`, a query made by `sql`, an API made by `api`, or any object that exports Arrow data.

A path or URL points at a .csv or .parquet file, a folder of them, or a Delta table. URLs:
s3://, gs://, az://, abfss://, and https:// for single files.
"""

class LolusomError(ValueError):
    """Raised when lolusom cannot read, compare or profile the data."""

class MismatchError(AssertionError):
    """Raised by every `assert_match` when the two sides differ too much."""

@final
class SideStats:
    """Counts for one side of a comparison."""

    @property
    def columns(self) -> list[str]:
        """The names of the key columns."""
    @property
    def rows(self) -> int:
        """Rows read."""
    @property
    def keys(self) -> int:
        """Distinct complete keys."""
    @property
    def duplicates(self) -> int:
        """Rows whose key had already been seen."""
    @property
    def empty(self) -> int:
        """Rows where any part of the key was null, empty, NaN or infinite."""

Key = str | tuple[str, ...]
"""Text for a key of one column; a tuple of texts for several."""

@final
class DayResult:
    """One day of a comparison."""

    @property
    def day(self) -> Date | None:
        """The day; None for keys without a date."""
    @property
    def only_source(self) -> list[Key]:
        """Keys only in the source, sorted."""
    @property
    def only_target(self) -> list[Key]:
        """Keys only in the target, sorted."""
    @property
    def both(self) -> int:
        """How many keys are in both, by their day in the source."""
    @property
    def changed_count(self) -> int:
        """Of `both`, how many rows have other values; 0 if values were not compared."""

@final
class ChangedRow:
    """A row that is in both sides, with other values."""

    @property
    def key(self) -> Key: ...
    @property
    def day(self) -> Date | None:
        """The day in the source; None without a date column."""
    @property
    def values(self) -> dict[str, tuple[str | None, str | None]]:
        """The columns that differ, each with its value in the source and in the target, as
        text. None for a null or an empty text."""

@final
class Repairs:
    """What to do to the target to make it like the source. Made by `CompareResult.repairs`.

    Also an Arrow table with one row for each key, as `to_polars` gives it.
    """

    @property
    def insert(self) -> list[Key]:
        """Keys that the target lacks."""
    @property
    def update(self) -> list[Key]:
        """Keys whose other values differ. Empty if the values were not compared."""
    @property
    def delete(self) -> list[Key]:
        """Keys that only the target has."""
    @property
    def days(self) -> list[Date | None]:
        """The days to load again, in order: every day, on either side, of any of these rows.

        None, last, is for rows without a date. Empty without a date column.
        """
    def __len__(self) -> int:
        """How many keys there are in all."""
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def to_polars(self) -> polars.DataFrame:
        """One row for each key: `action` (insert, update or delete), the key columns as in the source,
        and `day` if there is a date column. Needs Polars installed."""
    def to_pandas(self) -> pandas.DataFrame:
        """The same as a pandas DataFrame. Needs pandas and pyarrow installed."""

@final
class CompareResult:
    """The result of `compare`.

    Also an Arrow table with one row for every difference, as `to_polars` gives it.
    """

    @property
    def only_source(self) -> list[Key]:
        """Keys only in the source, sorted; by day first if a date column was given."""
    @property
    def only_target(self) -> list[Key]:
        """Keys only in the target, sorted the same way."""
    @property
    def both(self) -> int:
        """How many keys are in both."""
    @property
    def moved(self) -> int:
        """Of `both`, how many have a different day on each side."""
    @property
    def by_day(self) -> list[DayResult]:
        """One result per day that has any keys, in order. Empty without a date column."""
    @property
    def source(self) -> SideStats:
        """Counts for the source."""
    @property
    def target(self) -> SideStats:
        """Counts for the target."""
    @property
    def days_skipped(self) -> int:
        """How many days `skip_equal_days` left out. They are in no other count here."""
    @property
    def column_map(self) -> dict[str, str]:
        """The target's name for each column that has another one there: as given, or as `loose_names` found."""
    @property
    def undated(self) -> int:
        """How many keys `since` and `until` left out, as they have no date. They are in no other count here."""
    @property
    def changed(self) -> list[ChangedRow]:
        """Rows in both with other values, sorted like `only_source`. At most `max_changed` of
        them: `changed_count` has the number of all. Needs `values`."""
    @property
    def changed_count(self) -> int:
        """How many rows in both have other values. Needs `values`."""
    @property
    def changed_by_column(self) -> dict[str, int]:
        """Every column that was compared, and in how many rows it differs. Needs `values`."""
    @property
    def columns_only_source(self) -> list[str]:
        """Columns that the target does not have, so they were not compared. Needs `values`.

        Those from the names of folders, such as `day=04`, are in here but are no difference."""
    @property
    def columns_only_target(self) -> list[str]:
        """Columns that the source does not have. Needs `values`."""
    @property
    def matches(self) -> bool:
        """Whether `assert_match()` would pass."""
    def assert_match(
        self,
        *,
        max_only_source: int = 0,
        max_only_target: int = 0,
        max_changed: int = 0,
        max_duplicates: int = 0,
        max_empty: int = 0,
    ) -> None:
        """Raises `MismatchError`, saying what is wrong, if there is more of anything than
        allowed: keys on one side only, changed rows, rows that repeat a key, or rows without a
        complete key. The last two count for each side by itself.

        Two empty sides are not a match, nor is a column that the target lacks: leave it out
        with `ignore`. If the values were not compared, only the keys and days are checked.
        """
    def repairs(self, *, partial: bool = False) -> Repairs:
        """The keys to insert, update and delete in the target, and the days to load again.

        lolusom only lists them: it changes nothing. Raises LolusomError if the list would not be
        complete, because there are more changed rows than `max_changed`, or rows on another day
        in the target while the date column was not compared, or rows on either side that repeat a
        key or have none. `partial=True` leaves those last ones out, and lists the others. What
        `skip_equal_days`, `since` or `until` left out is never in the list.
        """
    def summary(self) -> str:
        """The result in a few lines of text."""
    def save_report(self, path: str | os.PathLike[str], title: str = "Comparison") -> None:
        """Writes the result to an HTML file, with the first 100 differences of each kind."""
    def _repr_html_(self) -> str: ...
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def to_polars(self) -> polars.DataFrame:
        """Every difference as a Polars DataFrame. Needs Polars installed.

        `status` is only_source, only_target or changed. Then come the key columns, `day` if
        there is a date column, and for each changed value its `column` and what it is in the
        `source` and the `target`.
        """
    def to_pandas(self) -> pandas.DataFrame:
        """The same as a pandas DataFrame. Needs pandas and pyarrow installed."""

def compare(
    source: Input,
    target: Input,
    key: str | Sequence[str] | None = None,
    *,
    date: str | None = None,
    since: Date | str | None = None,
    until: Date | str | None = None,
    values: bool | str | Sequence[str] = False,
    ignore: str | Sequence[str] | None = None,
    tolerance: float | dict[str, float] | None = None,
    max_changed: int = 100_000,
    skip_equal_days: bool = False,
    day_totals: str | Sequence[str] | None = None,
    memory: int | None = None,
    storage_options: dict[str, str] | None = None,
    column_map: dict[str, str] | None = None,
    loose_names: bool = False,
) -> CompareResult:
    """Compares the keys of a source and a target, and with `values` the other columns too.

    `source` and `target` are each a path or URL (a `.csv` or `.parquet` file, a folder of
    them, or a Delta table), or any object that exports Arrow data, such as a pandas or Polars
    DataFrame, a pyarrow Table or a DuckDB result. `key` names the key column in both, or
    several columns that make up the key together; by default, the first column.

    Keys are compared as text, so the number 1 in one side matches the text "1" in the other.
    Times are compared in UTC; one without a time zone is taken to be UTC.
    A date matches the same date at midnight.

    `date` names a date, timestamp or text column in both, to get results per day in
    `by_day`. `since` and `until` limit the report to those days, both included. Keys are
    matched whatever their day, so a row whose date changed counts as `moved`, not missing.

    `values=True` also compares every column that both sides have, for the keys in both; or
    name the columns to compare. `ignore` leaves columns out. Values are compared by what they
    mean: 10.50 equals 10.5, whether stored as a decimal, a floating-point number or text, and
    dates and times are as for keys. A null equals an empty text. `tolerance` is how far apart
    numbers may be, for all columns or by column: `{"amount": 0.01}`. Of a repeated key, the
    first row counts. `max_changed` limits how many changed rows are listed; all are counted.

    `skip_equal_days=True`, with `date` and `sql` on one side or both, lets the database count
    its rows per day first, and reads only the days with another number of rows. The other side
    can be a path or URL, of which only the date is read to count. That is much less to read
    from a database, but a day with one row missing and another too many is not noticed.
    `day_totals` names columns of numbers to add up per day as well, so that days with another
    total are read too. With it, `values` can be compared, but on a day that is not read, a
    change to any other column, or changes that cancel out, are not noticed.

    `column_map` is for columns with another name in the target: `{"OrderID": "order_id"}`, the
    source's name first. Everywhere else, and in the result, use the source's name.
    `loose_names=True` finds names that differ only in capitals, `_`, spaces and other signs, such as
    `OrderID` and `order_id`. It is an error if there is no telling which column is meant. Neither goes
    with `skip_equal_days`.

    `memory` is how many MiB of keys and values to hold, 1024 by default. The rest goes to a
    temporary file, deleted at the end. The keys found on one side only always stay in memory.

    `storage_options` are cloud storage settings, such as `{"aws_region": "eu-west-1"}`, used
    for both sides. AWS_*, AZURE_* and GOOGLE_* environment variables are read too; options
    win over them.
    """

@final
class ColumnProfile:
    """The profile of one column."""

    @property
    def name(self) -> str: ...
    @property
    def data_type(self) -> str:
        """The Arrow type, such as "Int64", "Utf8" or "Date32"."""
    @property
    def rows(self) -> int: ...
    @property
    def nulls(self) -> int: ...
    @property
    def blank(self) -> int | None:
        """Texts that are empty or only white space. Not nulls. None if not a column of text."""
    @property
    def empty(self) -> int | None:
        """Texts that are empty, which `blank` counts too. None if not a column of text."""
    @property
    def not_finite(self) -> int | None:
        """Numbers that are NaN or infinite. Not nulls. None if not a column of numbers."""
    @property
    def negative(self) -> int | None:
        """Numbers below zero. None if not a column of numbers."""
    @property
    def samples(self) -> list[str]:
        """The first different values in row order, as many as `profile` was asked for.

        Fewer if there are not so many among the first 10 000 or so.
        """
    @property
    def fill_rate(self) -> float:
        """Share of rows that are not null, from 0.0 to 1.0."""
    @property
    def distinct(self) -> int:
        """Distinct non-null values; an estimate when `distinct_exact` is False."""
    @property
    def distinct_exact(self) -> bool: ...
    @property
    def unique(self) -> bool | None:
        """Whether each non-null value appears once.

        None when there were too many to tell: over 32 million that are not in order, and no
        repeat found. `check_key` can always tell. Also None if there are no values at all.
        """
    @property
    def min(self) -> str | None:
        """Smallest non-null value, as text. None if all null or the type has no order."""
    @property
    def max(self) -> str | None:
        """Largest non-null value, as text. None if all null or the type has no order."""
    @property
    def mean(self) -> float | None:
        """Average of a column of numbers, without NaN and infinite values. None for other types."""
    @property
    def std(self) -> float | None:
        """Sample standard deviation of a column of numbers. None for fewer than two values."""
    @property
    def q25(self) -> float | None:
        """A quarter of the values are below this. Exact when `top_exact` is True.

        If not, it is a value from the column, a fraction of a percent of the rows out of place at
        most. The same goes for `median` and `q75`.
        """
    @property
    def median(self) -> float | None:
        """Half of the values are below this."""
    @property
    def q75(self) -> float | None:
        """Three quarters of the values are below this."""
    @property
    def top(self) -> list[tuple[str, int]]:
        """Most common values with their counts, largest first."""
    @property
    def top_exact(self) -> bool:
        """False when `top` comes from estimates.

        It then has only the values that are certain to be common, maybe none, and their
        counts can be up to half too low.
        """

@final
class ProfileResult:
    """The result of `profile`: one ColumnProfile per column.

    Also an Arrow table, one row per column: `pyarrow.table(result)`, `polars.DataFrame(result)`.
    """

    @property
    def rows(self) -> int: ...
    @property
    def columns(self) -> list[ColumnProfile]: ...
    def __getitem__(self, name: str) -> ColumnProfile: ...
    def __len__(self) -> int: ...
    def to_json(self) -> str:
        """The profile as text, to keep in a file or a table, for `compare_profiles`.

        It has values from the data: the smallest, the largest, the most common and the samples.
        """
    @staticmethod
    def from_json(text: str) -> ProfileResult:
        """Reads what `to_json` gave."""
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def to_polars(self) -> polars.DataFrame:
        """The profile as a Polars DataFrame. Needs Polars installed."""
    def to_pandas(self) -> pandas.DataFrame:
        """The profile as a pandas DataFrame. Needs pandas and pyarrow installed."""

@final
class ProfileChange:
    """One thing that moved further than its limit."""

    @property
    def column(self) -> str | None:
        """None if it is about the whole table."""
    @property
    def what(
        self,
    ) -> Literal[
        "rows",
        "column new",
        "column gone",
        "type",
        "key",
        "nulls",
        "blank",
        "not finite",
        "negative",
        "value share",
        "value new",
        "value gone",
        "form",
        "letters",
        "quotes",
        "spaces",
        "capitals",
        "small letters",
        "small first letters",
        "double spaces",
        "cut off",
        "length",
        "distinct",
        "smallest",
        "mean",
        "std",
        "scale",
    ]: ...
    @property
    def before(self) -> str: ...
    @property
    def after(self) -> str: ...

@final
class DriftResult:
    """The result of `compare_profiles`. Also an Arrow table: column, what, before, after."""

    @property
    def changes(self) -> list[ProfileChange]: ...
    @property
    def matches(self) -> bool:
        """Whether nothing moved further than its limit."""
    def assert_match(self) -> None:
        """Raises `MismatchError`, saying what moved, if anything did."""
    def summary(self) -> str:
        """The changes, one a line, and what could not be checked."""
    @property
    def not_checked(self) -> list[str]:
        """What could not be checked and in which columns, since an older version of lolusom made one of the profiles.
        That is also given as a `UserWarning`."""
    @property
    def not_found(self) -> list[str]:
        """The columns in `ignore` that neither profile has, as a name may be misspelled."""
    def __len__(self) -> int: ...
    def __bool__(self) -> Literal[True]: ...
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def to_polars(self) -> polars.DataFrame:
        """The changes as a Polars DataFrame. Needs Polars installed."""
    def to_pandas(self) -> pandas.DataFrame:
        """The changes as a pandas DataFrame. Needs pandas and pyarrow installed."""

def compare_profiles(
    before: ProfileResult,
    after: ProfileResult,
    *,
    ignore: str | Sequence[str | Sequence[str]] | None = None,
    rows: float | None = 0.5,
    nulls: float | None = 0.05,
    values: float | None = 0.1,
    distinct: float | None = 0.5,
    mean: float | None = 0.5,
    spread: float | None = 0.5,
    scale: float | None = 0.05,
) -> DriftResult:
    """Compares two profiles of the same table, and gives what moved further than its limit.

    For checking whether a load looks like the one before it. These always count: a column that is
    new, gone or of another kind of type, and nulls or repeats in a column that could be a key:
    whole numbers, codes or days that were all different. In a small load that takes more of them
    than can be chance. The others have a limit; None leaves that check out:

    - `rows`: the number of rows. 0.5 is half as many more or fewer.
    - `nulls`: the share of nulls, of empty texts, and of numbers that are NaN or infinite. 0.05 is from
      1% to 6%. The share of numbers below zero too, if there were a few before.
    - `values`: the share of the rows that one value has, for a column with only a few values. A
      new value, or one that is gone, then counts too. "Few" is as many as the `top` of `profile`:
      profile with `top=50` to include columns with up to 50 values. Dates, numbers with decimals,
      and columns in which every value is different are left out. It is also for how text is written,
      such as in capitals, in quotes, cut off, or `Last, First` for `First Last`, and for dates in a year
      that is far off.
    - `distinct`: the number of different values, unless it moves along with the rows.
    - `mean`: the average, in standard deviations, also of the length of text. A number below zero, if
      there was none, then counts too.
    - `spread`: the standard deviation. Neither this nor `mean` looks at ids that are given out
      one after the other, or at whole numbers that are dates, such as 20260131.
    - `scale`: all numbers of a column multiplied by one factor. 0.05 is from 1.05 times.

    What can be chance does not count, which matters most in small tables: with fewer than 30 rows,
    values and numbers are not looked at. Nor are marks of the load itself, such as a run id: a
    column with one value for the whole load that has a digit in it, or with only values of 6 digits
    or more.

    `ignore` has the columns to leave out. A pair of a column and the `what` of a change leaves out only
    that check: `ignore=["loaded_at", ("amount", "negative")]`. A name that neither profile has is in
    `not_found`, and in a pair it also gives a `UserWarning`.
    """

@final
class ColumnChange:
    """A column with another type in the target."""

    @property
    def column(self) -> str: ...
    @property
    def source(self) -> str:
        """The Arrow type, such as "Int64" or "Decimal128(10, 2)"."""
    @property
    def target(self) -> str: ...
    @property
    def change(self) -> Literal["kind", "narrower", "wider", "time zone"]:
        """kind: another kind of data, such as text for a number. narrower: the target cannot hold
        every value of the source. wider: it can, and more. time zone: only one side has one."""

@final
class SchemaResult:
    """The result of `compare_schemas`."""

    @property
    def only_source(self) -> list[str]:
        """Columns that the target lacks."""
    @property
    def only_target(self) -> list[str]: ...
    @property
    def changed(self) -> list[ColumnChange]: ...
    @property
    def same(self) -> int:
        """How many columns are in both with the same type."""
    @property
    def not_found(self) -> list[str]:
        """The columns in `ignore` that neither side has, as a name may be misspelled."""
    @property
    def column_map(self) -> dict[str, str]:
        """The target's name for each column that has another one there: as given, or as `loose_names` found."""
    @property
    def matches(self) -> bool:
        """Whether `assert_match()` would pass."""
    def assert_match(self, *, strict: bool = False) -> None:
        """Raises `MismatchError` if the target lacks a column, or has one that is of another kind
        or narrower. With `strict`, also if it has a new or wider one, or if only one side has a
        time zone."""

def compare_schemas(
    source: Input,
    target: Input,
    *,
    ignore: str | Sequence[str] | None = None,
    column_map: dict[str, str] | None = None,
    storage_options: dict[str, str] | None = None,
    loose_names: bool = False,
) -> SchemaResult:
    """Compares the columns by name, and their types. Their order does not matter.

    Types that hold the same are the same: any kind of text, or times in microseconds and finer.
    `ignore` leaves columns out. The other arguments are as for `compare`.

    The rows are not compared. A CSV file has no types, so they are taken from its values, and a
    query is started: add `WHERE 1 = 0` to it to save the database the work.
    """

@final
class KeyCheck:
    """The result of `check_key`."""

    @property
    def columns(self) -> list[str]: ...
    @property
    def is_key(self) -> bool:
        """Whether there are rows, all have a complete key, and none comes twice."""
    @property
    def rows(self) -> int: ...
    @property
    def keys(self) -> int:
        """Different complete keys. For one column: the exact number of distinct values, without
        nulls and empty texts."""
    @property
    def duplicates(self) -> int:
        """Rows whose key another row before them has."""
    @property
    def empty(self) -> int:
        """Rows where any part of the key is null, empty, NaN or infinite."""
    @property
    def matches(self) -> bool:
        """The same as `is_key`: whether `assert_match()` would pass."""
    def assert_match(self, *, max_duplicates: int = 0, max_empty: int = 0) -> None:
        """Raises `MismatchError`, saying what is wrong, if there are no rows, or more rows than allowed
        repeat a key or have no complete one."""

def check_key(
    source: Input,
    key: str | Sequence[str],
    *,
    memory: int = 1024,
    storage_options: dict[str, str] | None = None,
) -> KeyCheck:
    """Checks whether a column, or several together, is a key. Exact for any number of rows.

    Of Parquet files and Delta tables, only these columns are read. `memory` is how many MiB to
    use; the rest goes to temporary files, deleted at the end. `source` and `storage_options` are
    as for `compare`.
    """

@final
class MessyFile:
    """A messy CSV file, looked through once. Made by `messy`. Pass it as a source or target, or to
    anything that takes Arrow data: DuckDB, Polars, pandas, pyarrow. All columns are text, as
    written, and null where there is nothing."""

    @property
    def path(self) -> str: ...
    @property
    def columns(self) -> list[str]: ...
    @property
    def rows(self) -> int:
        """Rows of data, without those in `left_out`."""
    @property
    def delimiter(self) -> str: ...
    @property
    def before(self) -> list[str]:
        """The lines before the header, without empty ones."""
    @property
    def units(self) -> dict[str, str] | None:
        """The row of units under the header, for the columns that have one. Of two columns with
        one name, the last."""
    @property
    def left_out(self) -> dict[str, int]:
        """Rows that are not data, by kind: `header repeated`, `units row`, `subtotal/trailer`."""
    @property
    def nulls(self) -> dict[str, int]:
        """Cells with a text for nothing, such as `N/A`, per column that has them."""
    @property
    def totals(self) -> list[list[str]]:
        """The first 20 subtotals and trailers that were left out, as they were."""
    @property
    def decimal_comma_rows(self) -> int:
        """Rows with numbers written as `2.434,10`, which are now `2434.10`."""
    @property
    def decimal_commas(self) -> dict[str, int]:
        """The cells of those rows that were written anew, per column that has them. As in `nulls`,
        rows that are left out count too."""
    @property
    def too_long_rows(self) -> int:
        """Rows with something in more cells than there are columns. What is over is cut off."""
    def to_lists(self) -> list[list[str]]:
        """All rows, with an empty text for nothing. Takes the memory that Python lists take."""
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

def messy(
    path: str | PathLike[str],
    *,
    encoding: str | None = None,
    delimiter: Literal[",", ";", "\\t", "|"] | None = None,
    nulls: Sequence[str] | None = None,
    decimal_comma: bool = True,
) -> MessyFile:
    """Looks through a messy CSV file on this computer, and leaves out what is not data: lines
    before the header, the header again, a row of units, and rows with a subtotal or total. Finds
    the delimiter, unless it is given.

    The file is UTF-8, or UTF-16 if it starts with its mark. Any other `encoding` must be given,
    such as `"windows-1252"`. `nulls` are the texts that stand for nothing, in place of `N/A`,
    `NULL`, `none`, `nil`, `nan`, `-`, `--`, `(blank)`, `missing` and the like. With
    `decimal_comma=False`, numbers stay as they are written.

    The file is read a part at a time: once here, and again each time its rows are read. It must
    not change in between.
    """

@final
class ColumnDetail:
    """One column of a `DetailsCheck`. All counts are of keys, not of rows."""

    @property
    def name(self) -> str: ...
    @property
    def compared(self) -> int:
        """Keys with a value on two rows or more. Nothing can be said of the others."""
    @property
    def varying(self) -> int:
        """Keys with more than one value."""
    @property
    def partly_empty(self) -> int:
        """Keys with a value on one row and none on another."""
    @property
    def examples(self) -> list[str] | list[tuple[str, ...]]:
        """At most 5 of the keys with more than one value: always the same ones for the same data."""

@final
class DetailsCheck:
    """The result of `check_details`. `check["city"]` is one column."""

    @property
    def key(self) -> list[str]: ...
    @property
    def rows(self) -> int: ...
    @property
    def empty(self) -> int:
        """Rows where any part of the key is null, empty, NaN or infinite. They are left out of the rest."""
    @property
    def keys(self) -> int:
        """Different complete keys."""
    @property
    def repeated(self) -> int:
        """Keys on more than one row. The others cannot vary."""
    @property
    def columns(self) -> list[ColumnDetail]: ...
    @property
    def matches(self) -> bool:
        """Whether `assert_match()` would pass."""
    def assert_match(
        self, *, max_varying: int = 0, max_partly_empty: int | None = None, max_empty: int = 0
    ) -> None:
        """Raises `MismatchError`, saying what is wrong, if a column has more keys than allowed with more
        than one value, or if more rows than allowed have no complete key. With `max_partly_empty`, also if
        more keys have a value on some rows only.

        If there are no rows, or no key has two values to compare, that is an error too: then nothing
        was checked. For a column that was named in `columns`, that is so for each by itself."""
    def summary(self) -> str:
        """The result in a few lines of text."""
    def __getitem__(self, name: str) -> ColumnDetail: ...

def check_details(
    source: Input | dict[str, list[str]] | dict[str, list[str | None]],
    key: str | Sequence[str],
    *,
    columns: str | Sequence[str] | None = None,
    ignore: str | Sequence[str] | None = None,
    memory: int = 1024,
    storage_options: dict[str, str] | None = None,
) -> DetailsCheck:
    """Whether the other columns stay the same on all rows of a key: has a customer one city?

    `columns` are the ones to check, or all but the key and those in `ignore`. Case and spaces count.
    Null, an empty text, NaN and infinite numbers are no value, and not another one.

    Exact for any number of rows. What is kept takes 9 bytes for each key and column, and 64 bytes and
    its text for each key. If that is more than `memory` MiB, it goes to a temporary file.
    """

@final
class SeriesGap:
    """Periods without a row in one series."""

    @property
    def series(self) -> str | tuple[str, ...]: ...
    @property
    def after(self) -> str:
        """The time of the last row before the gap."""
    @property
    def before(self) -> str:
        """The time of the first row that follows it."""
    @property
    def missing(self) -> int:
        """How many periods have no row."""

@final
class SeriesCheck:
    """The result of `check_series`. If no frequency fits, all that needs one is None."""

    @property
    def rows(self) -> int: ...
    @property
    def empty(self) -> int:
        """Rows without a time or a complete series. They are left out of the rest."""
    @property
    def series(self) -> int:
        """How many series there are."""
    @property
    def start(self) -> str | None: ...
    @property
    def end(self) -> str | None: ...
    @property
    def duplicates(self) -> int:
        """Rows whose series and time another row before them has."""
    @property
    def steps(self) -> list[tuple[str, float]]:
        """The 3 most common steps from one row of a series to the next, and the share of all steps."""
    @property
    def frequency(self) -> str | None:
        """How far apart the rows are, such as `"day"`, `"2 weeks"` or `"15 minutes"`."""
    @property
    def closed(self) -> list[str] | None:
        """Weekdays with hardly any rows in the whole table, such as `["Saturday", "Sunday"]`. They are
        no gaps."""
    @property
    def gaps(self) -> int | None:
        """Periods without a row, between the first and the last row of each series."""
    @property
    def series_with_gaps(self) -> int | None: ...
    @property
    def largest_gaps(self) -> list[SeriesGap] | None:
        """The 5 largest gaps."""
    @property
    def empty_periods(self) -> int | None:
        """Periods in which no series has a row, such as holidays, or a load that failed."""
    @property
    def off_grid(self) -> int | None:
        """Rows that are not on the usual day or time, such as a Tuesday if weeks start on Monday."""
    @property
    def shortest(self) -> int | None:
        """The fewest periods from the first to the last row of a series, with its gaps."""
    @property
    def median(self) -> float | None: ...
    @property
    def longest(self) -> int | None: ...
    @property
    def ended(self) -> int | None:
        """Series that stop before the end of the table, for longer than any gap they had."""
    @property
    def slower(self) -> int | None:
        """Series of 4 rows or more in which no two are one period apart: they may be monthly in a daily
        table."""
    @property
    def matches(self) -> bool:
        """Whether `assert_match()` would pass."""
    def assert_match(
        self,
        *,
        max_gaps: int = 0,
        max_duplicates: int = 0,
        max_off_grid: int = 0,
        max_empty: int = 0,
        min_periods: int = 0,
        max_ended: int | None = None,
    ) -> None:
        """Raises `MismatchError`, saying what is wrong, if there are no rows, if no frequency fits, or
        if there is more of anything than allowed. With `min_periods`, also if a series is shorter, and with
        `max_ended`, if more of them stopped before the others."""
    def summary(self) -> str:
        """The result in a few lines of text."""

def check_series(
    source: Input | dict[str, list[str]] | dict[str, list[str | None]],
    time: str,
    *,
    series: str | Sequence[str] | None = None,
    frequency: str | None = None,
    memory: int = 1024,
    storage_options: dict[str, str] | None = None,
) -> SeriesCheck:
    """Whether a table of time series has one row for each series and period, as forecasting needs.

    `series` is the column, or several, that tells the series apart: without it, all rows are one. `time`
    is a column of dates or times, or of text that starts with `YYYY-MM-DD`, of which a zone is not used.
    With a time zone on the column, days and longer count as on the clock there.

    The frequency is found from the rows, and is the same for the whole table. Or give it: `"day"`
    (weekends too), `"weekday"` (Monday to Friday), `"week"`, `"month"`, `"quarter"`, `"year"`,
    `"hour"`, `"minute"`, `"second"`, or a number of them, such as `"15 minutes"`.

    A missing row can mean "none sold" or "not known": this counts them, and cannot tell which.

    Each row takes 16 bytes, and each series its text. If that is more than `memory` MiB, it goes to a
    temporary file. The rows of one series have to fit in memory.
    """

@final
class MaskedData:
    """The result of `mask`. Its rows can be read once: pass it to anything that takes Arrow data, such
    as `polars.DataFrame(masked)`, or take them as lists."""

    @property
    def how(self) -> dict[str, Literal["token", "rare", "scale", "shift", "keep", "drop"]]:
        """What is done with each column of the source, also with those you did not name."""
    def to_lists(self) -> list[list[str | None]]:
        """All rows as lists of text, with `None` for a null. This needs no Arrow library, and takes the
        memory that Python lists take."""
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

def mask(
    source: Input | dict[str, list[str]] | dict[str, list[str | None]],
    *,
    key: str | bytes | None = None,
    how: dict[str, Literal["token", "rare", "scale", "shift", "keep", "drop"]] | None = None,
    same: dict[str, str] | None = None,
    storage_options: dict[str, str] | None = None,
) -> MaskedData:
    """The source with other values of the same shape. Equal values stay equal and different values
    stay different, so counts, keys, joins and dependencies are those of the real data. This is not
    anonymous: read what it does not hide in docs/usage.md.

    `key` is a secret of at least 16 bytes, such as `secrets.token_hex(32)`: whoever has it can turn
    the values back. Tables only join if they have the same `key`, and the columns the same name.
    `same={"id": "customer_id"}` masks `id` as if it were called `customer_id`. Without `key`, a new
    one is used and forgotten.

    `how` is for the columns that are not to have the default of their type:

    - `"token"`: other letters and digits, for text, numbers and bytes. Free text only keeps its length
    - `"rare"`: the same, but `~rare~` for a text on fewer than 5 rows. Reads the source twice
    - `"scale"`: a number times one factor per column, which can be worked out from the result
    - `"shift"`: a date or time 1 to 30 days later, as many for all
    - `"keep"`: the real values, as for true/false columns
    - `"drop"`: leaves the column out

    A list, a struct or a time of day has no default: that is an error until you choose. Rows are masked
    as they are read, a part at a time.
    """

@final
class Chunks:
    """The result of `chunk`. Its rows can be read once, by whatever takes Arrow data:
    `pl.DataFrame(chunks)`, `pa.table(chunks)`."""

    @property
    def columns(self) -> list[str]: ...
    def to_lists(self) -> list[list[str | None]]:
        """All rows as lists of text, with `None` for a null. Needs no other library, but all the
        memory that Python lists take."""
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

def chunk(
    source: Input | dict[str, list[str]] | dict[str, list[str | None]],
    text: str,
    key: str | list[str],
    *,
    size: int = 1500,
    keep: str | list[str] | None = None,
    storage_options: dict[str, str] | None = None,
) -> Chunks:
    """Cuts long texts into pieces of at most `size` characters, for a search index. After a change of
    a document, nearly all its pieces and their ids are the same, so only a few are embedded again.

    `text` is the column with the texts, `key` tells the documents apart, and the columns in `keep` are
    repeated for each piece. The result has a row for each piece: the key, and then

    - `chunk`: its number in the document, from 0
    - `chunk_id`: made of the key and the text of the piece. It does not change between versions
    - `start`: how many characters are before it: it is `document[start : start + len(text)]`
    - `text`

    and the columns of `keep`. A piece ends before a heading or at an empty line if there is one within
    reach, or else at the end of a sentence, a line or a word. It has at least a quarter of `size`,
    unless the document is shorter or has very much white space there. Documents without text have no rows. Rows are cut as they are read, a
    part at a time.
    """

@final
class JsonPath:
    """All values at one path of a `JsonProfile`."""

    @property
    def path(self) -> str:
        """Such as `$.lines[*].sku`, as DuckDB takes it. `[*]` stands for the items of an array, and `.*`
        for all keys of an object whose keys are data, such as ids or dates."""
    @property
    def table(self) -> str:
        """Of what each value would be a row, if this were a column: `$` for the document, or an array
        such as `$.lines[*]`."""
    @property
    def rows(self) -> int:
        """The rows of that table: documents, or items of all the arrays together."""
    @property
    def missing(self) -> int:
        """Rows without this path. The other rows are the sum of `types`."""
    @property
    def nulls(self) -> int: ...
    @property
    def fill_rate(self) -> float:
        """The share of the rows with a value that is not null, from 0.0 to 1.0."""
    @property
    def types(self) -> dict[str, int]:
        """How many values there are of each type, the most common first: `boolean`, `integer`, `number`,
        `text`, `number text` for `"12.50"`, `json text` for `"{}"`, `date`, `time` (a date with a time),
        `object`, `array`, `empty text`, `empty object`, `empty array` and `null`."""
    @property
    def mixed(self) -> bool:
        """Whether there are types that do not go in one column, such as numbers and text."""
    @property
    def rounded(self) -> int:
        """Numbers with more digits than a 64-bit float holds, such as ids of 19 digits."""
    @property
    def lengths(self) -> tuple[int, int, int, int] | None:
        """How many items its arrays have: the fewest, the median, what 99% do not exceed, and the most.
        From 32 on, the two in the middle are rounded down by up to 1 in 16."""

@final
class JsonKind:
    """One kind of documents, or of the items of an array."""

    @property
    def path(self) -> str:
        """The path whose value tells the kind, such as `$.type`."""
    @property
    def table(self) -> str: ...
    @property
    def value(self) -> str:
        """A real value from the data."""
    @property
    def share(self) -> float:
        """Of the rows of that table in the sample, from 0.0 to 1.0."""
    @property
    def paths(self) -> dict[str, float]:
        """Every path with a value on rows of this kind, and the share of those that have it."""
    @property
    def decided(self) -> list[str]:
        """The paths that most rows of this kind have, and rows of some other kinds have not."""

@final
class JsonProfile:
    """The result of `profile_json`. Any library that takes Arrow data reads it as a table with one row
    for each path."""

    @property
    def rows(self) -> int: ...
    @property
    def nulls(self) -> int: ...
    @property
    def empty(self) -> int:
        """Rows with no text, or only white space."""
    @property
    def invalid(self) -> int:
        """Rows with a text that is not JSON. They are left out of the rest."""
    @property
    def invalid_examples(self) -> list[tuple[int, str]]:
        """The first 5 of them: the row, from 0, and what is wrong."""
    @property
    def repeated_keys(self) -> int:
        """Documents with a key twice in one object. The last one counts."""
    @property
    def too_deep(self) -> int:
        """Documents with more than 20 levels. What is below that is not looked at."""
    @property
    def paths(self) -> list[JsonPath]:
        """Those of one table together. `result["$.lines"]` gives one."""
    @property
    def kinds(self) -> list[JsonKind]:
        """Empty if no path tells which others there are."""
    @property
    def sampled(self) -> int:
        """How many rows `kinds` comes from: all, or those of about 10 000 documents."""
    @property
    def not_found(self) -> list[str]:
        """The paths of `maps` where no document has an object."""
    def summary(self) -> str: ...
    def to_polars(self) -> polars.DataFrame: ...
    def to_pandas(self) -> pandas.DataFrame: ...
    def __getitem__(self, path: str) -> JsonPath: ...
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

def profile_json(
    source: Input | dict[str, list[str]] | dict[str, list[str | None]],
    column: str,
    *,
    maps: str | list[str] | None = None,
    storage_options: dict[str, str] | None = None,
) -> JsonProfile:
    """What is in a column of JSON documents: every path, its types, how often it has a value, how long
    its arrays are, and which kinds of documents there are.

    An object whose keys are data, such as ids, dates or e-mail addresses, has one path for all of them,
    and so has one with more than 1000 different keys. Name others in `maps`, such as
    `maps=["$.prices"]` for one with currencies as its keys.

    Every document is read. Values of the data are not in the result, except those that tell the kinds.
    """

@final
class RelateResult:
    """The result of `relate`."""

    @property
    def rows(self) -> int: ...
    @property
    def columns(self) -> list[str]: ...
    @property
    def distinct(self) -> list[int]:
        """Different filled values per column, in the order of `columns`."""
    @property
    def filled(self) -> list[int]:
        """Filled rows per column, in the order of `columns`."""
    @property
    def unique(self) -> list[str]:
        """Columns filled on every row, with no value twice, as compared here: with `normalize="words"`,
        `AB1` and `aB1` are one value. `check_key` tells whether a column is a key as written."""
    @property
    def decides(self) -> list[tuple[str, str, int, int, int]]:
        """`(a, b, rows, repeated, broken)`: each value of `a` goes with one value of `b`. Of the
        `rows` where both are filled, `repeated` share their value of `a` with another row, and
        `broken` do not have the most common `b` of their `a`."""
    @property
    def pair_keys(self) -> list[tuple[str, str]]:
        """Two columns that are unique together: at most `max_pairs`, those with the fewest values
        first. Only looked for if no column is unique by itself."""
    @property
    def filled_groups(self) -> list[tuple[list[str], int]]:
        """Partly filled columns, grouped by the rows they are filled on, and on how many rows the
        first of each group is."""
    @property
    def apart(self) -> list[tuple[int, int]]:
        """Pairs of `filled_groups`, by position, that are never filled on the same row."""

def relate(
    source: Input | dict[str, list[str]] | dict[str, list[str | None]],
    *,
    decided: Input | dict[str, list[str]] | dict[str, list[str | None]] | None = None,
    normalize: Literal["words", "none"] = "words",
    max_broken: float = 0.05,
    min_support: float = 0.3,
    same_rows: float = 0.95,
    partly: float = 0.005,
    max_pairs: int = 5,
    threads: int = 0,
    storage_options: dict[str, str] | None = None,
) -> RelateResult:
    """Relationships between the columns of a source, on every row: columns that decide others,
    keys of one or two columns, and columns filled on the same rows.

    `max_broken` is the share of rows that may break "a decides b", and `min_support` the share
    that must share their value of `a` with another row. Columns with only one value are left out.
    `normalize="words"` sees `' Ann  Lee'` and `'ann lee'` as one value; `"none"` compares as
    written. Null, blank text, NaN and infinite numbers are empty. `decided` has the same columns,
    in the same order, and rows, with the values to compare `b` by.

    A column is partly filled if more than `partly` of the rows have a value and more than `partly`
    have none. Two are in one group if at least `same_rows` of the rows that have either have both.
    `max_pairs` is how many `pair_keys` to look for, and `threads` how many to use: 0 for one per
    processor, up to 16.

    Every value takes 4 bytes, each thread 4 bytes per row, and each different value 60 to
    100 bytes. `decided` takes as much again. Both also take a dict of columns as lists of text, which
    needs no Arrow library.
    """

def profile(
    source: Input,
    top: int = 5,
    storage_options: dict[str, str] | None = None,
    *,
    columns: str | Sequence[str] | None = None,
    samples: int = 0,
    exact_distinct: bool = False,
) -> ProfileResult:
    """Profiles every column of a source: rows, nulls, fill rate, distinct values, min and
    max, the most common values, and for numbers the average, spread and quartiles.

    `source` and `storage_options` are as for `compare`.
    `top` is how many of the most common values to keep per column, and `samples` how many of the
    first different ones. `columns` names the columns to look at; by default, all.

    Distinct values are counted exactly up to 100 000, or 64 MiB, per column; past that, `distinct`
    is an estimate (HyperLogLog, mostly within 0.5% and rarely more than 1.5% off), so are the
    quartiles, and `top` has only the values that clearly stand out, if any. Whether a column is
    `unique` is still told, up to 32 million values, or more if they are in order, and if it is,
    `distinct` is exact. The average and spread always cover every value.

    `exact_distinct=True` makes every `distinct` exact, and always tells whether a column is
    `unique`. It takes longer, up to about 512 MiB more memory, and room on disk for temporary
    files, deleted at the end: 8 bytes per value for numbers, dates and times, and 16 for text and
    decimals, only for columns with more than 100 000 different values. `top` and the quartiles
    stay as they are.
    """

@final
class VectorStats:
    """What the vectors of one column are like."""

    @property
    def rows(self) -> int: ...
    @property
    def missing(self) -> int:
        """Rows without a vector: null, or an empty list."""
    @property
    def dimensions(self) -> dict[int, int]:
        """How many vectors have each number of dimensions. More than one is usually a mistake."""
    @property
    def zero(self) -> int:
        """Vectors of only zeros, which have no direction."""
    @property
    def invalid(self) -> int:
        """Vectors with a null, a NaN or an infinity in them."""
    @property
    def normalized(self) -> int:
        """Vectors with a length of 1."""

@final
class VectorDifference:
    """A key whose vectors differ."""

    @property
    def key(self) -> Key: ...
    @property
    def reason(self) -> Literal["missing", "dimensions", "invalid", "changed"]:
        """Why: only one side has a vector; they have different numbers of dimensions; one is
        all zeros or has a value that is not a number; or they are less alike than the
        threshold."""
    @property
    def similarity(self) -> float | None:
        """The cosine, when the reason is "changed"."""

@final
class VectorResult:
    """The result of `compare_vectors`."""

    @property
    def only_source(self) -> list[Key]: ...
    @property
    def only_target(self) -> list[Key]: ...
    @property
    def both(self) -> int:
        """How many keys are in both."""
    @property
    def identical(self) -> int:
        """Of `both`, how many have exactly the same vector."""
    @property
    def different(self) -> list[VectorDifference]:
        """Of `both`, those whose vectors differ: by reason, then the least alike first."""
    @property
    def mean_similarity(self) -> float | None:
        """The average cosine over the keys in both."""
    @property
    def centroid_similarity(self) -> float | None:
        """How alike the averages of the two sides are, as a cosine. Well below 1 means the set
        as a whole has shifted, as after a change of model. None if the sides do not each have
        one and the same number of dimensions."""
    @property
    def source(self) -> SideStats: ...
    @property
    def target(self) -> SideStats: ...
    @property
    def source_vectors(self) -> VectorStats: ...
    @property
    def target_vectors(self) -> VectorStats: ...

def compare_vectors(
    source: Input,
    target: Input,
    vector: str,
    key: str | Sequence[str] | None = None,
    *,
    threshold: float = 0.999,
    memory: int | None = None,
    storage_options: dict[str, str] | None = None,
) -> VectorResult:
    """Compares the vectors, such as embeddings, of a source and a target by key.

    `vector` names the column with the vectors in both: lists of numbers, or text such as
    `[0.1, 0.2]`. Vectors with a cosine similarity below `threshold` count as different. The
    cosine looks at direction only, so a vector and its double are the same. The other
    arguments are as for `compare`. Of a repeated key, the first row counts.
    """

def profile_vectors(
    source: Input, vector: str, *, storage_options: dict[str, str] | None = None
) -> VectorStats:
    """Describes the vectors of one column: how many are missing, their dimensions, and those
    that are all zeros or not usable."""
