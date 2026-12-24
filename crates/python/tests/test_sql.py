"""SQL queries, on a real SQL Server. Skipped unless LOLUSOM_TEST_SQLSERVER is set.

It is an ODBC connection string to a server where this may create tables in tempdb. LocalDB,
which comes with SQL Server Express, does well on Windows:

    sqllocaldb create lolusom_test -s
    Driver={ODBC Driver 18 for SQL Server};Server=(localdb)\\lolusom_test;Database=tempdb;Trusted_Connection=yes
"""

import os
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

import lolusom

CONNECTION = os.environ.get("LOLUSOM_TEST_SQLSERVER", "")
if not CONNECTION:
    pytest.skip("LOLUSOM_TEST_SQLSERVER is not set", allow_module_level=True)
pyodbc = pytest.importorskip("pyodbc")

SETUP = """
DROP TABLE IF EXISTS lolusom_types, lolusom_orders;
CREATE TABLE lolusom_types (
    id int NOT NULL, big bigint, tiny tinyint, flag bit, amount decimal(12, 2), cost money,
    ratio float, code char(10), name nvarchar(50), note nvarchar(max), guid uniqueidentifier,
    day date, clock time(3), at datetime2, old datetime, small smalldatetime,
    moment datetimeoffset, raw varbinary(max), doc xml, nothing int
);
INSERT lolusom_types VALUES
    (1, 9007199254740993, 255, 1, 10.50, 1.5, 0.1, 'A1', N'Zoë 日本 😀', N'long', '6F9619FF-8B86-D011-B42D-00C04FC964FF',
     '2026-01-04', '23:30', '2026-01-04 23:30:00.1234567', '2026-01-04 23:30', '2026-01-04 23:30',
     '2026-01-05 01:30:00 +02:00', 0x01FF, '<a>1</a>', NULL),
    (2, NULL, 0, 0, -0.01, NULL, NULL, 'B22', N'', NULL, NULL,
     '0001-01-01', NULL, '9999-12-31', '1753-01-01', NULL,
     '9999-12-31 00:00:00 +00:00', NULL, NULL, NULL);
CREATE TABLE lolusom_orders (order_id int NOT NULL, line_no smallint NOT NULL, order_date datetime2 NOT NULL);
INSERT lolusom_orders VALUES
    (1001, 1, '2026-01-04'), (1001, 2, '2026-01-04'), (1002, 1, '2026-01-05'), (1002, 2, '2026-01-05');
"""


@pytest.fixture(scope="module", autouse=True)
def tables() -> Iterator[None]:
    connection = pyodbc.connect(CONNECTION, autocommit=True)
    connection.execute(SETUP)
    yield
    connection.execute("DROP TABLE lolusom_types, lolusom_orders")
    connection.close()


def query(text: str) -> lolusom.SqlQuery:
    return lolusom.sql(text, CONNECTION)


def frame_of(text: str) -> pl.DataFrame:
    connection = pyodbc.connect(CONNECTION)
    try:
        return pl.read_database(text, connection)
    finally:
        connection.close()


def test_every_type_can_be_profiled() -> None:
    result = lolusom.profile(query("SELECT * FROM lolusom_types"))
    assert result.rows == 2

    def ends(column: str) -> tuple[str | None, str | None]:
        return result[column].min, result[column].max

    assert ends("id") == ("1", "2")
    assert result["big"].max == "9007199254740993"
    assert ends("tiny") == ("0", "255")
    assert ends("amount") == ("-0.01", "10.50")
    assert ends("code") == ("A1", "B22")  # no padding
    assert result["name"].max == "Zoë 日本 😀"
    assert result["guid"].max == "6F9619FF-8B86-D011-B42D-00C04FC964FF"
    assert ends("day") == ("0001-01-01", "2026-01-04")
    # Past the end of Arrow's nanosecond times, which is in 2262.
    assert ends("at") == ("2026-01-04T23:30:00.123456", "9999-12-31T00:00:00")
    assert result["old"].min == "1753-01-01T00:00:00"
    assert ends("moment") == ("2026-01-04T23:30:00Z", "9999-12-31T00:00:00Z")
    assert result["nothing"].nulls == 2


def test_times_match_other_sources() -> None:
    frame = pl.DataFrame({"at": [datetime(2026, 1, 4, 23, 30, tzinfo=timezone.utc)]})
    for column in ("moment", "old", "small"):
        sql = query(f"SELECT {column} AS at FROM lolusom_types WHERE id = 1")
        result = lolusom.compare(sql, frame)
        assert result.both == 1, (column, result.only_source, result.only_target)


def test_composite_key_per_day_against_a_frame() -> None:
    target = pl.DataFrame(
        {
            "order_id": ["1001", "1001", "1002"],
            "line_no": [1, 2, 1],
            "order_date": [date(2026, 1, 4), date(2026, 1, 4), date(2026, 1, 5)],
        }
    )
    source = query("SELECT * FROM lolusom_orders")
    for key in (["order_id", "line_no"], ["order_id", "line_no", "order_date"]):
        result = lolusom.compare(source, target, key=key, date="order_date")
        assert result.only_source[0][:2] == ("1002", "2")
        assert [(d.day, len(d.only_source), d.both) for d in result.by_day] == [
            (date(2026, 1, 4), 0, 2),
            (date(2026, 1, 5), 1, 1),
        ]


def test_two_queries() -> None:
    odd = query("SELECT value AS n FROM GENERATE_SERIES(1, 200000) WHERE value % 1000 <> 7")
    result = lolusom.compare(query("SELECT value AS n FROM GENERATE_SERIES(1, 200000)"), odd)
    assert (len(result.only_source), result.both) == (200, 199_800)


def test_long_text_is_an_error_not_cut_short() -> None:
    text = "SELECT REPLICATE(CAST('x' AS varchar(max)), {}) AS note"
    assert lolusom.profile(query(text.format(60_000))).rows == 1
    with pytest.raises(lolusom.LolusomError, match="longer than 65536"):
        lolusom.profile(query(text.format(100_000)))


def test_errors_are_clear_and_keep_the_password() -> None:
    with pytest.raises(lolusom.LolusomError, match="source: database: .*Invalid object name"):
        lolusom.profile(query("SELECT * FROM no_such_table"))
    with pytest.raises(lolusom.LolusomError, match="must be one SELECT"):
        lolusom.profile(query("DECLARE @x int = 1"))

    # The first table is right, but it is not all that was asked for.
    with pytest.raises(lolusom.LolusomError, match="more than one table"):
        lolusom.profile(query("SELECT 1 AS a; SELECT 2 AS b"))
    with pytest.raises(lolusom.LolusomError, match="more than one table"):
        lolusom.compare(query("SELECT 1 AS a"), query("SELECT 1 AS a; SELECT 2 AS a"), key="a")
    with pytest.raises(lolusom.LolusomError, match="Divide by zero"):
        lolusom.profile(query("SELECT 1 AS a; SELECT 1 / 0 AS b"))
    assert lolusom.profile(query("SELECT 1 AS a; -- done")).rows == 1
    assert lolusom.profile(query("SELECT 1 AS a; DECLARE @x int = 1; PRINT 'done'")).rows == 1

    secret = "Driver={No Such Driver};Server=x;UID=me;PWD=hunter2"
    sql = lolusom.sql("SELECT 1 AS a", secret)
    assert repr(sql) == 'SqlQuery("SELECT 1 AS a")'
    with pytest.raises(lolusom.LolusomError) as error:
        lolusom.profile(sql)
    assert "hunter2" not in str(error.value)
    assert not hasattr(sql, "connection")


def test_vectors_match_a_frame() -> None:
    # SQL Server 2025 has a type for vectors. Older ones, and pgvector, give them as text.
    text = "SELECT * FROM (VALUES (1, '[0.25, -1, 3e-2]'), (2, '[1, 0, 0]'), (3, NULL)) t (id, v)"
    frame = pl.DataFrame({"id": [1, 2, 3], "v": [[0.25, -1.0, 0.03], [0.0, 1.0, 0.0], None]})
    for sql in (text, text.replace("SELECT *", "SELECT id, CAST(v AS vector(3)) AS v")):
        result = lolusom.compare_vectors(query(sql), frame, "v", key="id")
        assert (result.both, result.identical) == (3, 2), result.different
        assert [(d.key, d.similarity) for d in result.different] == [("2", 0.0)]


def test_only_days_with_other_counts_are_read() -> None:
    # Ten days of 100 rows, with a time zone, in which the day starts at another moment.
    rows = """SELECT i AS id, TODATETIMEOFFSET(DATEADD(second, i * 864, '2026-01-01'), '+02:00') AS at
        FROM (SELECT TOP 1000 ROW_NUMBER() OVER (ORDER BY object_id) - 1 AS i FROM sys.all_objects) n"""
    source = query(rows)
    target = query(f"SELECT * FROM ({rows}) r WHERE id NOT IN (250, 251, 777) -- gaps")
    for skip in (True, False):
        result = lolusom.compare(source, target, key="id", date="at", skip_equal_days=skip)
        assert result.only_source == ["250", "251", "777"]
        assert (result.days_skipped > 5) == skip
    same = lolusom.compare(source, source, key="id", date="at", skip_equal_days=True)
    assert (same.matches, same.source.rows) == (True, 0)


def test_days_with_other_totals_are_read() -> None:
    rows = '''SELECT i AS id, DATEADD(day, i / 100, CAST('2026-01-01' AS date)) AS day, CAST(i AS int) AS whole,
        CAST(i / 100.0 AS decimal(12, 2)) AS amount, CAST(i AS float) / 3 AS ratio, 'open' AS status
        FROM (SELECT TOP 1000 ROW_NUMBER() OVER (ORDER BY object_id) - 1 AS i FROM sys.all_objects) n'''

    def changed(columns: str) -> lolusom.SqlQuery:
        return query(f"SELECT id, day, {columns} FROM ({rows}) r")

    source = changed("whole, amount, ratio, status")

    def compare(columns: str, totals: list[str]) -> lolusom.CompareResult:
        return lolusom.compare(
            source, changed(columns), key="id", date="day", values=True, skip_equal_days=True, day_totals=totals
        )

    totals = ["whole", "amount", "ratio"]
    same = compare("whole, amount, ratio, status", totals)
    assert (same.matches, same.days_skipped, same.source.rows) == (True, 10, 0)
    assert "10 days with equal counts and equal totals of whole, amount, ratio, 1000 rows" in same.summary()

    # One cent, on the third day.
    cent = compare("whole, CASE WHEN id = 250 THEN amount + 0.01 ELSE amount END AS amount, ratio, status", totals)
    assert [(row.key, row.values) for row in cent.changed] == [("250", {"amount": ("2.5", "2.51")})]
    assert (cent.days_skipped, cent.source.rows) == (9, 100)

    # A 0 that became empty does not change the sum.
    empty = compare("CASE WHEN id > 0 THEN whole END AS whole, amount, ratio, status", totals)
    assert [(row.key, row.values) for row in empty.changed] == [("0", {"whole": ("0", None)})]

    # Stored in another way, the numbers are still the same.
    other = compare("whole * 1.000 AS whole, CAST(amount AS float) AS amount, ratio, status", totals)
    assert (other.matches, other.days_skipped) == (True, 10)

    # Too much for an int, and text is not noticed: that is what the summary warns about.
    large = changed("2000000000 + id AS whole, amount, ratio, status")
    result = lolusom.compare(large, large, key="id", date="day", skip_equal_days=True, day_totals="whole")
    assert result.days_skipped == 10
    assert compare("whole, amount, ratio, 'shut' AS status", totals).days_skipped == 10

    with pytest.raises(lolusom.LolusomError, match="source: database: counting per day"):
        compare("whole, amount, ratio, status", ["status"])


def test_days_are_skipped_with_a_file_on_one_side(tmp_path: Path) -> None:
    rows = """SELECT i AS id, DATEADD(day, i / 100, CAST('2026-01-01' AS date)) AS day,
        CAST(i / 100.0 AS decimal(12, 2)) AS amount, CAST(i AS float) / 3 AS ratio, CASE WHEN i % 7 > 0 THEN i END AS part
        FROM (SELECT TOP 1000 ROW_NUMBER() OVER (ORDER BY object_id) - 1 AS i FROM sys.all_objects) n"""
    frame = frame_of(rows)
    # One cent more, a 0 that became empty, two rows missing, and one more without a day.
    changed = frame.with_columns(
        amount=pl.when(id=250).then(pl.col("amount") + Decimal("0.01")).otherwise("amount"),
        ratio=pl.when(pl.col("id") > 0).then("ratio"),
    ).filter(~pl.col("id").is_in([720, 999]))
    changed = pl.concat([changed, frame[:1].with_columns(id=pl.lit(5000, frame["id"].dtype), day=pl.lit(None, pl.Date))])
    frame.write_delta(tmp_path / "same")
    changed.write_delta(tmp_path / "changed")
    changed.write_parquet(tmp_path / "changed.parquet")
    options = {"key": "id", "date": "day", "values": True, "skip_equal_days": True}
    totals = ["amount", "ratio", "part"]

    same = lolusom.compare(query(rows), tmp_path / "same", day_totals=totals, **options)
    assert (same.matches, same.days_skipped, same.source.rows, same.target.rows) == (True, 10, 0, 0)

    for location in (tmp_path / "changed", str(tmp_path / "changed.parquet")):
        result = lolusom.compare(query(rows), location, day_totals=totals, **options)
        assert (result.only_source, result.only_target) == (["720", "999"], ["5000"])
        assert {row.key: row.values for row in result.changed} == {
            "0": {"ratio": ("0", None)},
            "250": {"amount": ("2.5", "2.51")},
        }
        assert (result.days_skipped, result.source.rows, result.target.rows) == (6, 400, 399)
        # The other way round.
        turned = lolusom.compare(location, query(rows), day_totals=totals, **options)
        assert (turned.only_source, turned.only_target, turned.changed_count) == (["5000"], ["720", "999"], 2)

    keys = lolusom.compare(query(rows), tmp_path / "changed", key="id", date="day", skip_equal_days=True)
    assert (keys.only_source, keys.only_target, keys.days_skipped) == (["720", "999"], ["5000"], 8)

    with pytest.raises(lolusom.LolusomError, match='source: .*"day" has no numbers to add up'):
        lolusom.compare(tmp_path / "same", query(rows), day_totals="day", **options)


def test_skipped_days_are_the_same_days_on_both_sides(tmp_path: Path) -> None:
    # Ten days with a row every half hour in UTC. In +05:00 or -08:00, a day starts at another moment.
    # Row 5 is missing, so only its day is read. If that were not the same day on both sides, the
    # rows near its ends would seem to be missing too.
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    frame = pl.DataFrame({"id": range(480), "at": [start + timedelta(minutes=30 * i) for i in range(480)]})
    frame = frame.filter(pl.col("id") != 5).with_columns(pl.col("at").dt.convert_time_zone("America/New_York"))
    frame.write_parquet(tmp_path / "at.parquet")
    for zone in ("+05:00", "-08:00"):
        utc = "TODATETIMEOFFSET(DATEADD(minute, i * 30, '2026-01-01'), '+00:00')"
        rows = f"""SELECT i AS id, SWITCHOFFSET({utc}, '{zone}') AS at
            FROM (SELECT TOP 480 ROW_NUMBER() OVER (ORDER BY object_id) - 1 AS i FROM sys.all_objects) n"""
        naive = query(f"SELECT id, CAST(at AT TIME ZONE 'UTC' AS datetime2) AS at FROM ({rows}) r WHERE id <> 5")
        for target in (tmp_path / "at.parquet", naive):
            result = lolusom.compare(query(rows), target, key="id", date="at", skip_equal_days=True)
            assert (result.only_source, result.only_target, result.days_skipped) == (["5"], [], 9)


def test_what_a_driver_may_change() -> None:
    def same(ours: str, theirs: str) -> bool:
        source, target = query(f"SELECT 1 AS id, {ours} AS v"), query(f"SELECT 1 AS id, {theirs} AS v")
        return lolusom.compare(source, target, key="id", values=True).matches

    # Only the padding goes, not a line break or a tab.
    assert not same("CAST('a' + CHAR(9) AS char(5))", "CAST('a' AS char(5))")
    assert same("CAST('a' AS char(5))", "'a'")
    assert not same("'a' + CHAR(10) + 'b'", "'a' + CHAR(13) + CHAR(10) + 'b'")
    assert not same("HASHBYTES('SHA2_256', 'a')", "HASHBYTES('SHA2_256', 'b')")
    assert same("HASHBYTES('SHA2_256', 'a')", "HASHBYTES('SHA2_256', 'a')")
    # The query is used inside another one, to count the days.
    text = "SELECT order_id, line_no, order_date FROM lolusom_orders; -- all of them"
    result = lolusom.compare(
        query(text), query(text), key=["order_id", "line_no"], date="order_date", skip_equal_days=True
    )
    assert result.matches and result.days_skipped == 2


def test_day_totals_keep_every_digit(tmp_path: Path) -> None:
    def rows(amount: str) -> lolusom.SqlQuery:
        return query(
            "SELECT 1 AS id, CAST('2026-01-04' AS date) AS d, "
            f"CAST('{amount}' AS decimal(38, 18)) AS amount"
        )

    options = {"key": "id", "date": "d", "values": True, "skip_equal_days": True, "day_totals": "amount"}
    ours, theirs = rows("1234567.123456789012345678"), rows("1234567.123456789012345679")
    assert not lolusom.compare(ours, theirs, **options).matches
    path = tmp_path / "a.parquet"
    amount = Decimal("1234567.123456789012345678")
    frame = pl.DataFrame(
        {"id": [1], "d": [date(2026, 1, 4)], "amount": [amount]}, schema_overrides={"amount": pl.Decimal(38, 18)}
    )
    frame.write_parquet(path)
    assert lolusom.compare(ours, path, **options).days_skipped == 1
    assert not lolusom.compare(theirs, path, **options).matches


def test_names_in_another_style() -> None:
    # A query runs once, so its columns and rows come from the same run.
    theirs = lolusom.sql('SELECT 1 AS "OrderID", 2.50 AS "NetAmount" UNION ALL SELECT 2, 3.50', CONNECTION)
    ours = pl.DataFrame({"order_id": [1, 2], "net_amount": [2.5, 4.5]})
    result = lolusom.compare(ours, theirs, key="order_id", values=True, loose_names=True)
    assert (result.only_source, result.only_target, result.changed_count) == ([], [], 1)
    assert lolusom.compare(theirs, ours, key="OrderID", loose_names=True).matches
    assert lolusom.compare_schemas(theirs, ours, loose_names=True).only_source == []
