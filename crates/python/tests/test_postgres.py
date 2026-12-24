"""SQL queries, on a real PostgreSQL. Skipped unless LOLUSOM_TEST_POSTGRES is set.

It is an ODBC connection string to a server where this may create tables, such as a new, empty one:

    initdb -D test-data -U tester -A trust -E UTF8
    pg_ctl -D test-data -o "-p 54329 -c listen_addresses=127.0.0.1" start
    Driver={PostgreSQL Unicode(x64)};Server=127.0.0.1;Port=54329;Database=postgres;Uid=tester;
"""

import os
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

import lolusom

CONNECTION = os.environ.get("LOLUSOM_TEST_POSTGRES", "")
if not CONNECTION:
    pytest.skip("LOLUSOM_TEST_POSTGRES is not set", allow_module_level=True)
pyodbc = pytest.importorskip("pyodbc")

GUID = "6f9619ff-8b86-d011-b42d-00c04fc964ff"
SETUP = f"""
DROP TABLE IF EXISTS lolusom_types;
CREATE TABLE lolusom_types (
    id int NOT NULL, big bigint, small smallint, flag boolean, amount numeric(12, 2), free numeric,
    ratio float8, single real, code char(10), name varchar(50), note text, guid uuid,
    day date, clock time(3), at timestamp, moment timestamptz, raw bytea, doc jsonb, list int[], nothing int
);
INSERT INTO lolusom_types VALUES
    (1, 9007199254740993, 1, true, 10.50, 1.5, 0.1, 0.1, 'A1', 'Zoë 日本 😀', 'long', '{GUID}',
     '2026-01-04', '23:30', '2026-01-04 23:30:00.123456', '2026-01-05 01:30:00+02', '\\x01FF', '{{"a": 1}}',
     '{{1,2}}', NULL),
    (2, NULL, 0, false, -0.01, 1.123456789012345678901, 12345678.91, NULL, 'B22', '', NULL, NULL,
     '0001-01-01', NULL, '9999-12-31', '9999-12-31 00:00:00+00', NULL, NULL, NULL, NULL);
"""


@pytest.fixture(scope="module", autouse=True)
def tables() -> Iterator[None]:
    connection = pyodbc.connect(CONNECTION, autocommit=True)
    connection.execute(SETUP)
    yield
    connection.execute("DROP TABLE lolusom_types")
    connection.close()


def query(text: str) -> lolusom.SqlQuery:
    return lolusom.sql(text, CONNECTION)


def test_every_type_can_be_profiled() -> None:
    result = lolusom.profile(query("SELECT * FROM lolusom_types"))
    assert result.rows == 2

    def ends(column: str) -> tuple[str | None, str | None]:
        return result[column].min, result[column].max

    assert ends("id") == ("1", "2")
    assert result["big"].max == "9007199254740993"
    assert ends("flag") == ("false", "true")
    assert ends("amount") == ("-0.01", "10.50")
    assert ends("ratio") == ("0.1", "12345678.91")
    assert result["single"].max == "0.1"
    assert ends("code") == ("A1", "B22")  # no padding
    assert result["name"].max == "Zoë 日本 😀"
    assert result["guid"].max == GUID
    assert ends("day") == ("0001-01-01", "2026-01-04")
    assert ends("at") == ("2026-01-04T23:30:00.123456", "9999-12-31T00:00:00")
    assert ends("moment") == ("2026-01-04T23:30:00", "9999-12-31T00:00:00")
    assert result["doc"].max == '{"a": 1}'
    assert result["list"].max == "{1,2}"
    assert result["nothing"].nulls == 2


def test_every_digit_of_a_numeric_without_a_size() -> None:
    # The driver guesses its decimals from the first rows, so the long one comes late.
    sql = "SELECT CASE WHEN i < 20000 THEN 1.5 ELSE 1e40 + 0.123456789 END::numeric AS n FROM generate_series(1, 20000) i"
    assert lolusom.profile(query(sql))["n"].max == "1" + "0" * 40 + ".123456789"


def test_a_decimal_that_is_no_number_is_an_error() -> None:
    with pytest.raises(lolusom.LolusomError, match="NaN"):
        lolusom.profile(query("SELECT 'NaN'::numeric(10, 2) AS n"))


def test_keys_match_a_frame() -> None:
    frame = pl.DataFrame(
        {
            "flag": [True],
            "amount": [Decimal("10.50")],
            "ratio": [0.1],
            "guid": [GUID],
            "day": [date(2026, 1, 4)],
            "moment": [datetime(2026, 1, 4, 23, 30, tzinfo=timezone.utc)],
        }
    )
    for column in frame.columns:
        sql = query(f"SELECT {column} FROM lolusom_types WHERE id = 1")
        result = lolusom.compare(sql, frame.select(column))
        assert result.both == 1, (column, result.only_source, result.only_target)


def test_two_queries_per_day() -> None:
    sql = "SELECT i AS n, date '2026-01-01' + i % 3 AS day FROM generate_series(1, 200000) i"
    result = lolusom.compare(query(sql), query(f"{sql} WHERE i % 1000 <> 7"), key="n", date="day")
    assert (len(result.only_source), result.both, len(result.by_day)) == (200, 199_800, 3)


def test_long_text_is_an_error_not_cut_short() -> None:
    for kind in ("text", "varchar"):
        text = f"SELECT repeat('x', {{}})::{kind} AS note"
        assert len(lolusom.profile(query(text.format(60_000)))["note"].max) == 60_000
        with pytest.raises(lolusom.LolusomError, match="longer than 65536"):
            lolusom.profile(query(text.format(100_000)))


def test_errors_are_clear() -> None:
    with pytest.raises(lolusom.LolusomError, match='source: database: .*"no_such_table" does not exist'):
        lolusom.profile(query("SELECT * FROM no_such_table"))


def test_only_days_with_other_counts_are_read() -> None:
    # Ten days of 100 rows, on the last moments and the first ones too.
    rows = "SELECT i AS id, timestamptz '2026-01-01 00:00+00' + i * interval '14 min 24 s' AS at FROM generate_series(0, 999) i"
    source = query(f"{rows};")
    target = query(f"SELECT * FROM ({rows}) r WHERE id NOT IN (250, 251, 777) -- gaps")
    result = lolusom.compare(source, target, key="id", date="at", skip_equal_days=True)
    assert result.only_source == ["250", "251", "777"]
    assert (result.days_skipped, result.source.rows, result.both) == (8, 200, 197)
    assert "8 days with equal counts, 800 rows on each side" in result.summary()
    everything = lolusom.compare(source, target, key="id", date="at")
    assert everything.only_source == ["250", "251", "777"]

    same = lolusom.compare(source, source, key="id", date="at", skip_equal_days=True)
    same.assert_match()
    assert (same.days_skipped, same.source.rows) == (10, 0)
    nothing = query(f"SELECT * FROM ({rows}) r WHERE id < 0")
    with pytest.raises(lolusom.MismatchError, match="both sides are empty"):
        lolusom.compare(nothing, nothing, key="id", date="at", skip_equal_days=True).assert_match()

    with pytest.raises(lolusom.LolusomError, match="source: database: counting per day"):
        lolusom.compare(source, target, key="id", date="nope", skip_equal_days=True)


def test_days_with_other_totals_are_read() -> None:
    rows = '''SELECT i AS id, date '2026-01-01' + i / 100 AS day, i AS whole, (i / 100.0)::numeric(12, 2) AS amount,
        i / 3.0::float8 AS ratio, 'open' AS status FROM generate_series(0, 999) i'''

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


def test_a_query_can_end_in_a_comment() -> None:
    for end in (" -- done", "; -- done", " /* done */", ";"):
        assert lolusom.profile(query(f"SELECT 1 AS n{end}")).rows == 1, end


def test_days_are_skipped_with_a_delta_table_on_one_side(tmp_path: Path) -> None:
    # Ten days with a row every half hour, as the database keeps them: a moment, not a text.
    rows = """SELECT i AS id, timestamptz '2026-01-01 00:00+00' + i * interval '30 minutes' AS at, (i / 100.0)::numeric(12, 2) AS amount
        FROM generate_series(0, 479) i"""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    frame = pl.DataFrame(
        {
            "id": range(480),
            "at": [start + timedelta(minutes=30 * i) for i in range(480)],
            "amount": [Decimal(i) / 100 for i in range(480)],
        },
        schema_overrides={"amount": pl.Decimal(12, 2)},
    )
    frame.filter(pl.col("id") != 5).write_delta(tmp_path / "orders")
    result = lolusom.compare(
        query(rows), tmp_path / "orders", key="id", date="at", values=True, skip_equal_days=True, day_totals="amount"
    )
    assert (result.only_source, result.only_target, result.changed_count) == (["5"], [], 0)
    assert (result.days_skipped, result.source.rows, result.target.rows) == (9, 48, 47)

    with pytest.raises(lolusom.LolusomError, match="source: "):
        lolusom.profile(query("SELECT 1 AS a; SELECT 2 AS b"))


def test_a_numeric_with_a_negative_scale() -> None:
    with pytest.raises(lolusom.LolusomError, match="negative scale"):
        lolusom.profile(query("SELECT 1500::numeric(5, -2) AS v"))


def test_line_breaks_stay_as_they_are() -> None:
    ours, theirs = query(r"SELECT 1 AS id, E'a\nb' AS v"), query(r"SELECT 1 AS id, E'a\r\nb' AS v")
    assert not lolusom.compare(ours, theirs, key="id", values=True).matches
    assert lolusom.compare(ours, ours, key="id", values=True).matches


def test_names_in_another_style() -> None:
    # A query runs once, so its columns and rows come from the same run.
    theirs = lolusom.sql('SELECT 1 AS "OrderID", 2.50 AS "NetAmount" UNION ALL SELECT 2, 3.50', CONNECTION)
    ours = pl.DataFrame({"order_id": [1, 2], "net_amount": [2.5, 4.5]})
    result = lolusom.compare(ours, theirs, key="order_id", values=True, loose_names=True)
    assert (result.only_source, result.only_target, result.changed_count) == ([], [], 1)
    assert lolusom.compare(theirs, ours, key="OrderID", loose_names=True).matches
    assert lolusom.compare_schemas(theirs, ours, loose_names=True).only_source == []
