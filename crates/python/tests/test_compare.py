"""Tests for lolusom.compare, run against the built extension."""

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import lolusom

DATA = Path(__file__).parents[3] / "examples" / "data"


def check_sample_result(result: lolusom.CompareResult) -> None:
    assert result.only_source == ["C001", "C004"]
    assert result.only_target == ["C006", "C007"]
    assert result.both == 3


def test_files_csv_against_parquet() -> None:
    result = lolusom.compare(DATA / "source.csv", str(DATA / "target.parquet"))
    check_sample_result(result)
    assert result.source.columns == ["customer_id"]
    assert result.source.rows == 7
    assert result.source.keys == 5
    assert result.source.duplicates == 1
    assert result.source.empty == 1


def test_pyarrow_table_against_file() -> None:
    target = pa.table({"customer_id": ["C002", "C003", "C005", "C006", "C007"]})
    result = lolusom.compare(DATA / "source.csv", target)
    check_sample_result(result)


def test_polars_against_polars_with_named_key() -> None:
    source = pl.DataFrame({"name": ["Ada", "Ben"], "id": [1, 2]})
    target = pl.DataFrame({"id": ["2", "3"]})
    result = lolusom.compare(source, target, key="id")
    # Number 2 on one side matches text "2" on the other.
    assert result.only_source == ["1"]
    assert result.only_target == ["3"]
    assert result.both == 1


def test_missing_column_raises_lolusom_error() -> None:
    with pytest.raises(lolusom.LolusomError, match='source: column "nope" is not in the data'):
        lolusom.compare(DATA / "source.csv", DATA / "target.csv", key="nope")


def test_missing_file_raises_file_not_found() -> None:
    with pytest.raises(FileNotFoundError, match="source: .*nope.csv"):
        lolusom.compare(DATA / "nope.csv", DATA / "target.csv")


def test_unknown_format_raises_lolusom_error() -> None:
    with pytest.raises(lolusom.LolusomError, match="use a .csv or .parquet file"):
        lolusom.compare(DATA / "source.csv", DATA.parents[1] / "README.md")


def test_wrong_type_raises_type_error() -> None:
    with pytest.raises(TypeError):
        lolusom.compare(42, DATA / "target.csv")  # type: ignore[arg-type]


def test_repr() -> None:
    result = lolusom.compare(DATA / "source.csv", DATA / "target.csv")
    assert repr(result) == "CompareResult(only_source=2, only_target=2, both=3)"
    assert repr(result.target).startswith('SideStats(columns=["customer_id"], rows=5')


LINES = (DATA / "order_lines_source.csv", DATA / "order_lines_target.csv")


def test_composite_key_gives_tuples() -> None:
    result = lolusom.compare(*LINES, key=["order_id", "line_no"])
    assert result.only_source == [("1002", "2"), ("1003", "1")]
    assert result.only_target == [("1006", "1")]
    assert result.both == 5
    assert result.source.columns == ["order_id", "line_no"]
    assert result.by_day == []


def test_by_day() -> None:
    result = lolusom.compare(*LINES, key=("order_id", "line_no"), date="order_date")
    gaps = {d.day: (d.only_source, d.only_target) for d in result.by_day if d.only_source or d.only_target}
    assert gaps == {
        date(2026, 1, 5): ([("1002", "2"), ("1003", "1")], []),
        date(2026, 1, 7): ([], [("1006", "1")]),
    }
    assert [d.both for d in result.by_day] == [2, 1, 1, 1]
    assert result.moved == 1  # order 1004 is on the 6th in the source, the 7th in the target
    assert repr(result.by_day[1]) == "DayResult(day=2026-01-05, only_source=2, only_target=0, both=1)"


@pytest.mark.parametrize("until", [date(2026, 1, 5), "2026-01-05"])
def test_window(until: date | str) -> None:
    result = lolusom.compare(
        *LINES, key=["order_id", "line_no"], date="order_date", since="2026-01-05", until=until
    )
    assert [d.day for d in result.by_day] == [date(2026, 1, 5)]
    assert len(result.only_source) == 2
    assert result.only_target == []


def test_timestamps_and_missing_dates() -> None:
    source = pl.DataFrame(
        {"id": [1, 2], "at": [datetime(2026, 1, 4, 23, tzinfo=timezone.utc), None]}
    )
    target = pl.DataFrame({"id": [3], "at": ["2026-01-04 08:00:00"]})
    result = lolusom.compare(source, target, date="at")
    assert [(d.day, d.only_source, d.only_target) for d in result.by_day] == [
        (date(2026, 1, 4), ["1"], ["3"]),
        (None, ["2"], []),
    ]


def test_bad_arguments_raise_value_error() -> None:
    with pytest.raises(ValueError, match="need a date column"):
        lolusom.compare(*LINES, since="2026-01-05")
    with pytest.raises(ValueError, match="is after until"):
        lolusom.compare(*LINES, date="order_date", since="2026-01-06", until="2026-01-05")
    with pytest.raises(ValueError, match="not a YYYY-MM-DD date"):
        lolusom.compare(*LINES, date="order_date", since="last week")
    with pytest.raises(ValueError, match="at least one column"):
        lolusom.compare(*LINES, key=[])
    with pytest.raises(lolusom.LolusomError, match="use a date, timestamp or text column"):
        lolusom.compare(*LINES, date="order_id")


def test_memory_limit_does_not_change_the_result() -> None:
    # Long keys, so that they fill blocks and go to the temporary file.
    source = pl.DataFrame({"id": [f"{i:0200}" for i in range(100_000)]})
    target = source.filter(pl.int_range(pl.len()) % 1000 != 7)
    roomy = lolusom.compare(source, target)
    tight = lolusom.compare(source, target, memory=1)
    assert len(tight.only_source) == 100
    assert tight.only_source == roomy.only_source
    assert tight.both == roomy.both == 99_900


def test_pandas_ids_with_a_gap_still_match() -> None:
    # The missing value makes pandas store the ids as 1.0, 2.0, 3.0.
    source = pd.DataFrame({"id": [1, 2, 3]})
    target = pd.DataFrame({"id": [1, 2, 3, None]})
    assert str(target["id"].dtype) == "float64"
    result = lolusom.compare(source, target)
    assert (result.only_source, result.only_target, result.both) == ([], [], 3)
    assert result.target.empty == 1


def test_pandas_dates_match_real_dates() -> None:
    # pandas stores a date as a time at midnight.
    source = pl.DataFrame({"id": [1, 2], "day": [date(2026, 1, 4), date(2026, 1, 5)]})
    target = pd.DataFrame({"id": [1, 2], "day": pd.to_datetime(["2026-01-04", "2026-01-05"])})
    result = lolusom.compare(source, target, key=["id", "day"])
    assert (result.only_source, result.only_target, result.both) == ([], [], 2)


def orders(**changes: list) -> pl.DataFrame:
    columns = {
        "id": [1, 2, 3, 4],
        "day": [date(2026, 1, 1), date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 3)],
        "amount": [10.5, 20.0, 30.0, 40.0],
        "status": ["new", "paid", None, "paid"],
    }
    return pl.DataFrame(columns | changes)


def test_values_are_compared_when_asked() -> None:
    target = orders(amount=[10.5, 21.0, 30.004, 40.0], status=["new", "PAID", "", "paid"])[:3]
    result = lolusom.compare(orders(), target, key="id", values=True)
    assert repr(result) == "CompareResult(only_source=1, only_target=0, both=3, changed=2)"
    assert result.changed_count == 2
    assert result.changed_by_column == {"day": 0, "amount": 2, "status": 1}
    first = result.changed[0]
    assert (first.key, first.day) == ("2", None)
    assert first.values == {"amount": ("20", "21"), "status": ("paid", "PAID")}
    assert repr(first) == "ChangedRow(key='2', values={'amount': ('20', '21'), 'status': ('paid', 'PAID')})"

    result = lolusom.compare(orders(), target, "id", values=True, ignore="status", tolerance=0.01)
    assert [row.key for row in result.changed] == ["2"]
    result = lolusom.compare(orders(), target, "id", values=["amount"], tolerance={"amount": 1})
    assert (result.changed, result.changed_by_column) == ([], {"amount": 0})


def test_changed_rows_per_day() -> None:
    result = lolusom.compare(orders(), orders(amount=[0, 0, 30, 40]), "id", date="day", values=True)
    assert [(d.day.day, d.both, d.changed_count) for d in result.by_day] == [(1, 2, 2), (2, 1, 0), (3, 1, 0)]
    assert result.changed[0].day == date(2026, 1, 1)


def test_values_match_across_pandas_csv_and_parquet(tmp_path: Path) -> None:
    frame = orders()
    frame.write_csv(tmp_path / "a.csv")
    frame.write_parquet(tmp_path / "a.parquet")
    for a in (tmp_path / "a.csv", tmp_path / "a.parquet", frame.to_pandas(), frame):
        for b in (tmp_path / "a.csv", tmp_path / "a.parquet", frame.to_pandas(), frame):
            result = lolusom.compare(a, b, key="id", values=True)
            assert result.matches, result.changed


def test_only_so_many_changed_rows_are_listed() -> None:
    zeros = orders(amount=[0.0] * 4)
    result = lolusom.compare(orders(), zeros, key="id", values=True, max_changed=2)
    assert ([row.key for row in result.changed], result.changed_count) == (["1", "2"], 4)


def test_assert_match() -> None:
    lolusom.compare(orders(), orders(), key="id", values=True).assert_match()
    result = lolusom.compare(orders(), pl.concat([orders()[1:], orders()[1:2]]), key="id")
    assert not result.matches
    with pytest.raises(lolusom.MismatchError) as error:
        result.assert_match()
    assert str(error.value) == "1 key is only in the source: 1\ntarget: 1 row repeats a key"
    result.assert_match(max_only_source=1, max_duplicates=1)
    # A column that never arrived is a difference too.
    result = lolusom.compare(orders(), orders().drop("status"), key="id", values=True)
    with pytest.raises(AssertionError, match="columns only in the source: status"):
        result.assert_match()


def test_values_not_compared_is_an_error_not_an_empty_answer() -> None:
    result = lolusom.compare(orders(), orders(amount=[0.0] * 4), key="id")
    assert result.matches
    assert "values were not compared" in result.summary()
    for name in ("changed", "changed_count", "changed_by_column"):
        with pytest.raises(lolusom.LolusomError, match="values=True"):
            getattr(result, name)


def test_differences_as_one_table() -> None:
    target = pl.concat([orders(amount=[10.5, 21, 30, 40])[1:], orders(id=[7, 8, 9, 10])[:1]])
    result = lolusom.compare(orders(), target, key="id", values=True, date="day")
    table = result.to_polars()
    assert table.columns == ["status", "id", "day", "column", "source", "target"]
    assert table.rows() == [
        ("only_source", "1", date(2026, 1, 1), None, None, None),
        ("only_target", "7", date(2026, 1, 1), None, None, None),
        ("changed", "2", date(2026, 1, 1), "amount", "20", "21"),
    ]
    assert pa.table(result).num_rows == len(result.to_pandas()) == 3


def test_report(tmp_path: Path) -> None:
    result = lolusom.compare(orders(), orders(status=["<script>", "", "", ""]), "id", values=True)
    result.save_report(tmp_path / "report.html", title="Orders & more")
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Orders &amp; more" in page and "&lt;script&gt;" in page and "<script>" not in page
    assert "<html" not in result._repr_html_()


def test_value_arguments_are_checked() -> None:
    def fails(message: str, **arguments: object) -> None:
        with pytest.raises(ValueError, match=message):
            lolusom.compare(orders(), orders(), key="id", **arguments)

    fails("add values=True", tolerance=0.1)
    fails("add values=True", ignore="day")
    fails("0 or more", values=True, tolerance=-1)
    fails('"nope" is not in the data', values=["nope"])
    fails('"nope" is not in the data', values=True, ignore="nope")
    fails('"status" has a tolerance, but is not a number', values=True, tolerance={"status": 1})


def test_skipping_equal_days_needs_a_query_and_a_date() -> None:
    query = lolusom.sql("SELECT 1", "Driver=none")
    for source, target in ((orders(), query), ("a.parquet", "b.parquet")):
        with pytest.raises(ValueError, match="on one side or both"):
            lolusom.compare(source, target, key="id", date="day", skip_equal_days=True)
    with pytest.raises(ValueError, match="needs a date column"):
        lolusom.compare(query, query, key="id", skip_equal_days=True)
    with pytest.raises(ValueError, match="columns of numbers in day_totals"):
        lolusom.compare(query, query, key="id", date="day", values=True, skip_equal_days=True)
    with pytest.raises(ValueError, match="add skip_equal_days=True"):
        lolusom.compare(query, query, key="id", date="day", day_totals="amount")
    assert lolusom.compare(orders(), orders(), key="id").days_skipped == 0


def test_column_map(tmp_path) -> None:
    source = pl.DataFrame({"OrderID": [1, 2, 3], "Day": ["2026-01-01"] * 3, "Amount": [1.0, 2.0, 3.0], "same": [1, 1, 1]})
    target = pl.DataFrame({"same": [1, 1, 1], "amt": [1.0, 2.5, 4.0], "order_id": [1, 2, 4], "day": ["2026-01-01"] * 3})
    names = {"OrderID": "order_id", "Amount": "amt", "Day": "day"}
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    source.write_parquet(a)
    target.write_parquet(b)
    for left, right in ((source, target), (a, b)):
        result = lolusom.compare(left, right, key="OrderID", date="Day", values=True, column_map=names)
        assert (result.only_source, result.only_target, result.both) == (["3"], ["4"], 2)
        assert [(row.key, row.values) for row in result.changed] == [("2", {"Amount": ("2", "2.5")})]
        assert result.columns_only_target == []
        keys = lolusom.compare(left, right, key="OrderID", column_map=names)
        assert (keys.only_source, keys.only_target, keys.both) == (["3"], ["4"], 2)
        with pytest.raises(lolusom.LolusomError, match='target: column "nope" is not in the data'):
            lolusom.compare(left, right, key="OrderID", values=True, column_map={"OrderID": "nope"})
        with pytest.raises(lolusom.LolusomError, match='source: column "Nope"'):
            lolusom.compare(left, right, key="OrderID", values=True, column_map=names | {"Nope": "same"})
        # The target's own "same" is another column then.
        own = lolusom.compare(left, right, key="OrderID", values=True, column_map={"OrderID": "order_id", "same": "amt"})
        assert "same (target)" in own.columns_only_target


def test_keys_only_reads_a_file_with_other_columns(tmp_path) -> None:
    pl.DataFrame({"x": [1, 1], "id": [1, 2], "day": ["2026-01-01", "2026-01-02"]}).write_parquet(tmp_path / "a.parquet")
    pl.DataFrame({"day": ["2026-01-01"], "id": [1]}).write_parquet(tmp_path / "b.parquet")
    result = lolusom.compare(tmp_path / "a.parquet", tmp_path / "b.parquet", key="id", date="day")
    assert (result.only_source, result.both, len(result.by_day)) == (["2"], 1, 2)
    with pytest.raises(lolusom.LolusomError, match="nope"):
        lolusom.compare(tmp_path / "a.parquet", tmp_path / "b.parquet", key="nope")


@pytest.mark.parametrize("values", [None, True])
def test_rows_without_a_date_are_on_no_day(values) -> None:
    day = lambda n: f"2026-01-0{n}"
    source = pa.table({"k": [1, 2, 3, 4, None], "day": [None, None, day(3), None, None], "v": [1, 1, 1, 1, 1]})
    target = pa.table({"k": [2, 3, 4], "day": [None, None, day(3)], "v": [2, 1, 1]})
    options = {"key": "k", "date": "day", "values": values}
    every = lolusom.compare(source, target, **options)
    assert (every.only_source, every.both, every.undated) == (["1"], 3, 0)
    # The day of one side is enough.
    window = lolusom.compare(source, target, since=day(3), **options)
    assert (window.only_source, window.both, window.undated, len(window.by_day)) == ([], 2, 2, 1)
    text = "not counted, without a date: 2 keys, 1 of them only on one side, and 1 row without a complete key"
    assert text in window.summary() and "row has no complete key" not in window.summary()
    assert "Rows not counted, without a date" in window._repr_html_()
    # Nothing else is there.
    for limits in ({"since": day(4)}, {"until": day(2)}):
        assert "nothing was compared" in lolusom.compare(source, target, **options, **limits).summary()


def test_no_rows_on_the_days_that_were_asked_for() -> None:
    table = pa.table({"id": [1, 2], "day": [date(2026, 1, 1)] * 2})
    for days, text in [
        ({"since": "2027-01-01", "until": "2027-01-31"}, "from 2027-01-01 until 2027-01-31"),
        ({"since": "2027-01-01"}, "from 2027-01-01 on"),
        ({"until": date(2025, 12, 31)}, "until 2025-12-31"),
    ]:
        result = lolusom.compare(table, table, key="id", date="day", **days)
        with pytest.raises(lolusom.MismatchError, match=f"no rows {text}, so nothing was compared"):
            result.assert_match()
