"""Tests for lolusom.delta, compare_schemas and repairs, against the built extension."""

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake

import lolusom


@pytest.fixture
def table(tmp_path: Path) -> Path:
    """Version 0 has ids 1 to 3, version 1 also 4, and version 2 another amount for id 2."""
    path = tmp_path / "orders"
    write_deltalake(path, pa.table({"id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]}))
    write_deltalake(path, pa.table({"id": [4], "amount": [40.0]}), mode="append")
    DeltaTable(path).update(updates={"amount": "21.0"}, predicate="id = 2")
    return path


def ids(source: object) -> int:
    return lolusom.profile(source).rows


def test_delta_versions(table: Path) -> None:
    assert [ids(lolusom.delta(table, version)) for version in (0, 1, 2)] == [3, 4, 4]
    assert [ids(lolusom.delta(str(table), version)) for version in (-1, -2)] == [4, 3]
    assert ids(lolusom.delta(table)) == 4
    assert repr(lolusom.delta("t", -1)) == 'DeltaTable("t", version=-1)'


def test_compare_two_versions(table: Path) -> None:
    result = lolusom.compare(lolusom.delta(table, 0), table, key="id", values=True)
    assert (result.only_source, result.only_target) == ([], ["4"])
    assert result.changed[0].key == "2"
    assert result.changed[0].values == {"amount": ("20", "21")}


def test_delta_as_of(table: Path) -> None:
    # A version is as old as its file in the log: here, 8, 9 and 10 o'clock.
    second = datetime(2026, 1, 31, 9, tzinfo=timezone.utc)
    for version in range(3):
        written = (second + timedelta(hours=version - 1)).timestamp()
        os.utime(table / "_delta_log" / f"{version:020}.json", (written, written))
    assert ids(lolusom.delta(table, as_of=second)) == 4
    assert ids(lolusom.delta(table, as_of=second - timedelta(milliseconds=1))) == 3
    assert ids(lolusom.delta(table, as_of=second.replace(tzinfo=None))) == 4
    elsewhere = second.astimezone(timezone(timedelta(hours=5)))
    assert ids(lolusom.delta(table, as_of=elsewhere)) == 4
    for text, rows in [(elsewhere.isoformat(), 4), ("2026-01-31 08:30", 3), ("2026-02-01", 4)]:
        assert ids(lolusom.delta(table, as_of=text)) == rows
    changed = lolusom.compare(
        lolusom.delta(table, as_of="2026-01-31 09:30"), table, key="id", values=True
    )
    assert changed.changed_count == 1
    assert ids(lolusom.delta(table, as_of="2999-01-01 08:00")) == 4
    for long_ago in ("2001-01-01", date(2001, 1, 1)):
        text = "no version of 2001-01-01 00:00:00 UTC or before: the first that can be read is of 2026-01-31 08:00:00$"
        with pytest.raises(lolusom.LolusomError, match=text):
            ids(lolusom.delta(table, as_of=long_ago))


def test_delta_mistakes(table: Path, tmp_path: Path) -> None:
    for version in (9, -9):
        with pytest.raises(lolusom.LolusomError, match="version"):
            ids(lolusom.delta(table, version))
    with pytest.raises(lolusom.LolusomError, match="no Delta table"):
        ids(lolusom.delta(tmp_path / "nothing"))
    with pytest.raises(ValueError, match="not both"):
        lolusom.delta(table, 1, as_of="2026-01-01")
    with pytest.raises(ValueError, match="is not a time"):
        lolusom.delta(table, as_of="yesterday")


def test_a_vacuumed_version_is_an_error(table: Path) -> None:
    old = DeltaTable(table)
    old.vacuum(retention_hours=0, dry_run=False, enforce_retention_duration=False)
    assert ids(lolusom.delta(table)) == 4
    with pytest.raises(lolusom.LolusomError):
        ids(lolusom.delta(table, 0))


def test_schemas() -> None:
    source = pa.table({"id": pa.array([1], pa.int64()), "name": ["a"], "at": [datetime(2026, 1, 1)]})
    target = pa.table(
        {
            "id": pa.array([1], pa.int32()),
            "name": pa.array(["a"], pa.large_string()),
            "At": [datetime(2026, 1, 1)],
        }
    )
    result = lolusom.compare_schemas(source, target)
    assert (result.only_source, result.only_target, result.same) == (["at"], ["At"], 1)
    change = result.changed[0]
    assert (change.column, change.source, change.target) == ("id", "Int64", "Int32")
    assert change.change == "narrower"
    assert not result.matches
    with pytest.raises(lolusom.MismatchError, match="id: Int64 in the source, Int32"):
        result.assert_match()

    other_way = lolusom.compare_schemas(target, source, column_map={"At": "at"})
    other_way.assert_match()
    with pytest.raises(lolusom.MismatchError, match="holds more"):
        other_way.assert_match(strict=True)
    lolusom.compare_schemas(source, target, ignore=["id", "at"]).assert_match()


def test_repairs() -> None:
    days = [date(2026, 1, n) for n in (1, 2, 3, 4)]
    source = pl.DataFrame({"id": [1, 2, 3, 4], "day": days, "amount": [1, 2, 3, 4]})
    target = pl.DataFrame(
        {
            "id": [2, 3, 4, 5],
            "day": [days[1], days[2], date(2026, 1, 9), date(2026, 1, 7)],
            "amount": [2, 30, 4, 5],
        }
    )
    repairs = lolusom.compare(source, target, key="id", date="day", values=True).repairs()
    assert (repairs.insert, repairs.update, repairs.delete) == (["1"], ["3", "4"], ["5"])
    # Row 4 moved from the 9th to the 4th: both days are wrong in the target.
    assert repairs.days == [date(2026, 1, n) for n in (1, 3, 4, 7, 9)]
    assert len(repairs) == 4
    assert repairs.to_polars().rows()[0] == ("insert", 1, date(2026, 1, 1))
    assert repairs.to_polars().columns == ["action", "id", "day"]
    assert list(repairs.to_pandas()["action"]) == ["insert", "update", "update", "delete"]

    # What makes the target like the source, does.
    keep = ~pl.col("id").cast(pl.String).is_in(repairs.update + repairs.delete)
    again = source.filter(pl.col("id").cast(pl.String).is_in(repairs.insert + repairs.update))
    lolusom.compare(source, pl.concat([target.filter(keep), again]), key="id", values=True).assert_match()


def test_repairs_with_repeated_or_missing_keys() -> None:
    good = pl.DataFrame({"id": ["1", "2"], "n": [1, 2]})
    twice = pl.DataFrame({"id": ["1", "1", "3"], "n": [1, 5, 3]})
    none = pl.DataFrame({"id": ["1", None, ""], "n": [1, 2, 3]})
    for source, target, why in [
        (good, twice, "target: 1 row repeats a key"),
        (twice, good, "source: 1 row repeats a key"),
        (good, none, "target: 2 rows have no complete key"),
        (none, good, "source: 2 rows have no complete key"),
        (twice, twice, "source: 1 row repeats a key; target: 1 row repeats a key"),
        (good.clear(), good.clear(), "nothing was compared"),
    ]:
        with pytest.raises(lolusom.LolusomError, match=why):
            lolusom.compare(source, target, key="id", values=True).repairs()
    some = lolusom.compare(good, twice, key="id", values=True).repairs(partial=True)
    assert (some.insert, some.update, some.delete) == (["2"], [], ["3"])


def test_repairs_that_are_not_complete() -> None:
    source = pl.DataFrame({"id": [1, 2], "day": ["2026-01-01", "2026-01-02"], "n": [1, 2]})
    target = pl.DataFrame({"id": [1, 2], "day": ["2026-01-05", "2026-01-02"], "n": [3, 4]})
    with pytest.raises(lolusom.LolusomError, match="another day"):
        lolusom.compare(source, target, key="id", date="day").repairs()
    with pytest.raises(lolusom.LolusomError, match="raise max_changed"):
        lolusom.compare(source, target, key="id", values=True, max_changed=1).repairs()
    without_day = lolusom.compare(source, target, key="id", values=True).repairs()
    assert (without_day.update, without_day.days) == (["1", "2"], [])
    assert without_day.to_polars().columns == ["action", "id"]
