"""Tests for the checks of one table, run against the built extension: check_key, check_details, check_series."""

import datetime as dt
import random
from decimal import Decimal
from pathlib import Path

import polars as pl
import pyarrow as pa
import pytest

import lolusom

ORDERS = pl.DataFrame(
    {
        "id": [1, 1, 1, 2, 2, 3, None],
        "name": ["Ann", "Ann", None, "Bob", "Bob", "Cy", "x"],
        "city": ["Oslo", "Bergen", "Oslo", "Molde", "Molde", "Oslo", "x"],
        "amount": [1.5, 2.5, 3.5, 1.5, 9.0, 2.0, 1.0],
    }
)


def days(*lost: int, start: str = "2024-01-01", n: int = 366) -> list[dt.date]:
    first = dt.date.fromisoformat(start)
    return [first + dt.timedelta(days=i) for i in range(n) if i not in lost]


def test_a_key_can_stop_a_pipeline() -> None:
    check = lolusom.check_key(ORDERS, "id")
    assert check.matches is check.is_key is False
    with pytest.raises(lolusom.MismatchError) as error:
        check.assert_match()
    assert str(error.value) == "id: 3 rows have the key of another row\nid: 1 row has no complete key"
    check.assert_match(max_duplicates=3, max_empty=1)
    lolusom.check_key(ORDERS[3:6][1:], "id").assert_match()
    with pytest.raises(lolusom.MismatchError, match="no rows"):
        lolusom.check_key(ORDERS[:0], "id").assert_match(max_duplicates=9)


def test_details_that_vary() -> None:
    check = lolusom.check_details(ORDERS, "id")
    assert (check.key, check.rows, check.empty, check.keys, check.repeated) == (["id"], 7, 1, 3, 2)
    counts = {c.name: (c.compared, c.varying, c.partly_empty, c.examples) for c in check.columns}
    assert counts["name"] == (2, 0, 1, [])
    assert counts["city"] == (2, 1, 0, ["1"])
    assert counts["amount"][:3] == (2, 2, 0) and sorted(counts["amount"][3]) == ["1", "2"]
    assert not check.matches and check["city"].varying == 1
    with pytest.raises(lolusom.MismatchError, match="city: 1 key has more than one value: 1\n"):
        check.assert_match()
    only = lolusom.check_details(ORDERS, "id", columns="name")
    only.assert_match(max_empty=1)
    with pytest.raises(lolusom.MismatchError, match="name: 1 key has a value on some rows only"):
        only.assert_match(max_empty=1, max_partly_empty=0)
    assert [c.name for c in lolusom.check_details(ORDERS, "id", ignore=["city", "name"]).columns] == ["amount"]
    assert "the same for each key: name" in check.summary()
    with pytest.raises(KeyError):
        check["town"]
    assert repr(check).startswith('DetailsCheck(key=["id"], rows=7, keys=3, repeated=2, empty=1, varying=["city"')


def test_details_of_nothing_are_not_the_same() -> None:
    unique = pl.DataFrame({"id": [1, 2], "x": ["a", "b"]})
    with pytest.raises(lolusom.MismatchError, match="is the key unique"):
        lolusom.check_details(unique, "id").assert_match(max_varying=99)
    for options, message in (
        ({"key": "ID"}, 'column "ID" is not in the data'),
        ({"key": "id", "columns": ["y"]}, 'column "y" is not in the data'),
        ({"key": ["id", "x"]}, "no column to check"),
    ):
        with pytest.raises(lolusom.LolusomError, match=message):
            lolusom.check_details(unique, **options)


@pytest.mark.parametrize("memory", [0, 1024])
def test_details_are_as_polars_counts_them(tmp_path: Path, memory: int) -> None:
    rng = random.Random(3)
    n = 60_000
    pick = lambda values: [rng.choice(values) for _ in range(n)]  # noqa: E731
    table = pl.DataFrame(
        {
            "a": pick([*range(4000), None]),
            "b": pick(["x", "y", "", None]),
            "text": pick(["A", "B", "a", "", None]),
            "rare": [None if rng.random() < 0.9999 else "z" for _ in range(n)],
            "number": pick([1.0, 1.0, 1.0, -0.0, 0.0, float("nan"), None]),
            "price": pick([Decimal("1.50"), Decimal("1.5"), Decimal("2")]),
            "day": pick([dt.date(2024, 1, 1), dt.date(2024, 1, 2)]),
            "yes": pick([True, None]),
            "list": pick([[1, 2], [1], None]),
        }
    )
    table.write_parquet(tmp_path / "t.parquet", row_group_size=7000)
    values = table.with_columns(
        pl.col("b", "text").replace("", None),
        pl.col("number").fill_nan(None) + 0.0,
        pl.col("list").cast(pl.List(pl.String)).list.join(","),
    )
    for key in (["a"], ["a", "b"]):
        full = values.filter(*[pl.col(name).is_not_null() & (pl.col(name).cast(pl.String) != "") for name in key])
        groups = full.group_by(key)
        sizes = groups.len()["len"]
        for source in (table, tmp_path / "t.parquet"):
            check = lolusom.check_details(source, key, memory=memory)
            assert (check.rows, check.empty, check.keys) == (n, n - full.height, len(sizes))
            assert check.repeated == (sizes > 1).sum()
            for column in check.columns:
                x = pl.col(column.name)
                each = groups.agg(filled=x.count(), rows=pl.len(), values=x.drop_nulls().n_unique())
                expected = (
                    each.filter(pl.col("filled") > 1).height,
                    each.filter(pl.col("values") > 1).height,
                    each.filter((pl.col("filled") > 0) & (pl.col("filled") < pl.col("rows"))).height,
                )
                assert (column.compared, column.varying, column.partly_empty) == expected, column.name
                varying = set(each.filter(pl.col("values") > 1).select(pl.col(key).cast(pl.String)).rows())
                shown = [(k,) if isinstance(k, str) else k for k in column.examples]
                assert len(shown) == min(5, len(varying)) and set(shown) <= varying


def test_a_series_with_gaps(tmp_path: Path) -> None:
    table = pl.concat(
        [
            pl.DataFrame({"store": "A", "item": 1, "day": days()}),
            pl.DataFrame({"store": "A", "item": 2, "day": days(10, 11, 50)}),
            pl.DataFrame({"store": "B", "item": 1, "day": days(n=90)}),
        ]
    )
    table = pl.concat([table, table[:2], pl.DataFrame({"store": [None], "item": [1], "day": [dt.date(2024, 1, 1)]})], how="vertical_relaxed")
    table.write_csv(tmp_path / "t.csv")
    text = table.with_columns(pl.col("day").cast(pl.String))
    lists = {name: text[name].cast(pl.String).to_list() for name in text.columns}
    for source in (table, tmp_path / "t.csv", text, lists):
        check = lolusom.check_series(source, "day", series=["store", "item"])
        assert (check.rows, check.empty, check.series, check.duplicates) == (table.height, 1, 3, 2)
        assert (check.start, check.end, check.frequency, check.closed) == ("2024-01-01", "2024-12-31", "day", [])
        assert (check.gaps, check.series_with_gaps, check.empty_periods, check.off_grid) == (3, 1, 0, 0)
        assert (check.shortest, check.median, check.longest, check.ended, check.slower) == (90, 366.0, 366, 1, 0)
        first = check.largest_gaps[0]
        assert (first.series, first.after, first.before, first.missing) == (("A", "2"), "2024-01-10", "2024-01-13", 2)
    with pytest.raises(lolusom.MismatchError) as error:
        check.assert_match(min_periods=100)
    assert str(error.value).splitlines() == [
        "1 row has no time or no complete series",
        "2 rows have the series and time of another row",
        "3 periods have no row, in 1 series; the most: A + 2: 2 from 2024-01-10 to 2024-01-13",
        "1 series is shorter than 100 periods",
    ]
    check.assert_match(max_empty=1, max_duplicates=2, max_gaps=3)
    with pytest.raises(lolusom.MismatchError, match="^1 series ended before the others$"):
        check.assert_match(max_empty=1, max_duplicates=2, max_gaps=3, max_ended=0)
    assert check.summary().splitlines()[3] == "one row every day"
    assert repr(first) == 'SeriesGap(series=(\'A\', \'2\'), after="2024-01-10", before="2024-01-13", missing=2)'


def test_the_frequency_can_be_given() -> None:
    table = pl.DataFrame({"day": days()}).filter(pl.col("day").dt.weekday() < 6)
    found = lolusom.check_series(table, "day")
    assert (found.frequency, found.closed, found.gaps) == ("day", ["Saturday", "Sunday"], 0)
    assert found.matches and found.largest_gaps == []
    assert lolusom.check_series(table, "day", frequency="weekday").gaps == 0
    assert "one row every weekday\n" in lolusom.check_series(table, "day", frequency="weekday").summary()
    assert lolusom.check_series(table, "day", frequency="day").gaps == 104
    assert lolusom.check_series(table, "day", frequency="week").gaps == 0
    with pytest.raises(lolusom.LolusomError, match='frequency "daily" is not known, or too long: use'):
        lolusom.check_series(table, "day", frequency="daily")


def test_no_frequency_at_all() -> None:
    rng = random.Random(1)
    day = dt.date(2020, 1, 1)
    irregular = [day := day + dt.timedelta(days=rng.choice([11, 13, 17, 19, 23])) for _ in range(300)]
    check = lolusom.check_series(pl.DataFrame({"day": irregular}), "day")
    assert (check.frequency, check.gaps, check.closed, check.shortest, check.largest_gaps) == (None,) * 5
    assert len(check.steps) == 3 and 0.15 < check.steps[0][1] < 0.35
    with pytest.raises(lolusom.MismatchError, match=r"no frequency fits, as the steps are \d+ days"):
        check.assert_match(max_gaps=10**9)
    assert "None" in repr(check)


def test_hours_in_a_zone() -> None:
    utc = pl.datetime_range(dt.datetime(2024, 1, 1), dt.datetime(2024, 12, 31, 23), "1h", time_zone="UTC", eager=True)
    there = pl.DataFrame({"t": utc.dt.convert_time_zone("Europe/Oslo")})
    check = lolusom.check_series(there, "t")
    assert (check.frequency, check.gaps, check.duplicates, check.off_grid) == ("hour", 0, 0, 0)
    assert check.start == "2024-01-01 01:00:00"
    # Without the zone, one hour comes twice and one never.
    check = lolusom.check_series(there.with_columns(pl.col("t").dt.replace_time_zone(None)), "t")
    assert (check.frequency, check.gaps, check.duplicates) == ("hour", 1, 1)


def test_duplicates_are_found_if_only_some_rows_are_in_the_file() -> None:
    table = pl.DataFrame({"s": pl.int_range(0, 300_000, eager=True) // 100, "day": days(n=100) * 3000})
    table = pl.concat([table, table[-5000:]])
    for memory in (0, 1, 2, 3, 1024):
        assert lolusom.check_series(table, "day", series="s", memory=memory).duplicates == 5000, memory


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_a_time_from_far_away(unit: str) -> None:
    hours = pl.datetime_range(dt.datetime(2024, 1, 1), dt.datetime(2024, 1, 10), "1h", eager=True, time_unit=unit)
    late, early = 2**63 - 1, -(2**63) + 1
    for others in ([late], [early], [late, early]):
        for zone in (None, "Europe/Oslo"):
            far = pl.Series(others, dtype=pl.Int64).cast(pl.Datetime(unit))
            table = pl.DataFrame({"t": pl.concat([hours, far])}).with_columns(pl.col("t").dt.replace_time_zone("UTC"))
            if zone is None:
                table = table.with_columns(pl.col("t").dt.replace_time_zone(None))
            check = lolusom.check_series(table.to_arrow(), "t")
            assert check.frequency == "hour" and not check.matches
            assert check.gaps > 10**6 and check.empty_periods == check.gaps
            assert lolusom.check_series(table.to_arrow(), "t", frequency="month").gaps > 1000


@pytest.mark.parametrize("frequency", [None, "second", "6 hours", "day", "weekday", "month", "1000000 years"])
def test_the_ends_of_every_type(frequency: str | None) -> None:
    types = [pa.date32(), pa.date64(), *(pa.timestamp(unit, zone) for unit in ("s", "ms", "us", "ns") for zone in (None, "Europe/Oslo"))]
    for kind in types:
        bits = kind.bit_width - 1
        for values in ([-(2**bits)], [2**bits - 1], [-(2**bits), 0, 2**bits - 1], [0, 1, 2, 3, 2**bits - 1]):
            times = pa.array(values, pa.int32() if bits == 31 else pa.int64()).view(kind)
            try:
                check = lolusom.check_series(pa.table({"t": times}), "t", frequency=frequency)
            except lolusom.LolusomError as error:
                assert "too long" in str(error)  # noqa: PT017
                continue
            assert (check.rows, check.series, check.duplicates) == (len(values), 1, 0) and check.summary()
            assert len(values) < 3 or frequency == "1000000 years" or not check.matches


@pytest.mark.parametrize("zone", ["Europe/Oslo", "America/New_York", "Australia/Lord_Howe", "UTC"])
@pytest.mark.parametrize("hours", [2, 3, 6, 12])
def test_steps_of_some_hours_in_a_zone(zone: str, hours: int) -> None:
    utc = pl.datetime_range(dt.datetime(2024, 1, 1), dt.datetime(2024, 12, 31), f"{hours}h", time_zone="UTC", eager=True)
    there = pl.DataFrame({"t": utc.dt.convert_time_zone(zone)})
    for frequency in (None, f"{hours} hours"):
        lolusom.check_series(there, "t", frequency=frequency).assert_match()


@pytest.mark.parametrize("zone", ["America/Santiago", "Africa/Cairo", "Asia/Beirut", "America/Havana"])
def test_midnight_does_not_always_exist(zone: str) -> None:
    hours = pl.datetime_range(dt.datetime(2023, 1, 2), dt.datetime(2025, 12, 30), "1h", time_zone="UTC", eager=True)
    # The first hour that each day has there.
    there = pl.DataFrame({"t": hours.dt.convert_time_zone(zone)})
    table = there.group_by(pl.col("t").dt.date().alias("day")).agg(pl.col("t").min()).sort("t")[1:]
    check = lolusom.check_series(table, "t")
    assert table["t"].dt.hour().max() == 1 and check.frequency == "day"
    check.assert_match()


def test_names_that_cannot_be_meant() -> None:
    day = pl.DataFrame({"day": days(n=9)})
    with pytest.raises(lolusom.LolusomError, match='"day" is the time, and cannot be in series too'):
        lolusom.check_series(day, "day", series="day", frequency="day")
    twice = pa.table([[1, 1], ["a", "a"], ["b", "c"]], names=["id", "v", "v"])
    with pytest.raises(lolusom.LolusomError, match='two columns have the name "v"'):
        lolusom.check_details(twice, "id", columns="v")
    assert [column.varying for column in lolusom.check_details(twice, "id").columns] == [0, 1]
    orders = ORDERS.with_columns(region=pl.lit(None, dtype=pl.String))
    lolusom.check_details(orders, "id", ignore=["city", "amount"]).assert_match(max_empty=1)
    with pytest.raises(lolusom.MismatchError, match="^region: no key has two values to compare, so it was not checked$"):
        lolusom.check_details(orders, "id", columns=["name", "region"]).assert_match(max_empty=1)
    nobody = pl.DataFrame({"id": [None, ""], "x": [1, 2]}, schema={"id": pl.String, "x": pl.Int64})
    with pytest.raises(lolusom.MismatchError, match="^no row has a complete key, so nothing was checked$"):
        lolusom.check_details(nobody, "id").assert_match(max_empty=2)
    with pytest.raises(lolusom.MismatchError, match="no row has a complete key"):
        lolusom.check_key(nobody, "id").assert_match(max_empty=2)


def test_month_ends_of_two_rows() -> None:
    table = pl.DataFrame({"day": [dt.date(2024, 1, 30), dt.date(2024, 2, 29)]})
    assert lolusom.check_series(table, "day", frequency="month").off_grid == 0
    assert lolusom.check_series(table, "day", frequency="1 month").frequency == "month"


def test_the_recipes_of_the_guide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    duckdb = pytest.importorskip("duckdb")
    monkeypatch.chdir(tmp_path)
    guide = (Path(__file__).parents[3] / "docs/usage.md").read_text(encoding="utf-8")
    recipe = lambda title, kind: guide.split(f"### {title}\n")[1].split(f"```{kind}\n")[1].split("```")[0]  # noqa: E731

    regions = ["North", None, "South", "South"]
    sales = pl.DataFrame({"region": regions * 3, "day": days(n=12), "amount": [0.1, 0.2, 0.3, 0.1] * 3})
    sales.write_parquet("sales.parquet")
    totals = sales.with_columns(pl.col("region").fill_null("(none)"), pl.col("amount").cast(pl.Decimal(18, 2)))
    totals = totals.group_by("region", "day").agg(pl.col("amount").sum())
    totals.write_parquet("sales_by_region.parquet")
    exec(recipe("Do the totals add up?", "python"), {"lolusom": lolusom})  # noqa: S102
    wrong = totals.with_columns(amount=pl.col("amount") + Decimal("0.01"))
    wrong.write_parquet("sales_by_region.parquet")
    with pytest.raises(lolusom.MismatchError):
        exec(recipe("Do the totals add up?", "python"), {"lolusom": lolusom})  # noqa: S102

    pl.DataFrame({"customer_id": [1, 1, 2, None]}).write_parquet("orders.parquet")
    pl.DataFrame({"customer_id": [1, 2, 3]}).write_parquet("customers.parquet")
    exec(recipe("Has every row a parent?", "python"), {"lolusom": lolusom})  # noqa: S102
    renamed = pl.DataFrame({"id": [1, 3]})
    found = lolusom.compare("orders.parquet", renamed, key="customer_id", column_map={"customer_id": "id"})
    assert 'column_map={"customer_id": "id"}' in guide and found.only_source == ["2"]
    pl.DataFrame({"customer_id": [1, 2, 9]}).write_parquet("orders.parquet")
    with pytest.raises(ValueError, match="unknown customers: .'9'"):
        exec(recipe("Has every row a parent?", "python"), {"lolusom": lolusom})  # noqa: S102

    cities = {1: "AAA", 2: "AAB", 3: "ABA", 4: "ABBCC"}
    rows = [(key, i, city) for key, all_of in cities.items() for i, city in enumerate(all_of)]
    orders = pl.DataFrame(rows, schema=["customer_id", "ordered_at", "city"], orient="row").to_arrow()  # noqa: F841
    assert duckdb.sql(recipe("Do the details stay the same?", "sql")).fetchall() == [(3, 1, 2)]
