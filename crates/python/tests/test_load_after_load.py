"""What only shows when the same check runs after each load, day after day."""

import datetime as dt
import random
from decimal import Decimal

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import lolusom


def write(folder, table) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(table if isinstance(table, pa.Table) else pa.table(table), folder / "x.parquet")


def drift(before, after) -> set[tuple[str | None, str]]:
    before, after = (lolusom.profile(t, top=50) for t in (before, after))
    return {(c.column, c.what) for c in lolusom.compare_profiles(before, after).changes}


# Folders


@pytest.mark.parametrize("shops", [["001", "002"], ["001", "A12"]])
def test_codes_in_folder_names_stay_codes(tmp_path, shops) -> None:
    for shop in shops:
        write(tmp_path / f"store={shop}", {"id": [1]})
    table = pl.DataFrame({"id": [1, 1], "store": shops})
    for options in ({"key": ["store", "id"]}, {"key": ["store", "id"], "values": True}):
        assert lolusom.compare(tmp_path, table, **options).matches
        assert lolusom.compare(table, tmp_path, **options).matches
    assert lolusom.compare_schemas(tmp_path, table).matches


def test_days_in_folder_names_fit_numbers_and_text(tmp_path) -> None:
    for day in ("4", "09", "23"):
        write(tmp_path / f"day={day}", {"id": [int(day)]})
    numbers = pl.DataFrame({"id": [4, 9, 23], "day": [4, 9, 23]})
    assert lolusom.compare(tmp_path, numbers, key=["day", "id"]).matches
    assert lolusom.compare(tmp_path, numbers, key="id", values=True).matches
    assert lolusom.compare_schemas(tmp_path, numbers).matches
    text = numbers.with_columns(day=pl.Series(["4", "09", "23"]))
    assert lolusom.compare(tmp_path, text, key="id", values=True).matches
    assert not lolusom.compare(tmp_path, numbers.with_columns(day=1), key="id", values=True).matches


def test_files_of_one_folder_written_by_different_tools(tmp_path) -> None:
    text, large = pa.string(), pa.large_string()
    days = [
        {"id": pa.array([1], pa.int32()), "s": pa.array(["a"], text), "x": pa.nulls(1)},
        {"id": pa.array([2], pa.int64()), "s": pa.array(["b"], large), "x": pa.array([1.5])},
        {"id": pa.array([3.0, None]), "s": pa.array(["c", None], text), "x": pa.nulls(2)},
    ]
    for day, table in enumerate(days):
        write(tmp_path / f"d={day}", table)
    result = lolusom.profile(tmp_path)
    assert (result.rows, result["id"].max, result["x"].max) == (4, "3", "1.5")
    write(tmp_path / "d=9", {"id": [2.5], "s": ["d"], "x": [1.0]})
    with pytest.raises(lolusom.LolusomError, match="cannot hold every value"):
        lolusom.profile(tmp_path)


def test_csv_files_with_a_new_column(tmp_path) -> None:
    def day(number: int, text: str) -> None:
        folder = tmp_path / "in" / f"day={number:02}"
        folder.mkdir(parents=True)
        (folder / "x.csv").write_text(text)

    day(1, "id,a\n1,x\n")
    day(2, "id,a,price\n2,y,1.5\n")
    day(3, "price,id,note,a\n2.5,3,n,z\n")
    day(4, "id,a\n4,w\n")
    table = pl.DataFrame({
        "id": [1, 2, 3, 4], "a": ["x", "y", "z", "w"], "price": [None, 1.5, 2.5, None], "note": [None, None, "n", None],
    })
    result = lolusom.compare(tmp_path / "in", table, key="id", values=True)
    assert result.matches and result.columns_only_source == ["day"]
    found = lolusom.profile(tmp_path / "in")
    assert [c.name for c in found.columns] == ["id", "a", "day", "price", "note"]
    assert (found["price"].nulls, found["price"].mean, found["day"].nulls) == (2, 2.0, 0)
    assert lolusom.compare_schemas(tmp_path / "in", table).matches
    lost = lolusom.compare(tmp_path / "in", table.drop("price"), key="id", values=True)
    assert not lost.matches
    # A new column in place of another may be the same one with a new name.
    day(5, "id,b\n5,v\n")
    with pytest.raises(lolusom.LolusomError, match="day=05.x.csv has other columns than .*x.csv: it does not have a; it also has b"):
        lolusom.profile(tmp_path / "in")


def test_a_column_that_is_in_some_files_and_in_folder_names(tmp_path) -> None:
    for day, text in {"01": "id,x\n1,a\n", "02": "id,day,x\n2,02,b\n", "03": "id,x,new\n3,c,7\n"}.items():
        (tmp_path / f"day={day}").mkdir()
        (tmp_path / f"day={day}" / "x.csv").write_text(text)
    found = lolusom.profile(tmp_path)
    assert (found["day"].nulls, found["day"].distinct, found["new"].nulls) == (0, 3, 2)


# CSV files, of which the types are a guess


@pytest.mark.parametrize("codes", [["1.10", "1.20"], ["2026-01-05 08:00:00"], ["True"], ["1e+3"], ["+5", "A"]])
def test_csv_against_text_is_compared_as_written(tmp_path, codes) -> None:
    path = tmp_path / "a.csv"
    path.write_text("k,v\n" + "".join(f"{code},{code}\n" for code in codes))
    table = pl.DataFrame({"k": codes, "v": codes})
    assert lolusom.compare(path, table, key="k", values=True).matches
    assert lolusom.compare(table, path, key="k", values=True).matches
    renamed = table.rename({"k": "code"})
    assert lolusom.compare(path, renamed, key="k", values=True, column_map={"k": "code"}).matches
    lost = table.with_columns(v=pl.col("v").str.replace("1.10", "1.1", literal=True))
    assert lolusom.compare(path, lost, key="k", values=True).matches == (codes[0] != "1.10")


def test_csv_types_are_no_schema_change(tmp_path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("id,amount,name\n1,2.50,x\n")
    schema = {"id": pl.Int32, "amount": pl.Decimal(12, 2), "name": pl.String}
    assert lolusom.compare_schemas(path, pl.DataFrame(schema=schema)).matches
    assert not lolusom.compare_schemas(path, pl.DataFrame(schema=schema | {"name": pl.Int32})).matches


# Compare and repair


def test_a_delta_table_that_is_written_to_stays_at_its_version(tmp_path) -> None:
    n = 400_000
    right = pl.DataFrame({"id": range(n), "v": range(n)})
    right.with_columns(v=pl.when(pl.col("id") < 5).then(-1).otherwise("v")).write_delta(tmp_path / "t")
    result = lolusom.compare(right, tmp_path / "t", key="id", values=True)
    assert result.changed_count == 5
    assert lolusom.compare(tmp_path / "t", str(tmp_path / "t"), key="id", values=True).matches


def test_a_window_with_only_undated_rows_is_empty() -> None:
    table = pl.DataFrame({"id": [1, 2], "d": [dt.date(2026, 1, 1), None], "v": [1, 2]})
    day = {"since": "2026-02-10", "until": "2026-02-10"}
    assert not lolusom.compare(table, table, key="id", date="d", values=True, **day).matches


def test_only_repeats_in_the_window_count() -> None:
    days = [dt.date(2026, 1, 1)] * 3 + [dt.date(2026, 1, 2)]
    table = pl.DataFrame({"id": [1, 1, None, 2], "d": days})
    second = lolusom.compare(table, table, key="id", date="d", since="2026-01-02", until="2026-01-02")
    assert second.matches and len(second.repairs()) == 0
    # The table as a whole still has them.
    assert (second.source.duplicates, second.source.empty) == (1, 1)
    first = lolusom.compare(table, table, key="id", date="d", since="2026-01-01", until="2026-01-01")
    assert not first.matches
    # A new row with an old key is on the new day.
    again = table.with_columns(id=pl.Series([1, 3, 4, 1]))
    assert not lolusom.compare(again, again, key="id", date="d", since="2026-01-02").matches


def test_repairs_have_the_type_of_the_source() -> None:
    zone = pl.Datetime("us", "Europe/Paris")
    keys = [
        pl.Series([dt.datetime(2026, 1, 1, 8), dt.datetime(2025, 1, 1)]),
        pl.Series([dt.datetime(2026, 7, 1, 8), dt.datetime(2025, 1, 1)]).dt.replace_time_zone("UTC").cast(zone),
        pl.Series([Decimal("1.50"), Decimal("2.00")]),
        pl.Series([1.0, 2.5]),
        pl.Series(["a", "007"]),
        pl.Series([dt.date(2026, 1, 1), dt.date(2025, 1, 1)]),
    ]
    for key in keys:
        source = pl.DataFrame({"k": key, "v": [1, 2]})
        inserts = lolusom.compare(source, source.clear(), key="k").repairs().to_polars()
        assert inserts.join(source, on="k").height == 2


def test_the_date_can_be_ignored() -> None:
    source = pl.DataFrame({"id": [1, 2], "d": [dt.date(2026, 1, 1)] * 2, "v": [1, 2]})
    target = pl.DataFrame({"id": [1], "d": [dt.date(2026, 1, 5)], "v": [1]})
    result = lolusom.compare(source, target, key="id", date="d", values=True, ignore="d")
    assert result.repairs().insert == ["2"]


def test_a_column_that_is_missing_cannot_be_repaired_by_key() -> None:
    source = pl.DataFrame({"id": [1], "v": [1], "new": [1]})
    result = lolusom.compare(source, source.drop("new"), key="id", values=True)
    with pytest.raises(lolusom.LolusomError, match="no column new"):
        result.repairs()
    assert len(result.repairs(partial=True)) == 0


def test_one_moment_in_two_time_zones_is_on_one_day() -> None:
    time = pl.Series([dt.datetime(2026, 1, 1, 23, 30)]).dt.replace_time_zone("UTC")
    paris = pl.DataFrame({"id": [1], "d": time.dt.convert_time_zone("Europe/Paris")})
    result = lolusom.compare(paris, pl.DataFrame({"id": [1], "d": time}), key="id", date="d")
    assert result.matches and [d.day for d in result.by_day] == [dt.date(2026, 1, 1)]


def test_flags_with_a_null_in_pandas() -> None:
    flags = pl.DataFrame({"id": [1, 2, 3], "v": [True, False, None]})
    numbers = pl.DataFrame({"id": [1, 2, 3], "v": [1.0, 0.0, None]})
    assert lolusom.compare(flags, numbers, key="id", values=True).matches


def test_the_target_has_an_id_of_its_own() -> None:
    source = pl.DataFrame({"id": [7], "v": [1]})
    target = pl.DataFrame({"id": [100], "cust_id": [7], "v": [1]})
    result = lolusom.compare(source, target, key="id", values=True, column_map={"id": "cust_id"})
    assert result.matches and result.columns_only_target == ["id (target)"]


def test_a_table_with_only_a_key() -> None:
    table = pl.DataFrame({"a": [1], "b": [2]})
    result = lolusom.compare(table, table, key=["a", "b"], values=True)
    assert result.matches and result.changed_by_column == {}
    # But not if something could have been compared.
    with pytest.raises(lolusom.LolusomError, match="no values to compare"):
        lolusom.compare(table, table.rename({"b": "c"}), key="a", values=True)


def test_capitals_in_a_name() -> None:
    table = pl.DataFrame({"ID": [1]})
    with pytest.raises(lolusom.LolusomError, match='"id" is not in the data, but "ID" is'):
        lolusom.compare(table, table, key="id")


# Drift


def test_late_rows_are_ordinary() -> None:
    def load(day, first, late):
        days = [dt.date(2026, 1, day)] * 800
        ids = [first + i // 4 for i in range(800)]
        for i in range(late):
            days[i], ids[i] = dt.date(2026, 1, day - 1), first - 5 - i
        return pl.DataFrame({"day": days, "order": ids})

    assert drift(load(5, 1000, 0), load(6, 1200, 1)) == set()
    assert drift(load(5, 1000, 0), load(6, 1200, 3)) == set()


def test_new_ids_in_small_loads_are_ordinary() -> None:
    def load(first, form):
        return pl.DataFrame({"id": [form.format(first + i // 8) for i in range(320)]})

    for form in ("SO-{}", "A{:04}", "orders_{}.csv"):
        assert drift(load(10_000, form), load(10_040, form)) == set()
    # But a new kind of value is not.
    before = load(10_000, "SO-{}")
    assert ("id", "value new") in drift(before, before.with_columns(id=pl.lit("ERR")))
    states = pl.DataFrame({"s": ["paid", "open", "sent"] * 100})
    assert ("s", "value new") in drift(states, states.with_columns(pl.col("s").str.to_uppercase()))


def test_storage_is_no_other_type() -> None:
    before = pl.DataFrame({"price": [10, 12, 14, 12] * 50, "t": ["a", "b"] * 100, "e": [None] * 200})
    after = pa.table({
        "price": pa.array([10.0, 12.5, 14.0, 12.0] * 50),
        "t": pa.array(["a", "b"] * 100).dictionary_encode(),
        "e": pa.array([dt.date(2026, 1, 1)] + [None] * 199),
    })
    assert not {what for _, what in drift(before, after)} & {"type"}
    assert ("t", "type") in drift(before, before.with_columns(t=1))


def test_large_whole_numbers_are_checked() -> None:
    random.seed(4)
    prices = pl.DataFrame({"p": [random.randrange(150_000, 900_000) for _ in range(5000)]})
    assert ("p", "mean") in drift(prices, prices * 100)
    spoiled = prices.with_columns(p=pl.when(pl.int_range(5000) % 5 < 2).then(999_999).otherwise("p"))
    assert ("p", "value share") in drift(prices, spoiled)
    shops = pl.DataFrame({"revenue": random.sample(range(1000, 90_000), 60)})
    assert ("revenue", "mean") in drift(shops, shops * 100)


def test_signs_that_flip_after_a_refund() -> None:
    random.seed(5)
    rows = [abs(random.gauss(50, 10)) for _ in range(5000)]
    before = pl.DataFrame({"a": [-rows[0], *rows[1:]]})
    after = pl.DataFrame({"a": [-a if i % 10 == 0 else a for i, a in enumerate(rows)]})
    assert ("a", "negative") in drift(before, after)


def test_dates_that_stand_for_none() -> None:
    random.seed(6)
    births = pl.Series([dt.date(1950, 1, 1) + dt.timedelta(days=random.randrange(18_000)) for _ in range(2000)])
    before = pl.DataFrame({"born": births})
    for none in (dt.date(1900, 1, 1), dt.date(9999, 12, 31)):
        after = before.with_columns(born=pl.when(pl.int_range(2000) % 3 == 0).then(none).otherwise("born"))
        assert ("born", "value share") in drift(before, after)
        # A load later it is known.
        assert drift(after, after.sample(fraction=1, with_replacement=True, seed=1)) == set()
    assert drift(before, before.sample(fraction=1, with_replacement=True, seed=1)) == set()


def test_a_rare_other_value_in_a_constant_column() -> None:
    def load(rare):
        return pl.DataFrame({"vat": [9.0] * rare + [21.0] * (60 - rare)})

    assert drift(load(0), load(1)) == drift(load(1), load(0)) == set()
    assert drift(load(0), load(30)) != set()


def test_ids_that_are_written_in_a_new_way() -> None:
    def ids(form, rows=500, first=10_000, lines=1):
        return pl.DataFrame({"id": [form.format(first + i // lines) for i in range(rows)]})

    old = ids("SO-{}")
    for form in ("X{}", "so-{}", "SO{}", "SO-{}-1", "{}"):
        for lines in (1, 8):
            before, after = ids("SO-{}", lines=lines), ids(form, first=15_000, lines=lines)
            assert drift(before, after) == {("id", "form")}
    assert drift(old, ids("SO-{}", first=15_000)) == set()
    # A part of the load is enough, but one row is not.
    assert ("id", "form") in drift(old, pl.concat([ids("SO-{}", 400, 15_000), ids("X{}", 100)]))
    assert drift(old, pl.concat([ids("SO-{}", 499, 15_000), ids("X{}", 1)])) == set()
    # Random letters and digits, names and addresses are not written in one way.
    random.seed(8)
    hexes = [pl.DataFrame({"id": [f"{random.getrandbits(32):08x}" for _ in range(500)]}) for _ in range(2)]
    assert drift(*hexes) == set()
    streets = [f"{a}{b}straat" for a in "KLMNP" for b in ("erk", "oop", "olen", "eer", "eur", "aan")]
    homes = [pl.DataFrame({"at": [f"{random.choice(streets)} {random.randrange(200)}" for _ in range(500)]}) for _ in range(2)]
    assert drift(*homes) == set()
    message = lolusom.compare_profiles(lolusom.profile(old), lolusom.profile(ids("X{}"))).summary()
    assert message == 'id: written in a new way: "X#" (100.0%), was mostly "SO-#"'


def test_order_numbers_that_were_unique_by_chance() -> None:
    random.seed(9)

    def load(first):
        orders = [first + i for i in range(250) for _ in range(1 + (random.random() < 0.01))]
        return pl.DataFrame({"nr": orders, "code": [f"SO-{n}" for n in orders]})

    loads = [load(1000 + 250 * i) for i in range(60)]
    assert [drift(a, b) for a, b in zip(loads, loads[1:])] == [set()] * 59
    assert ("code", "key") in drift(pl.DataFrame({"nr": range(300), "code": [f"SO-{n}" for n in range(300)]}), pl.concat([loads[0]] * 2))
    # One phone number is missing, or a fifth of them.
    phones = pl.DataFrame({"phone": [f"06{random.randrange(10**8):08}" for _ in range(400)]})
    missing = lambda n: phones.with_columns(phone=pl.when(pl.int_range(400) >= n).then("phone"))
    assert drift(phones, missing(1)) == set()
    assert ("phone", "key") in drift(phones, missing(80))


def test_repeated_ids_are_found_for_any_kind_of_id_and_size() -> None:
    random.seed(10)
    start = 1000

    def in_a_row(n):
        nonlocal start
        start += n
        return list(range(start - n, start))

    kinds = [
        in_a_row,
        *(lambda n, most=most: random.sample(range(most), n) for most in (10**5, 10**6, 10**9)),
        lambda n: [random.getrandbits(62) for _ in range(n)],
        lambda n: [f"SO-{i}" for i in in_a_row(n)],
        lambda n: [f"C{i}" for i in random.sample(range(10**6), n)],
    ]

    def found(before, after):
        return "key" in {what for _, what in drift(pl.DataFrame({"id": before}), pl.DataFrame({"id": after}))}

    for i, ids in enumerate(kinds):
        for n in (3, 5, 9, 10, 30, 100, 300, 600, 1000, 3000):
            old, new = ids(n), ids(n)
            assert found(old, new * 2), ("all rows of a new load twice", i, n)
            assert found(old, old * 2), ("all rows of the same table twice", i, n)
            assert found(old, old * 3), ("three times", i, n)
            assert not found(old, new), ("a good load", i, n)
            if n >= 10:
                assert found(old, old + old[:1]), ("one row of the same table twice", i, n)
            if n >= 100:
                assert found(old, new + new[: n // 10]), ("a tenth of a new load twice", i, n)
            elif n >= 5:
                assert not found(old, new + new[:1]), ("one repeat in a small new load", i, n)
    # One order with two lines, after some with one.
    assert not found([1, 2, 3, 4], [5, 5])
    assert not found(["A1", "A2", "A3"], ["A4", "A4", "A5", "A5"])


def test_one_repeated_id_in_a_large_load_and_other_types_of_ids() -> None:
    random.seed(11)

    def found(before, after, what="key"):
        return ("id", what) in drift(pl.DataFrame({"id": before}), pl.DataFrame({"id": after}))

    def numbers(digits, n):
        return random.sample(range(10 ** (digits - 1), 10**digits), n)

    def as_floats(ids, missing=0):
        return [None] * missing + [float(i) for i in ids[missing:]]

    for n in (1000, 3000, 10_000, 40_000):
        for digits in (7, 8, 9, 12):
            old, new = numbers(digits, n), numbers(digits, n)
            assert found(old, new + new[:1]) and not found(old, new), (digits, n)
            for missing in (0, 1):
                was, now = as_floats(old, missing), as_floats(new, missing)
                assert found(was, now + now[-1:]) and not found(was, now), (digits, n, missing)
    old, new = as_floats(numbers(9, 300), 1), as_floats(numbers(9, 300), 1)
    assert found(old, new * 2) and not found(old, new)
    # From whole numbers to floats, since one is missing now.
    assert found(numbers(9, 2000), as_floats(numbers(9, 2000), 1))

    # One row for each day, whatever the type.
    first = dt.datetime(2026, 1, 1)
    days = pl.DataFrame({"id": [first + dt.timedelta(d) for d in range(800)]})
    zone = pl.col("id").dt.replace_time_zone("Europe/Paris")
    for kind in (pl.col("id").cast(pl.Date), pl.col("id"), zone):
        old, new = days[:400].select(kind)["id"], days[400:].select(kind)["id"]
        assert found(old, pl.concat([new, new])) and not found(old, new)
    # But not the times of events, or amounts.
    events = [first + dt.timedelta(seconds=random.randrange(10**8)) for _ in range(2000)]
    assert not found(events, events + events[:1])
    amounts = [round(random.uniform(1, 10**8), 2) for _ in range(2000)]
    assert not found(amounts, amounts + amounts[:1])


def test_a_missing_id_can_be_nan() -> None:
    import numpy as np

    def load(first, missing=0, repeats=0, n=2000):
        ids = np.arange(first, first + n).astype(float)
        ids[:missing] = np.nan
        ids[n - repeats :] = ids[missing : missing + repeats]
        return pa.table({"id": ids})

    def change(before, after):
        before, after = (lolusom.profile(t, top=50) for t in (before, after))
        return [str(c) for c in lolusom.compare_profiles(before, after).changes]

    for missing in (1, 2, 50):
        assert change(load(10_000, missing), load(12_000, missing)) == []
        for repeats, text in ((1, "1 repeat"), (3, "3 repeats")):
            found = change(load(10_000, missing), load(12_000, missing, repeats))
            assert len(found) == 1 and f"id: key was unique, now with {text}" in found[0]
    # None before, and some now.
    assert "id: key was unique, without nulls, now with 1 null or NaN" in change(load(10_000), load(12_000, 1))[0]
    assert "now with 2 repeats and 3 nulls or NaN" in change(load(10_000), load(12_000, 3, 2))[0]
    # A profile that was saved says the same.
    saved = lolusom.ProfileResult.from_json(lolusom.profile(load(10_000, 2)).to_json())
    assert lolusom.compare_profiles(saved, lolusom.profile(load(12_000, 2, 1))).changes[0].after == "with 1 repeat"


def test_nan_is_a_value_in_a_profile() -> None:
    nan = float("nan")
    for column, wanted in {
        (nan, 1.0, nan, -2.0, float("inf")): (4, False, "-2.0", "NaN", ("NaN", 2)),
        (nan, 1.0): (2, True, "1.0", "NaN", ("1.0", 1)),
        (nan, nan): (1, False, "NaN", "NaN", ("NaN", 2)),
    }.items():
        found = lolusom.profile(pa.table({"n": list(column)}))["n"]
        assert (found.distinct, found.unique, found.min, found.max, found.top[0]) == wanted
        assert (found.nulls, len(found.top)) == (0, found.distinct)


@pytest.mark.parametrize("odd", [float("nan"), float("inf"), float("-inf")])
def test_numbers_that_are_not_finite(odd) -> None:
    """Counted as missing for a key, and as a value for all else."""
    import numpy as np

    rng = np.random.default_rng(3)

    def ids(first, odds=0, repeats=0, n=2000):
        found = np.arange(first, first + n).astype(float)
        found[:odds] = odd
        found[n - repeats :] = found[odds : odds + repeats]
        return found

    def kinds(before, after, **limits):
        before, after = (lolusom.profile(pa.table({"x": x}), top=50) for x in (before, after))
        return {c.what: c.after for c in lolusom.compare_profiles(before, after, **limits).changes}

    for odds in (1, 2, 50):
        assert kinds(ids(10_000, odds), ids(12_000, odds)) == {}
        assert kinds(ids(10_000, odds), ids(12_000, odds, 3)) == {"key": "with 3 repeats"}
    text = "1 null or NaN" if odd != odd else "1 null, NaN or infinite"
    assert kinds(ids(10_000), ids(12_000, 1)) == {"key": f"with {text}"}

    # A price or a measurement: whichever limit is left out, another one tells.
    prices = [rng.lognormal(3, 1, 2000).round(2) for _ in range(2)]
    for share in (600, 2000):
        spoiled = np.concatenate([np.full(share, odd), prices[1][share:]])
        assert "not finite" in kinds(prices[0], spoiled)
        assert "value share" in kinds(prices[0], spoiled, nulls=None)
    assert "distinct" in kinds(prices[0], np.full(2000, odd), nulls=None, values=None)
    assert kinds(*prices) == {}
    # A time as a number, which moves on in each load, but not to this.
    times = np.repeat(np.arange(1000), 2) * 60.0 + 1.7e9
    assert "value share" in kinds(times, np.where(rng.random(2000) < 0.3, odd, times + 60_000), nulls=None)
