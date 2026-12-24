"""Tests for lolusom.compare_profiles, run against the built extension."""

import json
import random
from datetime import date

import polars as pl
import pytest

import lolusom


def orders(rows: int, start: int = 1, **columns: list) -> pl.DataFrame:
    """Orders as a pipeline would load them: the same kind of data each time."""
    random.seed(start)
    data = {
        "order_id": list(range(start, start + rows)),
        "status": random.choices(["open", "paid", "sent"], [2, 5, 3], k=rows),
        "amount": [round(random.gauss(50, 10), 2) for _ in range(rows)],
        "email": [f"user{random.randrange(10**9)}@example.com" for _ in range(rows)],
    }
    return pl.DataFrame({**data, **columns})


def drift(before: pl.DataFrame, after: pl.DataFrame, **limits: object) -> dict[tuple, tuple]:
    result = lolusom.compare_profiles(lolusom.profile(before), lolusom.profile(after), **limits)
    return {(c.column, c.what): (c.before, c.after) for c in result.changes}


def test_another_normal_load_is_not_drift() -> None:
    for rows, start in [(5000, 5001), (4000, 90_000), (7000, 1)]:
        assert drift(orders(5000), orders(rows, start)) == {}


def test_what_goes_wrong() -> None:
    before = orders(1000)
    amounts = before["amount"].to_list()

    assert drift(before, orders(300)) == {(None, "rows"): ("1000", "300")}
    assert drift(before, before.with_columns(pl.col("amount") * 100)).keys() == {
        ("amount", "mean"),
        ("amount", "std"),
    }
    assert drift(before, orders(1000, amount=[None] * 200 + amounts[200:])) == {
        ("amount", "nulls"): ("0.0%", "20.0%")
    }
    assert drift(before, orders(1000, amount=[-5.0] * 20 + amounts[20:])).keys() == {
        ("amount", "smallest")
    }
    assert drift(before, orders(1000, order_id=[2, *range(2, 1001)])) == {
        ("order_id", "key"): ("unique, without nulls", "with 1 repeat")
    }
    assert drift(before, before.drop("email").with_columns(new=1)) == {
        ("new", "column new"): ("", "Int32"),
        ("email", "column gone"): ("Utf8View", ""),
    }
    assert ("amount", "type") in drift(before, before.with_columns(pl.col("amount").cast(str)))
    assert ("email", "blank") in drift(before, before.with_columns(email=pl.lit("")))


def test_a_column_with_few_values() -> None:
    before = orders(1000)
    paid = before.with_columns(status=pl.lit("paid"))
    found = drift(before, paid)
    assert found.keys() == {("status", "value share"), ("status", "value gone")}
    lost = before.with_columns(pl.col("status").replace("open", "lost"))
    found = drift(before, lost)
    assert found["status", "value new"][1].startswith('"lost"')
    assert found["status", "value gone"][0].startswith('"open"')


def test_new_ids_dates_and_amounts_are_not_new_values() -> None:
    def load(day: int) -> pl.DataFrame:
        data = {
            "id": range(day, day + 4),
            "code": [f"A{day + n}" for n in range(4)],
            "day": [date(2026, 1, day)] * 4,
            "amount": [day + 0.5, 20.0, 40.0, 40.0],
        }
        return pl.DataFrame(data)

    assert drift(load(1), load(5)) == {}


def test_amounts_are_no_key_but_ids_are() -> None:
    ids = pl.DataFrame({"n": range(100)})
    twice = pl.DataFrame({"n": [*range(50, 60), *range(10, 100)]})
    for kind in (pl.Float64, pl.Decimal(12, 2)):
        before, after = (t.with_columns(n=pl.col("n") + 0.25) for t in (ids, twice))
        assert drift(before.cast(kind), after.cast(kind)) == {}
        # Nulls still count, by their share.
        nulls = after.cast(kind).with_columns(n=pl.when(pl.col("n") > 19).then("n"))
        assert drift(before.cast(kind), nulls, mean=None, spread=None).keys() == {("n", "nulls")}
    for kind in (pl.Int64, pl.Decimal(12, 0), pl.String):
        assert ("n", "key") in drift(ids.cast(kind), twice.cast(kind))
    # As pandas stores ids if one is missing.
    assert ("n", "key") in drift(ids.cast(pl.Float64), twice.cast(pl.Float64))


def test_marks_of_the_load_and_dates_as_numbers_are_not_drift() -> None:
    def load(day: int) -> pl.DataFrame:
        return orders(
            1000,
            day * 1000,
            run_id=[day] * 1000,
            run=[f"0b9f42a1-77c3-4e15-9d2e-{day:012}"] * 1000,
            file=[f"orders_202601{day:02}_{n % 3}.csv" for n in range(1000)],
            day=[20260100 + day - n % 2 for n in range(1000)],
            month=[202600 + day] * 1000,
            due=[(20260100 + day, 0, 99991231)[n % 3] for n in range(1000)],
        )

    assert drift(load(2), load(9)) == {}
    # One word for the whole load is not a mark: this is real.
    euro, dollar = (orders(1000, currency=[c] * 1000) for c in ("EUR", "USD"))
    assert ("currency", "value new") in drift(euro, dollar)


def test_small_tables_move_by_chance() -> None:
    before = pl.DataFrame({"kind": ["a", "b", "b"], "n": [1.0, 5.0, 9.0]})
    after = pl.DataFrame({"kind": ["a", "a", "c", "c", "c"], "n": [90.0, None, 80.0, 70.0, 80.0]})
    assert drift(before, after) == {}
    assert drift(before, after.clear()) == {(None, "rows"): ("3", "0")}


@pytest.mark.parametrize("times", [1.1, 0.9, 1.25])
def test_all_prices_wrong_by_one_factor(times: float) -> None:
    before = orders(5000)
    after = orders(5000, 5001).with_columns(pl.col("amount") * times)
    found = drift(before, after)
    assert "amount" in {column for column, _ in found}
    if times == 1.25:
        return
    wide = [random.lognormvariate(3, 1) for _ in range(20_000)]
    prices = pl.DataFrame({"price": wide})
    dear = prices * times
    assert drift(prices, dear).keys() == {("price", "scale")}
    message = lolusom.compare_profiles(lolusom.profile(prices), lolusom.profile(dear)).summary()
    assert message == f"price: all numbers are about {times:.2f} times as large"
    assert drift(prices, dear, scale=0.2) == {}


def test_values_that_stand_for_nothing() -> None:
    n = 20_000
    before = pl.DataFrame({
        "price": [random.lognormvariate(3, 1) for _ in range(n)],
        "email": [f"user{i}@example.com" for i in range(n)],
    })
    fifth = pl.int_range(n) % 5 == 0

    def spoiled(column, value):
        return before.with_columns(pl.when(fifth).then(pl.lit(value)).otherwise(column).alias(column))

    assert ("price", "not finite") in drift(before, spoiled("price", float("nan")))
    assert lolusom.profile(spoiled("price", float("inf")))["price"].not_finite == n // 5
    assert ("price", "value share") in drift(before, spoiled("price", 0.0))
    assert ("email", "value share") in drift(before, spoiled("email", "N/A"))


def test_ids_on_several_rows_go_on() -> None:
    def lines(first):
        return pl.DataFrame({"order_id": [first + i // 3 for i in range(3000)]})

    assert drift(lines(1), lines(1001)) == {}
    assert drift(lines(1), lines(50_000)) == {}
    assert drift(lines(1)[:600], lines(50_000)[:600]) == {}
    assert ("order_id", "mean") in drift(lines(1), lines(1) * 100)


def test_numbers_that_go_on() -> None:
    def load(first, times=1):
        days = [first + i % 7 for i in range(3000)]
        return pl.DataFrame({"week": days, "meter": [(d + random.random()) * times for d in days]})

    assert drift(load(100), load(107)) == {}
    assert ("week", "mean") in drift(load(100), load(200))
    # Celsius to Fahrenheit.
    degrees = pl.DataFrame({"t": [15 + i % 11 for i in range(3000)]})
    assert drift(degrees, degrees.with_columns(t=pl.col("t") * 9 // 5 + 32)) != {}


def test_the_first_numbers_below_zero() -> None:
    def load(rows, refunds):
        return pl.DataFrame({"amount": [-5.0 if i < refunds else i % 90 + 0.5 for i in range(rows)]})

    # A few refunds may just not have been in the last load.
    assert drift(load(1000, 0), load(1000, 2)) == {}
    assert ("amount", "smallest") in drift(load(1000, 0), load(1000, 20))
    assert lolusom.profile(load(1000, 20))["amount"].negative == 20


def test_unique_by_chance() -> None:
    ages = pl.DataFrame({"age": [31, 45, 62, 19, 77]})
    assert drift(ages, pl.DataFrame({"age": [31, 31, 50, 20, 70]})) == {}
    ids = pl.DataFrame({"id": range(1, 11)})
    # Of so few rows, one repeat may just not have been there before. Several would have.
    assert drift(ids, pl.DataFrame({"id": [1, 1, *range(3, 11)]})) == {}
    assert ("id", "key") in drift(ids, pl.concat([ids, ids]))
    codes = pl.DataFrame({"id": [random.getrandbits(62) for _ in range(2000)]})
    assert drift(codes[:300], codes[[0, 0, *range(2, 300)]]) == {}
    assert ("id", "key") in drift(codes[:300], codes[[*range(10), *range(290)]])
    assert ("id", "key") in drift(codes, codes[[0, 0, *range(2, 2000)]])


def test_a_saved_profile_that_cannot_be_right() -> None:
    saved = json.loads(lolusom.profile(orders(10)).to_json())
    saved["columns"][0]["nulls"] = 11
    with pytest.raises(lolusom.LolusomError, match="cannot be right"):
        lolusom.ProfileResult.from_json(json.dumps(saved))


def test_limits_and_ignore() -> None:
    before, after = orders(1000), orders(1000).with_columns(pl.col("amount") + 7)
    assert ("amount", "mean") in drift(before, after)
    assert drift(before, after, mean=1) == {}
    assert drift(before, after, mean=None) == {}
    assert drift(before, after, ignore="amount") == {}
    with pytest.raises(ValueError, match="mean must be 0 or more"):
        drift(before, after, mean=-1)


def test_empty_loads() -> None:
    before, nothing = orders(100), orders(100).clear()
    assert drift(before, nothing) == {(None, "rows"): ("100", "0")}
    assert drift(nothing, before) == {(None, "rows"): ("0", "100")}
    assert drift(nothing, nothing) == {}


def test_result() -> None:
    before, after = lolusom.profile(orders(1000)), lolusom.profile(orders(300))
    result = lolusom.compare_profiles(before, after)
    assert not result.matches
    assert result.summary() == "rows was 1000, now 300"
    with pytest.raises(lolusom.MismatchError, match="rows was 1000, now 300"):
        result.assert_match()
    assert result.to_polars().rows() == [(None, "rows", "1000", "300")]
    same = lolusom.compare_profiles(before, before)
    same.assert_match()
    assert same and same.matches and len(same) == 0


def test_saved_profile() -> None:
    odd = orders(50, amount=[0.1, 1e300, -1e300, None, float("inf")] * 10)
    for frame in (orders(1000), odd, orders(1).clear()):
        profile = lolusom.profile(frame, samples=2)
        again = lolusom.ProfileResult.from_json(profile.to_json())
        assert again.rows == profile.rows
        assert lolusom.compare_profiles(profile, again).matches
        if frame is not odd:
            assert again.to_polars().equals(profile.to_polars())
    for text in ("", "{}", '{"lolusom_profile": 2, "rows": 1, "columns": []}'):
        with pytest.raises(lolusom.LolusomError, match="not a profile saved by lolusom"):
            lolusom.ProfileResult.from_json(text)
