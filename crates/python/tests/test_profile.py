"""Tests for lolusom.profile, run against the built extension."""

from datetime import date
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import lolusom

DATA = Path(__file__).parents[3] / "examples" / "data"


def test_csv_file() -> None:
    result = lolusom.profile(DATA / "source.csv")
    assert result.rows == 7
    assert len(result) == 3
    assert [c.name for c in result.columns] == ["customer_id", "name", "signup_date"]

    key = result["customer_id"]
    assert key.data_type == "Utf8"
    assert key.nulls == 1
    assert key.fill_rate == pytest.approx(6 / 7)
    assert key.distinct == 5
    assert key.distinct_exact
    assert key.unique is False  # C004 appears twice
    assert (key.min, key.max) == ("C001", "C005")
    assert key.top[0] == ("C004", 2)

    day = result["signup_date"]
    assert day.data_type == "Date32"
    assert (day.min, day.max) == ("2026-01-04", "2026-01-06")


def test_check_key_counts_distinct_values_exactly() -> None:
    frame = pl.DataFrame({"n": [i % 150_000 for i in range(200_000)]})
    assert not lolusom.profile(frame)["n"].distinct_exact
    assert lolusom.check_key(frame, "n").keys == 150_000


def test_unknown_column_raises_key_error() -> None:
    result = lolusom.profile(DATA / "target.parquet")
    with pytest.raises(KeyError):
        result["nope"]


def test_polars_input_and_top() -> None:
    frame = pl.DataFrame({"id": [1, 2, 3], "colour": ["red", "red", "blue"]})
    result = lolusom.profile(frame, top=1)
    assert result["id"].unique is True
    assert (result["id"].min, result["id"].max) == ("1", "3")
    assert result["colour"].top == [("red", 2)]


def test_as_arrow_table() -> None:
    table = pa.table(lolusom.profile(DATA / "source.csv"))
    assert table.num_rows == 3
    assert table.column("column").to_pylist() == ["customer_id", "name", "signup_date"]
    top = table.column("top_values").to_pylist()[0][0]
    assert top == {"value": "C004", "count": 2}


def test_to_polars_and_to_pandas() -> None:
    result = lolusom.profile(DATA / "target.parquet")
    frame = result.to_polars()
    assert isinstance(frame, pl.DataFrame)
    assert frame["column"].to_list() == ["customer_id", "amount"]
    assert frame["unique"].to_list() == [True, True]

    pandas_frame = result.to_pandas()
    assert isinstance(pandas_frame, pd.DataFrame)
    assert list(pandas_frame["distinct"]) == [5, 5]


def test_pandas_dates_input() -> None:
    frame = pd.DataFrame({"day": [date(2026, 1, 5), None, date(2026, 1, 3)]})
    result = lolusom.profile(pa.Table.from_pandas(frame))
    day = result["day"]
    assert day.nulls == 1
    assert (day.min, day.max) == ("2026-01-03", "2026-01-05")


def test_repr() -> None:
    result = lolusom.profile(DATA / "target.parquet")
    assert repr(result) == "ProfileResult(rows=5, columns=2)"
    assert repr(result["customer_id"]).startswith('ColumnProfile(name="customer_id"')


def test_numbers_match_polars() -> None:
    frame = pl.DataFrame({"n": [5, 1, None, 3, 10, 3], "x": [0.5, 2.5, 1.0, None, -4.0, 9.0], "t": list("abcdef")})
    result = lolusom.profile(frame)
    for name in ("n", "x"):
        column, values = result[name], frame[name]
        assert column.mean == pytest.approx(values.mean())
        assert column.std == pytest.approx(values.std())
        for found, share in ((column.q25, 0.25), (column.median, 0.5), (column.q75, 0.75)):
            assert found == pytest.approx(values.quantile(share, "linear"))
    assert result["t"].mean is None
    assert result["t"].median is None
    assert result.to_polars()["mean"].to_list()[2] is None


def test_large_parquet_file_matches_polars(tmp_path: Path) -> None:
    n = 250_000
    frame = pl.select(id=pl.int_range(n), few=pl.int_range(n) % 1000).with_columns(
        text=pl.format("t{}", pl.col("id")), wide=(pl.col("id") * 7919 % n).cast(pl.Float64) / 8
    )
    frame.write_parquet(tmp_path / "large.parquet")
    result = lolusom.profile(tmp_path / "large.parquet")
    assert [c.name for c in result.columns] == frame.columns
    assert result.rows == n
    assert result["few"].distinct == 1000
    assert result["few"].top[0] == ("0", 250)
    for name in ("id", "few", "wide"):
        column, values = result[name], frame[name]
        assert column.mean == pytest.approx(values.mean())
        assert column.std == pytest.approx(values.std())
        assert column.median == pytest.approx(values.median(), rel=0.01)
    assert result["text"].distinct == pytest.approx(n, rel=0.03)
    assert (result["text"].min, result["text"].max) == ("t0", "t99999")


def test_large_columns_are_known_to_be_unique_or_not() -> None:
    n = 300_000
    once = pl.select(id=pl.int_range(n)).with_columns(name=pl.format("n{}", pl.col("id")))
    result = lolusom.profile(once)
    assert [(c.unique, c.distinct, c.distinct_exact) for c in result.columns] == [(True, n, True)] * 2

    result = lolusom.profile(pl.concat([once, once.head(1)]))
    assert [c.unique for c in result.columns] == [False, False]
    assert result["id"].distinct == pytest.approx(n, rel=0.02)


def test_blank_texts_bytes_and_zeros() -> None:
    frame = pl.DataFrame({"text": ["", " \t", "a", None], "raw": [b"\xff\x00", b"\xfe", b"ok", b"ok"], "x": [0.0, -0.0, 1.0, 1.0]})
    result = lolusom.profile(frame)
    assert [c.blank for c in result.columns] == [2, None, None]
    assert result.to_polars()["blank"].to_list() == [2, None, None]
    assert result["raw"].distinct == 3
    assert result["raw"].max == "0xff00"
    assert result["x"].distinct == 2


def test_no_values_are_not_unique() -> None:
    table = pa.table({"none": pa.array([None, None], pa.int64()), "one": [1, None]})
    result = lolusom.profile(table)
    assert (result["none"].unique, result["one"].unique) == (None, True)
    assert lolusom.profile(table.slice(0, 0))["one"].unique is None


def test_distinct_estimate_is_never_too_high() -> None:
    n = 1_000_000
    values = pl.select(x=pl.int_range(n) * 7919 + 13)["x"].to_list()
    values[-1] = values[n // 2]
    x = lolusom.profile(pl.DataFrame({"x": values}))["x"]
    assert x.unique is False
    assert 0.98 * n < x.distinct < n


def test_columns_samples_and_empty(tmp_path: Path) -> None:
    frame = pl.DataFrame({"id": [3, 3, None, 1, 2], "t": ["", " ", "b", None, "a"], "x": [1.5] * 5})
    path = tmp_path / "a.parquet"
    frame.write_parquet(path)
    for source in (frame, path):
        result = lolusom.profile(source, columns=["t", "id"], samples=2)
        assert [c.name for c in result.columns] == ["t", "id"]
        assert (result["t"].empty, result["t"].blank, result["id"].empty) == (1, 2, None)
        assert (result["t"].samples, result["id"].samples) == (["", " "], ["3", "1"])
        assert result.to_polars()["samples"].to_list() == [["", " "], ["3", "1"]]
        assert lolusom.profile(source, columns="x")["x"].samples == []
        with pytest.raises(ValueError, match="at least one column"):
            lolusom.profile(source, columns=[])
        with pytest.raises(lolusom.LolusomError, match='column "nope" is not in the data'):
            lolusom.profile(source, columns=["id", "nope"])


def test_check_key(tmp_path: Path) -> None:
    n = 50_000
    frame = pl.select(a=pl.int_range(n) % 200, b=pl.int_range(n) // 200, g=pl.int_range(n).shuffle(1))
    frame = frame.with_columns(t=pl.format("u{}@x", pl.col("g")))
    path = tmp_path / "a.parquet"
    pl.concat([frame, frame.head(3), pl.DataFrame({"a": [None], "b": [1], "g": [None], "t": [""]}, frame.schema)]).write_parquet(path)
    for memory in (1024, 0):
        for key in (["a", "b"], "g", "t", ["t", "a"]):
            again = lolusom.check_key(path, key, memory=memory)
            assert (again.rows, again.keys, again.duplicates, again.empty) == (n + 4, n, 3, 1)
            assert not again.is_key
            assert lolusom.check_key(frame, key, memory=memory).is_key
    assert not lolusom.check_key(frame, "a").is_key
    assert repr(lolusom.check_key(frame, "g")).startswith("KeyCheck(columns=[\"g\"], is_key=True, rows=50000")
    with pytest.raises(lolusom.LolusomError, match='column "nope" is not in the data'):
        lolusom.check_key(path, "nope")
    delta = lolusom.check_key(DATA / "target_delta", "customer_id")
    assert (delta.is_key, delta.rows) == (True, 5)


def test_exact_distinct() -> None:
    n = 400_000
    numbers = [i * 48_271 % 150_001 for i in range(n)]
    frame = pl.DataFrame({"n": numbers, "text": [f"{i}@x" for i in numbers], "few": [1, 2] * (n // 2)})
    estimated, exact = lolusom.profile(frame), lolusom.profile(frame, exact_distinct=True)
    for name in ("n", "text"):
        assert not estimated[name].distinct_exact
        assert (exact[name].distinct, exact[name].distinct_exact) == (150_001, True)
        assert exact[name].unique is False
        # Nothing else is different.
        assert exact[name].mean == estimated[name].mean
        assert exact[name].top == estimated[name].top
    assert exact["few"].distinct == 2
    # Unlike a key, an empty text is a value here.
    texts = pl.DataFrame({"t": ["", None, *(f"{i}@x" for i in range(120_000))]})
    column = lolusom.profile(texts, exact_distinct=True)["t"]
    assert (column.distinct, column.unique) == (120_001, True)
