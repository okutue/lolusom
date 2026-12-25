"""Tests for lolusom.mask, run against the built extension."""

import datetime as dt
import random
import re
from decimal import Decimal
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import lolusom

KEY = "0123456789abcdef"
NAMES = ["Wilhelmina Vandenberghe", "Bartholomew Featherstone", "Aleksandra Kowalczykowska", "Maximiliano Echeverria"]


def masked(source, **options) -> pl.DataFrame:
    return pl.DataFrame(lolusom.mask(source, **{"key": KEY} | options))


def orders(n: int = 4000) -> pl.DataFrame:
    rng = random.Random(1)
    towns = {f"Town{i}": f"Region {i % 7}" for i in range(60)}
    people = [(1000 + i, f"{NAMES[i % 4]} {i}", rng.choice(list(towns))) for i in range(500)]
    rows = []
    for i in range(n):
        number, name, town = rng.choice(people)
        rows.append(
            {
                "order_id": 100_000 + i,
                "customer_id": number,
                # As people write them: relate takes these as one.
                "name": rng.choice([name, name.upper(), name.replace(" ", "  ") + " "]),
                "town": town if i % 9 else None,
                "region": towns[town] if i % 9 else None,
                "amount": Decimal(rng.randint(-5000, 90_000)) / 100,
                "ordered": dt.date(2024, 1, 1) + dt.timedelta(days=rng.randint(0, 500)),
                "line": i % 3,
                "note": "please deliver this to the back door " + str(i % 50) if i % 4 == 0 else None,
                "paid": i % 2 == 0,
            }
        )
    return pl.DataFrame(rows, schema_overrides={"amount": pl.Decimal(12, 2)})


def test_keys_and_relationships_stay() -> None:
    real = orders()
    other = masked(real)
    assert (other.height, other.columns) == (real.height, real.columns)
    before, after = (lolusom.relate(table, normalize="none") for table in (real, other))
    for what in ("distinct", "filled", "unique", "decides", "pair_keys", "filled_groups", "apart"):
        assert getattr(before, what) == getattr(after, what), what
    before, after = (lolusom.relate(table) for table in (real, other))
    assert (before.decides, before.distinct) == (after.decides, after.distinct)
    for key in ("order_id", "customer_id", ["customer_id", "ordered"]):
        first, second = (lolusom.check_key(table, key) for table in (real, other))
        assert (first.keys, first.duplicates, first.empty) == (second.keys, second.duplicates, second.empty)
    for column in ("customer_id", "town", "amount"):
        counts = [sorted(table[column].value_counts()["count"]) for table in (real, other)]
        assert counts[0] == counts[1]
    # Dates keep their order and their gaps.
    moved = (other["ordered"] - real["ordered"]).unique().to_list()
    assert len(moved) == 1 and 1 <= moved[0].days <= 30
    assert other["paid"].equals(real["paid"])


def test_tables_with_one_key_join() -> None:
    real = orders()
    customers = real.select(id="customer_id", town="town").unique("id", maintain_order=True)
    joined = real.join(customers, left_on="customer_id", right_on="id").height
    for ids in (pl.Int32, pl.Int64, pl.String, pl.Float64, pl.Decimal(18, 0), pl.Decimal(18, 2)):
        table = customers.with_columns(pl.col("id").cast(ids))
        other = masked(table, same={"id": "customer_id"})
        other = other.with_columns(pl.col("id").cast(pl.Float64).cast(pl.Int64))
        assert masked(real).join(other, left_on="customer_id", right_on="id").height == joined
        # Under its own name it has a key of its own.
        apart = masked(table).with_columns(pl.col("id").cast(pl.Float64).cast(pl.Int64))
        assert masked(real).join(apart, left_on="customer_id", right_on="id").height < joined / 2


def test_no_real_value_leaves(tmp_path: Path) -> None:
    table = pa.table(
        {
            "name": pa.array(NAMES * 25),
            "kind": pa.array(NAMES * 25).dictionary_encode().slice(0, 100),
            "part": pa.array(["Someone Elsewhere-Entirely", *NAMES * 25]).slice(1),
            "note": pa.array([f"we spoke to {name} about it again" for name in NAMES * 25]),
            "code": pa.array([name.encode() for name in NAMES * 25]),
        }
    ).replace_schema_metadata({"owner": "Wilhelmina Vandenberghe"})
    enum = pl.Series("enum", ["Unusedcategoryname", *NAMES][1:2] * 100, dtype=pl.Enum(["Unusedcategoryname", *NAMES]))
    table = table.append_column("enum", enum.to_arrow())
    frame = pd.DataFrame({"cat": pd.Categorical(NAMES[:1] * 9, categories=["Unusedcategoryname", *NAMES])})
    words = [word.lower() for name in [*NAMES, "Someone Elsewhere-Entirely", "Unusedcategoryname"] for word in name.split()]
    for source in (table, pl.from_arrow(table).with_columns(enum), frame):
        batches = pa.table(lolusom.mask(source, key=KEY))
        pq.write_table(batches, tmp_path / "x.parquet", compression="none")
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, batches.schema) as writer:
            writer.write_table(batches)
        for data in ((tmp_path / "x.parquet").read_bytes(), sink.getvalue().to_pybytes()):
            data = data.lower()
            assert [word for word in words if word.encode() in data] == []


def test_every_column_says_what_was_done() -> None:
    how = {"town": "rare", "amount": "scale", "note": "drop", "line": "keep"}
    data = lolusom.mask(orders(), key=KEY, how=how)
    assert data.how == {
        "order_id": "token",
        "customer_id": "token",
        "name": "token",
        "region": "token",
        "ordered": "shift",
        "paid": "keep",
    } | how
    assert KEY not in repr(data) and '"town": "rare"' in repr(data)
    table = pl.DataFrame(data)
    assert "note" not in table.columns and table["line"].equals(orders()["line"])
    share = (table["amount"].cast(pl.Float64) / orders()["amount"].cast(pl.Float64)).drop_nans()
    assert 1.2 < share.median() < 4.1
    # Again with what it says, it gives the same.
    assert masked(orders(), how=data.how).equals(table)


def test_the_rows_can_be_read_once() -> None:
    data = lolusom.mask(orders(10), key=KEY)
    assert pa.table(data).num_rows == 10
    for read in (pa.table, pl.DataFrame, lolusom.profile):
        with pytest.raises(Exception, match="read already"):
            read(data)
    # In lolusom's own functions too.
    assert lolusom.profile(lolusom.mask(orders(10), key=KEY)).rows == 10


def test_rare_values_need_a_source_that_can_be_read_twice(tmp_path: Path) -> None:
    table = pl.DataFrame({"town": ["Oslo"] * 5 + ["Bergen"] * 4 + [None]})
    table.write_parquet(tmp_path / "t.parquet")
    table.write_delta(tmp_path / "delta")
    for source in (table, table.to_arrow(), table.to_pandas(), tmp_path / "t.parquet", tmp_path / "delta"):
        towns = masked(source, how={"town": "rare"})["town"].to_list()
        assert towns[5:] == ["~rare~"] * 4 + [None] and len(set(towns[:5])) == 1
        assert re.fullmatch("[A-Z][a-z]{3}", towns[0])
    once = table.to_arrow().to_reader()
    with pytest.raises(Exception, match="(?i)rows the first time|released|consumed|read twice|closed"):
        masked(once, how={"town": "rare"})


class OneResult:
    """As a database that has one open result: with a new one, the one before ends."""

    def __init__(self, table: pa.Table) -> None:
        self.table, self.opened = table, 0

    def __arrow_c_stream__(self, requested_schema=None):
        self.opened += 1
        mine = self.opened

        def batches():
            for batch in self.table.to_batches(max_chunksize=500):
                if mine != self.opened:
                    raise RuntimeError("this result was closed by a later one")
                yield batch

        return pa.RecordBatchReader.from_batches(self.table.schema, batches()).__arrow_c_stream__()


def test_a_source_is_never_open_twice_at_the_same_time() -> None:
    for how, times in ((None, 1), ({"town": "rare"}, 2)):
        source = OneResult(orders().to_arrow())
        assert masked(source, how=how).equals(masked(orders(), how=how))
        assert source.opened == times


def test_signs_of_word_processors_stay() -> None:
    names = ["O’Brien", "O’BRIEN", "D’Angelo", "D’ANGELO", "A – B", "a – b", "5 €", "“Pepe”"]
    table = pl.DataFrame({"name": names * 20, "id": [1, 1, 2, 2, 3, 3, 4, 5] * 20})
    before, after = lolusom.relate(table), lolusom.relate(masked(table))
    assert (before.decides, before.distinct) == (after.decides, after.distinct)
    assert masked(table)["name"][0][1] == "’"


def test_codes_that_look_like_a_date_are_replaced() -> None:
    codes = [f"{a:04}-{b:02}-{c:02}" for a in (612, 1799, 2200, 8471, 9000, 9401, 9912, 9999) for b in (1, 10, 12) for c in (5, 20, 30)]
    real = pl.DataFrame({"code": codes})
    pairs = zip(codes, masked(real)["code"], strict=True)
    assert sum(code[:4] == token[:4] for code, token in pairs) <= 2
    assert masked(real)["code"].n_unique() == len(codes)


def test_plain_lists_in_and_out() -> None:
    columns = {"id": ["1234", "7", None], "name": ["Acme Ltd", "", None], "day": ["2026-01-31", "x", None]}
    data = lolusom.mask(columns, key=KEY)
    rows = data.to_lists()
    assert rows[0][2] > "2026-01-31" and rows[1][1] == "" and rows[2] == [None, None, None]
    assert [list(row) for row in masked(pl.DataFrame(columns)).rows()] == rows
    with pytest.raises(lolusom.LolusomError, match="read already"):
        data.to_lists()
    assert lolusom.mask({"a": ["x"] * 5 + ["y"]}, key=KEY, how={"a": "rare"}).to_lists()[-1] == ["~rare~"]
    assert lolusom.mask({"a": []}, key=KEY).to_lists() == []
    nothing = pa.table({"id": [9], "x": pa.nulls(1)})
    assert lolusom.mask(nothing, key=KEY).to_lists()[0][1] is None
    # Of any type, as text.
    table = orders(20)
    rows = lolusom.mask(table, key=KEY).to_lists()
    same = masked(table)
    assert [row[same.columns.index("amount")] for row in rows] == [str(x) for x in same["amount"]]
    assert [row[same.columns.index("ordered")] for row in rows] == [str(x) for x in same["ordered"]]
    assert [row[same.columns.index("paid")] for row in rows][:2] == ["true", "false"]


def test_without_a_key_nobody_can_do_it_again() -> None:
    table = pl.DataFrame({"x": ["abcdefghijkl"]})
    first, second = (pl.DataFrame(lolusom.mask(table))["x"][0] for _ in range(2))
    assert first != second
    assert masked(table, key=KEY.encode()).equals(masked(table))


@pytest.mark.parametrize(
    ("options", "kind", "message"),
    [
        ({"key": "short"}, ValueError, "at least 16 bytes: make one with secrets.token_hex"),
        ({"how": {"town": "mask"}}, ValueError, "must be 'token', 'rare', .* not \"mask\""),
        ({"how": {"twon": "keep"}}, lolusom.LolusomError, 'source: column "twon" of how is not in the data'),
        ({"same": {"twon": "x"}}, lolusom.LolusomError, 'column "twon" of same'),
        ({"how": {"town": "scale"}}, lolusom.LolusomError, "can be 'token', 'rare', 'keep', 'drop', and not 'scale'"),
        ({"key": 5}, TypeError, "key"),
    ],
)
def test_mistakes_are_errors_at_the_call(options: dict, kind: type, message: str) -> None:
    with pytest.raises(kind, match=message) as error:
        lolusom.mask(orders(5), **options)
    assert "short" not in str(error.value) and "Wilhelmina" not in str(error.value)


def test_a_type_without_a_token_has_to_be_chosen() -> None:
    table = pl.DataFrame({"id": [1], "tags": [["a"]], "at": [dt.time(9)]})
    with pytest.raises(lolusom.LolusomError, match='"tags" is a List, which cannot be masked'):
        lolusom.mask(table, how={"at": "keep"})
    assert masked(table, how={"at": "keep", "tags": "drop"}).columns == ["id", "at"]


def test_files_and_the_examples_of_the_documentation(tmp_path: Path) -> None:
    text = (Path(__file__).parents[3] / "docs/usage.md").read_text(encoding="utf-8")
    text = text.split("### What becomes of a value")[1].split("### ")[0]
    one = lambda value, kind: str(masked(pl.DataFrame({"c": [value]}, schema={"c": kind}))["c"][0])  # noqa: E731
    for value, kind in (
        ("Acme Ltd", pl.String),
        ("ACME  LTD", pl.String),
        (1234, pl.Int64),
        (Decimal("10.50"), pl.Decimal(10, 2)),
        ("2026-01-31T09:30:00Z", pl.String),
    ):
        assert f"`{value}`" in text and f"`{one(value, kind)}`" in text, one(value, kind)
    (tmp_path / "x.csv").write_text("c,n\nAcme Ltd,1234\nBob,\n", encoding="utf-8")
    assert masked(tmp_path / "x.csv")["c"][0] == "Chiy Ccr"
