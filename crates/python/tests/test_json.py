"""Tests for `profile_json`, run against the built extension."""

import json
import random
from collections import Counter
from pathlib import Path

import duckdb
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import lolusom


def order(i: int) -> dict:
    return {
        "id": i,
        "customer": {"id": i % 50, "vat": f"NL{i}" if i % 8 == 0 else None},
        "lines": [{"sku": f"S{j}", "price": 9.5 if j % 2 else 10} for j in range(i % 4)],
        "created": "2026-03-01T10:00:00Z" if i % 5 else "",
    }


ORDERS = pl.DataFrame({"n": range(1000), "payload": [json.dumps(order(i)) for i in range(1000)]})


def test_a_column_of_orders() -> None:
    found = lolusom.profile_json(ORDERS, "payload")
    assert (found.rows, found.nulls, found.empty, found.invalid, found.invalid_examples) == (1000, 0, 0, 0, [])
    assert (found.repeated_keys, found.too_deep, found.sampled, found.kinds) == (0, 0, 1000, [])
    assert [p.path for p in found.paths] == [
        "$", "$.created", "$.customer", "$.customer.id", "$.customer.vat", "$.id", "$.lines",
        "$.lines[*]", "$.lines[*].price", "$.lines[*].sku",
    ]  # fmt: skip
    vat = found["$.customer.vat"]
    assert (vat.table, vat.rows, vat.missing, vat.nulls, vat.fill_rate) == ("$", 1000, 0, 875, 0.125)
    assert vat.types == {"null": 875, "text": 125} and not vat.mixed and vat.rounded == 0 and vat.lengths is None
    assert found["$.lines"].lengths == (0, 1, 3, 3)
    price = found["$.lines[*].price"]
    assert (price.table, price.rows, price.types) == ("$.lines[*]", 1500, {"integer": 1000, "number": 500})
    assert found["$.created"].types == {"time": 800, "empty text": 200}
    with pytest.raises(KeyError):
        found["$.nothing"]
    summary = found.summary()
    assert "$.lines[*]: 1500 rows" in summary and "0 to 3 items, median 1" in summary and "12.5%" in summary
    assert repr(found) == "JsonProfile(rows=1000, invalid=0, paths=10, kinds=0)"
    assert repr(vat).startswith('JsonPath(path="$.customer.vat", rows=1000, missing=0, nulls=875, types={"null": 875')


def test_the_result_is_a_table() -> None:
    found = lolusom.profile_json(ORDERS, "payload")
    table = found.to_polars()
    assert table.columns == [
        "path", "table", "rows", "missing", "nulls", "fill_rate", "types", "mixed", "rounded",
        "shortest", "median", "p99", "longest",
    ]  # fmt: skip
    assert table["path"].to_list() == [p.path for p in found.paths]
    texts = table.explode("types").unnest("types").filter(pl.col("type") == "text")
    assert texts["path"].to_list() == ["$.customer.vat", "$.lines[*].sku"]
    assert isinstance(found.to_pandas(), pd.DataFrame)
    rows = duckdb.connect().sql("select count(*) from found where fill_rate = 1").fetchall()
    assert rows == [(sum(p.fill_rate == 1 for p in found.paths),)]


def test_every_way_in(tmp_path: Path) -> None:
    expected = lolusom.profile_json(ORDERS, "payload").summary()
    ORDERS.write_parquet(tmp_path / "o.parquet")
    ORDERS.write_csv(tmp_path / "o.csv")
    lists = {"payload": ORDERS["payload"].to_list()}
    arrow = ORDERS.to_arrow()
    for source in (tmp_path / "o.parquet", str(tmp_path / "o.csv"), lists, arrow, ORDERS.to_pandas(), arrow.to_reader(7)):
        assert lolusom.profile_json(source, "payload").summary() == expected
    lines = tmp_path / "o.jsonl"
    lines.write_text("\n".join(ORDERS["payload"]), encoding="utf-8")
    query = f"select json from read_ndjson_objects('{lines.as_posix()}')"
    assert lolusom.profile_json(duckdb.connect().sql(query), "json").summary() == expected


def test_the_paths_are_those_of_duckdb() -> None:
    names = ["a", "a.b", "a b", 'q"u', "b[0]", "größe", "$oid", "x_1", "[*]"]
    rng = random.Random(4)

    def value(depth: int) -> object:
        kind = rng.randrange(10)
        if kind < 3 and depth < 4:
            return {rng.choice(names): value(depth + 1) for _ in range(rng.randrange(4))}
        if kind < 5 and depth < 4:
            return [value(depth + 1) for _ in range(rng.randrange(4))]
        return rng.choice([None, True, 1, 2.5, "", "x", "2026-01-31"])

    texts = pl.DataFrame({"j": [json.dumps({name: value(1) for name in names}) for _ in range(200)]})
    db = duckdb.connect()
    db.execute("create table t as select j::json as j from texts")
    found = lolusom.profile_json(texts, "j")
    assert len(found.paths) > 200
    for path in found.paths[:300]:
        is_list = "[*]" in path.path.replace('"[*]"', "")
        count = "sum(len(json_extract(j, ?)))" if is_list else "count(json_extract(j, ?))"
        assert db.execute(f"select {count} from t", [path.path]).fetchone() == (path.rows - path.missing,), path.path


def test_the_same_for_any_order_and_any_batches() -> None:
    rng = random.Random(1)
    rows = [json.dumps({"type": rng.choice("abc"), rng.choice("xyz"): {str(rng.random()): [1] * rng.randrange(50)}}) for _ in range(5000)]
    rows += [None, "", "{"]
    first = lolusom.profile_json(pa.table({"j": rows}), "j")
    for batches in (1, 100, 5003):
        rng.shuffle(rows)
        found = lolusom.profile_json(pa.table({"j": rows}).to_reader(batches), "j")
        assert found.to_polars().equals(first.to_polars())
        assert [(k.value, k.share, k.paths, k.decided) for k in found.kinds] == [(k.value, k.share, k.paths, k.decided) for k in first.kinds]


def test_kinds_of_events() -> None:
    def event(i: int) -> dict:
        kind = ["created", "paid", "sent"][i % 3]
        return {"type": kind, "at": i, **{"created": {"by": "x"}, "paid": {"amount": 1.5}, "sent": {}}[kind]}

    found = lolusom.profile_json({"e": [json.dumps(event(i)) for i in range(300)]}, "e")
    assert [(k.path, k.table, k.value, k.decided) for k in found.kinds] == [
        ("$.type", "$", "created", ["$.by"]),
        ("$.type", "$", "paid", ["$.amount"]),
        ("$.type", "$", "sent", []),
    ]
    paid = found.kinds[1]
    assert paid.share == pytest.approx(1 / 3) and paid.paths == {"$.amount": 1, "$.at": 1, "$.type": 1}
    assert repr(paid) == 'JsonKind(path="$.type", value="paid", share=0.3333, decided=["$.amount"])'
    assert 'kind $.type = "paid", 33.3% of $: $.amount' in found.summary()
    # Of the items in an array too.
    blocks = [json.dumps({"blocks": [event(j) for j in range(i, i + 3)]}) for i in range(100)]
    kinds = lolusom.profile_json({"e": blocks}, "e").kinds
    assert Counter(k.table for k in kinds) == {"$.blocks[*]": 3} and kinds[0].path == "$.blocks[*].type"


def test_keys_that_are_data() -> None:
    rows = {"j": [json.dumps({"prices": {"EUR": 1, "USD": i}, "by_id": {str(i): {"n": 1}}}) for i in range(5000)]}
    paths = [p.path for p in lolusom.profile_json(rows, "j").paths]
    assert "$.by_id.*.n" in paths and "$.prices.EUR" in paths and len(paths) == 7
    for maps in ("$.prices", ["$.prices"]):
        found = lolusom.profile_json(rows, "j", maps=maps)
        assert found["$.prices.*"].rows == 10_000 and found.not_found == []
    found = lolusom.profile_json(rows, "j", maps="$.prices.*")
    assert found.not_found == ["$.prices.*"] and "maps: no document has an object at $.prices.*" in found.summary()
    wide = {"j": [json.dumps({f"a{i}": {f"b{i}_{j}": 1 for j in range(900)}}) for i in range(900)]}
    with pytest.raises(lolusom.LolusomError, match="more than 100000 different paths.*maps"):
        lolusom.profile_json(wide, "j")
    with pytest.raises(ValueError, match="maps: \"prices\" is not a path"):
        lolusom.profile_json(rows, "j", maps="prices")


def test_mistakes() -> None:
    bad = lolusom.profile_json({"j": ["{}", "{'secret': 1}", None, "[1"]}, "j")
    assert bad.invalid_examples == [(1, "character 2: expected a key in quotes"), (3, "character 3: the document ends too early")]
    assert "row 1: character 2" in bad.summary() and "secret" not in bad.summary()
    structs = pl.DataFrame({"s": [{"a": 1}], "n": [1]})
    for column, message in (
        ("s", 'column "s" is a Struct, not text with JSON. Write it as JSON first'),
        ("n", 'column "n" is Int64, not text'),
        ("x", 'column "x" is not in the data'),
    ):
        with pytest.raises(lolusom.LolusomError, match=message):
            lolusom.profile_json(structs, column)
    empty = lolusom.profile_json(pl.DataFrame({"j": []}, schema={"j": pl.String}), "j")
    assert (empty.rows, empty.paths, empty.kinds) == (0, [], []) and empty.to_polars().height == 0
