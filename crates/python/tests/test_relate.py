"""Tests for lolusom.relate, run against the built extension."""

import random

import polars as pl
import pyarrow as pa
import pytest

import lolusom


def pairs(result: lolusom.RelateResult) -> set[tuple[str, str]]:
    return {(a, b) for a, b, *_ in result.decides}


def test_a_key_decides_its_attributes_and_not_an_amount() -> None:
    table = pa.table({
        "order_id": [1, 2, 3, 4, 5, 6],
        "customer": ["c1", "c1", "c2", "c2", "c3", "c3"],
        "name": ["Ann", " ann", "Bob", "Bob", "Cy", "Cy"],
        "amount": [5.0, 7.0, 5.0, 9.0, 1.0, 2.0],
    })
    result = lolusom.relate(table)
    assert result.rows == 6
    assert result.unique == ["order_id"]
    assert ("customer", "name") in pairs(result)
    assert ("customer", "amount") not in pairs(result)
    assert not any(a == "order_id" for a, _ in pairs(result))
    # As written, ' ann' is another name than 'Ann'.
    assert ("customer", "name") not in pairs(lolusom.relate(table, normalize="none"))


def test_two_columns_that_are_a_key_together() -> None:
    result = lolusom.relate(pl.DataFrame({"country": ["uk", "uk", "fr", "fr"], "year": [2024, 2025, 2024, 2025]}))
    assert result.unique == []
    assert result.pair_keys == [("country", "year")]
    # A null is no part of a key.
    result = lolusom.relate(pl.DataFrame({"country": ["uk", "uk", "fr", None], "year": [2024, 2025, 2024, 2025]}))
    assert result.pair_keys == []


def test_columns_filled_on_the_same_rows() -> None:
    table = pa.table({
        "kind": ["tap", "refund"] * 50,
        "stop": ["s1", None] * 50,
        "zone": ["z1", ""] * 50,
        "reason": [None, "late"] * 50,
    })
    result = lolusom.relate(table)
    assert result.filled_groups == [(["stop", "zone"], 50), (["reason"], 50)]
    assert result.apart == [(0, 1)]


def test_the_same_answer_as_counting_it_plainly_on_any_number_of_threads() -> None:
    rng = random.Random(7)
    n = 3000
    base = [rng.randrange(40) for _ in range(n)]
    columns = {
        "a": [f"a{v}" for v in base],
        "b": [f"b{v // 4}" if rng.random() > 0.03 else "b99" for v in base],
        "c": [str(rng.randrange(5)) for _ in range(n)],
        "d": [f"d{v % 7}" if rng.random() > 0.5 else "" for v in base],
    }
    expected = {}
    for a, left in columns.items():
        for b, right in columns.items():
            if a == b:
                continue
            groups: dict[str, dict[str, int]] = {}
            for x, y in zip(left, right):
                if x and y:
                    groups.setdefault(x, {}).setdefault(y, 0)
                    groups[x][y] += 1
            rows = sum(sum(g.values()) for g in groups.values())
            repeated = sum(s for g in groups.values() if (s := sum(g.values())) >= 2)
            broken = sum(sum(g.values()) - max(g.values()) for g in groups.values())
            if repeated / rows >= 0.3 and broken / rows <= 0.05:
                expected[a, b] = (rows, repeated, broken)
    assert expected
    for threads in (1, 2, 8):
        result = lolusom.relate(pa.table(columns), threads=threads)
        assert {(a, b): (r, s, x) for a, b, r, s, x in result.decides} == expected


def test_the_decided_side_must_match_and_the_way_to_compare_must_be_known() -> None:
    table = pa.table({"a": ["1", "1"], "b": ["x", "y"]})
    with pytest.raises(lolusom.LolusomError, match="as many rows as the source: 1, not 2"):
        lolusom.relate(table, decided=pa.table({"a": ["1"], "b": ["x"]}))
    with pytest.raises(lolusom.LolusomError, match="in the same order"):
        lolusom.relate(table, decided=table.select(["b", "a"]))
    with pytest.raises(ValueError, match="'words' or 'none'"):
        lolusom.relate(table, normalize="loose")


def test_columns_as_lists_of_text() -> None:
    columns = {"id": ["1", "1", "2", "2"], "name": ["Ann", "Ann", None, "Bo"], "naïve": ["x", "y", "z", ""]}
    lists, arrow = lolusom.relate(columns), lolusom.relate(pa.table(columns))
    assert lists.decides == arrow.decides and lists.filled == arrow.filled == [4, 3, 3]
    assert lolusom.relate(columns, decided=columns).decides == arrow.decides
    with pytest.raises(TypeError, match='column "n" must be a list of text'):
        lolusom.relate({"n": [1, 2]})
    with pytest.raises(ValueError, match="has 1 values and the first column 2"):
        lolusom.relate({"a": ["1", "2"], "b": ["1"]})
    assert lolusom.relate({}).columns == []


def test_values_of_any_type_count_as_in_check_key() -> None:
    digests = [bytes([255, i, 254]) for i in range(6)]
    nested = [{"x": i} for i in range(6)]
    lists = [["a, b"], ["a", "b"], ["c"], [None], [""], ["d"]]
    table = pa.table({
        "bytes": pa.array(digests, pa.binary()),
        "fixed": pa.array(digests, pa.binary(3)),
        "struct": nested,
        "list": lists,
        "far": pa.array([2**31 - 1, 0, 1, 2, 3, 4], pa.date32()),
        "text": pa.array(list("abcdef"), pa.string_view()),
        "large": pa.array(list("abcdef"), pa.large_string()),
        "category": pa.array(list("abcdef")).dictionary_encode(),
    })
    result = lolusom.relate(table)
    assert result.distinct == result.filled == [6] * 8
    for name in table.column_names:
        assert (name in result.unique) is lolusom.check_key(table, name).is_key is True


def test_bytes_that_are_no_text_can_break_a_pair() -> None:
    table = pa.table({"id": list("111222"), "hash": [b"a", b"a", b"\xff", b"b", b"b", b"\xfe"]})
    assert lolusom.relate(table, normalize="none").decides == [("hash", "id", 6, 4, 0)]


def test_nan_is_empty_and_minus_zero_is_zero() -> None:
    nan = float("nan")
    for kind in (pa.float64(), pa.float32()):
        assert lolusom.relate(pa.table({"f": pa.array([0.0, -0.0, 1.0], kind)})).distinct == [2]
        table = pa.table({
            "country": ["u", "u", "f", "f"], "year": ["4", "5", "4", "5"], "v": pa.array([1.0, 2.0, float("inf"), nan], kind)
        })
        result = lolusom.relate(table)
        assert (result.filled, result.unique, result.pair_keys) == ([4, 4, 2], [], [("country", "year")])
    # In text it is a value like any other.
    assert lolusom.relate({"t": ["nan", "x"]}).filled == [2]


def test_lower_case_by_the_word() -> None:
    result = lolusom.relate({"k": ["1", "1", "2", "2"], "v": ["ΝΊΚΟΣ", "Νίκος", "b", "b"]})
    assert ("k", "v") in pairs(result)


def test_large_text_and_many_rows_in_one_batch() -> None:
    # 3 GB if each row were copied, over what 32 bits can count; here all rows share one text of 1 MB.
    big = pl.Series("t", ["x" * 1_000_000]).gather([0] * 3000).to_frame()
    assert lolusom.relate(big, normalize="none").distinct == [1]
    n = 20_001  # over the rows that are read at a time, and not a whole number of times that
    result = lolusom.relate(pa.table({"i": list(range(n)), "half": [i // 2 for i in range(n)], "o": [float(i % 7) for i in range(n)]}))
    assert result.unique == ["i"] and result.distinct == [n, 10_001, 7]


def test_shares_are_from_0_to_1() -> None:
    table = {"a": ["1", "1"], "b": ["x", "y"]}
    for name in ("max_broken", "min_support", "same_rows", "partly"):
        for wrong in (5, -0.1, float("nan")):
            with pytest.raises(ValueError, match=f"{name} is a share"):
                lolusom.relate(table, **{name: wrong})


def test_no_support_asked_for() -> None:
    table = {"a": ["1", "2", "3"], "b": ["x", "x", "y"]}
    assert lolusom.relate(table).decides == []
    assert ("a", "b", 3, 0, 0) in lolusom.relate(table, min_support=0).decides


def test_no_rows() -> None:
    result = lolusom.relate(pa.table({"a": pa.array([], pa.string())}))
    assert (result.rows, result.unique, result.decides) == (0, [], [])
