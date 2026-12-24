"""Names that differ only in capitals and signs, and versions that are not there."""

import itertools
import random

import pyarrow as pa
import pyarrow.csv
import pyarrow.parquet
import pytest
from deltalake import DeltaTable, write_deltalake

import lolusom

SOURCE = pa.table({"OrderID": [1, 2, 3], "Net Amount": [1.5, 2.5, 3.5], "Loaded": [1, 1, 1], "day": ["a", "b", "c"]})
TARGET = pa.table({"day": ["a", "b", "x"], "order_id": [1, 2, 4], "net_amount": [1.5, 9.5, 3.5], "extra": [0, 0, 0]})


def write(table, route, path):
    """Gives a function, as a reader can be read only once."""
    if route == "parquet":
        pa.parquet.write_table(table, path)
    elif route == "csv":
        pa.csv.write_csv(table, path)
    elif route in ("delta", "version"):
        write_deltalake(path, table)
    routes = {
        "reader": table.to_reader,
        "table": lambda: table,
        "version": lambda: lolusom.delta(path, version=0),
    }
    return routes.get(route, lambda: path)


ROUTES = ["parquet", "csv", "delta", "version", "reader", "table"]


@pytest.mark.parametrize("routes", list(itertools.product(ROUTES, ROUTES)), ids="-".join)
def test_the_same_result_as_with_a_map(routes, tmp_path) -> None:
    source = write(SOURCE, routes[0], str(tmp_path / f"source.{routes[0]}"))
    target = write(TARGET, routes[1], str(tmp_path / f"target.{routes[1]}"))

    def run(**options):
        result = lolusom.compare(source(), target(), key="OrderID", **options)
        changed = result.changed if "values" in options else []
        return result.summary(), result.only_source, result.only_target, list(map(repr, changed))

    for options in ({"values": True, "ignore": ["Loaded"]}, {"values": ["Net Amount"]}, {}):
        loose = run(loose_names=True, **options)
        assert loose == run(column_map={"OrderID": "order_id", "Net Amount": "net_amount"}, **options)
        assert loose[1:3] == (["3"], ["4"])
        assert len(loose[3]) == ("values" in options)


def test_schemas_with_loose_names() -> None:
    result = lolusom.compare_schemas(SOURCE, TARGET, loose_names=True)
    assert (result.only_source, result.only_target, result.same) == (["Loaded"], ["extra"], 3)
    assert lolusom.compare_schemas(SOURCE, TARGET, ignore=["Loaded"], loose_names=True).matches
    # They are strict without it.
    assert lolusom.compare_schemas(SOURCE, TARGET).same == 1


def test_which_name_goes_first() -> None:
    same = lambda *names: pa.table({name: [n] for n, name in enumerate(names)})
    schemas = lambda a, b, **o: lolusom.compare_schemas(a, b, loose_names=True, **o)
    # The very same name.
    result = schemas(same("id", "ID"), same("ID", "id"))
    assert result.matches and result.same == 2 and result.only_target == []
    result = schemas(same("OrderID"), same("order_id", "OrderID"))
    assert result.matches and result.only_target == ["order_id"]
    # One that is left over.
    result = schemas(same("id", "I_D"), same("id", "i d"))
    assert result.matches and result.same == 2
    # The one that is given.
    result = schemas(same("OrderID", "a"), same("order_id", "order-id", "A"), column_map={"OrderID": "order-id"})
    assert result.matches and result.only_target == ["order_id"]
    # No telling.
    for a, b in ((("OrderID",), ("order_id", "orderid")), (("Order_ID", "OrderID"), ("order_id",))):
        with pytest.raises(lolusom.LolusomError, match="no telling .*column_map"):
            schemas(same(*a), same(*b))
        with pytest.raises(lolusom.LolusomError, match="no telling .*column_map"):
            lolusom.compare(same(*a), same(*b), key=a[0], loose_names=True)
    # Of no matter, if they are not compared.
    a, b = same("k", "OrderID", "order_id", "v"), same("K", "ORDER ID", "x", "V")
    assert lolusom.compare(a, b, key="k", loose_names=True).source.keys == 1
    for options in ({"values": True, "ignore": ["OrderID", "order_id"]}, {"values": ["v"]}):
        assert lolusom.compare(a, b, key="k", loose_names=True, **options).changed_by_column == {"v": 0}
    assert schemas(a, b, ignore=["OrderID", "order_id"]).matches
    for options in ({"values": True, "ignore": ["OrderID"]}, {"values": ["order_id"]}, {"values": True}):
        with pytest.raises(lolusom.LolusomError, match="no telling"):
            lolusom.compare(a, b, key="k", loose_names=True, **options)
    assert schemas(a, b, ignore=["OrderID", "order_id"]).column_map == {"k": "K", "v": "V"}
    # A sign between two digits counts.
    result = schemas(same("col_1_2", "v 1.0", "zip2"), same("col_12", "V-1_0", "zip_2"))
    assert (result.only_source, result.only_target, result.same) == (["col_1_2"], ["col_12"], 2)
    result = lolusom.compare(SOURCE, TARGET, key="OrderID", loose_names=True)
    assert result.column_map == {"OrderID": "order_id"}
    # Names of only signs, and in other letters.
    result = schemas(same("#", "Größe", "Ä_B", "Straße"), same("%", "GRÖSSE", "äb", "STRAßE"))
    assert (result.only_source, result.only_target, result.same) == (["#"], ["%"], 3)


def test_a_name_that_is_not_there_at_all() -> None:
    with pytest.raises(lolusom.LolusomError, match="is not in the data"):
        lolusom.compare(SOURCE, pa.table({"nr": [1]}), key="OrderID", loose_names=True)
    with pytest.raises(ValueError, match="skip_equal_days"):
        lolusom.compare(SOURCE, TARGET, key="OrderID", date="day", skip_equal_days=True, loose_names=True)


def test_repairs_with_loose_names() -> None:
    repairs = lolusom.compare(
        SOURCE, TARGET, key="OrderID", values=True, ignore=["Loaded"], loose_names=True
    ).repairs()
    given = lolusom.compare(
        SOURCE, TARGET, key="OrderID", values=True, ignore=["Loaded"],
        column_map={"OrderID": "order_id", "Net Amount": "net_amount"},
    ).repairs()
    assert pa.table(repairs) == pa.table(given)


def test_a_version_that_is_not_there(tmp_path) -> None:
    path = str(tmp_path / "t")
    for n in range(3):
        write_deltalake(path, pa.table({"id": [n]}), mode="append")
    assert lolusom.profile(lolusom.delta(path, version=2)).columns[0].rows == 3
    for version in (3, 999):
        with pytest.raises(lolusom.LolusomError, match=f"there is no version {version}, the latest is 2$"):
            lolusom.profile(lolusom.delta(path, version=version))
    with pytest.raises(lolusom.LolusomError, match="there is no version 5 before the latest, which is 2$"):
        lolusom.profile(lolusom.delta(path, version=-5))
    with pytest.raises(lolusom.LolusomError, match="source: "):
        lolusom.profile(lolusom.delta(str(tmp_path / "none"), version=1))
    # Its log was cleaned up.
    DeltaTable(path).create_checkpoint()
    for version in (0, 1):
        (tmp_path / "t" / "_delta_log" / f"{version:020}.json").unlink()
    with pytest.raises(lolusom.LolusomError, match="no version 1 any more: .* The first is 2, the latest is 2$"):
        lolusom.profile(lolusom.delta(path, version=1))
    for back, version in ((1, 1), (2, 0)):
        text = rf"no version {version} \({back} before the latest\) any more: .* The first is 2, the latest is 2$"
        with pytest.raises(lolusom.LolusomError, match=text):
            lolusom.profile(lolusom.delta(path, version=-back))


def test_a_sharp_s_in_capitals() -> None:
    source, target = (pa.table({"id": [1], name: [2]}) for name in ("Größe", "GRÖẞE"))
    assert lolusom.compare(source, target, key="id", values=True, loose_names=True).column_map == {"Größe": "GRÖẞE"}


STYLES = [
    lambda words: "_".join(words),
    lambda words: "".join(word.capitalize() for word in words),
    lambda words: " ".join(words),
    lambda words: "-".join(words).upper(),
    lambda words: words[0] + "".join(word.title() for word in words[1:]),
    lambda words: f"[{'.'.join(words)}]",
]


def test_random_tables_in_another_style() -> None:
    rng = random.Random(18)
    words = ["order", "id", "net", "amount", "Größe", "date", "x1", "été"]
    for _ in range(300):
        names = {"".join(name): name for name in (rng.sample(words, rng.randrange(1, 4)) for _ in range(5))}
        ours, theirs = ([rng.choice(STYLES)(name) for name in names.values()] for _ in range(2))
        rows = rng.randrange(2, 30)
        source = [[rng.randrange(40) for _ in range(rows)] for _ in names]
        target = [column[rng.randrange(2) :] for column in source]
        target = [column[-min(map(len, target)) :] for column in target]
        order = rng.sample(range(len(names)), len(names))

        def run(columns, **options):
            sides = pa.table(source, names=ours), pa.table([target[i] for i in order], names=[columns[i] for i in order])
            result = lolusom.compare(*sides, key=ours[0], values=True, **options)
            return result.summary(), result.only_source, result.only_target, list(map(repr, result.changed))

        given = run(theirs, column_map=dict(zip(ours, theirs, strict=True)))
        assert run(theirs, loose_names=True) == given == run(ours), (ours, theirs)
