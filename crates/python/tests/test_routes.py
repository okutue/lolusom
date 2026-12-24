"""One awkward table through every kind of file and database: each has to give the same answers."""

import datetime as dt
import os
import random
from decimal import Decimal
from pathlib import Path

import deltalake
import lolusom
import polars as pl
import pyarrow as pa
import pyarrow.csv
import pyarrow.parquet as pq
import pytest

N = 300
UTC = dt.timezone.utc
ODD = ["a,b", 'say "hi"', "line\nbreak", "  spaces  ", "007", "1e5", "NaN", "null", "é日本😀", "'x'", "\\N", "#", "a\tb", ";"]
PARTS = ["x", "y z", "a=b", "a/b", "50%", "ü"]
OLD = [dt.date(year, 3, 4) for year in (1, 1582, 1899, 1969, 2262, 9999)]
FIRST = dt.datetime(2026, 1, 1)


def table() -> pa.Table:
    rng = random.Random(3)

    def column(kind, make, nulls=0.1):
        return pa.array([None if rng.random() < nulls else make(i) for i in range(N)], kind)

    return pa.table(
        {
            "id": pa.array([i * 7 + 1 for i in range(N)]),
            "small": column(pa.int32(), lambda i: rng.randint(-9, 9)),
            "big": column(pa.int64(), lambda i: (2**62 + rng.randrange(10**9)) * (-1) ** i),
            "price": column(pa.decimal128(12, 2), lambda i: Decimal(rng.randint(-(10**6), 10**6)).scaleb(-2)),
            "exact": column(pa.decimal128(30, 8), lambda i: Decimal(rng.randint(1, 10**25)).scaleb(-8)),
            "ratio": column(pa.float64(), lambda i: rng.random() * rng.choice([1, 1e-12, 1e15])),
            "flag": column(pa.bool_(), lambda i: rng.random() < 0.5),
            "name": column(pa.string(), lambda i: rng.choice(ODD) + (str(i) if i % 2 else "")),
            "code": column(pa.string(), lambda i: f"{i:05}", 0),
            "day": column(pa.date32(), lambda i: FIRST.date() + dt.timedelta(rng.randrange(20))),
            "old": column(pa.date32(), lambda i: rng.choice(OLD)),
            "at": column(pa.timestamp("us"), lambda i: FIRST + dt.timedelta(microseconds=rng.randrange(10**13))),
            "utc": column(
                pa.timestamp("us", "UTC"),
                lambda i: (FIRST + dt.timedelta(seconds=rng.randrange(10**7))).replace(tzinfo=UTC),
            ),
            "part": column(pa.string(), lambda i: rng.choice(PARTS), 0),
        }
    )


CHANGED = {
    "small": 77,
    "big": 5,
    "price": Decimal("0.01"),
    "exact": Decimal("0.00000001"),
    "ratio": 0.12345,
    "flag": None,
    "name": "other",
    "code": "0",
    "day": dt.date(2026, 2, 1),
    "old": dt.date(2000, 1, 1),
    "at": FIRST - dt.timedelta(microseconds=1),
    "utc": (FIRST - dt.timedelta(1)).replace(tzinfo=UTC),
    "part": "z",
}


def with_changes(table: pa.Table) -> tuple[pa.Table, dict[str, str]]:
    """Another value in each column, each on a row of its own. And which key has it."""
    keys = {}
    for i, (name, value) in enumerate(CHANGED.items()):
        values = table[name].to_pylist()
        row = next(row for row in range(i * 20, N) if values[row] is not None)
        values[row] = value
        keys[name] = str(table["id"][row])
        at = table.column_names.index(name)
        table = table.set_column(at, name, pa.array(values, table.schema.field(name).type))
    return table, keys


def in_parts(table: pa.Table, folder: Path, write, ending: str) -> Path:
    for start in range(0, N, 70):
        write(table.slice(start, 70), folder / f"{start:03}.{ending}")
    return folder


def write_csv(table: pa.Table, path: Path, **options) -> Path:
    pl.from_arrow(table).write_csv(path, **options)
    return path


def write_parquet(table: pa.Table, path: Path, **options) -> Path:
    pq.write_table(table, path, **options)
    return path


def write_delta(table: pa.Table, path: Path, **options) -> Path:
    deltalake.write_deltalake(str(path), table, **options)
    return path


def delta_with_a_past(table: pa.Table, path: Path) -> Path:
    write_delta(table.select(["id", "small"]).slice(0, 1), path)
    deltalake.DeltaTable(str(path)).delete()
    write_delta(table.slice(0, 200), path, mode="append", schema_mode="merge")
    deltalake.DeltaTable(str(path)).delete("id > 700")
    write_delta(table.slice(100), path, mode="append")
    deltalake.DeltaTable(str(path)).optimize.compact()
    return path


def hive(table: pa.Table, path: Path) -> Path:
    pq.write_to_dataset(table, path, partition_cols=["part"])
    return path


def arrow_csv(table: pa.Table, path: Path) -> Path:
    pyarrow.csv.write_csv(table, path)
    return path


ROUTES = {
    "polars": lambda t, p: pl.from_arrow(t),
    "chunks": lambda t, p: pa.concat_tables([t.slice(i, 33) for i in range(0, N, 33)]),
    "parquet": lambda t, p: write_parquet(t, p / "t.parquet"),
    "parquet v2 pages": lambda t, p: write_parquet(t, p / "t.parquet", data_page_version="2.0", row_group_size=13),
    "parquet int96": lambda t, p: write_parquet(t, p / "t.parquet", use_deprecated_int96_timestamps=True),
    "parquet plain": lambda t, p: write_parquet(t, p / "t.parquet", use_dictionary=False, compression="gzip"),
    "parquet folder": lambda t, p: in_parts(t, p, write_parquet, "parquet"),
    "parquet partitions": hive,
    "csv": lambda t, p: write_csv(t, p / "t.csv"),
    "csv by arrow": lambda t, p: arrow_csv(t, p / "t.csv"),
    "csv all in quotes": lambda t, p: write_csv(t, p / "t.csv", quote_style="always"),
    "csv from Windows": lambda t, p: write_csv(t, p / "t.csv", include_bom=True, line_terminator="\r\n"),
    "csv folder": lambda t, p: in_parts(t, p, write_csv, "csv"),
    "delta": lambda t, p: write_delta(t, p / "t"),
    "delta partitions": lambda t, p: write_delta(t, p / "t", partition_by=["day", "part"]),
    "delta with a past": lambda t, p: delta_with_a_past(t, p / "t"),
}

SQL_TYPES = {
    "SQLSERVER": "bigint, int, bigint, decimal(12, 2), decimal(30, 8), float, bit, nvarchar(100), varchar(5), date, date,"
    " datetime2(6), datetimeoffset(6), nvarchar(10)",
    "POSTGRES": "bigint, int, bigint, numeric(12, 2), numeric(30, 8), float8, boolean, text, varchar(5), date, date,"
    " timestamp, timestamptz, text",
}


def database(which: str):
    def route(table: pa.Table, folder: Path) -> lolusom.SqlQuery:
        connect = os.environ.get(f"LOLUSOM_TEST_{which}", "")
        if not connect:
            pytest.skip(f"LOLUSOM_TEST_{which} is not set")
        pyodbc = pytest.importorskip("pyodbc")
        kinds = SQL_TYPES[which].replace(", 2)", ";2)").replace(", 8)", ";8)").split(", ")
        kinds = [kind.replace(";", ", ") for kind in kinds]
        columns = ", ".join(f'"{name}" {kind}' for name, kind in zip(table.column_names, kinds, strict=True))
        # Without a CAST, a driver can cut a time down to whole seconds.
        values = ", ".join(f"CAST(? AS {kind})" for kind in kinds)
        name = f"lolusom_{folder.name}".replace("-", "_").lower()
        connection = pyodbc.connect(connect, autocommit=True)
        connection.execute(f"DROP TABLE IF EXISTS {name}")
        connection.execute(f"CREATE TABLE {name} ({columns})")
        for row in table.to_pylist():
            texts = [v.isoformat(sep=" ") if isinstance(v, dt.datetime) else v for v in row.values()]
            connection.execute(f"INSERT INTO {name} VALUES ({values})", texts)
        connection.close()
        return lolusom.sql(f"SELECT * FROM {name}", connect)

    return route


ROUTES |= {which: database(which) for which in SQL_TYPES}


@pytest.fixture
def drop_tables():
    yield
    for which in SQL_TYPES:
        if connect := os.environ.get(f"LOLUSOM_TEST_{which}", ""):
            connection = pytest.importorskip("pyodbc").connect(connect, autocommit=True)
            for name in ("lolusom_same", "lolusom_changed"):
                connection.execute(f"DROP TABLE IF EXISTS {name}")
            connection.close()


@pytest.mark.parametrize("route", ROUTES)
def test_every_route_gives_the_same_answers(route: str, tmp_path: Path, drop_tables) -> None:
    folders = [tmp_path / name for name in ("same", "changed")]
    for folder in folders:
        folder.mkdir()
    before = table()
    after, keys = with_changes(before)
    same = ROUTES[route](before, folders[0])

    result = lolusom.compare(before, same, key="id", values=True)
    assert result.matches, result.summary()
    assert lolusom.check_key(same, "id").is_key
    ours, theirs = (lolusom.profile(source, top=50) for source in (before, same))
    for name in before.column_names:
        a, b = ours[name], theirs[name]
        assert (a.nulls, a.distinct, a.unique) == (b.nulls, b.distinct, b.unique), name
        if name != "utc":  # Which a CSV file has as a time without a zone.
            assert (a.min, a.max) == (b.min, b.max), name
    assert lolusom.compare_profiles(ours, theirs).changes == []

    other = ROUTES[route](after.slice(0, N - 1), folders[1])
    result = lolusom.compare(before, other, key="id", values=True)
    assert result.changed_by_column == {**{n: 0 for n in result.changed_by_column}, **{n: 1 for n in keys}}
    assert {next(iter(row.values)): row.key for row in result.changed} == keys
    assert (len(result.only_source), len(result.only_target)) == (1, 0)


def test_files_of_a_folder_with_other_types(tmp_path: Path) -> None:
    """Each value as it was written, or an error: never one that lost something."""
    kinds = {
        pa.int32(): [5, 2**31 - 1],
        pa.int64(): [5, 2**53 + 1],
        pa.float32(): [0.5],
        pa.float64(): [0.5, 0.12345, 1e300, float("nan")],
        pa.decimal128(5, 2): [Decimal("1.25"), Decimal("999.99")],
        pa.decimal128(12, 4): [Decimal("1.2345"), Decimal("99999999.1234")],
        pa.timestamp("s"): [dt.datetime(9999, 1, 1)],
        pa.timestamp("us"): [dt.datetime(2026, 1, 1, 0, 0, 0, 1)],
        pa.timestamp("ns"): [dt.datetime(2026, 1, 1, 0, 0, 0, 1)],
    }
    read = 0
    for first, values in kinds.items():
        for other, them in kinds.items():
            for value in them:
                write_parquet(pa.table({"id": [1], "v": pa.array(values[:1], first)}), tmp_path / "a.parquet")
                wanted = pa.table({"id": [2], "v": pa.array([value], other)})
                write_parquet(wanted, tmp_path / "b.parquet")
                try:
                    result = lolusom.compare(tmp_path, wanted, key="id", values=True)
                except lolusom.LolusomError as error:
                    assert first != other and "v is " in str(error)
                    continue
                assert (result.both, result.changed_count) == (1, 0), (first, other, value)
                read += 1
    assert read > 40
