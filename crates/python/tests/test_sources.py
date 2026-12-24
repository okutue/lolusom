"""Folders, Delta tables and cloud storage, through lolusom.compare and lolusom.profile.

The S3 tests talk to moto, a fake S3 server running on this machine. Nothing leaves it.
"""

from collections.abc import Iterator
from pathlib import Path

import boto3
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake
from moto.server import ThreadedMotoServer

import lolusom

DATA = Path(__file__).parents[3] / "examples" / "data"
BUCKET = "lolusom-test"


def check_sample_result(result: lolusom.CompareResult) -> None:
    assert result.only_source == ["C001", "C004"]
    assert result.only_target == ["C006", "C007"]
    assert result.both == 3


def test_csv_against_delta() -> None:
    check_sample_result(lolusom.compare(DATA / "source.csv", DATA / "target_delta"))


def test_partitioned_delta_table_after_a_delete(tmp_path: Path) -> None:
    table = tmp_path / "orders"
    frame = pl.DataFrame({"id": [1, 2, 3, 4], "day": ["mon", "mon", "tue", "tue"]})
    write_deltalake(table, frame, partition_by=["day"])
    DeltaTable(table).delete("id = 4")

    result = lolusom.profile(table)
    assert result.rows == 3
    assert result["id"].max == "3"
    # Partition values are in folder names, not in the files, and must still show up.
    assert result["day"].top == [("mon", 2), ("tue", 1)]


def test_times_match_between_csv_and_delta(tmp_path: Path) -> None:
    # Delta keeps the time zone; the CSV file has the same times without one.
    times = ["2026-01-04 23:30:00", "2026-01-05 10:00:00"]
    (tmp_path / "events.csv").write_text("sensor,at\n" + "".join(f"s1,{t}\n" for t in times))
    at = pl.Series("at", times).str.to_datetime(time_unit="us", time_zone="UTC")
    write_deltalake(tmp_path / "events", pl.DataFrame({"sensor": ["s1", "s1"], "at": at}))

    result = lolusom.compare(
        tmp_path / "events.csv", tmp_path / "events", key=["sensor", "at"], date="at"
    )
    assert (result.only_source, result.only_target, result.both) == ([], [], 2)
    assert result.moved == 0


@pytest.fixture(scope="module")
def s3() -> Iterator[dict[str, str]]:
    """A fake S3 with the sample files in it. Yields the storage options to reach it."""
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    host, port = server.get_host_and_port()
    endpoint = f"http://{host}:{port}"
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    client.create_bucket(Bucket=BUCKET)
    for path in DATA.rglob("*"):
        if path.is_file():
            client.upload_file(str(path), BUCKET, f"in/{path.relative_to(DATA).as_posix()}")
    for name in ("one", "two"):
        client.upload_file(str(DATA / "target.parquet"), BUCKET, f"parts/{name}.parquet")
    yield {
        "aws_endpoint": endpoint,
        "aws_allow_http": "true",
        "aws_region": "us-east-1",
        "aws_access_key_id": "test",
        "aws_secret_access_key": "test",
    }
    server.stop()


@pytest.mark.parametrize("target", ["target.csv", "target.parquet", "target_delta"])
def test_s3_target(s3: dict[str, str], target: str) -> None:
    url = f"s3://{BUCKET}/in/{target}"
    check_sample_result(lolusom.compare(DATA / "source.csv", url, storage_options=s3))


def test_s3_delta_versions(s3: dict[str, str], tmp_path: Path) -> None:
    for n in (1, 2):
        write_deltalake(tmp_path / "t", pa.table({"id": [n]}), mode="append")
    client = boto3.client(
        "s3",
        endpoint_url=s3["aws_endpoint"],
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    for path in tmp_path.rglob("*"):
        if path.is_file():
            client.upload_file(str(path), BUCKET, path.relative_to(tmp_path).as_posix())
    url = f"s3://{BUCKET}/t"
    result = lolusom.compare(lolusom.delta(url, -1), url, "id", values=False, storage_options=s3)
    assert (result.both, result.only_target) == (1, ["2"])


def test_s3_folder(s3: dict[str, str]) -> None:
    result = lolusom.profile(f"s3://{BUCKET}/parts/", storage_options=s3)
    assert result.rows == 10
    assert result["customer_id"].distinct == 5


def test_s3_settings_from_environment(s3: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in s3.items():
        monkeypatch.setenv(name.upper(), value)
    check_sample_result(lolusom.compare(DATA / "source.csv", f"s3://{BUCKET}/in/target.csv"))

    # Options win over the environment.
    monkeypatch.setenv("AWS_ENDPOINT", "http://127.0.0.1:1")
    result = lolusom.compare(
        DATA / "source.csv", f"s3://{BUCKET}/in/target.csv", storage_options=s3
    )
    check_sample_result(result)


def test_s3_nothing_there(s3: dict[str, str]) -> None:
    with pytest.raises(lolusom.LolusomError, match="no .csv or .parquet files"):
        lolusom.profile(f"s3://{BUCKET}/nope.csv", storage_options=s3)


@pytest.mark.parametrize("kind", ["parquet", "csv"])
def test_folder_with_columns_in_another_order(tmp_path: Path, kind: str) -> None:
    first = pl.DataFrame({"id": [1, 2], "a": ["x", "y"], "b": ["p", "q"]})
    second = pl.DataFrame({"b": ["r"], "id": [3], "a": ["z"]})
    getattr(first, f"write_{kind}")(tmp_path / f"1.{kind}")
    getattr(second, f"write_{kind}")(tmp_path / f"2.{kind}")
    whole = pl.concat([first, second.select(first.columns)])
    lolusom.compare(tmp_path, whole, key="id", values=True).assert_match()
    assert lolusom.check_key(tmp_path, ["a", "b"]).keys == 3
    assert [c.name for c in lolusom.profile(tmp_path).columns] == ["id", "a", "b"]


def test_folder_with_other_columns_says_which(tmp_path: Path) -> None:
    pl.DataFrame({"id": [1], "a": ["x"], "n": [1]}).write_parquet(tmp_path / "1.parquet")
    pl.DataFrame({"b": ["r"], "n": ["1"], "id": [3]}).write_parquet(tmp_path / "2.parquet")
    with pytest.raises(lolusom.LolusomError, match=r"2\.parquet has .*does not have a; it also has b"):
        lolusom.profile(tmp_path)
    pl.DataFrame({"a": ["r"], "n": ["1"], "id": [3]}).write_parquet(tmp_path / "2.parquet")
    with pytest.raises(lolusom.LolusomError, match=r"2\.parquet has .*n is .*, not Int64"):
        lolusom.profile(tmp_path)


def test_pandas_before_it_exported_arrow(monkeypatch) -> None:
    frame = pd.DataFrame({"id": [1, 2, 2], "t": ["a", None, "b"]})
    expected = lolusom.profile(frame).to_polars()
    monkeypatch.delattr(pd.DataFrame, "__arrow_c_stream__")
    assert lolusom.profile(frame).to_polars().equals(expected)
    assert lolusom.check_key(frame, "id").duplicates == 1
    assert lolusom.compare(frame[:2], frame[:1], key="id").only_source == ["2"]


def test_other_objects_get_a_clear_error() -> None:
    spark = type("DataFrame", (), {"__module__": "pyspark.sql.connect.dataframe"})
    with pytest.raises(TypeError, match=r"target: a Spark DataFrame .*toArrow"):
        lolusom.compare(pd.DataFrame({"id": [1]}), spark(), key="id")
    with pytest.raises(TypeError, match=r"source: expected a path.*not builtins\.int"):
        lolusom.profile(5)


def test_s3_csv_folder_with_a_new_column(s3: dict[str, str]) -> None:
    client = boto3.client(
        "s3",
        endpoint_url=s3["aws_endpoint"],
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    for day, text in {"01": "id,a\n1,x\n", "02": "id,a,price\n2,y,1.5\n"}.items():
        client.put_object(Bucket=BUCKET, Key=f"grown/day={day}/x.csv", Body=text.encode())
    table = pl.DataFrame({"id": [1, 2], "a": ["x", "y"], "price": [None, 1.5], "day": ["01", "02"]})
    options = {"key": "id", "values": True, "storage_options": s3}
    assert lolusom.compare(f"s3://{BUCKET}/grown", table, **options).matches
    client.put_object(Bucket=BUCKET, Key="grown/day=03/x.csv", Body=b"id,b\n3,z\n")
    with pytest.raises(lolusom.LolusomError, match="does not have a; it also has b"):
        lolusom.compare(f"s3://{BUCKET}/grown", table, **options)


def test_s3_parquet_folder_with_a_new_column(s3: dict[str, str], tmp_path: Path) -> None:
    client = boto3.client(
        "s3",
        endpoint_url=s3["aws_endpoint"],
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )

    def upload(day: str, table: pl.DataFrame) -> None:
        table.write_parquet(tmp_path / "x.parquet")
        client.upload_file(str(tmp_path / "x.parquet"), BUCKET, f"grown_parquet/day={day}/x.parquet")

    upload("01", pl.DataFrame({"id": [1], "a": ["x"]}))
    upload("02", pl.DataFrame({"id": [2], "a": ["y"], "price": [1.5]}))
    url = f"s3://{BUCKET}/grown_parquet"
    table = pl.DataFrame({"id": [1, 2], "a": ["x", "y"], "price": [None, 1.5], "day": ["01", "02"]})
    options = {"key": "id", "values": True, "storage_options": s3}
    assert lolusom.compare(url, table, **options).matches
    upload("03", pl.DataFrame({"id": [3], "b": ["z"]}))
    with pytest.raises(lolusom.LolusomError, match="does not have a.*; it also has b"):
        lolusom.compare(url, table, **options)


def write_all(folder: Path, *tables: pl.DataFrame) -> Path:
    folder.mkdir()
    for i, table in enumerate(tables):
        table.write_parquet(folder / f"{i}.parquet")
    return folder


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0), (1, 0, 2)])
def test_parquet_folder_with_new_columns(tmp_path: Path, order: tuple[int, ...]) -> None:
    """Whichever file comes first, a file without a column has no values in it."""
    tables = [
        pl.DataFrame({"id": [1, 2], "a": ["x", "y"]}),
        pl.DataFrame({"id": [3], "a": ["z"], "price": [1.5]}),
        pl.DataFrame({"new": [[1, 2]], "price": [2.5], "id": [4], "a": [None]}, schema_overrides={"a": pl.String}),
    ]
    folder = write_all(tmp_path / "t", *(tables[i] for i in order))
    whole = pl.concat(tables, how="diagonal")
    flat = whole.drop("new")
    result = lolusom.compare(folder, flat, key="id", values=True, ignore=["new"])
    assert (result.both, result.changed_count, result.matches) == (4, 0, True)
    wrong = flat.with_columns(price=pl.lit(0.0))
    assert lolusom.compare(folder, wrong, key="id", values=True, ignore=["new"]).changed_count == 4
    profile = lolusom.profile(folder)
    assert (profile.rows, profile["price"].nulls, profile["new"].nulls) == (4, 2, 3)
    assert lolusom.compare_schemas(folder, whole).matches
    assert lolusom.check_key(folder, "id").is_key
    assert not lolusom.check_key(folder, ["id", "price"]).is_key


def test_parquet_folder_with_a_new_column_of_other_types(tmp_path: Path) -> None:
    old = pl.DataFrame({"id": [1]})
    empty = pl.DataFrame({"id": [2], "n": [None]})
    small = pl.DataFrame({"id": [3], "n": [7]}, schema={"id": pl.Int64, "n": pl.Int32})
    large = pl.DataFrame({"id": [4], "n": [2**40]})
    whole = pl.DataFrame({"id": [1, 2, 3], "n": [None, None, 7]})
    folder = write_all(tmp_path / "a", old, empty, small)
    lolusom.compare(folder, whole, key="id", values=True).assert_match()
    folder = write_all(tmp_path / "b", old, small, large)
    with pytest.raises(lolusom.LolusomError, match="n is Int64 in one file"):
        lolusom.compare(folder, whole, key="id", values=True)


def test_parquet_folder_with_a_renamed_column(tmp_path: Path) -> None:
    first = pl.DataFrame({"id": [1], "price": [1.5], "a": ["x"]})
    folder = write_all(tmp_path / "t", first, first.rename({"price": "cost"}))
    with pytest.raises(lolusom.LolusomError, match="does not have price; it also has cost"):
        lolusom.profile(folder)
    with pytest.raises(lolusom.LolusomError, match="does not have price; it also has cost"):
        lolusom.compare(folder, first, key="id", values=True)


def test_parquet_folder_with_a_broken_file_says_which(tmp_path: Path) -> None:
    folder = write_all(tmp_path / "t", pl.DataFrame({"id": [1]}), pl.DataFrame({"id": [2]}))
    (folder / "1.parquet").write_bytes(b"not a table")
    with pytest.raises(lolusom.LolusomError, match=r"1\.parquet"):
        lolusom.profile(folder)
