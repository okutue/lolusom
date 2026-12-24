"""Data that once gave a wrong answer without an error."""

import datetime as dt
import json
import random
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import lolusom


def same(a, b, type_a=None, type_b=None, **options) -> bool:
    """Whether two columns of values count as equal."""
    source = pa.table({"id": range(len(a)), "v": pa.array(a, type_a)})
    target = pa.table({"id": range(len(b)), "v": pa.array(b, type_b or type_a)})
    return lolusom.compare(source, target, key="id", values=True, **options).matches


@pytest.mark.parametrize("kind", [pa.binary(), pa.large_binary(), pa.binary_view(), pa.binary(2)])
def test_bytes(kind) -> None:
    assert not same([b"\xff\x00"], [b"\xfe\x01"], kind)
    assert not same([b"\xff\x00"], [None], kind)
    assert same([b"\xff\x00"], [b"\xff\x00"], kind, pa.binary())
    keys = pa.table({"k": pa.array([b"\xff\x00", b"\xfe\x01"], kind)})
    result = lolusom.compare(keys, keys, key="k")
    assert (result.both, result.source.empty) == (2, 0)
    assert lolusom.check_key(keys, "k").is_key


def test_lists_and_structs() -> None:
    texts = pa.list_(pa.string())
    assert not same([["a, b"]], [["a", "b"]], texts)
    assert not same([[None]], [[""]], texts)
    assert same([["a", "b"], None, []], [["a", "b"], None, []], texts, pa.large_list(pa.string()))
    assert same([[1, 2]], [[1.0, 2.0]], pa.list_(pa.int64()), pa.list_(pa.float64()))
    assert not same([{"a": "1, b: 2", "b": "3"}], [{"a": "1", "b": "2, b: 3"}])
    column = lolusom.profile(pa.table({"x": [["a", "b"], ["a, b"]]}), exact_distinct=True)["x"]
    assert (column.distinct, column.unique) == (2, True)


def test_tolerance() -> None:
    inf = float("inf")
    assert not same([inf], [1.0], tolerance=0.01)
    assert not same([inf], [-inf], tolerance=0.01)
    assert same([inf], [inf], tolerance=0.01)
    assert not same([1234567890123456789], [1234567890123457000], tolerance=0.01)
    assert not same([10**16], [10**16 + 8], tolerance=0.01)
    assert not same([Decimal("12345678901234567890.00")], [Decimal("12345678901234567000.00")], tolerance=0.01)
    assert same([Decimal("1.00")], [Decimal("1.01")], tolerance=0.01)
    assert same([1.00], [1.01], tolerance=0.01)
    assert not same([Decimal("1.00")], [Decimal("1.02")], tolerance=0.01)
    assert same([5], [7], tolerance=2)
    coded = pa.table({"id": [0], "v": pa.array([1.0]).dictionary_encode()})
    assert lolusom.compare(coded, pa.table({"id": [0], "v": [1.001]}), key="id", values=True, tolerance={"v": 0.01}).matches


def test_digits_lost_in_floating_point() -> None:
    assert not same([16777217], [16777216.0], pa.int64(), pa.float32())
    assert not same([9007199254740993], [9007199254740992.0], pa.int64(), pa.float64())
    assert same([2**60, 5, 2**24], [2.0**60, 5.0, 2.0**24], pa.int64(), pa.float64())
    assert same([Decimal("0.10")], [0.1])


def test_booleans_are_only_one_and_zero() -> None:
    assert same([True, False], [1, 0], pa.bool_(), pa.int64())
    assert not same([True], [5], pa.bool_(), pa.int64())


def test_times_outside_the_calendar() -> None:
    assert not same([2**63 - 1], [2**63 - 2], pa.timestamp("us"))
    assert not same([2**31 - 1], [5], pa.date32())
    assert same([2**63 - 1], [2**63 - 1], pa.timestamp("us"))


def test_two_columns_with_one_name(tmp_path) -> None:
    def table(*values):
        return pa.Table.from_arrays([pa.array([v]) for v in values], names=["id", "a", "a"][: len(values)])

    for source, target in [(table(1, 5, 5), table(1, 5, 9)), (table(1, 5), table(1, 5, 9))]:
        with pytest.raises(lolusom.LolusomError, match='two columns have the name "a"'):
            lolusom.compare(source, target, key="id", values=True)
        assert lolusom.compare(source, target, key="id").matches
    with pytest.raises(lolusom.LolusomError, match="given twice"):
        lolusom.compare(table(1, 5), table(1, 5), key=["id", "id"])
    twice = lolusom.profile(table(1, 5, 9))
    assert not lolusom.compare_profiles(twice, twice).changes


def test_rows_on_another_day() -> None:
    source = pl.DataFrame({"id": [1], "d": [dt.date(2026, 1, 2)], "v": [1]})
    target = source.with_columns(d=dt.date(2026, 1, 5))
    result = lolusom.compare(source, target, key="id", date="d", values=["v"])
    assert not result.matches and result.moved == 1
    # Not if the day is left out on purpose.
    assert lolusom.compare(source, target, key="id", date="d", values=True, ignore="d").matches
    # A window has the rows of either side.
    day = {"since": "2026-01-05", "until": "2026-01-05"}
    result = lolusom.compare(source, target, key="id", date="d", values=True, **day)
    assert not result.matches
    assert result.repairs().days == [dt.date(2026, 1, 2), dt.date(2026, 1, 5)]
    nothing = lolusom.compare(source, target, key="id", date="d", values=True, since="2027-01-01")
    assert not nothing.matches and "nothing was compared" in nothing.summary()
    undated = source.with_columns(d=pl.lit(None, pl.Date))
    result = lolusom.compare(undated, target, key="id", date="d", values=True)
    assert result.repairs().days == [dt.date(2026, 1, 5), None]


def test_days_to_load_again_are_in_the_time_zone() -> None:
    zone = pa.timestamp("us", "Asia/Tokyo")

    def table(day):
        # Early in the morning in Tokyo, which is the day before in UTC.
        time = dt.datetime(2026, 1, day - 1, 20, tzinfo=dt.timezone.utc)
        return pa.table({"id": [1], "d": pa.array([time], zone)})

    result = lolusom.compare(table(2), table(10), key="id", date="d", values=True)
    assert result.repairs().days == [dt.date(2026, 1, 2), dt.date(2026, 1, 10)]


def test_decimals_and_large_numbers_as_keys() -> None:
    whole = pa.table({"id": pa.array([1, 10**16])})
    decimals = pa.table({"id": pa.array([Decimal("1.00"), Decimal(10**16)], pa.decimal128(20, 2))})
    floats = pa.table({"id": [1.0, 1e16]})
    assert lolusom.compare(whole, decimals).matches
    assert lolusom.compare(whole, floats).matches


def test_column_map_and_ignore() -> None:
    table = pa.table({"id": [1], "a": [1], "b": [2]})
    with pytest.raises(ValueError, match="two columns"):
        lolusom.compare(table, table, key="id", values=True, column_map={"a": "b", "b": "b"})
    other = pa.table({"id": [1], "a": [5], "b": [2]})
    assert lolusom.compare(table, other, key="id", values=["a", "b"], ignore="a").matches


def test_schemas_of_lists_and_structs(tmp_path) -> None:
    table = pl.DataFrame({"tags": [["a"]], "s": [{"x": 1}]})
    table.write_parquet(tmp_path / "a.parquet")
    table.write_delta(tmp_path / "t")
    assert lolusom.compare_schemas(tmp_path / "a.parquet", tmp_path / "t").matches


def test_polars_column_of_only_nulls() -> None:
    table = pl.DataFrame({"id": [1, 2], "x": [None, None]})
    assert lolusom.profile(table)["x"].nulls == 2
    assert lolusom.compare(table, table, key="id", values=True).matches


def csv(folder, name, text) -> str:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    return str(path)


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ("007", "7"),
        ("12345678901234567.89", "12345678901234567.12"),
        ("1.0E400", "2.0E999"),
        ("12E3", "120E2"),
        ("9007199254740993", "9007199254740992"),
    ],
)
def test_csv_keeps_what_is_written(tmp_path, ours, theirs) -> None:
    a = csv(tmp_path, "a.csv", f"k,v\n1,{ours}\n2,1.5\n")
    b = csv(tmp_path, "b.csv", f"k,v\n1,{theirs}\n2,1.5\n")
    assert not lolusom.compare(a, b, key="k", values=True).matches
    assert lolusom.compare(a, a, key="k", values=True).matches
    both = csv(tmp_path, "both.csv", f"k\n{ours}\n{theirs}\n1.5\n")
    assert lolusom.check_key(both, "k").is_key


def test_csv_that_is_not_right(tmp_path) -> None:
    for text, why in [
        ('id,n\n1,"Smith\n2,Jones\n', "opens on line 2 is not closed"),
        ("a;b\n1;2\n", "semicolons"),
        ("<!DOCTYPE html>\n<html>\n", "web page"),
        ("id\n1\n".encode("utf-16"), "UTF-16"),
        ("id,n\n1,caf\xe9\n".encode("latin-1"), "line 2 has bytes that are not UTF-8"),
        ("a,b\n1,2,3\n", "line 2 has 3 values"),
    ]:
        with pytest.raises(lolusom.LolusomError, match=why):
            lolusom.profile(csv(tmp_path, "a.csv", text))
    odd = lolusom.profile(csv(tmp_path, "a.csv", "d\n2026-01-31\n2026-02-30\n"))["d"]
    assert (odd.data_type, odd.distinct) == ("Utf8", 2)


def test_csv_folder_has_one_type_for_a_column(tmp_path) -> None:
    csv(tmp_path, "f/a.csv", "id,z,n\n1,,1\n")
    csv(tmp_path, "f/b.csv", "id,z,n\nA2,7,2.5\n")
    csv(tmp_path, "f/c.csv", "id,z,n\n")
    result = lolusom.profile(tmp_path / "f")
    assert result.rows == 2
    assert [result[c].data_type for c in ("id", "z", "n")] == ["Utf8", "Int64", "Float64"]


def test_columns_in_folder_names(tmp_path) -> None:
    for day in ("2026-01-01", "2026-01-02"):
        folder = tmp_path / "h" / f"day={day}" / "city=New%20York"
        folder.mkdir(parents=True)
        pq.write_table(pa.table({"id": [1]}), folder / "x.parquet")
    result = lolusom.profile(tmp_path / "h")
    assert (result["day"].data_type, result["day"].distinct) == ("Date32", 2)
    assert result["city"].min == "New York"
    parts = lolusom.compare(tmp_path / "h", tmp_path / "h", key=["id", "day"], date="day")
    assert (parts.both, len(parts.by_day)) == (2, 2)


def test_folders_of_dates_against_their_table(tmp_path) -> None:
    def land(name, day):
        folder = tmp_path / name / "year=2026" / "month=01" / f"day={day:02}"
        folder.mkdir(parents=True)
        pq.write_table(pa.table({"id": [day], "v": [day * 2]}), folder / "x.parquet")
        return tmp_path / name

    # Each load has the same types, whatever its day.
    loads = [lolusom.profile(land(f"load{day}", day)) for day in (4, 9, 10, 23)]
    assert {load["day"].data_type for load in loads} == {"Utf8"}
    assert all(c.what != "type" for c in lolusom.compare_profiles(loads[1], loads[2]).changes)

    # The table need not have what only the names of folders say.
    folder, table = land("all", 4), pl.DataFrame({"id": [4], "v": [8]})
    result = lolusom.compare(folder, table, key="id", values=True)
    assert result.matches and result.columns_only_source == ["year", "month", "day"]
    assert "names of the source's folders: year, month, day" in result.summary()
    schemas = lolusom.compare_schemas(folder, table)
    assert schemas.matches and schemas.only_source == ["year", "month", "day"]
    with pytest.raises(lolusom.MismatchError, match="year, month, day"):
        schemas.assert_match(strict=True)
    # But a column of the data itself has to be there, and one that both have has to be right.
    assert not lolusom.compare(folder, table.drop("v").with_columns(w=1, year=2026), key="id", values=True).matches
    assert not lolusom.compare(folder, table.with_columns(day=5), key="id", values=True).matches
    assert lolusom.compare(folder, table.with_columns(day=4), key="id", values=True).matches


def test_folder_with_data_that_would_be_left_out(tmp_path) -> None:
    csv(tmp_path, "a/a.csv", "id\n1\n")
    csv(tmp_path, "a/b.csv.gz", b"\x1f\x8b")
    with pytest.raises(lolusom.LolusomError, match="compressed"):
        lolusom.profile(tmp_path / "a")
    (tmp_path / "lake").mkdir()
    pl.DataFrame({"id": [1]}).write_delta(tmp_path / "lake" / "t1")
    with pytest.raises(lolusom.LolusomError, match="Delta table inside"):
        lolusom.profile(tmp_path / "lake")


def test_damaged_parquet_file(tmp_path) -> None:
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"a": range(200_000), "b": range(200_000)}), path, compression="none")
    data = bytearray(path.read_bytes())
    columns = pq.ParquetFile(path).metadata.row_group(0)
    for i in range(2):
        column = columns.column(i)
        start = column.dictionary_page_offset or column.data_page_offset
        data[start : start + 4] = b"\xff\xff\xff\xff"
    path.write_bytes(bytes(data))
    with pytest.raises(lolusom.LolusomError):
        lolusom.profile(path)


def test_a_damaged_file_gives_an_error_that_can_be_caught(tmp_path) -> None:
    """The library that reads Parquet panics on some, which `except Exception` would not catch."""
    rng = random.Random(3)
    table = pa.table({"id": range(300), "name": [f"name {i % 37}" for i in range(300)], "x": [[1.0]] * 300})
    path = tmp_path / "a.parquet"
    errors = 0
    for compression in ("snappy", "none"):
        pq.write_table(table, path, compression=compression)
        whole = path.read_bytes()
        for _ in range(700):
            data = bytearray(whole)
            for _ in range(rng.choice([1, 2, 5, 20])):
                data[rng.randrange(len(data) - 1500, len(data))] = rng.choice([0, 255, 127, 128, rng.randrange(256)])
            path.write_bytes(data)
            for read in (lambda: lolusom.profile(path), lambda: lolusom.compare(path, table, "id")):
                try:
                    read()
                except (lolusom.LolusomError, OSError, ValueError):
                    errors += 1
    assert errors > 500


@pytest.fixture
def server():
    """Answers each path with what is in `pages`: text, or a function of the query."""
    pages = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path, _, query = self.path.partition("?")
            answer = pages[path]
            headers = {"Last-Modified": "Thu, 01 Jan 2026 00:00:00 GMT"}
            if callable(answer):
                answer = answer(query)
            if isinstance(answer, tuple):
                answer, headers = answer[0], headers | answer[1]
            body = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
            self.send_response(200)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

        def do_HEAD(self):
            self.do_GET()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield pages, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_web_file_with_a_query(server) -> None:
    pages, url = server
    pages["/a.csv"] = lambda query: b"id\n1\n" if query == "year=2025" else b"id\n1\n2\n"
    options = {"allow_http": "true"}
    assert lolusom.profile(f"{url}/a.csv?year=2025", storage_options=options).rows == 1
    assert lolusom.profile(f"{url}/a.csv", storage_options=options).rows == 2
    for address in (f"{url}/a.csv?year=2025", f"{url}/a.csv"):
        with pytest.raises(lolusom.LolusomError, match="allow_http"):
            lolusom.profile(address)


def test_api_that_stops_early(server) -> None:
    pages, url = server
    row = [{"id": 1}]

    def by_page(*answers):
        return lambda query: answers[int(query.split("page=")[1]) - 1]

    def read(**options):
        return lolusom.profile(lolusom.api(f"{url}/a", **options)).rows

    pages["/a"] = by_page({"data": row, "has_more": True}, {"data": [], "has_more": True})
    with pytest.raises(lolusom.LolusomError, match="more pages"):
        read(page_param="page")
    pages["/a"] = by_page({"data": row}, {"data": [], "error": "rate limited"})
    with pytest.raises(lolusom.LolusomError, match="rate limited"):
        read(page_param="page", records="data")
    # A total that is of one page.
    more = [{"data": [{"id": n}], "total": 1, "has_more": n < 3} for n in range(1, 4)]
    pages["/a"] = by_page(*more)
    with pytest.raises(lolusom.LolusomError, match="says it has 1 records, but gave 3"):
        read(page_param="page", total="total")
    # Something else has no more.
    pages["/a"] = {"account": {"has_more": False}, "data": row, "links": {"following": "/b"}}
    pages["/b"] = {"account": {"has_more": False}, "data": [{"id": 2}], "links": {}}
    assert read(next="links.following") == 2
    pages["/a"] = {"data": row, "total": 900}
    with pytest.raises(lolusom.LolusomError, match="nothing at"):
        read(next="nxt")
    for link in ('</b>; rel = "next"', '</b>; Rel="next"'):
        pages["/a"] = ({"data": row}, {"Link": link})
        assert read() == 2


def test_api_numbers_keep_their_digits(server) -> None:
    pages, url = server
    pages["/a"] = b'\xef\xbb\xbf[{"id":123456789012345678901},{"id":123456789012345678902}]'
    column = lolusom.profile(lolusom.api(f"{url}/a"))["id"]
    assert (column.distinct, column.max) == (2, "123456789012345678902")
    pages["/a"] = b'[{"id":9007199254740993},{"id":9007199254740992},{"id":1.5}]'
    assert lolusom.profile(lolusom.api(f"{url}/a"))["id"].distinct == 3


def test_a_password_is_not_shown_for_any_kind_of_address() -> None:
    for address in (
        "ftp://me:secret@host.invalid/a.csv",
        "sftp://me:secret@host.invalid/a.csv",
        "https://me:a#secret@host.invalid/t",
    ):
        for source in (address, lolusom.delta(address)):
            assert "secret" not in repr(source) or source is address
            # An address that cannot be read as one is taken for a file that is not there.
            with pytest.raises((lolusom.LolusomError, OSError)) as error:
                lolusom.profile(source)
            assert "secret" not in str(error.value), address
    assert "secret" not in repr(lolusom.delta("az://box/t?sv=1&sig=secret"))
    assert "secret" not in repr(lolusom.delta("s3://key:secret@bucket/t"))
