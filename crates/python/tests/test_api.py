"""Paged web APIs, against a small server on this machine that pages in every common way."""

import json
import threading
from collections import Counter
from collections.abc import Iterator
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import polars as pl
import pytest

import lolusom

ORDERS = [
    {
        "id": i,
        "customer": {"id": f"C{i % 7}"},
        # The first page has only nulls here.
        "note": None if i < 30 else f"note {i}",
        "created": f"2026-01-{i // 40 + 1:02}T10:00:00Z",
    }
    for i in range(95)
]
SIZE = 20
TOKEN = "secret-token"


class Handler(BaseHTTPRequestHandler):
    requests: Counter[str] = Counter()

    def log_message(self, *args: object) -> None:
        pass

    def reply(self, body: object, status: int = 200, **headers: str) -> None:
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        way = url.path.strip("/")
        self.requests[self.path] += 1
        base = f"http://{self.headers['Host']}"

        start = int(query.get("offset", 0))
        if "page" in query:
            start = (int(query["page"]) - 1) * SIZE
        rows = ORDERS[start : start + SIZE]
        following = start + SIZE if start + SIZE < len(ORDERS) else None

        match way:
            case "private" if self.headers["Authorization"] != f"Bearer {TOKEN}":
                self.reply({"error": "who are you?"}, 401)
            case "link":
                link = f'<{base}/link?offset={following}>; rel="next"' if following else ""
                self.reply(rows, Link=link)
            case "next" | "private":
                next_url = f"/{way}?offset={following}" if following else None
                self.reply({"data": {"orders": rows}, "paging": {"next": next_url}})
            case "cursor":
                self.reply({"items": rows, "next_cursor": following, "warnings": []})
            case "numbered":
                self.reply({"results": rows, "count": len(ORDERS)})
            case "wrong-total":
                self.reply({"results": rows, "count": 99})
            case "ignores-page":
                self.reply({"results": ORDERS[:SIZE]})
            case "busy" if self.requests[self.path] < 3:
                self.reply("slow down", 429, Retry_After="0")
            case "busy":
                self.reply(rows if start == 0 else [])
            case "down":
                self.reply("<h1>Sorry</h1>", 503, Retry_After="0")
            case "breaks-on-page-3" if query.get("page") == "3":
                self.reply("out of memory", 500, Retry_After="0")
            case "breaks-on-page-3":
                self.reply(rows)
            case "loops":
                self.reply({"items": rows, "next": "/loops?offset=20"})
            case "leaks":
                self.reply({"items": rows, "next": "http://other.invalid/orders"})
            case "redirect-leaks":
                self.reply("", 302, Location="http://other.invalid/orders")
            case "html":
                self.reply("<html>Please log in</html>")
            case "none":
                self.reply([])
            case _:
                self.reply({"error": f"no {way}"}, 404)


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


WAYS: dict[str, dict[str, str | int]] = {
    "link": {},
    "next": {"records": "data.orders", "next": "paging.next"},
    "cursor": {"records": "items", "cursor": "next_cursor", "cursor_param": "offset"},
    "numbered": {"page_param": "page"},
    "numbered?by=offset": {"offset_param": "offset", "total": "count"},
}


@pytest.mark.parametrize("way", WAYS)
def test_every_way_of_paging_gives_every_record(server: str, way: str) -> None:
    target = pl.DataFrame({"id": [i for i in range(95) if i != 41]})
    api = lolusom.api(f"{server}/{way}", **WAYS[way])  # type: ignore[arg-type]
    result = lolusom.compare(api, target, key="id")
    assert (result.only_source, result.only_target, result.both) == (["41"], [], 94)


def test_columns_and_days(server: str) -> None:
    api = lolusom.api(f"{server}/link")
    profile = lolusom.profile(api)
    assert [(c.name, c.data_type) for c in profile.columns] == [
        ("id", "Int64"),
        ("customer.id", "Utf8"),
        ("note", "Utf8"),
        ("created", "Timestamp(µs)"),
    ]
    assert profile["note"].nulls == 30
    assert profile["customer.id"].distinct == 7

    target = pl.DataFrame(ORDERS[:90]).select("id", pl.col("created").str.to_datetime(time_zone="UTC"))
    result = lolusom.compare(api, target, key=["id", "created"], date="created")
    assert [d.day for d in result.by_day if d.only_source] == [date(2026, 1, 3)]
    assert len(result.only_source) == 5


def test_headers_and_params_are_sent_and_not_shown(server: str) -> None:
    where = {"records": "data.orders", "next": "paging.next"}
    headers = {"Authorization": f"Bearer {TOKEN}"}
    api = lolusom.api(f"{server}/private", headers=headers, params={"api_key": TOKEN}, **where)
    assert lolusom.profile(api).rows == 95
    assert TOKEN not in repr(api)
    assert repr(api).startswith("Api(")

    wrong = lolusom.api(f"{server}/private?api_key={TOKEN}", **where)
    assert TOKEN not in repr(wrong)
    with pytest.raises(lolusom.LolusomError, match="401 Unauthorized.*who are you") as error:
        lolusom.profile(wrong)
    assert TOKEN not in str(error.value)


def test_a_busy_server_is_tried_again(server: str) -> None:
    assert lolusom.profile(lolusom.api(f"{server}/busy", page_param="page")).rows == 20
    with pytest.raises(lolusom.LolusomError, match=r"503 .*Sorry.*tried 5 times"):
        lolusom.profile(lolusom.api(f"{server}/down"))


@pytest.mark.parametrize(
    ("way", "settings", "message"),
    [
        # Each of these would give a table with records missing.
        ("next", {"records": "data.orders"}, "seem to be more pages.*paging.next"),
        ("next", {"records": "data.orders", "next": "paging.nxt"}, "seem to be more pages"),
        ("numbered", {}, "seem to be more pages.*count"),
        ("ignores-page", {"page_param": "page"}, "page 2 .*same records"),
        ("wrong-total", {"page_param": "page", "total": "count"}, "99 records, but gave 95"),
        ("breaks-on-page-3", {"page_param": "page"}, "page 3 .*500 .*out of memory"),
        ("loops", {"next": "next"}, "already read"),
        # These would give the wrong table, or none.
        ("cursor", {}, "several lists.*items.*warnings"),
        ("next", {}, "no list of records"),
        ("next", {"records": "data.rows"}, 'no field "data.rows"'),
        ("numbered", {"page_param": "page", "total": "total"}, 'no number at "total"'),
        ("html", {}, "not JSON: <html>Please log in"),
        ("none", {}, "no records"),
        ("nowhere", {}, "404 Not Found"),
        # These are mistakes in the settings.
        ("next", {"next": "a", "page_param": "b"}, "give one way of paging"),
        ("next", {"cursor": "a"}, "go together"),
    ],
)
def test_never_a_wrong_table(
    server: str, way: str, settings: dict[str, str], message: str
) -> None:
    with pytest.raises(lolusom.LolusomError, match=message):
        lolusom.profile(lolusom.api(f"{server}/{way}", **settings))  # type: ignore[arg-type]


@pytest.mark.parametrize("way", ["leaks", "redirect-leaks"])
def test_a_token_is_not_sent_to_another_server(server: str, way: str) -> None:
    api = lolusom.api(f"{server}/{way}", next="next", headers={"Authorization": TOKEN})
    with pytest.raises(lolusom.LolusomError, match="another server"):
        lolusom.profile(api)


@pytest.fixture
def leading() -> Iterator[tuple[str, list[tuple[str, dict[str, str]]]]]:
    """A server that sends everything on to another one, and what that one was sent."""
    got: list[tuple[str, dict[str, str]]] = []

    class Second(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            got.append((self.path, dict(self.headers.items())))
            body = b"id\n1\n" if ".csv" in self.path else b'[{"id": 1}]'
            self.send_response(200)
            self.send_header("Last-Modified", "Thu, 01 Jan 2026 00:00:00 GMT")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

        do_HEAD = do_GET

    second = ThreadingHTTPServer(("127.0.0.1", 0), Second)

    class First(Second):
        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/refused.csv":
                self.send_response(403)
            else:
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{second.server_port}{path}")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_HEAD = do_GET

    first = ThreadingHTTPServer(("127.0.0.1", 0), First)
    for server in (first, second):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{first.server_port}", got
    for server in (first, second):
        server.shutdown()


def test_secrets_in_an_address_stay_with_its_server(leading) -> None:
    host, got = leading
    options = {"allow_http": "true"}
    for source in (
        lolusom.api(f"http://{host}/a", params={"key": TOKEN}),
        lolusom.api(f"http://me:{TOKEN}@{host}/a"),
        f"http://{host}/a.csv?sig={TOKEN}",
        f"http://me:{TOKEN}@{host}/a.csv",
    ):
        got.clear()
        assert lolusom.profile(source, storage_options=options).rows == 1
        assert got
        for path, headers in got:
            assert TOKEN not in path + str(headers)
            assert "Authorization" not in {name.title() for name in headers}


def test_secrets_in_an_address_are_not_shown(leading) -> None:
    host, _ = leading
    options = {"allow_http": "true"}
    address = f"http://me:{TOKEN}@{host}/refused.csv"
    for source in (address, f"{address}?sig={TOKEN}", lolusom.api(address), lolusom.delta(address)):
        with pytest.raises(lolusom.LolusomError) as error:
            lolusom.profile(source, storage_options=options)
        assert TOKEN not in str(error.value)
        assert f"{host}/refused.csv" in str(error.value)
    assert repr(lolusom.delta(address)) == f'DeltaTable("http://{host}/refused.csv")'
    assert repr(lolusom.api(f"{address}?key={TOKEN}")) == f'Api("http://{host}/refused.csv")'


def test_a_password_in_an_address_is_sent() -> None:
    got = []

    class Private(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            got.append(self.headers["Authorization"])
            self.send_response(200)
            self.send_header("Last-Modified", "Thu, 01 Jan 2026 00:00:00 GMT")
            self.send_header("Content-Length", "5")
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(b"id\n1\n")

        do_HEAD = do_GET

    server = ThreadingHTTPServer(("127.0.0.1", 0), Private)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://me:p%40ss@127.0.0.1:{server.server_port}/a.csv"
    assert lolusom.profile(address, storage_options={"allow_http": "true"}).rows == 1
    server.shutdown()
    assert set(got) == {"Basic bWU6cEBzcw=="}  # me:p@ss


def test_commands_for_a_terminal_are_written_out() -> None:
    class Rude(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "8")
            self.end_headers()
            self.wfile.write(b"\x1b[31mred")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Rude)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with pytest.raises(lolusom.LolusomError, match="not JSON") as error:
        lolusom.profile(lolusom.api(f"http://127.0.0.1:{server.server_port}/a"))
    server.shutdown()
    assert "\x1b" not in str(error.value)
