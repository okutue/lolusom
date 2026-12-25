"""Tests for `chunk`, run against the built extension."""

import random
from pathlib import Path

import duckdb
import polars as pl
import pyarrow as pa
import pytest

import lolusom

WORDS = "the parcel order customer pays within month late early shop returns before after about seller house".split()


def paragraph(rng: random.Random, sentences: int = 5) -> str:
    each = (" ".join(rng.choices(WORDS, k=rng.randrange(6, 16))).capitalize() + "." for _ in range(sentences))
    return " ".join(each)


def document(seed: int, paragraphs: int) -> str:
    rng = random.Random(seed)
    return "\n\n".join(paragraph(rng) for _ in range(paragraphs))


DOCUMENTS = pl.DataFrame(
    {
        "title": [f"Title {i}" for i in range(30)],
        "body": [document(i, i) for i in range(29)] + [None],
        "document_id": range(30),
    }
)


def test_pieces_are_the_text() -> None:
    chunks = lolusom.chunk(DOCUMENTS, "body", "document_id", keep="title")
    names = ["document_id", "chunk", "chunk_id", "start", "text", "title"]
    assert chunks.columns == names and repr(chunks).startswith('Chunks(columns=["document_id", "chunk"')
    table = pl.DataFrame(chunks)
    assert table.columns == names
    assert table.schema["document_id"] == pl.Int64 and table.schema["chunk"] == table.schema["start"] == pl.Int64
    assert table["document_id"].unique().sort().to_list() == list(range(1, 29))
    bodies = dict(DOCUMENTS.select("document_id", "body").iter_rows())
    for key, number, _, start, text, title in table.iter_rows():
        assert bodies[key][start : start + len(text)] == text and 0 < len(text) <= 1500 and title == f"Title {key}"
        assert text == text.strip() and (number == 0) == (start == 0)
    assert table["chunk_id"].is_unique().all() and set(table["chunk_id"].str.len_chars()) == {32}
    whole = table.group_by("document_id", maintain_order=True).agg(pl.col("text").str.join(" "))
    assert [text.split() for text in whole["text"]] == [bodies[key].split() for key in whole["document_id"]]


def test_the_ids_are_kept_after_a_change() -> None:
    long = {"id": ["a"], "body": [document(1, 200)]}
    before = pl.DataFrame(lolusom.chunk(long, "body", "id"))
    assert before.height > 60
    for at in (0, 100, 5000, 60_000):
        text = long["body"][0]
        at = text.index(". ", at) + 2 if at else 0
        changed = {"id": ["a"], "body": [text[:at] + "This sentence is new here. " + text[at:]]}
        after = pl.DataFrame(lolusom.chunk(changed, "body", "id"))
        repairs = lolusom.compare(after, before, key="chunk_id", values=["text"]).repairs()
        assert 1 <= len(repairs.insert) <= 4 and len(repairs.delete) <= 4 and not repairs.update


def test_the_daily_job_of_the_guide() -> None:
    chunks = lambda documents: pl.DataFrame(lolusom.chunk(documents, "body", "document_id", keep=["title"]))  # noqa: E731
    index = chunks(DOCUMENTS)
    documents = DOCUMENTS.with_columns(
        title=pl.when(pl.col("document_id") == 3).then(pl.lit("New title")).otherwise("title"),
        body=pl.when(pl.col("document_id") == 5).then(pl.lit(None)).otherwise("body"),
    ).filter(pl.col("document_id") != 7)
    today = chunks(documents)
    repairs = lolusom.compare(today, index, key="chunk_id", values=["title", "chunk", "start"]).repairs()
    of = lambda key: set(index.filter(pl.col("document_id").is_in(key))["chunk_id"])  # noqa: E731
    assert set(repairs.delete) == of([5, 7]) and set(repairs.update) == of([3]) and not repairs.insert
    index = pl.concat(
        [
            index.filter(~pl.col("chunk_id").is_in([*repairs.delete, *repairs.update])),
            today.filter(pl.col("chunk_id").is_in([*repairs.insert, *repairs.update])),
        ]
    )
    lolusom.compare(today, index, key="chunk_id", values=True).assert_match()


def test_every_way_in(tmp_path: Path) -> None:
    expected = lolusom.chunk(DOCUMENTS, "body", "document_id", size=300).to_lists()
    DOCUMENTS.write_parquet(tmp_path / "d.parquet")
    DOCUMENTS.write_csv(tmp_path / "d.csv")
    texts = {name: [None if v is None else str(v) for v in DOCUMENTS[name]] for name in ("document_id", "body")}
    packed = DOCUMENTS.with_columns(pl.col("body").cast(pl.Categorical))
    for source in (tmp_path / "d.parquet", tmp_path / "d.csv", texts, packed, DOCUMENTS.to_arrow().to_reader(3)):
        assert lolusom.chunk(source, "body", ["document_id"], size=300).to_lists() == expected
    chunks = pa.RecordBatchReader.from_stream(lolusom.chunk(DOCUMENTS, "body", "document_id", size=300))
    assert duckdb.connect().sql("select count(*), max(len(text)) <= 300 from chunks").fetchall() == [(len(expected), True)]


def test_a_new_row_in_a_csv_file_keeps_the_ids(tmp_path: Path) -> None:
    file = tmp_path / "d.csv"
    rows = "id,body\n1.10,First.\n007,Second.\n2026-01-01 10:00:00,12.50\n"
    file.write_text(rows, encoding="utf-8")
    before = lolusom.chunk(file, "body", "id").to_lists()
    assert [(row[0], row[4]) for row in before] == [("1.10", "First."), ("007", "Second."), ("2026-01-01 10:00:00", "12.50")]
    file.write_text(rows + "A7,Third.\n", encoding="utf-8")
    assert lolusom.chunk(file, "body", "id").to_lists()[:3] == before


@pytest.mark.parametrize("kind", ["category", "list"])
def test_shared_values_make_no_tiny_batches(kind: str) -> None:
    n = 100_000
    ids = pa.array(range(n))
    if kind == "category":
        table = pa.table({"id": ids, "body": pa.array([f"Review {i} of somebody in a town." for i in range(n)]).dictionary_encode()})
    else:
        lists = pa.ListArray.from_arrays(pa.array(range(0, n * 16 + 1, 16), pa.int32()), pa.array([0.5] * (n * 16)))
        table = pa.table({"id": ids, "body": pa.array(["Short."] * n), "vector": lists})
    chunks = pa.RecordBatchReader.from_stream(lolusom.chunk(table, "body", "id", keep=None if kind == "category" else "vector"))
    assert sum(1 for _ in chunks) < 200
    how = {} if kind == "category" else {"vector": "drop"}
    assert sum(1 for _ in pa.RecordBatchReader.from_stream(lolusom.mask(table, how=how))) < 50


def test_rows_can_be_read_once() -> None:
    chunks = lolusom.chunk(DOCUMENTS, "body", "document_id")
    pl.DataFrame(chunks)
    with pytest.raises(lolusom.LolusomError, match="the chunks were read already"):
        chunks.to_lists()


def test_long_documents_come_in_batches() -> None:
    body = document(3, 3000)
    table = pa.table({"id": range(40), "body": [body] * 40})
    reader = pa.RecordBatchReader.from_stream(lolusom.chunk(table, "body", "id"))
    sizes = [batch.nbytes for batch in reader]
    assert len(sizes) > 3 and max(sizes) < 12 << 20


def test_mistakes() -> None:
    table = pl.DataFrame({"id": [1, None], "body": ["a", "b"], "text": ["c", "d"], "list": [[1], [2]]})
    for error, message, args, options in (
        (ValueError, "size must be at least 100", ("body", "id"), {"size": 99}),
        (ValueError, "size must be at least 100", ("body", "id"), {"size": -1}),
        (ValueError, 'key has "id" twice', ("body", ["id", "id"]), {}),
        (ValueError, "key must name at least one column", ("body", []), {}),
        (ValueError, 'keep has "body"', ("body", "id"), {"keep": "body"}),
        (lolusom.LolusomError, 'column "nope" is not in the data', ("nope", "id"), {}),
        (lolusom.LolusomError, 'column "nope" is not in the data', ("body", "id"), {"keep": ["nope"]}),
        (lolusom.LolusomError, 'column "list" is a list or struct, not text', ("list", "id"), {}),
        (lolusom.LolusomError, 'column "id" is Int64, not text', ("id", "text"), {}),
        (lolusom.LolusomError, 'would have two columns "text"', ("body", "id"), {"keep": "text"}),
    ):
        with pytest.raises(error, match=message):
            lolusom.chunk(table, *args, **options)
    with pytest.raises(lolusom.LolusomError, match='without a key: "id" is null or empty where there is a text'):
        lolusom.chunk(table, "body", "id").to_lists()
