"""Tests for lolusom.messy, run against the built extension."""

from pathlib import Path

import polars as pl
import pyarrow as pa
import pytest

import lolusom

EXPORT = """# made by Ledger 4
Monthly report

Day;Amount;City;Note
date;EUR;town;
2024-01-01;2.434,10;Leeds;x
2024-01-02;12,50;N/A;Total Ltd
day; AMOUNT;City;Note
2024-01-03;3,00;York;-
Subtotal;2.449,60;;
""" + "".join(f"2024-02-{d:02};{d}.50;Hull;z\n" for d in range(1, 25)) + "2024-03-01;1;Bath;y;more\nEnd of report;;;\n"


@pytest.fixture
def export(tmp_path: Path) -> lolusom.MessyFile:
    (tmp_path / "ledger.csv").write_text(EXPORT, encoding="utf-8")
    return lolusom.messy(tmp_path / "ledger.csv")


def test_it_leaves_out_what_is_no_data_and_says_so(export: lolusom.MessyFile) -> None:
    assert export.columns == ["Day", "Amount", "City", "Note"]
    assert export.before == ["# made by Ledger 4", "Monthly report"]
    assert export.units == {"Day": "date", "Amount": "EUR", "City": "town"}
    assert export.left_out == {"header repeated": 1, "units row": 1, "subtotal/trailer": 2}
    assert export.nulls == {"City": 1, "Note": 1}
    assert (export.rows, export.delimiter, export.decimal_comma_rows, export.too_long_rows) == (28, ";", 4, 1)
    rows = export.to_lists()
    assert rows[:3] == [
        ["2024-01-01", "2434.10", "Leeds", "x"], ["2024-01-02", "12.50", "", "Total Ltd"], ["2024-01-03", "3.00", "York", ""]
    ]
    assert len(rows) == 28 and rows[-1] == ["2024-03-01", "1", "Bath", "y"]


def test_it_is_a_source_for_everything_and_more_than_once(export: lolusom.MessyFile) -> None:
    frame = pl.DataFrame(export)
    assert frame.shape == (28, 4) and frame["City"].null_count() == 1
    assert pa.table(export).num_rows == 28
    assert lolusom.profile(export)["Day"].unique is True
    assert lolusom.relate(export).unique == ["Day"]
    assert lolusom.compare(export, frame, "Day").both == 28
    assert lolusom.check_key(export, "Day").is_key


def test_texts_for_nothing_can_be_named(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("a,b\n-,?\nNone,1\n", encoding="utf-8")
    assert lolusom.messy(str(path)).to_lists() == [["", "?"], ["", "1"]]
    assert lolusom.messy(path, nulls=["?"]).to_lists() == [["-", ""], ["None", "1"]]
    assert lolusom.messy(path, nulls=[]).nulls == {}


def test_the_report_shows_what_was_changed(export: lolusom.MessyFile) -> None:
    assert export.decimal_commas == {"Amount": 4}  # the subtotal too
    assert export.totals == [["Subtotal", "2.449,60", "", ""], ["End of report", "", "", ""]]


def test_rules_can_be_turned_off(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_text('id,answers,income\n1,"1,2","45,000"\n2,"1,3,4","51,000"\n', encoding="utf-8")
    assert lolusom.messy(path).to_lists()[0] == ["1", "1.2", "45.000"]
    assert lolusom.messy(path).decimal_commas == {"answers": 1, "income": 1}
    assert lolusom.messy(path, decimal_comma=False).to_lists() == [["1", "1,2", "45,000"], ["2", "1,3,4", "51,000"]]
    path.write_text("a;b\n1,5;2,5\n", encoding="utf-8")
    assert lolusom.messy(path, delimiter=",").columns == ["a;b"]
    with pytest.raises(ValueError, match="delimiter must be"):
        lolusom.messy(path, delimiter="x")


def test_a_long_list_of_codes_is_no_number(tmp_path: Path) -> None:
    rows = "".join(f"A{i},{i},2024-01-01\n" for i in range(30))
    (tmp_path / "a.csv").write_text("codes,qty,day\nlist,n,d\n" + "A0 " * 50_000 + ",1,2024-01-01\n" + rows)
    assert lolusom.messy(tmp_path / "a.csv").rows == 31


def test_encodings(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_bytes("name,n\nJosé,1\n".encode("cp1252"))
    with pytest.raises(lolusom.LolusomError, match='a.csv: CSV: line 2 is not UTF-8.*encoding="windows-1252"'):
        lolusom.messy(path)
    assert lolusom.messy(path, encoding="cp1252").to_lists() == [["José", "1"]]
    path.write_bytes("name\tn\r\nJosé\t1\r\n".encode("utf-16"))
    assert lolusom.messy(path).to_lists() == [["José", "1"]]
    with pytest.raises(lolusom.LolusomError, match="unknown encoding"):
        lolusom.messy(path, encoding="klingon")
    path.write_bytes("name,n\nJosé,1\n".encode("utf-16-le"))
    assert lolusom.messy(path, encoding="utf_16_le").to_lists() == [["José", "1"]]
    path.write_bytes("name,n\nJose,1\n".encode("utf-16-le"))
    with pytest.raises(lolusom.LolusomError, match="zero byte"):
        lolusom.messy(path)
    path.write_text("name,n\nJosé,1\n", encoding="utf-8")
    assert lolusom.messy(path, encoding="ascii").to_lists() == [["José", "1"]]
    path.write_bytes(b"name,n\r\n" + b"x,1\r\n" * 50 + b"\r\nJos\xe9,1\r\n")
    with pytest.raises(lolusom.LolusomError, match="line 53 is not UTF-8"):
        lolusom.messy(path)
    path.write_text("a,b\nne\u0301ant,1\n", encoding="utf-8")
    assert lolusom.messy(path, nulls=["ne\u0301ant"]).nulls == {"a": 1}


def test_what_cannot_be_read(tmp_path: Path, export: lolusom.MessyFile) -> None:
    with pytest.raises(FileNotFoundError, match="none.csv"):
        lolusom.messy(tmp_path / "none.csv")
    (tmp_path / "empty.csv").write_text("\n\n")
    with pytest.raises(lolusom.LolusomError, match="no header"):
        lolusom.messy(tmp_path / "empty.csv")
    with pytest.raises(lolusom.LolusomError, match="on this computer"):
        lolusom.messy("https://example.com/a.csv")
    with pytest.raises(lolusom.LolusomError) as error:
        lolusom.messy("https://me:secret@example.com/a.csv?sig=secret")
    assert "secret" not in str(error.value) and "https://example.com/a.csv" in str(error.value)
    with pytest.raises(lolusom.LolusomError, match="folder"):
        lolusom.messy(tmp_path)
    (tmp_path / "a.xlsx").write_bytes(b"PK\x03\x04rest")
    with pytest.raises(lolusom.LolusomError, match="zip file, as Excel"):
        lolusom.messy(tmp_path / "a.xlsx")
    (tmp_path / "q.csv").write_text('id,item\n1,x\n2,"6 pipe\n3,y\n')
    with pytest.raises(lolusom.LolusomError, match="quote that opens on line 3 is not closed"):
        lolusom.messy(tmp_path / "q.csv")
    assert lolusom.messy(Path(export.path).as_uri()).rows == 28
    Path(export.path).write_text("Day;Amount\n1;2\n", encoding="utf-8")
    with pytest.raises(lolusom.LolusomError, match="was changed"):
        export.to_lists()
