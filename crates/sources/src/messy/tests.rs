use std::io::Write;

use arrow::array::AsArray;

use super::written::{casefold, is_date, is_number};
use super::*;

fn find(bytes: &[u8], encoding: Option<&str>) -> Result<Messy, SourceError> {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(bytes).unwrap();
    let path = file.into_temp_path().keep().unwrap();
    let encoding = encoding.map(String::from);
    Messy::find(
        &path,
        &How {
            encoding,
            ..How::default()
        },
    )
}

fn rows(messy: &Messy) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for batch in messy.open().unwrap() {
        let batch = batch.unwrap();
        for row in 0..batch.num_rows() {
            let cell = |c: &ArrayRef| {
                c.as_string::<i32>()
                    .iter()
                    .nth(row)
                    .unwrap()
                    .unwrap_or("")
                    .to_string()
            };
            rows.push(batch.columns().iter().map(cell).collect());
        }
    }
    std::fs::remove_file(&messy.path).unwrap();
    assert_eq!(rows.len() as u64, messy.rows);
    rows
}

#[test]
fn an_export_with_everything_wrong_with_it() {
    let mut text = String::from(
        "# made by Ledger 4\r\nMonthly report\r\n\r\nDay;Amount;Hours;Note\r\ndate;EUR;h;\r\n",
    );
    for day in 1..=24 {
        text += &format!("2024-01-{day:02};2.434,{day:02};{day};x\r\n");
        if day == 12 {
            text += "\r\nDAY;amount ;Hours;Note\r\nSubtotal;;;\r\n";
        }
    }
    text += "2024-02-01;2.410;N/A;y,z;extra\r\nEND OF REPORT;;;\r\n";
    let messy = find(text.as_bytes(), None).unwrap();
    assert_eq!(messy.delimiter, b';');
    assert_eq!(messy.before, ["# made by Ledger 4", "Monthly report"]);
    assert_eq!(messy.columns, ["Day", "Amount", "Hours", "Note"]);
    assert_eq!(messy.units.as_deref().unwrap(), ["date", "EUR", "h", ""]);
    assert_eq!(
        (messy.headers_again, messy.totals(), messy.too_long),
        (1, 2, 1)
    );
    assert_eq!((messy.decimal_comma_rows, messy.rows), (24, 25));
    assert_eq!(messy.decimal_commas, [0, 24, 0, 0]);
    let totals = [["Subtotal", "", "", ""], ["END OF REPORT", "", "", ""]];
    assert_eq!(messy.totals_seen, totals);
    assert_eq!(messy.nothings, [0, 0, 1, 0]);
    let rows = rows(&messy);
    assert_eq!(rows[0], ["2024-01-01", "2434.01", "1", "x"]);
    // No cell of this row says that it has decimal commas.
    assert_eq!(rows[24], ["2024-02-01", "2.410", "", "y,z"]);
}

#[test]
fn a_clean_file_is_as_it_was() {
    let messy = find(b"a,b\n1, x \n2,\"y, \"\"z\"\"\nw\"\n", None).unwrap();
    assert_eq!(rows(&messy), [["1", " x "], ["2", "y, \"z\"\nw"]]);
    assert!(messy.units.is_none() && messy.before.is_empty());
}

#[test]
fn encodings_are_told_and_never_guessed() {
    let error = find(b"name,n\nJos\xe9,1\n", None).unwrap_err().to_string();
    assert!(
        error.contains("line 2 is not UTF-8") && error.contains("windows-1252"),
        "{error}"
    );
    // Also where the two halves of a letter are in two cells.
    assert!(find(b"a,b\n\xc3,\xa9\n", None).is_err());
    assert_eq!(
        rows(&find(b"name,n\nJos\xe9,1\n", Some("cp1252")).unwrap())[0],
        ["José", "1"]
    );
    assert_eq!(
        rows(&find(b"\xef\xbb\xbfname,n\nx,1\n", None).unwrap())[0],
        ["x", "1"]
    );
    let mut wide = vec![0xff, 0xfe];
    wide.extend(
        "name\tn\r\nJosé\t1\r\n"
            .encode_utf16()
            .flat_map(u16::to_le_bytes),
    );
    let messy = find(&wide, None).unwrap();
    assert_eq!(
        (messy.delimiter, messy.columns[0].as_str()),
        (b'\t', "name")
    );
    assert_eq!(rows(&messy)[0], ["José", "1"]);
    wide.push(0);
    assert!(
        find(&wide, None)
            .unwrap_err()
            .to_string()
            .contains("no text in UTF-16LE")
    );
    assert!(
        find(b"a\n", Some("klingon"))
            .unwrap_err()
            .to_string()
            .contains("unknown encoding")
    );
}

#[test]
fn the_header_is_found() {
    let found = |text: &str| {
        let text = text.to_string() + &"8,1;2,5;3,5;x\n9,1;2,6;3,6;x\n".repeat(6);
        let messy = find(text.as_bytes(), None).unwrap();
        let names = messy.columns.join("|");
        rows(&messy);
        names
    };
    // As many commas as semicolons in the rows, but not in the header.
    assert_eq!(
        found("Time;Temperature;Humidity;Place\n"),
        "Time|Temperature|Humidity|Place"
    );
    assert_eq!(found("Report, May\nTime;T;H;P\n"), "Time|T|H|P");
    assert_eq!(found("#;T;H;P\n"), "#|T|H|P");
    assert_eq!(found("#id;T;H;P\n"), "#id|T|H|P");
    assert_eq!(found("# made;by;me;.\nid;T;H;P\n"), "id|T|H|P");
    assert_eq!(found("Report;;;\n;;;\nid;T;H;P\n"), "id|T|H|P");
    assert_eq!(found("id;;;\n"), "id|||");
    assert_eq!(found("# by SAP\n#\n# in 2024\nid;T;H;P\n"), "id|T|H|P");
    assert_eq!(
        found("#Report;;;\nid;2019;2020;2021\n"),
        "id|2019|2020|2021"
    );
    assert_eq!(
        found("#made;2024-01-05;by;me\nid;2019;2020;2021\n"),
        "id|2019|2020|2021"
    );
    assert_eq!(found("#id;2019;2020;2021\n"), "#id|2019|2020|2021");
    let title = "Berlin, Dahlem\nDay\tTemperature, °C\tPlace\n".to_string()
        + &"01.01.2024\t3,4\tB1\n".repeat(9);
    let messy = find(title.as_bytes(), None).unwrap();
    assert_eq!(
        (rows(&messy).len(), messy.columns[1].as_str()),
        (9, "Temperature, °C")
    );
    let merged =
        "Customer,Address,,,\nMiller,Main St,Leeds,UK,\nSmith,High St,York,UK,2024-01-05\n";
    assert_eq!(rows(&find(merged.as_bytes(), None).unwrap()).len(), 2);
    // Few rows under several titles, also of text alone, or with a title of as many cells.
    let columns = |text: &str| {
        let messy = find(text.as_bytes(), None).unwrap();
        rows(&messy);
        (messy.columns.join("|"), messy.rows)
    };
    let is = |names: &str, rows| (names.to_string(), rows);
    let report = "Sales\nRegion: North\nMade: 2024-01-05\n\nid,item,qty\n1,Bolt,5\n2,Nut,7\n";
    assert_eq!(columns(report), is("id|item|qty", 2));
    let german = "Umsatz, Q1\nFiliale: Köln\n\nDatum;Betrag\n01.01.2024;12,50\n02.01.2024;9,90\n";
    assert_eq!(columns(german), is("Datum|Betrag", 2));
    let text = "Staff;;\n;;\nname;city;land\nAnn;Leeds;UK\nBob;York;UK\n";
    assert_eq!(columns(text), is("name|city|land", 2));
    let sentence = "Region: North, South, West\nday,note,sum\n2024-06-05,x,3.5\n2024-06-06,y,4.5\n";
    assert_eq!(columns(sentence), is("day|note|sum", 2));
    assert_eq!(columns("a,b,c\nx,y,UK,\nz,w,UK,\n"), is("a|b|c", 2));
    // A row with line breaks in it is one row.
    let breaks = "Export\n\nid;note;n\n".to_string() + &"1;\"a\nb; c\nd\";5\n".repeat(12);
    assert_eq!(columns(&breaks), is("id|note|n", 12));
    // Sections, notes and a summary are part of the table, and no titles above another.
    let sections = "Owner,Account,Stage\n\nNorth\nAnn,Acme,Open\nBob,Globex,Won\n\nSouth\nLee,Initech,Lost\n\nWest\nJohn,Wind,Won\nAnn,Cont,Won\n";
    assert_eq!(columns(sections), is("Owner|Account|Stage", 8));
    let summary = "No,Day,Vendor,Net\n1,2024-03-27,Rewe,8.3\n2,2024-03-28,Edeka,1.5\n\nSummary\nStatus,Count\nOpen,6\nClosed,28\nNew,2\n";
    assert_eq!(columns(summary), is("No|Day|Vendor|Net", 7));
    assert_eq!(
        columns("code,action,note\nCZ,and,\nEY,to\nCY,refund\nGX,will\nAX,refund,\nGY,Mon,"),
        is("code|action|note", 6)
    );
    let ending_empty = "By:,admin\n\nSKU,Item,Price,Min\nJ-2,Bolt,5.5,4,\nJ-3,Nut,6.5,1,\n\nMade by Acme, Inc.\nTotal,-48.94\nBalance,39.05\n";
    assert_eq!(columns(ending_empty).0, "SKU|Item|Price|Min");
    // Spaces after the commas of a real header.
    assert_eq!(
        columns("Model, Year\nCorolla,2019\nCivic,2020\nGolf,2017\n"),
        is("Model| Year", 3)
    );
    assert_eq!(
        columns("Time, Temp, Status\nboot,nan,init\n1,20.5,ok\n2,20.6,ok\n"),
        is("Time| Temp| Status", 3)
    );
    // One cell short, over a row of units.
    assert_eq!(
        columns("Name,Sum,Day\ntext,USD,yyyy-mm-dd,\nA,1.5,2024-01-02,\nB,9.0,2024-01-05,\n").0,
        "Name|Sum|Day"
    );
    // Lists of one column, with commas in them.
    assert_eq!(
        columns(
            "address\nPortland, OR\n5 Main Ave, Apt 38, Leeds\nRome, IT\n1 Hill, York\nOslo, NO\n"
        )
        .0,
        "address"
    );
    assert_eq!(
        columns("place\nBerlin, DE\nParis, FR\nRome, IT\n"),
        is("place", 3)
    );
    assert_eq!(columns("name\nSmith, John\nDiaz, Carla\n"), is("name", 2));
    assert_eq!(columns("wert\n1,5\n2,5\n3,5\n"), is("wert", 3));
    // What pandas writes for a series: zeros, not the header again.
    let series = find(b",0\nBerlin,3\nParis,0\n,0\nLyon,5\n", None).unwrap();
    assert_eq!((rows(&series).len(), series.headers_again), (3, 1));
    let short = "a;b;c\n".to_string() + &"1;2;3;\n".repeat(5);
    let messy = find(short.as_bytes(), None).unwrap();
    assert_eq!((messy.columns.len(), rows(&messy).len()), (3, 5));
    let no_names = ",".repeat(12);
    let empty = format!("id,name{no_names}\n1,x{no_names}\n2,y{no_names}\n");
    assert_eq!(rows(&find(empty.as_bytes(), None).unwrap()).len(), 2);
}

#[test]
fn a_quote_that_is_not_closed_is_an_error() {
    for text in ["a;b\n1;x\n2;\"y\n3;z\n", "a;b\n2;\"y\n3;z\n4;\"w\n5;v\n"] {
        let error = find(text.as_bytes(), None).unwrap_err().to_string();
        assert!(error.contains("the quote that opens on line"), "{error}");
    }
    assert_eq!(
        rows(&find(b"a;b\n1;\"x\"y\n", None).unwrap()),
        [["1", "xy"]]
    );
}

#[test]
fn decimal_commas_of_all_kinds() {
    let text = "k;v\n1,5;1 234,567\n1,5;1.200.000.000\n1,5;1 234,56\n1,5;1\u{202f}234,56 €\n1,5;192.168.178.100\n1,5;1.234.567.890\n1,5;2.410\nx;0,125\n";
    let messy = find(text.as_bytes(), None).unwrap();
    assert_eq!(messy.decimal_commas, [7, 6]);
    let cells: Vec<String> = rows(&messy).into_iter().map(|row| row[1].clone()).collect();
    assert_eq!(
        cells,
        [
            "1234.567",
            "1200000000",
            "1234.56",
            "1234.56 €",
            "192.168.178.100",
            "1234567890",
            "2410",
            "0,125"
        ]
    );
}

#[test]
fn a_file_that_changed_is_an_error() {
    let messy = find(b"a,b\n1,2\n", None).unwrap();
    std::fs::write(&messy.path, b"a,b\n1,2\n3,4\n").unwrap();
    assert!(
        messy
            .open()
            .err()
            .unwrap()
            .to_string()
            .contains("was changed")
    );
    std::fs::remove_file(&messy.path).unwrap();
}

#[test]
fn many_rows_and_long_text() {
    let mut text = String::from("i,t\n");
    for i in 0..20_000 {
        text += &format!(
            "{i},{}\n",
            if i == 9000 {
                "long ".repeat(100_000)
            } else {
                "s".into()
            }
        );
    }
    let messy = find(text.as_bytes(), None).unwrap();
    let sizes: Vec<usize> = messy
        .open()
        .unwrap()
        .map(|b| b.unwrap().num_rows())
        .collect();
    assert_eq!(sizes, [8192, 8192, 3616]);
    assert_eq!(rows(&messy)[19_999], ["19999", "s"]);
}

#[test]
fn nothing_but_a_header_or_not_even_that() {
    assert_eq!(rows(&find(b"a,b\n", None).unwrap()).len(), 0);
    assert!(matches!(find(b"", None), Err(SourceError::NoHeader)));
    assert!(matches!(find(b"\n \n", None), Err(SourceError::NoHeader)));
}

#[test]
fn totals_are_whole_words_at_the_start_or_later() {
    for total in [
        "TOTAL",
        "Sub total:",
        "grand total",
        "x (totals)",
        "records = 12",
        "Page 2 of 9",
        "End of report",
    ] {
        assert!(says_total(total), "{total}");
    }
    for other in [
        "", "totally", "²total", "x²total", "3 total", "²total", "total_x", "records", "page 2",
    ] {
        assert!(!says_total(other), "{other}");
    }
}

#[test]
fn numbers_dates_and_case_as_in_python() {
    for number in [
        "£1,234.50",
        "(12.00)",
        "USD 99",
        "99USD",
        "394.58 vCPU-s",
        "44.32 DR",
        "1 234 567",
        "14.03%",
        "1e5",
        "1_000",
        "٣",
    ] {
        assert!(is_number(number), "{number}");
    }
    for other in [
        "",
        "0161 496 0873",
        "00ab1e99",
        "nan",
        "1e99",
        "GBP",
        "1__0",
        "12-05",
    ] {
        assert!(!is_number(other), "{other}");
    }
    assert!(!is_number(&"A0 ".repeat(100_000)), "and in no time");
    for date in [
        "2024-02-29",
        "05MAR24",
        "5 March 2024",
        "31/12/2024 23:59",
        "12/31/2024 11:59 PM",
        "2024-01-01T10:00:00Z",
        "2024-01-01 10:00:00+01:00",
        "01.02.2024",
    ] {
        assert!(is_date(date), "{date}");
    }
    for other in [
        "2023-02-29",
        "51.5074",
        "-118.24",
        "31/31/2024",
        "2024-01",
        "10:30",
        "2024-01-01 25:00",
    ] {
        assert!(!is_date(other), "{other}");
    }
    assert_eq!(casefold("Straße ΝΊΚΟΣ"), casefold("STRASSE νίκος"));
}
