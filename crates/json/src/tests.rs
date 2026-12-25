use arrow::array::{BinaryArray, DictionaryArray, Int64Array, NullArray, RecordBatchIterator};
use arrow::datatypes::Int32Type;

use super::*;

fn of(documents: ArrayRef, maps: &[&str]) -> Result<JsonProfile, JsonError> {
    let batch = RecordBatch::try_from_iter([("j", documents)]).unwrap();
    let schema = batch.schema();
    let rows = batch.num_rows();
    let batches: Vec<_> = (0..rows)
        .step_by(3)
        .map(|at| Ok(batch.slice(at, 3.min(rows - at))))
        .collect();
    let maps: Vec<String> = maps.iter().map(|path| path.to_string()).collect();
    profile(RecordBatchIterator::new(batches, schema), "j", &maps)
}

fn look(documents: &[&str], maps: &[&str]) -> JsonProfile {
    of(Arc::new(StringArray::from(documents.to_vec())), maps).unwrap()
}

/// `path rows missing types`, for each path but the first.
fn lines(found: &JsonProfile) -> Vec<String> {
    let line = |path: &JsonPath| {
        let types = path.types().map(|(name, count)| format!("{name} {count}"));
        let types = types.collect::<Vec<_>>().join(", ");
        let mixed = if path.mixed { " mixed" } else { "" };
        format!(
            "{} {} {} {types}{mixed}",
            path.path, path.rows, path.missing
        )
    };
    found.paths[1..].iter().map(line).collect()
}

#[test]
fn rows_are_those_of_the_table_a_path_is_in() {
    let found = look(
        &[
            r#"{"a":{"b":1}}"#,
            r#"{"a":[{"b":1},{"b":null},3]}"#,
            r#"{"a":{}}"#,
            "{}",
        ],
        &[],
    );
    assert_eq!(
        lines(&found),
        [
            "$.a 4 1 array 1, empty object 1, object 1 mixed",
            "$.a.b 4 3 integer 1",
            "$.a[*] 3 0 object 2, integer 1 mixed",
            "$.a[*].b 3 1 integer 1, null 1",
        ]
    );
    let item = &found.paths[4];
    assert_eq!(
        (item.table.as_str(), item.fill_rate()),
        ("$.a[*]", 1.0 / 3.0)
    );
    assert_eq!(found.paths[1].lengths, Some([3; 4]));
}

#[test]
fn types_are_what_decides_a_column() {
    let types = |values: &[&str]| {
        let documents: Vec<String> = values
            .iter()
            .map(|value| format!("{{\"v\":{value}}}"))
            .collect();
        let documents: Vec<&str> = documents.iter().map(String::as_str).collect();
        let found = look(&documents, &[]);
        let path = found.paths[1].clone();
        let types = path
            .types()
            .map(|(name, count)| format!("{name} {count}"))
            .collect::<Vec<_>>();
        (types.join(", "), path.rounded, path.mixed)
    };
    for (values, expected, rounded, mixed) in [
        (
            &["1", "1.0", "1e3", "-0"][..],
            "integer 2, number 2",
            0,
            false,
        ),
        (
            &[
                "9007199254740992",
                "9007199254740993",
                "9223372036854775807",
                "9223372036854775808",
            ],
            "integer 3, number 1",
            2,
            false,
        ),
        (
            &["1e400", "0.1234567890123456789", "12.50"],
            "number 3",
            2,
            false,
        ),
        (
            &["null", "\"\"", "{}", "[]"],
            "empty array 1, empty object 1, empty text 1, null 1",
            0,
            true,
        ),
        (
            &["null", "\"\"", "3"],
            "empty text 1, integer 1, null 1",
            0,
            false,
        ),
        (
            &[
                "\"12.50\"",
                "\"007\"",
                "\"+31\"",
                "\"1e5\"",
                "\"-3\"",
                "\".5\"",
                "\"1.\"",
                "\"-\"",
            ],
            "text 6, number text 2",
            0,
            false,
        ),
        (
            &[
                "\"2026-01-31\"",
                "\"2026-02-30\"",
                "\"2026-01-31T09:30\"",
                "\"20260131\"",
            ],
            "date 1, number text 1, text 1, time 1",
            0,
            false,
        ),
        (
            &[r#""{\"a\":1}""#, r#"" [] ""#, r#""[draft] x""#, r#""{x}""#],
            "json text 2, text 2",
            0,
            false,
        ),
        (&["true", "\"true\""], "boolean 1, text 1", 0, true),
    ] {
        assert_eq!(
            types(values),
            (expected.into(), rounded, mixed),
            "{values:?}"
        );
    }
}

#[test]
fn keys_that_are_data_are_one_path() {
    let days = [
        r#"{"d":{"2026-01-31":1,"2026-02-01":2,"total":3}}"#,
        r#"{"d":{"17":1}}"#,
    ];
    assert_eq!(
        lines(&look(&days, &[])),
        [
            "$.d 2 0 object 2",
            "$.d.total 2 1 integer 1",
            "$.d.* 3 0 integer 3"
        ]
    );
    let prices = [r#"{"p":{"EUR":1}}"#, r#"{"p":{"USD":2,"SEK":3}}"#];
    assert_eq!(look(&prices, &[]).paths.len(), 5);
    assert_eq!(
        lines(&look(&prices, &["$.p"])),
        ["$.p 2 0 object 2", "$.p.* 3 0 integer 3"]
    );
    // One that is not there is no error: it may be on another day.
    assert_eq!(look(&prices, &["$.q.*.r"]).paths.len(), 5);
    assert!(matches!(
        of(Arc::new(StringArray::from(vec!["1"])), &["p"]),
        Err(JsonError::Path(_))
    ));

    let wide = |from: usize, to: usize| {
        let keys = (from..to).map(|i| format!("\"k{i}\":{{\"v\":{i}}}"));
        format!("{{\"o\":{{{}}}}}", keys.collect::<Vec<_>>().join(","))
    };
    assert_eq!(
        look(&[&wide(0, 500), &wide(500, 1000)], &[]).paths.len(),
        2002
    );
    let found = look(&[&wide(0, 500), &wide(500, 1001)], &[]);
    assert_eq!(
        lines(&found),
        [
            "$.o 2 0 object 2",
            "$.o.* 1001 0 object 1001",
            "$.o.*.v 1001 0 integer 1001"
        ]
    );
}

#[test]
fn too_many_paths_are_an_error_and_not_all_memory() {
    let documents: Vec<String> = (0..400)
        .map(|i| {
            let fields = (0..300).map(|j| format!("\"b{j}\":1"));
            format!("{{\"a{i}\":{{{}}}}}", fields.collect::<Vec<_>>().join(","))
        })
        .collect();
    let documents: ArrayRef = Arc::new(StringArray::from(documents));
    assert!(matches!(
        of(documents.clone(), &[]),
        Err(JsonError::TooMany)
    ));
    assert_eq!(of(documents, &["$"]).unwrap().paths.len(), 302);
}

#[test]
fn rows_without_a_document() {
    let documents: ArrayRef = Arc::new(StringArray::from(vec![
        None,
        Some(""),
        Some(" \n "),
        Some("null"),
        Some("{\"a\":1,}"),
        Some("\u{feff}{\"a\":1}"),
        Some("{\"a\":1,\"a\":\"x\"}"),
    ]));
    let found = of(documents, &[]).unwrap();
    assert_eq!(
        (found.rows, found.nulls, found.empty, found.invalid),
        (7, 1, 2, 1)
    );
    assert_eq!(
        found.invalid_examples,
        [(4, "character 8: expected a key in quotes".into())]
    );
    assert_eq!(found.repeated_keys, 1);
    // The document that is null, and the last of the two values.
    assert_eq!(lines(&found), ["$.a 3 1 integer 1, text 1 mixed"]);
    let deep = "[".repeat(300) + &"]".repeat(300);
    let found = look(&[&deep], &[]);
    assert_eq!(
        (found.too_deep, found.invalid, found.paths.len()),
        (1, 0, 21)
    );
}

#[test]
fn columns_of_other_types() {
    let bytes: ArrayRef = Arc::new(BinaryArray::from_iter([
        Some(&b"{\"a\":1}"[..]),
        Some(b"\xff"),
        None,
    ]));
    let found = of(bytes, &[]).unwrap();
    assert_eq!((found.rows, found.nulls, found.invalid), (3, 1, 1));
    let packed: DictionaryArray<Int32Type> = [Some("{}"), None, Some("{}")].into_iter().collect();
    assert_eq!(of(Arc::new(packed), &[]).unwrap().paths[0].rows, 2);
    assert_eq!(of(Arc::new(NullArray::new(4)), &[]).unwrap().nulls, 4);
    let error = of(Arc::new(Int64Array::from(vec![1])), &[])
        .unwrap_err()
        .to_string();
    assert_eq!(error, "column \"j\" is Int64, not text with JSON");
}

#[test]
fn a_type_field_tells_the_kinds() {
    let kinds = ["order", "refund", "visit"];
    let mut documents: Vec<String> = (0..90)
        .map(|i| {
            let kind = kinds[i % 3];
            let own = if i % 3 == 2 {
                String::new()
            } else {
                format!(",\"{kind}_id\":{i}")
            };
            let sometimes = if i % 4 == 0 { ",\"note\":\"x\"" } else { "" };
            format!("{{\"type\":\"{kind}\",\"n\":{i}{own}{sometimes}}}")
        })
        .collect();
    let find = |documents: &[String]| {
        look(
            &documents.iter().map(String::as_str).collect::<Vec<_>>(),
            &[],
        )
    };
    let found = find(&documents);
    assert_eq!(found.sampled, 90);
    let told: Vec<_> = found
        .kinds
        .iter()
        .map(|kind| (kind.value.as_str(), kind.decided.clone()))
        .collect();
    let own = |path: &str| vec![path.to_string()];
    assert_eq!(
        told,
        [
            ("order", own("$.order_id")),
            ("refund", own("$.refund_id")),
            ("visit", vec![])
        ]
    );
    assert_eq!(found.kinds[0].path, "$.type");
    // In any order.
    documents.reverse();
    assert_eq!(find(&documents), found);
    // Fields that are there or not, as it comes, make no kinds.
    let optional: Vec<String> = (0..200u32)
        .map(|i| {
            let hash = i.wrapping_mul(2_654_435_769) >> 7;
            let fields = (0..8)
                .filter(|bit| hash >> bit & 1 == 1)
                .map(|bit| format!(",\"f{bit}\":1"));
            format!(
                "{{\"type\":\"{}\"{}}}",
                kinds[i as usize % 3],
                fields.collect::<String>()
            )
        })
        .collect();
    assert!(find(&optional).kinds.is_empty());
}

#[test]
fn a_path_in_maps_that_is_not_there_changes_nothing() {
    let wide = |keys: usize| {
        let keys = (0..keys).map(|i| format!("\"k{i}\":1"));
        format!("{{\"o\":{{{}}}}}", keys.collect::<Vec<_>>().join(","))
    };
    let found = look(&[&wide(1000)], &["$.o.nothere", "$.o", "$.o.*"][..1]);
    assert_eq!(
        (found.paths.len(), found.not_found),
        (1002, vec!["$.o.nothere".to_string()])
    );
    let found = look(&[&wide(3)], &["$.o", "$.o.*", "$.x"]);
    assert_eq!(
        (found.paths.len(), found.not_found),
        (3, vec!["$.o.*".to_string(), "$.x".into()])
    );
    let deep = format!("${}", ".a".repeat(100_000));
    assert_eq!(look(&["{\"a\":{}}"], &[&deep]).not_found, [deep]);
    // A name that was asked for counts once a document has it.
    let maps = ["$.o.k1000"];
    assert_eq!(
        look(&[&wide(1000), "{\"o\":{\"k1000\":{}}}"], &maps)
            .paths
            .len(),
        3
    );
}

#[test]
fn whether_there_are_too_many_paths_does_not_depend_on_the_threads() {
    // 1200 ids with 110 fields each: before it is known that they are ids, these are 132 000 paths.
    let documents = (0..1200).map(|i| {
        let fields = (0..110).map(|j| format!("\"f{j}\":1"));
        format!(
            "{{\"o\":{{\"id_{i}x\":{{{}}}}}}}",
            fields.collect::<Vec<_>>().join(",")
        )
    });
    let documents: Vec<String> = documents.flat_map(|text| vec![text; 5]).collect();
    let documents: ArrayRef = Arc::new(StringArray::from(documents));
    for _ in 0..5 {
        assert_eq!(of(documents.clone(), &[]).unwrap().paths.len(), 113);
    }
}

#[test]
fn a_few_odd_documents_hide_no_kinds() {
    let event = |i: usize| format!("{{\"type\":\"t{}\",\"own{}\":1}}", i % 3, i % 3);
    let mut documents: Vec<String> = (0..900).map(event).collect();
    let odd = [
        "1.5".into(),
        "[]".into(),
        "\"2026-01-31\"".into(),
        format!("\"{}\"", "x".repeat(101)),
    ];
    documents.extend(
        odd.iter()
            .map(|value: &String| format!("{{\"type\":{value}}}")),
    );
    // Longer than all documents in the sample may be.
    documents.push(format!("{{\"text\":\"{}\"}}", "x".repeat(65 << 20)));
    let found = look(
        &documents.iter().map(String::as_str).collect::<Vec<_>>(),
        &[],
    );
    let kinds: Vec<&str> = found.kinds.iter().map(|kind| kind.value.as_str()).collect();
    assert_eq!((found.sampled, kinds), (904, vec!["t0", "t1", "t2"]));
}
