use std::sync::Arc;

use arrow::array::{
    ArrayRef, Date32Array, Date64Array, Float64Array, Int64Array, RecordBatch, RecordBatchIterator,
    StringArray, TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray,
};

use super::*;
use crate::values::ValueOptions;

/// Collects with room to spare, so nothing spills.
fn collect(reader: impl RecordBatchReader, columns: &Columns) -> Result<Keys, KeydiffError> {
    collect_keys(reader, columns, &[], DEFAULT_BUDGET)
}

fn compare(source: &Keys, target: &Keys, window: Window) -> Diff {
    super::compare(source, target, window, 100).unwrap()
}

fn reader(batches: Vec<Vec<(&str, ArrayRef)>>) -> impl RecordBatchReader {
    let batches: Vec<_> = batches
        .into_iter()
        .map(|columns| {
            let columns = columns.into_iter().map(|(name, array)| (name, array, true));
            Ok(RecordBatch::try_from_iter_with_nullable(columns).unwrap())
        })
        .collect();
    let schema = batches[0].as_ref().unwrap().schema();
    RecordBatchIterator::new(batches, schema)
}

fn strings(values: &[Option<&str>]) -> ArrayRef {
    Arc::new(StringArray::from(values.to_vec()))
}

fn columns(key: &[&str], date: Option<&str>) -> Columns {
    Columns {
        key: key.iter().map(|k| k.to_string()).collect(),
        date: date.map(str::to_string),
    }
}

fn day(text: &str) -> NaiveDate {
    text.parse().unwrap()
}

/// Keys with days, given as `("key", "2026-01-04")`, or `""` for no date.
fn dated(pairs: &[(&str, &str)]) -> Keys {
    let ids = StringArray::from_iter_values(pairs.iter().map(|p| p.0));
    let days = StringArray::from_iter_values(pairs.iter().map(|p| p.1));
    let batch: Vec<(&str, ArrayRef)> = vec![("id", Arc::new(ids)), ("day", Arc::new(days))];
    collect(reader(vec![batch]), &columns(&["id"], Some("day"))).unwrap()
}

fn undated(ids: &[&str]) -> Keys {
    let ids: ArrayRef = Arc::new(StringArray::from(ids.to_vec()));
    collect(reader(vec![vec![("id", ids)]]), &Columns::default()).unwrap()
}

/// Just the first part of each key.
fn names(missing: &[Missing]) -> Vec<&str> {
    missing.iter().map(|m| m.key[0].as_str()).collect()
}

#[test]
fn collects_text_keys_across_batches() {
    let keys = collect(
        reader(vec![
            vec![("id", strings(&[Some("a"), Some("b")]))],
            vec![("id", strings(&[Some("b"), None, Some(""), Some("c")]))],
        ]),
        &Columns::default(),
    )
    .unwrap();
    assert_eq!(keys.columns, ["id"]);
    let diff = compare(&keys, &undated(&[]), Window::default());
    let expected = SideCounts {
        rows: 6,
        keys: 3,
        duplicates: 1,
        empty: 2,
    };
    assert_eq!(diff.source, expected);
}

#[test]
fn number_keys_match_text_keys() {
    let numbers: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(20)]));
    let source = collect(reader(vec![vec![("id", numbers)]]), &columns(&["id"], None));
    let diff = compare(&source.unwrap(), &undated(&["20", "3"]), Window::default());
    assert_eq!(names(&diff.only_source), ["1"]);
    assert_eq!(names(&diff.only_target), ["3"]);
    assert_eq!(diff.both, 1);
    assert!(diff.by_day.is_empty());
}

#[test]
fn missing_column_is_an_error() {
    for wanted in [columns(&["nope"], None), columns(&["id"], Some("nope"))] {
        let batch = vec![("id", strings(&[Some("a")]))];
        let err = collect(reader(vec![batch]), &wanted).unwrap_err();
        assert!(matches!(err, KeydiffError::MissingColumn(name) if name == "nope"));
    }
}

#[test]
fn composite_keys_need_every_part_and_do_not_run_together() {
    let side = |a: &[Option<&str>], b: &[Option<&str>]| {
        let batch = vec![("a", strings(a)), ("b", strings(b))];
        collect(reader(vec![batch]), &columns(&["a", "b"], None)).unwrap()
    };
    let source = side(
        &[Some("x"), Some("xy"), Some("x"), None],
        &[Some("yz"), Some("z"), None, Some("z")],
    );
    let target = side(&[Some("x")], &[Some("yz")]);
    // "x" + "yz" and "xy" + "z" would look the same if the parts were just joined.
    let diff = compare(&source, &target, Window::default());
    assert_eq!((diff.source.keys, diff.source.empty), (2, 2));
    assert_eq!(diff.only_source.len(), 1);
    assert_eq!(diff.only_source[0].key, ["xy", "z"]);
    assert_eq!(diff.both, 1);
}

#[test]
fn counts_per_day_with_undated_keys_last() {
    let source = dated(&[
        ("a", "2026-01-04"),
        ("b", "2026-01-05"),
        ("c", "2026-01-05"),
        ("z", ""),
    ]);
    let target = dated(&[
        ("a", "2026-01-04"),
        ("c", "2026-01-05"),
        ("d", "2026-01-06"),
    ]);
    let diff = compare(&source, &target, Window::default());

    assert_eq!(names(&diff.only_source), ["b", "z"]);
    let counts = |only_source, only_target, both| DayCounts {
        only_source,
        only_target,
        both,
        changed: 0,
    };
    assert_eq!(
        diff.by_day,
        [
            (Some(day("2026-01-04")), counts(0, 0, 1)),
            (Some(day("2026-01-05")), counts(1, 0, 1)),
            (Some(day("2026-01-06")), counts(0, 1, 0)),
            (None, counts(1, 0, 0)),
        ]
    );
}

#[test]
fn days_outside_the_calendar_are_one_group_at_the_end() {
    let dated = |days: &[(&str, Option<i32>)]| {
        let ids = StringArray::from_iter_values(days.iter().map(|d| d.0));
        let days: Date32Array = days.iter().map(|d| d.1).collect();
        let batch: Vec<(&str, ArrayRef)> = vec![("id", Arc::new(ids)), ("day", Arc::new(days))];
        collect(reader(vec![batch]), &columns(&["id"], Some("day"))).unwrap()
    };
    let source = dated(&[
        ("low", Some(i32::MIN + 1)),
        ("real", Some(20_000)),
        ("high", Some(i32::MAX)),
        ("none", None),
    ]);
    let diff = compare(&source, &dated(&[("z", Some(20_000))]), Window::default());
    // In the same order as the counts per day, since they are handed out by that.
    assert_eq!(diff.only_source[0].key, ["real"]);
    let days: Vec<_> = diff
        .by_day
        .iter()
        .map(|(d, n)| (*d, n.only_source))
        .collect();
    assert_eq!(days, [(Some(day("2024-10-04")), 1), (None, 3)]);
}

#[test]
fn a_large_batch_is_read_in_parts() {
    let ids = StringArray::from_iter_values((0..20_000).map(|i| i.to_string()));
    let keys = collect(
        reader(vec![vec![("id", Arc::new(ids))]]),
        &Columns::default(),
    )
    .unwrap();
    assert_eq!((keys.rows, keys.empty), (20_000, 0));
    let same = compare(&keys, &keys, Window::default());
    assert_eq!((same.both, same.source.duplicates), (20_000, 0));
}

#[test]
fn a_key_whose_date_changed_is_moved_not_missing() {
    let source = dated(&[("a", "2026-01-04")]);
    let target = dated(&[("a", "2026-01-09")]);
    // Even when the window holds only one of the two dates.
    for until in [None, Some(day("2026-01-05"))] {
        let diff = compare(&source, &target, Window { since: None, until });
        assert_eq!((diff.only_source.len(), diff.only_target.len()), (0, 0));
        assert_eq!((diff.both, diff.moved), (1, 1));
    }
}

#[test]
fn window_includes_both_ends_and_leaves_out_undated_keys() {
    let source = dated(&[
        ("a", "2026-01-03"),
        ("b", "2026-01-04"),
        ("c", "2026-01-05"),
        ("d", "2026-01-06"),
        ("z", ""),
    ]);
    let window = Window {
        since: Some(day("2026-01-04")),
        until: Some(day("2026-01-05")),
    };
    let diff = compare(&source, &dated(&[]), window);
    assert_eq!(names(&diff.only_source), ["b", "c"]);
    assert_eq!((diff.undated.keys, diff.undated.one_side), (1, 1));

    // A date on one side is enough, and without a window nothing is left out.
    let (undated, day_4) = (dated(&[("z", "")]), dated(&[("z", "2026-01-04")]));
    for (a, b) in [(&undated, &day_4), (&day_4, &undated)] {
        let diff = compare(a, b, window);
        assert_eq!((diff.both, diff.moved, diff.undated.keys), (1, 1, 0));
    }
    let diff = compare(&undated, &dated(&[]), Window::default());
    assert_eq!(
        (names(&diff.only_source), diff.undated.keys),
        (vec!["z"], 0)
    );
}

#[test]
fn repeated_key_takes_its_earliest_day() {
    let keys = dated(&[("a", "2026-01-05"), ("a", ""), ("a", "2026-01-04")]);
    let diff = compare(&keys, &dated(&[]), Window::default());
    assert_eq!(diff.only_source[0].day, Some(day("2026-01-04")));
    assert_eq!(diff.source.duplicates, 2);
}

#[test]
fn days_from_each_kind_of_column() {
    let one = |array: ArrayRef| {
        day::days(&array, "d").map(|days| days.is_valid(0).then(|| days.value_as_date(0).unwrap()))
    };
    let expected = Some(day("2026-01-04"));

    assert_eq!(
        one(Arc::new(Date32Array::from(vec![20_457]))).unwrap(),
        expected
    );
    for text in [
        "2026-01-04",
        "2026-01-04 10:00:00",
        "2026-01-04T23:30:00+02:00",
    ] {
        assert_eq!(one(strings(&[Some(text)])).unwrap(), expected, "{text}");
    }

    // 23:30 on 3 January in UTC is already 4 January in Oslo.
    let late = TimestampSecondArray::from(vec![20_457 * 86_400 - 1_800]);
    assert_eq!(
        one(Arc::new(late.clone())).unwrap(),
        Some(day("2026-01-03"))
    );
    let oslo = late.with_timezone("Europe/Oslo");
    assert_eq!(one(Arc::new(oslo)).unwrap(), expected);

    for bad in ["04/01/2026", "2026-13-01", "2026-01-045", "soon"] {
        let err = one(strings(&[Some(bad)])).unwrap_err();
        assert!(matches!(err, KeydiffError::BadDate { .. }), "{bad}");
    }
    let number: ArrayRef = Arc::new(Int64Array::from(vec![20_260_104]));
    assert!(matches!(one(number), Err(KeydiffError::NotDates { .. })));
}

#[test]
fn files_have_key_columns_then_the_day() {
    let folder = std::env::temp_dir().join(format!("keydiff-test-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("out.csv");
    let read = || std::fs::read_to_string(&path).unwrap();

    // A key with a comma must be quoted, or it would read back as two columns.
    let source = dated(&[("b,c", "2026-01-04"), ("z", "")]);
    let diff = compare(&source, &dated(&[]), Window::default());
    let date = source.date_column.as_deref();
    let date = date.filter(|date| !source.columns.iter().any(|c| c == date));
    write_missing(&path, &source.columns, date, &diff.only_source).unwrap();
    assert_eq!(read(), "id,day\n\"b,c\",2026-01-04\nz,\n");
    write_by_day(&path, &diff).unwrap();
    assert_eq!(
        read(),
        "day,only_source,only_target,both\n2026-01-04,1,0,0\n,1,0,0\n"
    );

    // A date that is part of the key is not written twice.
    let batch = vec![
        ("id", strings(&[Some("a")])),
        ("day", strings(&[Some("2026-01-04")])),
    ];
    let source = collect(reader(vec![batch]), &columns(&["id", "day"], Some("day"))).unwrap();
    let diff = compare(&source, &dated(&[]), Window::default());
    let date = source.date_column.as_deref();
    let date = date.filter(|date| !source.columns.iter().any(|c| c == date));
    write_missing(&path, &source.columns, date, &diff.only_source).unwrap();
    assert_eq!(read(), "id,day\na,2026-01-04\n");

    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn spilling_to_disk_does_not_change_the_result() {
    // Enough keys to fill blocks and use several threads, with gaps, repeats and dates.
    let side = |skip: usize, budget: usize| {
        let ids: Vec<usize> = (0..300_000).filter(|i| i % skip != 0).collect();
        let columns = |ids: &[usize]| -> Vec<(&str, ArrayRef)> {
            let names = ids.iter().map(|i| format!("{i:0>120}"));
            let days = ids.iter().map(|&i| (i % 30) as i32);
            vec![
                ("id", Arc::new(StringArray::from_iter_values(names))),
                ("day", Arc::new(Date32Array::from_iter_values(days))),
            ]
        };
        let batches = vec![columns(&ids), columns(&ids[..1000])];
        collect_keys(
            reader(batches),
            &self::columns(&["id"], Some("day")),
            &[],
            budget,
        )
        .unwrap()
    };

    let in_memory = (side(1000, DEFAULT_BUDGET), side(777, DEFAULT_BUDGET));
    assert_eq!(in_memory.0.spilled_bytes(), 0);
    let spilled = (side(1000, 1 << 20), side(777, 1 << 20));
    assert!(spilled.0.spilled_bytes() > 0 && spilled.1.spilled_bytes() > 0);

    let expected = compare(&in_memory.0, &in_memory.1, Window::default());
    assert_eq!(expected.source.duplicates, 1000);
    // 0 is a multiple of both, so it is on neither side.
    assert_eq!(expected.only_target.len(), 299);
    assert_eq!(expected.only_source.len(), 386);
    assert_eq!(compare(&spilled.0, &spilled.1, Window::default()), expected);
    // One side spilled and the other not must work too.
    assert_eq!(
        compare(&spilled.0, &in_memory.1, Window::default()),
        expected
    );
}

#[test]
fn whole_floating_point_keys_match_whole_numbers() {
    let numbers: ArrayRef = Arc::new(Float64Array::from(vec![
        Some(1.0),
        Some(-2.0),
        Some(0.5),
        None,
        Some(613_662.0),
    ]));
    let source = collect(reader(vec![vec![("id", numbers)]]), &Columns::default()).unwrap();
    let target = undated(&["1", "-2", "0.5", "613662"]);
    let diff = compare(&source, &target, Window::default());
    assert_eq!((diff.both, diff.source.empty), (4, 1));
    assert!(diff.only_source.is_empty() && diff.only_target.is_empty());
}

#[test]
fn the_same_moment_matches_across_time_zones_and_units() {
    // 2026-01-04 23:30 UTC, which is the next day in Oslo.
    let seconds = 20_457 * 86_400 + 23 * 3_600 + 30 * 60;
    let plain = TimestampSecondArray::from(vec![seconds]);
    let nanos = TimestampNanosecondArray::from(vec![seconds * 1_000_000_000]);
    let spellings: [ArrayRef; 4] = [
        Arc::new(plain.clone()),
        Arc::new(plain.clone().with_timezone("UTC")),
        Arc::new(plain.with_timezone("+05:30")),
        Arc::new(nanos.with_timezone("Europe/Oslo")),
    ];
    let expected = undated(&["2026-01-04T23:30:00"]);
    for spelling in spellings {
        let data_type = spelling.data_type().clone();
        let side = collect(reader(vec![vec![("at", spelling)]]), &Columns::default()).unwrap();
        let diff = compare(&side, &expected, Window::default());
        assert_eq!((diff.both, diff.only_source), (1, vec![]), "{data_type}");
    }
}

#[test]
fn a_date_matches_the_same_date_at_midnight() {
    let midnight = 20_457 * 86_400;
    let columns: [ArrayRef; 4] = [
        Arc::new(Date32Array::from(vec![20_457])),
        Arc::new(Date64Array::from(vec![midnight * 1_000])),
        Arc::new(TimestampSecondArray::from(vec![midnight])),
        Arc::new(TimestampSecondArray::from(vec![midnight]).with_timezone("UTC")),
    ];
    let expected = undated(&["2026-01-04"]);
    for column in columns {
        let data_type = column.data_type().clone();
        let side = collect(reader(vec![vec![("d", column)]]), &Columns::default()).unwrap();
        let diff = compare(&side, &expected, Window::default());
        assert_eq!((diff.both, diff.only_source), (1, vec![]), "{data_type}");
    }

    // A moment after midnight is not the date.
    let later = TimestampMillisecondArray::from(vec![midnight * 1_000 + 1]);
    let batch: Vec<(&str, ArrayRef)> = vec![("d", Arc::new(later))];
    let side = collect(reader(vec![batch]), &Columns::default()).unwrap();
    let diff = compare(&side, &expected, Window::default());
    assert_eq!(names(&diff.only_source), ["2026-01-04T00:00:00.001"]);
}

/// Compares two tables with their values.
fn compare_values(
    source: Vec<(&str, ArrayRef)>,
    target: Vec<(&str, ArrayRef)>,
    date: Option<&str>,
    options: &ValueOptions,
    most: usize,
) -> Diff {
    let columns = columns(&["id"], date);
    let (source, target) = (reader(vec![source]), reader(vec![target]));
    let plan = values::plan(&source.schema(), &target.schema(), &columns.key, options).unwrap();
    // No room at all, so that everything that can goes through the temporary file.
    let read = |reader| collect_keys(reader, &columns, &plan.columns, 0).unwrap();
    let (source, target) = (
        read(Box::new(source) as Box<dyn RecordBatchReader>),
        read(Box::new(target)),
    );
    super::compare(&source, &target, Window::default(), most).unwrap()
}

fn ids(range: std::ops::Range<i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(range))
}

/// The changes as `key column source>target`.
fn changes(diff: &Diff) -> Vec<String> {
    let values = diff.values.as_ref().unwrap();
    let mut all = Vec::new();
    for row in &values.rows {
        for c in &row.changes {
            let text = |v: &Option<String>| v.clone().unwrap_or("-".into());
            let column = &values.columns[c.column].0;
            all.push(format!(
                "{} {column} {}>{}",
                row.key.join("+"),
                text(&c.source),
                text(&c.target)
            ));
        }
    }
    all
}

#[test]
fn finds_changed_values_and_counts_them() {
    let diff = compare_values(
        vec![
            ("id", ids(0..5)),
            (
                "name",
                strings(&[Some("a"), Some("b"), None, Some(""), Some("e")]),
            ),
            (
                "day",
                strings(&[Some("2026-01-02"), Some("2026-01-01"), None, None, None]),
            ),
            ("extra", ids(0..5)),
        ],
        vec![
            (
                "name",
                strings(&[Some("A"), Some("b"), Some(""), Some("d")]),
            ),
            (
                "day",
                strings(&[Some("2026-01-02"), Some("2026-01-03"), None, None]),
            ),
            ("id", ids(0..4)),
            ("other", ids(0..4)),
        ],
        Some("day"),
        &ValueOptions::default(),
        100,
    );
    assert_eq!(
        changes(&diff),
        ["1 day 2026-01-01>2026-01-03", "0 name a>A", "3 name ->d"]
    );
    assert_eq!((diff.both, diff.moved), (4, 1));
    let per_day: Vec<_> = diff
        .by_day
        .iter()
        .map(|(_, n)| (n.both, n.changed))
        .collect();
    assert_eq!(per_day, [(1, 1), (1, 1), (2, 1)]);
    let values = diff.values.unwrap();
    assert_eq!(values.changed, 3);
    assert_eq!(values.columns, [("name".into(), 2), ("day".into(), 1)]);
}

#[test]
fn the_same_value_in_another_type_is_equal() {
    use arrow::array::{BooleanArray, Decimal128Array, Float32Array, TimestampMicrosecondArray};
    let decimals: ArrayRef = Arc::new(
        Decimal128Array::from(vec![1050, 0, -5])
            .with_precision_and_scale(12, 2)
            .unwrap(),
    );
    let floats: ArrayRef = Arc::new(Float64Array::from(vec![10.5, -0.0, -0.05]));
    let singles: ArrayRef = Arc::new(Float32Array::from(vec![10.5, 0.0, -0.05]));
    let texts = strings(&[Some("10.50"), Some("0"), Some("-5e-2")]);
    let times: ArrayRef = Arc::new(
        // The last is 9999-12-31, too far for nanoseconds.
        TimestampMicrosecondArray::from(vec![0, 1_500_000, 253_402_214_400_000_000])
            .with_timezone("+02:00"),
    );
    let written = strings(&[
        Some("1970-01-01"),
        Some("1970-01-01 02:00:01.5+02:00"),
        Some("9999-12-31"),
    ]);
    let flags: ArrayRef = Arc::new(BooleanArray::from(vec![true, false, true]));
    let bits: ArrayRef = Arc::new(Int64Array::from(vec![1, 0, 1]));
    let words = strings(&[Some("True"), Some("f"), Some("1")]);
    for (a, b) in [
        (&decimals, &floats),
        (&decimals, &singles),
        (&floats, &singles),
        (&decimals, &texts),
        (&floats, &texts),
        (&singles, &texts),
        (&times, &written),
        (&flags, &bits),
        (&flags, &words),
    ] {
        for (a, b) in [(a, b), (b, a)] {
            let side = |v: &ArrayRef| vec![("id", ids(0..3)), ("v", v.clone())];
            let diff = compare_values(side(a), side(b), None, &ValueOptions::default(), 100);
            assert_eq!(
                changes(&diff),
                [""; 0],
                "{} {}",
                a.data_type(),
                b.data_type()
            );
        }
    }
}

#[test]
fn a_real_difference_is_not_smoothed_over() {
    let cases: [(ArrayRef, ArrayRef, &str); 5] = [
        // Neighbours that are one and the same as 64-bit floating point.
        (
            Arc::new(Int64Array::from(vec![9_007_199_254_740_993])),
            strings(&[Some("9007199254740992")]),
            "0 v 9007199254740993>9007199254740992",
        ),
        (strings(&[Some("007")]), ids(7..8), "0 v 007>7"),
        (strings(&[Some("n/a")]), ids(0..1), "0 v n/a>0"),
        (
            Arc::new(Float64Array::from(vec![f64::NAN])),
            Arc::new(Float64Array::from(vec![1.0])),
            "0 v NaN>1",
        ),
        (strings(&[Some("a ")]), strings(&[Some("a")]), "0 v a >a"),
    ];
    for (a, b, expected) in cases {
        let side = |v: ArrayRef| vec![("id", ids(0..1)), ("v", v)];
        let diff = compare_values(side(a), side(b), None, &ValueOptions::default(), 100);
        assert_eq!(changes(&diff), [expected]);
    }
}

#[test]
fn tolerance_for_all_numbers_or_for_one_column() {
    let numbers = |values: &[f64]| Arc::new(Float64Array::from(values.to_vec())) as ArrayRef;
    let run = |tolerance, own: &[(&str, f64)]| {
        let options = ValueOptions {
            tolerance,
            tolerances: own.iter().map(|(name, t)| (name.to_string(), *t)).collect(),
            ..Default::default()
        };
        let side = |a: ArrayRef, b: ArrayRef| vec![("id", ids(0..2)), ("a", a), ("b", b)];
        let diff = compare_values(
            side(numbers(&[1.0, 5.0]), numbers(&[1.0, 5.0])),
            side(numbers(&[1.01, 5.02]), numbers(&[1.01, 5.0])),
            None,
            &options,
            100,
        );
        diff.values
            .unwrap()
            .columns
            .iter()
            .map(|(_, n)| *n)
            .collect::<Vec<_>>()
    };
    assert_eq!(run(0.0, &[]), [2, 1]);
    assert_eq!(run(0.01, &[]), [1, 0]);
    assert_eq!(run(0.0, &[("a", 0.1)]), [0, 1]);
}

#[test]
fn keeps_the_first_changed_rows_and_counts_all() {
    let n = 200_000;
    let one = Arc::new(Int64Array::from_iter_values((0..n).map(|_| 1))) as ArrayRef;
    let two = Arc::new(Int64Array::from_iter_values((0..n).map(|i| 1 + i % 2))) as ArrayRef;
    for most in [0, 1, 1_500] {
        let side = |v: &ArrayRef| vec![("id", ids(100_000..100_000 + n)), ("v", v.clone())];
        let diff = compare_values(side(&one), side(&two), None, &ValueOptions::default(), most);
        let values = diff.values.unwrap();
        assert_eq!(values.changed, 100_000);
        let keys: Vec<_> = values.rows.iter().map(|row| row.key[0].clone()).collect();
        let first: Vec<_> = (0..most).map(|i| (100_001 + 2 * i).to_string()).collect();
        assert_eq!(keys, first);
    }
}

#[test]
fn a_plan_names_what_cannot_be_compared() {
    let batch = |names: &[&str]| {
        let columns = names.iter().map(|name| (*name, ids(0..1)));
        reader(vec![columns.collect()]).schema()
    };
    let (a, b) = (
        batch(&["id", "x", "old", "loaded"]),
        batch(&["id", "new", "x"]),
    );
    let plan = |options: ValueOptions| values::plan(&a, &b, &[], &options);
    let ignore = vec!["loaded".to_string()];
    let found = plan(ValueOptions {
        ignore,
        ..Default::default()
    })
    .unwrap();
    let names: Vec<_> = found.columns.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        (names, found.only_source, found.only_target),
        (vec!["x"], vec!["old".into()], vec!["new".into()])
    );

    let error = |options| plan(options).unwrap_err().to_string();
    let columns = vec!["old".to_string()];
    assert_eq!(
        error(ValueOptions {
            columns,
            ..Default::default()
        }),
        "column \"old\" is not in the data"
    );
    let ignore = vec!["typo".to_string()];
    assert_eq!(
        error(ValueOptions {
            ignore,
            ..Default::default()
        }),
        "column \"typo\" is not in the data"
    );
    let ignore = vec!["x".to_string()];
    assert!(
        error(ValueOptions {
            ignore,
            ..Default::default()
        })
        .contains("no column in common")
    );
}
