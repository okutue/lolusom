use arrow::array::{DictionaryArray, Float64Array, RecordBatchIterator, StringViewArray};
use arrow::datatypes::Int32Type;

use super::*;

const SENTENCE: &str = "The parcel was sent on Monday and came back a week later.";

fn starts(text: &str, size: usize) -> Vec<(usize, usize)> {
    let pieces = cut(text, size).into_iter();
    let pieces = pieces.map(|piece| {
        let piece_text = &text[piece.bytes.clone()];
        let length = piece_text.chars().count();
        // The numbers are those of characters.
        let again: String = text.chars().skip(piece.start).take(length).collect();
        assert_eq!(again, piece_text);
        (piece.start, piece.start + length)
    });
    pieces.collect()
}

fn chunks(
    columns: Vec<(&str, ArrayRef)>,
    key: &[&str],
    size: usize,
) -> Result<RecordBatch, String> {
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let schema = batch.schema();
    let key: Vec<String> = key.iter().map(|name| name.to_string()).collect();
    let plan = Plan::new(&schema, "t", &key, &[], size).map_err(|e| e.to_string())?;
    let source = RecordBatchIterator::new([Ok(batch)], schema);
    let chunks = plan.read(Box::new(source));
    let schema = chunks.schema();
    let chunks = chunks.collect::<Result<Vec<_>, _>>();
    let chunks = chunks.map_err(|e| e.to_string())?;
    Ok(arrow::compute::concat_batches(&schema, &chunks).unwrap())
}

fn ids(batch: &RecordBatch) -> Vec<String> {
    let ids = batch["chunk_id"].as_string::<i32>().iter().flatten();
    ids.map(String::from).collect()
}

/// People keep these in their search index. If this test fails, the change must go, not the test: they would have
/// to embed everything again.
#[test]
fn ids_and_cuts_do_not_change_between_versions() {
    let one = |key: ArrayRef, text: &str| {
        let text: ArrayRef = Arc::new(StringArray::from(vec![text]));
        ids(&chunks(vec![("k", key), ("t", text)], &["k"], 1500).unwrap())
    };
    let hello = "59311e7bdab1951c796bffc7b81022d8";
    let keys: [ArrayRef; 4] = [
        Arc::new(Int64Array::from(vec![1])),
        Arc::new(Float64Array::from(vec![1.0])),
        Arc::new(StringArray::from(vec!["1"])),
        Arc::new(["1"].into_iter().collect::<DictionaryArray<Int32Type>>()),
    ];
    for key in keys {
        assert_eq!(one(key, " Hello.\n"), [hello]);
    }
    let two: Vec<(&str, ArrayRef)> = vec![
        ("a", Arc::new(StringArray::from(vec!["x"]))),
        ("b", Arc::new(StringArray::from(vec!["1"]))),
        ("t", Arc::new(StringViewArray::from(vec!["漢字"]))),
    ];
    assert_eq!(
        ids(&chunks(two, &["a", "b"], 100).unwrap()),
        ["e763d7209899a04bb7d4af8ae7c631eb"]
    );

    let s = SENTENCE;
    for (text, expected) in [
        ("x".repeat(101), vec![(0, 72), (72, 101)]),
        (format!("{s}\n\n{s}"), vec![(0, 57), (59, 116)]),
        (format!("{s}\r\n\r\n{s}"), vec![(0, 57), (61, 118)]),
        // A heading stays with its text, and with a heading below it.
        (
            format!("{s}\n\n## Returns\n\n{s} {s}"),
            vec![(0, 57), (59, 128), (129, 186)],
        ),
        (
            format!("{s}\n\n# Orders\n\n## Returns\n\n{s}"),
            vec![(0, 57), (59, 138)],
        ),
        (
            "word ".repeat(60),
            vec![(0, 54), (55, 124), (125, 209), (210, 299)],
        ),
        (
            format!("a{}{} {}", " ".repeat(500), "b".repeat(60), "c".repeat(60)),
            vec![(0, 1), (501, 561), (562, 622)],
        ),
        (
            "今天天气很好，我们去公园散步，看见很多花。".repeat(8),
            vec![(0, 63), (63, 105), (105, 168)],
        ),
        (
            "他说：“今天天气很好。”我们去公园散步，看见很多花。".repeat(6),
            vec![(0, 64), (64, 156)],
        ),
        (
            "彼は「はい。」と言った。それから長い道を歩いて駅に着いた。".repeat(5),
            vec![(0, 29), (29, 58), (58, 145)],
        ),
        (
            "वह घर गया। उसने खाना खाया और सो गया। ".repeat(5),
            vec![(0, 73), (74, 158), (159, 184)],
        ),
        (
            "அவன் வீட்டிற்கு வந்தான். அவள் போனாள். ".repeat(5),
            vec![(0, 37), (38, 138), (139, 189)],
        ),
        (
            "ภาษาไทยไม่มีช่องว่างระหว่างคำ".repeat(6),
            vec![(0, 59), (59, 120), (120, 174)],
        ),
        (
            "هل وصلت الرسالة إلى المكتب؟ نعم، وصلت أمس. ".repeat(5),
            vec![(0, 70), (71, 113), (114, 214)],
        ),
        (
            "오늘은 날씨가 좋습니다. 우리는 공원에 갔습니다. ".repeat(6),
            vec![(0, 69), (70, 167)],
        ),
        (
            "Er sagte: „Das ist gut.“ Dann ging er am 12. Mai mit Dr. Weber nach Hause. ".repeat(4),
            vec![(0, 99), (100, 174), (175, 224), (225, 299)],
        ),
        (
            "Il a dit : « C’est bien ! » Puis il est parti avec 12\u{202f}345 € en poche. "
                .repeat(4),
            vec![(0, 27), (28, 69), (70, 167), (168, 209), (210, 279)],
        ),
        (
            "👨\u{200d}👩\u{200d}👧\u{200d}👦".repeat(30),
            vec![(0, 91), (91, 154), (154, 210)],
        ),
        (
            "ამანათი გვიან მოვიდა. ყუთი ღია იყო. ".repeat(4),
            vec![(0, 71), (72, 143)],
        ),
        ("🇳🇱🇧🇪".repeat(40), vec![(0, 54), (54, 82), (82, 160)]),
        (
            "e\u{301}".repeat(120),
            vec![(0, 82), (82, 116), (116, 206), (206, 240)],
        ),
        (
            format!("e{}", "\u{301}".repeat(250)),
            vec![(0, 100), (100, 200), (200, 251)],
        ),
        (" \n\u{3000}".into(), vec![]),
        ("  Hello.\n".into(), vec![(2, 8)]),
    ] {
        assert_eq!(starts(&text, 100), expected, "{text}");
    }
}

#[test]
fn a_change_changes_few_pieces() {
    // Words of a made-up text, always the same.
    let mut seed = 5u64;
    let mut next = |below: usize| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as usize % below
    };
    let syllables = [
        "ta", "ri", "mon", "ve", "sul", "ka", "do", "len", "pi", "ora",
    ];
    let mut words: Vec<String> = Vec::new();
    for at in 0..12_000 {
        let word: String = (0..1 + next(4)).map(|_| syllables[next(10)]).collect();
        words.push(match at % 11 {
            10 => word + ".",
            _ => word,
        });
    }
    let of = |words: &[String]| {
        let text = words.join(" ");
        let pieces = cut(&text, 1000).into_iter();
        pieces
            .map(|piece| text[piece.bytes].to_string())
            .collect::<Vec<_>>()
    };
    let before = of(&words);
    assert!(before.len() > 60);
    let mut changed = 0;
    for at in [0, 3, 700, 4000, 6500, 9000, 11_990, 12_000] {
        let mut words = words.clone();
        words.splice(
            at..at,
            ["some", "words", "more", "at", "this", "place."].map(String::from),
        );
        let known: std::collections::HashSet<&String> = before.iter().collect();
        changed += of(&words)
            .iter()
            .filter(|piece| !known.contains(piece))
            .count();
    }
    // Eight changes. With pieces of one length, most of what comes after each would be new.
    assert!(changed <= 20, "{changed}");
}

/// Whether a sentence that ends like this is one, and what follows is the next.
#[test]
fn sentences_end_where_people_end_them() {
    let filler = "some words without any end between them and then a few more of ";
    let cuts_after = |first: &str, second: &str| {
        // The only place that is better than a space.
        let text = format!("{filler}{first}{second}{filler}{filler}");
        let start = filler.chars().count() + first.chars().count();
        starts(&text, 130)[0].1 == start
    };
    for (first, second) in [
        ("the house.", " He "),
        ("it.", " He "),
        ("(the house).", " He "),
        ("\"the house\".", " He "),
        ("**the house**.", " He "),
        ("the house.[1][12]", " He "),
        ("the house...", " He "),
        ("„the house.“", " Er "),
        ("»the house.«", " Er "),
        ("« the house. »", " Il "),
        ("« the house\u{a0}! »", " Il "),
        ("50%.", " He "),
        ("the year 2024.", " He "),
        ("cafe\u{301}.", " He "),
        ("வந்தான்.", " அவள் "),
        ("他。”", "我"),
        ("彼．", "そ"),
    ] {
        assert!(cuts_after(first, second), "{first}{second}");
    }
    for (first, second) in [
        ("see Dr.", " Smith "),
        ("e.g.", " This "),
        ("the 12.", " May "),
        ("No.", " Five "),
        ("really?", " he asked "),
        ("about 3.", " 5 "),
        ("「はい。」", "と"),
        ("5．", "5"),
        ("« bien", " ! "),
        ("« bien !", " » "),
    ] {
        assert!(!cuts_after(first, second), "{first}{second}");
    }
}

/// What a person would keep together stays together, though there is a place to cut within it.
#[test]
fn titles_questions_and_rows_stay_whole() {
    let s = SENTENCE;
    let first = |text: String, size: usize| text[cut(&text, size)[0].bytes.clone()].to_string();
    // The first piece could have ended after the title too.
    for title in [
        "Returns",
        "3. RETURNS",
        "Who pays for this?",
        "**Who pays for this?**",
        "The buyer sends:",
    ] {
        assert_eq!(
            first(format!("{s}\n\n{title}\n\n{s} {s}"), 100),
            s,
            "{title}"
        );
        assert_eq!(
            first(format!("{s}\r\n\r\n{title}\r\n\r\n{s} {s}"), 100),
            s,
            "{title}"
        );
    }
    // A heading is the best place if there is an empty line below it. In code there is not.
    let paragraphs = format!("{s}\n\n{s}\n\n");
    assert_eq!(
        first(format!("{paragraphs}# Returns\n\n{s}\n\n{s}"), 200),
        paragraphs.trim_end()
    );
    let code = "PORT=1 run --now";
    let text = format!("{s}\n\n{code}\n\n# a comment\n{code}\n\n{code}\n{code}\n");
    assert_eq!(first(text, 110), s);
    // Rows with sentences in them.
    let row = |i: usize| format!("| {i} | It came late. The box was open | yes |\n");
    let long = |i: usize| {
        format!(
            "{i},It came late. The box was open. {},yes\n",
            "and more ".repeat(12)
        )
    };
    let table: String = (0..60).map(row).collect();
    let file: String = (0..60).map(long).collect();
    for (text, size) in [(table, 300), (file, 900)] {
        for piece in cut(&text, size) {
            assert!(
                text[..piece.bytes.start].is_empty() || text[..piece.bytes.start].ends_with('\n')
            );
        }
    }
}

#[test]
fn records_that_differ_only_in_the_middle_come_together_again() {
    let same = "no alarm, the battery is fine and nothing else was found today ".repeat(3);
    let text = |more: usize| {
        let rows = (0..500).filter(|i| *i != 3 || more == 1);
        rows.map(|i| format!("Station 12: {same}{i} degrees, {same}\n"))
            .collect::<String>()
    };
    let pieces = |text: &str| {
        let pieces = cut(text, 1500).into_iter();
        pieces
            .map(|piece| text[piece.bytes].to_string())
            .collect::<std::collections::HashSet<_>>()
    };
    let (before, after) = (pieces(&text(0)), pieces(&text(1)));
    assert!(before.len() > 100 && after.difference(&before).count() <= 6);
}

#[test]
fn code_and_logs_are_no_headings() {
    let line = "x = 1  # nothing else on this line of the program\n";
    // The empty line is better than the line before the comment.
    let code = format!("{0}# a comment\n{0}\n{0}{0}{0}", line);
    assert_eq!(starts(&code, 200)[1].0, 2 * line.len() + 13);
    // Lines that all end alike, as in a log. One more line changes few pieces.
    let log = |extra: usize| {
        let lines = (0..2000).filter(|i| i % 700 != 3 || i / 700 < extra);
        let lines =
            lines.map(|i| format!("2026-01-01T{:02}:{:02} INFO all is well\n", i / 60, i % 60));
        let text: String = lines.collect();
        let pieces = cut(&text, 1000).into_iter();
        pieces
            .map(|piece| text[piece.bytes].to_string())
            .collect::<std::collections::HashSet<_>>()
    };
    let (before, after) = (log(1), log(2));
    assert!(before.len() > 60 && after.difference(&before).count() <= 4);
}

#[test]
fn long_letters_and_large_kept_values_take_no_more_time_or_memory() {
    // This took minutes when each piece looked at all that is left.
    let text = format!("e{}", "\u{301}".repeat(3_000_000));
    assert_eq!(cut(&text, 100).len(), 30_001);
    let schema = Schema::new(vec![
        Field::new("k", DataType::Utf8, true),
        Field::new("t", DataType::Utf8, true),
        Field::new("more", DataType::Utf8, true),
    ]);
    let names = |name: &str| [name.to_string()];
    let plan = Plan::new(&schema, "t", &names("k"), &names("more"), 100).unwrap();
    let columns: Vec<ArrayRef> = ["k".into(), "word ".repeat(2000), "m".repeat(1 << 20)]
        .map(|text| Arc::new(StringArray::from(vec![text])) as ArrayRef)
        .into();
    let batch = RecordBatch::try_new(Arc::new(schema.clone()), columns).unwrap();
    let source = RecordBatchIterator::new([Ok(batch)], Arc::new(schema));
    let rows = plan
        .read(Box::new(source))
        .map(|batch| batch.unwrap().num_rows());
    assert!(rows.max().unwrap() <= 9);
}

#[test]
fn repeated_pieces_have_their_own_ids() {
    let text = format!("{SENTENCE}\n\n").repeat(4);
    let key: ArrayRef = Arc::new(StringArray::from(vec!["a", "b"]));
    let texts: ArrayRef = Arc::new(StringArray::from(vec![text.as_str(), &text]));
    let batch = chunks(vec![("k", key), ("t", texts)], &["k"], 100).unwrap();
    let ids = ids(&batch);
    assert_eq!(ids.len(), 8);
    assert_eq!(
        ids.iter().collect::<std::collections::HashSet<_>>().len(),
        8
    );
    assert_eq!(
        batch["chunk"]
            .as_primitive::<arrow::datatypes::Int64Type>()
            .values()[4..],
        [0, 1, 2, 3]
    );
}

#[test]
fn mistakes_are_errors() {
    let text: ArrayRef = Arc::new(StringArray::from(vec![Some("a"), None, Some(" ")]));
    let key: ArrayRef = Arc::new(StringArray::from(vec![Some("x"), None, Some("")]));
    // Only a text needs a key.
    assert_eq!(
        chunks(vec![("k", key.clone()), ("t", text)], &["k"], 100)
            .unwrap()
            .num_rows(),
        1
    );
    let text: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "c"]));
    let error = |columns, key: &[&str], size| chunks(columns, key, size).unwrap_err();
    let all = || vec![("k", key.clone()), ("t", text.clone())];
    assert!(error(all(), &["k"], 100).contains("without a key: \"k\" is null or empty where"));
    assert!(error(all(), &["k"], 99).contains("at least 100"));
    assert!(error(all(), &["K"], 100).contains("\"K\" is not in the data"));
    assert!(error(all(), &[], 100).contains("key must name"));
    assert!(error(all(), &["k", "k"], 100).contains("key has \"k\" twice"));
    // The column of the pieces has this name.
    let named: Vec<(&str, ArrayRef)> = vec![("text", key.clone()), ("t", text.clone())];
    assert!(error(named, &["text"], 100).contains("two columns \"text\""));
    let numbers: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
    assert!(
        error(vec![("k", key.clone()), ("t", numbers)], &["k"], 100).contains("is Int64, not text")
    );
}
