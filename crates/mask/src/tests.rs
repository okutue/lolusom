use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::array::*;
use arrow::compute::{cast, concat_batches};
use arrow::datatypes::*;

use crate::rare::{RARE, count_up_to};
use crate::value::{Factor, RunKey, Tokens};
use crate::{How, MaskError, Plan, count};

const KEY: &[u8] = b"0123456789abcdef";

fn tokens(column: &str) -> Tokens {
    let run = RunKey::new(KEY);
    Tokens::new(run.column(column), run.shift())
}

type Columns = Vec<(&'static str, ArrayRef)>;

fn reader(columns: Columns) -> Box<dyn RecordBatchReader + Send> {
    let columns = columns.into_iter().map(|(name, array)| (name, array, true));
    let batch = RecordBatch::try_from_iter_with_nullable(columns).unwrap();
    let schema = batch.schema();
    Box::new(RecordBatchIterator::new([Ok(batch)], schema))
}

fn plan(columns: &Columns, how: &[(&str, &str)], same: &[(&str, &str)]) -> Result<Plan, MaskError> {
    let how = how
        .iter()
        .map(|(name, how)| (name.to_string(), how.parse().unwrap()));
    let same = same
        .iter()
        .map(|(name, other)| (name.to_string(), other.to_string()));
    let schema = reader(columns.clone()).schema();
    Plan::new(&schema, Some(KEY), &how.collect(), &same.collect())
}

fn mask(columns: Columns, how: &[(&str, &str)]) -> RecordBatch {
    let masked = plan(&columns, how, &[]).unwrap().read(reader(columns));
    let schema = masked.schema();
    concat_batches(&schema, &masked.collect::<Result<Vec<_>, _>>().unwrap()).unwrap()
}

fn texts(values: &[Option<&str>]) -> ArrayRef {
    Arc::new(StringArray::from(values.to_vec()))
}

fn ints(values: &[i64]) -> ArrayRef {
    Arc::new(Int64Array::from(values.to_vec()))
}

fn shown(array: &ArrayRef) -> Vec<Option<String>> {
    let text = cast(array, &DataType::Utf8).unwrap();
    text.as_string::<i32>()
        .iter()
        .map(|text| text.map(String::from))
        .collect()
}

#[test]
fn tokens_do_not_change_between_versions() {
    // From another program with the same rules, in Python.
    assert_eq!(RunKey::new(KEY).shift(), 21);
    let mut tokens = tokens("c");
    for (text, token) in [
        ("123", "390"),
        (
            "12345678901234567890123456789012345678",
            "63420892737646489015740442750881774920",
        ),
        ("9223372036854775813", "9874713264527958535"),
        ("-0012", "-0089"),
        (" 123 ", " 390 "),
        ("Acme Ltd", "Chiy Ccr"),
        ("ACME  LTD ", "CHIY  CCR "),
        ("Café 12", "Roxŀ 60"),
        ("O-", "H-"),
        ("M", "U"),
        ("2434.10", "7851.56"),
        ("2026-01-31T10:00:00Z", "2026-02-21T10:00:00Z"),
        ("2026-13-05", "6835-24-24"),
        ("8999-12-31", "7581-39-74"),
        ("9912-10-05", "6907-62-16"),
        ("2199-12-31", "1800-01-21"),
        ("9999-12-31 23:59:59", "9999-12-31 23:59:59"),
        ("2026-01-31 10:15 -4711", "6788-25-13 55:86 -9578"),
        ("5", "1"),
        ("1234567890123456", "5263227175197130"),
        ("9007199254740993", "9297792039934423"),
        ("O’Brien", "V’Jqjji"),
        ("€ 12", "€ 49"),
        ("9999-12-31", "9999-12-31"),
        (
            "550e8400-e29b-41d4-a716-446655440000",
            "555j0744-l30s-75f7-p816-209538265154",
        ),
        (
            "jan.de.vries-bakker@example-company.com",
            "bbn.vd.ebomb-hiwppl@drboewy-stpllad.ape",
        ),
        (
            "the cat sat on the mat today",
            "<28 chars, 7 words, #88e493a34638bac63052599584ccc902>",
        ),
        (
            "東京",
            "<2 chars, 1 words, #d779adeabf999bf5448457525b922599>",
        ),
        ("-", "<1 chars, 1 words, #6a237e67758a99f4e6c027f7271e7aec>"),
        ("", ""),
        ("  ", "  "),
        ("000", "000"),
    ] {
        assert_eq!(tokens.text(text), token, "{text}");
    }
    assert_eq!(tokens.whole(123), 390);
    assert_eq!(tokens.bytes(&[0, 1]), [0xec, 0x0c]);
    let long: Vec<u8> = (0..16).collect();
    let token = [
        0x28, 0x1a, 0x92, 0xa4, 0x14, 0x35, 0xbd, 0x75, 0xd3, 0x04, 0xe7, 0x5b, 0x24, 0x72, 0xeb,
        0x2f,
    ];
    assert_eq!(tokens.bytes(&long), token);
    let factor = Factor::of(&RunKey::new(KEY).column("c"));
    assert_eq!(
        (factor.whole(1050), factor.whole(-5)),
        (Some(1896), Some(-9))
    );
    assert_eq!(factor.float(10.5), 18.9643516125);
}

#[test]
fn different_values_stay_different_in_every_small_shape() {
    let letters = || (b'a'..=b'z').map(char::from);
    let two = letters().flat_map(|a| letters().map(move |b| format!("{a}{b}")));
    let small: Vec<String> = two.collect();
    let shapes: Vec<Vec<String>> = vec![
        (0..10_000).map(|n| n.to_string()).collect(),
        (0..10_000).map(|n| format!("{n:04}")).collect(),
        (0..10_000).map(|n| format!("-{n}")).collect(),
        (0..1000)
            .map(|n| format!("{}.{:02}", n / 100, n % 100))
            .collect(),
        small.iter().map(|text| text.to_uppercase()).collect(),
        small
            .iter()
            .map(|text| text[..1].to_uppercase() + &text[1..])
            .collect(),
        small
            .iter()
            .map(|text| format!("é{}", &text[1..]))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect(),
        // All that looks like a date, whether it is one or not.
        (0..10_000)
            .map(|n| format!("2026-{:02}-{:02}", n / 100, n % 100))
            .collect(),
        small,
    ];
    let mut tokens = tokens("x");
    let mut all = HashSet::new();
    let mut values = HashSet::new();
    for value in shapes.into_iter().flatten() {
        let token = tokens.text(&value);
        assert_eq!(token.len(), value.len(), "{value} {token}");
        all.insert(token);
        values.insert(value);
    }
    assert_eq!(all.len(), values.len());
}

#[test]
fn whole_numbers_keep_their_size_and_fit_their_type() {
    let mut tokens = tokens("x");
    let edges = [
        1 << 63,
        1 << 64,
        10i128.pow(18),
        10i128.pow(19),
        10i128.pow(37),
    ];
    let near = edges.iter().flat_map(|edge| edge - 300..edge + 300);
    let near: Vec<i128> = near
        .chain(10i128.pow(38) - 300..10i128.pow(38))
        .chain(1..300)
        .collect();
    let mut all = HashSet::new();
    for &number in &near {
        let token = tokens.whole(number);
        assert_eq!(token.to_string().len(), number.to_string().len());
        assert_eq!(token < 1 << 63, number < 1 << 63, "{number}");
        assert_eq!(token < 1 << 64, number < 1 << 64, "{number}");
        assert_eq!(tokens.text(&number.to_string()), token.to_string());
        if -number != i64::MIN.into() {
            assert_eq!(tokens.whole(-number), -token);
        }
        all.insert(token);
    }
    assert_eq!(all.len(), near.iter().collect::<HashSet<_>>().len());
    assert_eq!(
        (tokens.whole(0), tokens.whole(i64::MIN.into())),
        (0, i64::MIN.into())
    );
}

#[test]
fn one_number_has_one_token_in_every_type() {
    let ids = ints(&[7, 1234, 0, -56, 2_000_000_000]);
    let same = |array: ArrayRef| shown(mask(vec![("id", array)], &[]).column(0));
    let expected = same(ids.clone());
    assert_eq!(expected[2].as_deref(), Some("0"));
    for data_type in [
        DataType::Int32,
        DataType::Decimal128(18, 0),
        DataType::Decimal64(12, 0),
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
    ] {
        assert_eq!(
            same(cast(&ids, &data_type).unwrap()),
            expected,
            "{data_type}"
        );
    }
    // Pandas makes floats of ids if one is missing, and a decimal can have places.
    for data_type in [DataType::Float64, DataType::Decimal128(18, 2)] {
        let masked = mask(vec![("id", cast(&ids, &data_type).unwrap())], &[]);
        assert_eq!(
            shown(&cast(masked.column(0), &DataType::Int64).unwrap()),
            expected
        );
    }
}

#[test]
fn numbers_with_places_stay_different_and_as_large() {
    let cents: Vec<i128> = (-20_000..20_000).collect();
    let decimals: Decimal128Array = cents.iter().map(|&n| Some(n)).collect();
    let decimals = decimals.with_precision_and_scale(9, 2).unwrap();
    let masked = mask(vec![("x", Arc::new(decimals))], &[]);
    let masked = masked.column(0).as_primitive::<Decimal128Type>();
    assert_eq!(masked.data_type(), &DataType::Decimal128(9, 2));
    let floats: ArrayRef = Arc::new(Float64Array::from_iter_values(
        cents.iter().map(|&n| n as f64 / 100.0),
    ));
    let floats = mask(vec![("x", floats)], &[]);
    let floats = floats.column(0).as_primitive::<Float64Type>();
    for ((&cents, &token), float) in cents.iter().zip(masked.values()).zip(floats.values()) {
        assert_eq!(cents.signum(), token.signum());
        assert_eq!(
            cents.to_string().len(),
            token.to_string().len(),
            "{cents} {token}"
        );
        // 10.50 is as long as 10.5, in both.
        assert_eq!(
            (token as f64 / 100.0).to_bits(),
            (float + 0.0).to_bits(),
            "{cents}"
        );
    }
    assert_eq!(
        masked.values().iter().collect::<HashSet<_>>().len(),
        cents.len()
    );

    let mut tokens = tokens("x");
    let mut float = |n: f64| tokens.float(n, &format!("{n:e}"));
    for number in [
        f64::MAX,
        f64::MIN_POSITIVE,
        5e-324,
        1e300,
        0.1 + 0.2,
        1e15,
        123_456_789_012_345_680.0,
    ] {
        let token = float(number);
        assert!(token.is_finite() && token > 0.0, "{number}");
        let times = token / number;
        assert!((0.05..20.0).contains(&times), "{number:e} {token:e}");
    }
    assert!(float(f64::NAN).is_nan());
    assert_eq!(float(f64::NEG_INFINITY), f64::NEG_INFINITY);
    assert!(float(-0.0).is_sign_positive());
}

#[test]
fn only_a_whole_date_is_a_date() {
    let mut tokens = tokens("x");
    for (text, moved) in [
        ("2026-01-31", "2026-02-21"),
        (" 2026-01-31 09:30 ", " 2026-02-21 09:30 "),
        (
            "2026-01-31T09:30:15.123456+02:00",
            "2026-02-21T09:30:15.123456+02:00",
        ),
        ("2026-01-31 09:30:15 +0200", "2026-02-21 09:30:15 +0200"),
        ("2024-02-29t23:59z", "2024-03-21t23:59z"),
    ] {
        assert_eq!(tokens.text(text), moved);
    }
    // Whatever else is there would stay as it is.
    for text in [
        "2026-01-31 Anna Smit",
        "2026-01-31-JANSEN",
        "2026-01-31T",
        "2026-01-31 09:30 x",
        "2026-02-30",
        "0000-01-01",
        "2026-01-31T24:00",
        "2026-01-31 09:30:15.",
        "2026-01-31T09:30+2",
        "2026-01-31T09:30 ",
        "2026-01-31T09:30:15.1234567890",
    ] {
        let token = tokens.text(text);
        let is_moved = token.starts_with("2026-02-21") || token.starts_with("2026-03-23");
        assert_eq!(is_moved, text == "2026-01-31T09:30 ", "{text} {token}");
    }
    let token = tokens.text("2026-01-31 Anna Smit");
    assert!(!token.contains("Anna") && !token.contains("Smit"));
}

#[test]
fn dates_move_together_in_every_type() {
    let days = Date32Array::from(vec![
        Some(20_000),
        None,
        Some(0),
        Some(2_932_896),
        Some(i32::MIN),
        Some(-719_162),
    ]);
    let text = texts(&[
        Some("2024-10-04"),
        None,
        Some("1970-01-01"),
        Some("9999-12-31"),
        None,
        Some("0001-01-01"),
    ]);
    let time = |unit| {
        cast(
            &days.slice(0, 4),
            &DataType::Timestamp(unit, Some("Europe/Paris".into())),
        )
    };
    let masked = mask(
        vec![
            ("day", Arc::new(days.slice(0, 4))),
            ("text", text.slice(0, 4)),
            ("s", time(TimeUnit::Second).unwrap()),
            ("us", time(TimeUnit::Microsecond).unwrap()),
        ],
        &[],
    );
    let expected = [
        Some("2024-10-25"),
        None,
        Some("1970-01-22"),
        Some("9999-12-31"),
    ];
    let expected = expected.map(|day| day.map(String::from));
    assert_eq!(shown(masked.column(0)), expected);
    assert_eq!(shown(masked.column(1)), expected);
    for i in [2, 3] {
        assert!(
            masked
                .column(i)
                .data_type()
                .to_string()
                .contains("Europe/Paris")
        );
        // The day in Paris.
        let day = cast(masked.column(i), &DataType::Date32).unwrap();
        assert_eq!(shown(&day), expected);
    }
    // No two become the same at the ends, and nothing is too large.
    let ends = |from: i32| (from - 100..from + 100).chain([i32::MIN, i32::MAX]);
    for end in [-719_162, 2_567_655] {
        let all: Vec<i32> = ends(end).collect();
        let masked = mask(vec![("d", Arc::new(Date32Array::from(all.clone())))], &[]);
        let moved: HashSet<_> = masked
            .column(0)
            .as_primitive::<Date32Type>()
            .values()
            .iter()
            .collect();
        assert_eq!(moved.len(), all.len());
    }
    let nanoseconds = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
    let array = TimestampNanosecondArray::from(nanoseconds.to_vec());
    let masked = mask(vec![("t", Arc::new(array))], &[]);
    let moved = masked
        .column(0)
        .as_primitive::<TimestampNanosecondType>()
        .values();
    let day = 86_400_000_000_000i64;
    assert_eq!(moved[2..5], [21 * day - 1, 21 * day, 21 * day + 1]);
    assert_eq!(moved.iter().collect::<HashSet<_>>().len(), 7);
}

#[test]
fn long_values_leave_nothing_in_place() {
    let mut tokens = tokens("x");
    let long = "h".repeat(200);
    let token = tokens.text(&long);
    let stay = token.chars().filter(|&c| c == 'h').count();
    assert!(token.len() == 200 && stay < 30, "{stay}");
    assert!(
        tokens
            .text(&"h".repeat(201))
            .starts_with("<201 chars, 1 words, #")
    );
    assert_ne!(tokens.text(&long.replacen('h', "i", 1))[1..], token[1..]);
    assert_eq!(tokens.text("one two three four five").split(' ').count(), 5);
    assert!(
        tokens
            .text("one two three four five six")
            .starts_with("<27 chars, 6 words, #")
    );
}

#[test]
fn scaled_numbers_stay_different_and_in_order() {
    let factor = Factor::of(&RunKey::new(KEY).column("x"));
    let scaled: Vec<i128> = (-20_000..=20_000)
        .map(|n| factor.whole(n).unwrap())
        .collect();
    assert!(scaled.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!((scaled[20_000], -scaled[0]), (0, scaled[40_000]));
    assert_eq!(factor.whole(i128::MAX), None);
    let amounts = cast(&ints(&[100, 0, -5]), &DataType::Decimal128(5, 2)).unwrap();
    let masked = mask(vec![("x", amounts)], &[("x", "scale")]);
    assert_eq!(masked.column(0).data_type(), &DataType::Decimal128(6, 2));

    let large = vec![("x", ints(&[5_000_000_000_000_000_000]))];
    let error = plan(&large, &[("x", "scale")], &[])
        .unwrap()
        .read(reader(large))
        .next();
    let error = error.unwrap().unwrap_err().to_string();
    assert!(
        error.contains("column \"x\" has a number that does not fit") && !error.contains("5000")
    );
}

#[test]
fn a_part_of_a_table_brings_nothing_else() {
    let whole = StringArray::from(vec![Some("Jan Bakker"), Some("Eva Smit"), None, Some("x")]);
    let secret = Int64Array::new(vec![51_000, 99_000].into(), Some(vec![true, false].into()));
    let words: DictionaryArray<Int32Type> = ["Piet Vos", "Eva Smit"].into_iter().collect();
    let metadata = HashMap::from([("note".to_string(), "customers of Bakker".to_string())]);
    let field = |name: &str, array: &dyn Array| {
        Field::new(name, array.data_type().clone(), true).with_metadata(metadata.clone())
    };
    let part = whole.slice(2, 2);
    let words = words.slice(0, 1).into_data();
    let words = concat_words(&words);
    let columns: Vec<ArrayRef> = vec![Arc::new(part), Arc::new(secret), words];
    let fields = ["name", "pay", "word"]
        .iter()
        .zip(&columns)
        .map(|(name, array)| field(name, array));
    let schema = Schema::new_with_metadata(fields.collect::<Vec<_>>(), metadata.clone());
    let batch = RecordBatch::try_new(Arc::new(schema), columns).unwrap();
    for how in [How::Token, How::Keep] {
        let how: HashMap<String, How> = ["name", "pay", "word"]
            .map(|name| (name.into(), how))
            .into();
        let plan = Plan::new(&batch.schema(), Some(KEY), &how, &HashMap::new()).unwrap();
        let source = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut masked = plan.read(Box::new(source));
        let masked = masked.next().unwrap().unwrap();
        assert!(masked.schema().metadata().is_empty());
        assert!(
            masked
                .schema()
                .fields()
                .iter()
                .all(|field| field.metadata().is_empty())
        );
        for array in masked.columns() {
            let data = array.to_data();
            assert!(data.child_data().is_empty() && data.offset() == 0);
            for buffer in data.buffers() {
                let bytes = buffer.as_slice();
                for real in [&b"Bakker"[..], b"Smit", &99_000i64.to_le_bytes()] {
                    assert!(!bytes.windows(real.len()).any(|part| part == real));
                }
            }
        }
    }
}

/// A category of two rows, with more names than are used.
fn concat_words(words: &ArrayData) -> ArrayRef {
    let words = DictionaryArray::<Int32Type>::from(words.clone());
    let keys = Int32Array::from(vec![0, 0]);
    Arc::new(DictionaryArray::new(keys, words.values().clone()))
}

#[test]
fn values_on_few_rows_are_hidden_if_asked() {
    let cities = ["Oslo"; 5]
        .into_iter()
        .chain(["Bergen"; 4])
        .chain(["ACME", " acme", "Acme", "acme", "acMe "]);
    let mut cities: Vec<Option<&str>> = cities.map(Some).collect();
    cities.extend([None, Some(" ")]);
    let columns = vec![
        ("city", texts(&cities)),
        ("id", ints(&(0..16).collect::<Vec<_>>())),
    ];
    let plan = |columns: &Columns| plan(columns, &[("city", "rare")], &[]).unwrap();
    let read = |counted: Columns| {
        let plan = plan(&columns);
        assert_eq!(plan.rare(), ["city"]);
        let counts = count(reader(counted), &plan.rare()).unwrap();
        plan.with_counts(counts)
            .read(reader(columns.clone()))
            .collect::<Result<Vec<_>, _>>()
    };
    let masked = read(columns.clone()).unwrap();
    let masked = shown(masked[0].column(0));
    let rare = |i: usize| masked[i].as_deref() == Some(RARE);
    assert!((0..5).all(|i| !rare(i)) && (5..9).all(rare) && (9..14).all(|i| !rare(i)));
    assert_eq!(masked[14..], [None, Some(" ".to_string())]);

    // A source that can be read once has nothing the second time.
    let nothing = columns
        .iter()
        .map(|(name, array)| (*name, array.slice(0, 0)))
        .collect();
    let error = read(nothing).unwrap_err().to_string();
    assert!(
        error.contains("0 rows the first time and 16 the second"),
        "{error}"
    );
    let error = count_up_to(reader(columns.clone()), &["city".to_string()], 2)
        .err()
        .unwrap();
    assert!(error.to_string().contains("\"city\" has more than"));
}

#[test]
fn the_same_for_batches_of_any_size() {
    let n = 40_000;
    let ids: Vec<i64> = (0..n).map(|i| i * 7919 % 10_007).collect();
    let names: Vec<String> = ids.iter().map(|id| format!("Name {id}")).collect();
    let columns: Columns = vec![
        ("id", ints(&ids)),
        ("name", Arc::new(StringArray::from(names))),
    ];
    let whole = mask(columns.clone(), &[]);
    let batch = reader(columns.clone()).next().unwrap().unwrap();
    for size in [777, 8191, 8192, 8193] {
        let starts = (0..n as usize).step_by(size);
        let parts: Vec<_> = starts
            .map(|at| Ok(batch.slice(at, size.min(n as usize - at))))
            .collect();
        let source = Box::new(RecordBatchIterator::new(parts, batch.schema()));
        let masked = plan(&columns, &[], &[]).unwrap().read(source);
        let masked: Vec<_> = masked.collect::<Result<_, _>>().unwrap();
        assert_eq!(
            concat_batches(&whole.schema(), &masked).unwrap(),
            whole,
            "{size}"
        );
    }
}

#[test]
fn names_and_keys_decide_what_joins() {
    let ids = ints(&[1, 22, 333]);
    let read = |name: &'static str, key: Option<&[u8]>, same: &[(&str, &str)]| {
        let same = same
            .iter()
            .map(|(name, other)| (name.to_string(), other.to_string()))
            .collect();
        let columns = vec![(name, ids.clone())];
        let plan = Plan::new(
            &reader(columns.clone()).schema(),
            key,
            &HashMap::new(),
            &same,
        )
        .unwrap();
        plan.read(reader(columns))
            .next()
            .unwrap()
            .unwrap()
            .column(0)
            .clone()
    };
    let orders = read("customer_id", Some(KEY), &[]);
    assert_eq!(&read("id", Some(KEY), &[("id", "customer_id")]), &orders);
    assert_ne!(&read("id", Some(KEY), &[]), &orders);
    assert_ne!(
        &read("customer_id", Some(b"another key of 16"), &[]),
        &orders
    );
    assert_ne!(
        &read("customer_id", None, &[]),
        &read("customer_id", None, &[])
    );
}

#[test]
fn mistakes_are_errors_before_any_row() {
    let list = ListArray::from_iter_primitive::<Int32Type, _, _>([Some(vec![Some(1)])]);
    let time: ArrayRef = Arc::new(Time64MicrosecondArray::from(vec![5]));
    let day: ArrayRef = Arc::new(Date32Array::from(vec![5]));
    let columns: Columns = vec![("day", day), ("name", texts(&[Some("x")]))];
    let error = |columns: &Columns, how: &[(&str, &str)], same: &[(&str, &str)]| {
        plan(columns, how, same).err().unwrap().to_string()
    };
    assert_eq!(
        error(&columns, &[("cty", "keep")], &[]),
        "column \"cty\" of how is not in the data"
    );
    assert_eq!(
        error(&columns, &[], &[("Day", "x")]),
        "column \"Day\" of same is not in the data"
    );
    assert_eq!(
        error(&columns, &[("day", "token")], &[]),
        "column \"day\" is Date32, so it can be 'shift', 'keep', 'drop', and not 'token'"
    );
    assert_eq!(
        error(&columns, &[("day", "drop"), ("name", "drop")], &[]),
        "how drops every column"
    );
    let times: Columns = vec![("at", time)];
    assert_eq!(
        error(&times, &[], &[]),
        "column \"at\" is Time64(µs), which cannot be masked: choose in how from 'keep', 'drop'"
    );
    assert!(plan(&times, &[("at", "keep")], &[]).is_ok());
    let lists: Columns = vec![("l", Arc::new(list)), ("x", ints(&[1]))];
    assert!(
        error(&lists, &[], &[])
            .ends_with("is a List, which cannot be masked: choose in how from 'drop'")
    );
    assert!(error(&lists, &[("l", "keep")], &[]).ends_with("and not 'keep'"));
    let masked = mask(lists, &[("l", "drop")]);
    assert_eq!(masked.schema().fields().len(), 1);
    let short = Plan::new(
        &Schema::empty(),
        Some(b"short"),
        &HashMap::new(),
        &HashMap::new(),
    );
    assert!(
        short
            .err()
            .unwrap()
            .to_string()
            .contains("secrets.token_hex(32)")
    );
}

#[test]
fn long_ids_that_pandas_made_floats_still_join() {
    let ids: Vec<i64> = (0..100)
        .map(|i| 1_700_000_000_000_000 + 7 * i)
        .chain([1 << 52, (1 << 53) - 1])
        .collect();
    let whole = mask(vec![("id", ints(&ids))], &[]);
    let floats = cast(&ints(&ids), &DataType::Float64).unwrap();
    let floats = mask(vec![("id", floats)], &[]);
    assert_eq!(
        &cast(floats.column(0), &DataType::Int64).unwrap(),
        whole.column(0)
    );
    // And the larger ones never get a token of these.
    let mut tokens = tokens("id");
    for i in 0..2000u64 {
        let large = ((1u64 << 53) + 1000 * i) as f64;
        assert!(tokens.float(large, &format!("{large:e}")) >= (1u64 << 53) as f64);
    }
}

#[test]
fn nothing_hides_in_a_number_that_is_none() {
    // R and others keep there why a value is missing.
    let tagged = f64::from_bits(0x7ff8_0000_1234_5678);
    let floats: ArrayRef = Arc::new(Float64Array::from(vec![tagged, 1.5]));
    for how in ["token", "scale"] {
        let masked = mask(vec![("x", floats.clone())], &[("x", how)]);
        let number = masked.column(0).as_primitive::<Float64Type>().value(0);
        assert_eq!(number.to_bits(), f64::NAN.to_bits(), "{how}");
    }
}

#[test]
fn a_column_can_be_packed_twice() {
    let words: DictionaryArray<Int32Type> = ["Acme Ltd", "Bob", "Acme Ltd"].into_iter().collect();
    let runs = Int32Array::from(vec![2, 3, 5]);
    let packed: ArrayRef = Arc::new(RunArray::try_new(&runs, &words).unwrap());
    let plain = ["Acme Ltd", "Acme Ltd", "Bob", "Acme Ltd", "Acme Ltd"].map(Some);
    let expected = mask(vec![("x", texts(&plain))], &[]);
    assert_eq!(mask(vec![("x", packed)], &[]).column(0), expected.column(0));
}

/// Fails as the libraries do that read a damaged file.
struct Broken(SchemaRef);

impl Iterator for Broken {
    type Item = Result<RecordBatch, arrow::error::ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        panic!("of Jan Bakker")
    }
}

impl RecordBatchReader for Broken {
    fn schema(&self) -> SchemaRef {
        self.0.clone()
    }
}

#[test]
fn a_panic_of_the_source_is_an_error() {
    let columns: Columns = vec![("x", ints(&[1]))];
    let source = Broken(reader(columns.clone()).schema());
    let mut masked = plan(&columns, &[], &[]).unwrap().read(Box::new(source));
    let error = masked.next().unwrap().unwrap_err().to_string();
    assert!(error.contains("may be damaged") && !error.contains("Bakker"));
    assert!(masked.next().is_none());
}
