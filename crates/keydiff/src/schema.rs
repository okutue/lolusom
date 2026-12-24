//! What differs between the columns of two tables: which are missing, and which have another
//! type. Types that hold the same are the same here, so that a table can be compared with its
//! copy in another system.

use std::collections::BTreeMap;

use arrow::datatypes::{DataType, Fields, Schema, TimeUnit};

use crate::folders::{are_numbers, is_from_folder, is_guessed};

/// How a type differs from that of the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// Another kind of data, such as text for a number.
    Kind,
    /// The same kind, but the target cannot hold every value of the source as it is.
    Narrower,
    /// The same kind, and the target can hold every value of the source.
    Wider,
    /// Times, of which one side says in which time zone they are, and the other does not.
    TimeZone,
}

impl Change {
    /// Of several, the one that matters most.
    fn weight(self) -> u8 {
        match self {
            Change::Wider => 0,
            Change::TimeZone => 1,
            Change::Narrower => 2,
            Change::Kind => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Change::Kind => "kind",
            Change::Narrower => "narrower",
            Change::Wider => "wider",
            Change::TimeZone => "time zone",
        }
    }
}

/// A column in both, with another type.
#[derive(Debug, Clone, PartialEq)]
pub struct TypeChange {
    pub column: String,
    pub source: DataType,
    pub target: DataType,
    pub change: Change,
}

/// The result of [`compare`]. Each list is in the order of the columns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SchemaDiff {
    pub only_source: Vec<String>,
    pub only_target: Vec<String>,
    /// Those of `only_source` that come from the names of folders, not from the data.
    pub from_folders: Vec<String>,
    pub changed: Vec<TypeChange>,
    /// How many columns are in both, with the same type.
    pub same: usize,
}

/// The target's names for the columns of the source, if capitals and signs do not matter: `order_id` for
/// `OrderID`. A column with the very same name goes first, and `given` has the ones that are known.
/// An error if there is no telling which column is meant, unless none of them `is_needed`, by their
/// names in the source.
pub fn loose_names(
    source: &Schema,
    target: &Schema,
    given: &BTreeMap<String, String>,
    is_needed: impl Fn(&str) -> bool,
) -> Result<BTreeMap<String, String>, String> {
    let names = |schema: &Schema| -> Vec<String> {
        let fields = schema.fields().iter();
        fields.map(|field| field.name().clone()).collect()
    };
    let (ours, theirs) = (names(source), names(target));
    let is_done = |name: &String| given.contains_key(name) || theirs.contains(name);
    let is_taken = |name: &String| given.values().any(|taken| taken == name) || ours.contains(name);
    let plain = |name: &str| -> String {
        // `col_1_2` is not `col_12`.
        let digits_apart = |i: usize, c: char| {
            let (before, after) = (&name[..i], &name[i..]);
            let next = after.chars().find(|c| c.is_alphanumeric());
            !c.is_alphanumeric()
                && before.ends_with(char::is_numeric)
                && next.is_some_and(char::is_numeric)
        };
        let kept = name
            .char_indices()
            .filter_map(|(i, c)| match digits_apart(i, c) {
                true => Some('_'),
                false => c.is_alphanumeric().then_some(c),
            });
        let letters = kept;
        // `Größe` is `GRÖSSE` in capitals, and `GRÖẞE` with the capital that few use.
        let letters = letters.map(|c| if c == 'ẞ' { 'ß' } else { c });
        let capitals = letters.flat_map(char::to_uppercase);
        capitals.flat_map(char::to_lowercase).collect()
    };
    let mut alike: BTreeMap<String, (Vec<&String>, Vec<&String>)> = BTreeMap::new();
    for name in ours.iter().filter(|name| !is_done(name)) {
        alike.entry(plain(name)).or_default().0.push(name);
    }
    for name in theirs.iter().filter(|name| !is_taken(name)) {
        alike.entry(plain(name)).or_default().1.push(name);
    }
    let mut found = given.clone();
    for (plain, (ours, theirs)) in alike {
        match (&ours[..], &theirs[..]) {
            _ if plain.is_empty() => {}
            ([], _) | (_, []) => {}
            ([ours], [theirs]) => {
                found.insert(ours.to_string(), theirs.to_string());
            }
            _ if !ours.iter().any(|name| is_needed(name)) => {}
            _ => {
                return Err(format!(
                    "loose_names: there is no telling which of {ours:?} in the source is which of \
                     {theirs:?} in the target: name them in column_map"
                ));
            }
        }
    }
    Ok(found)
}

/// Compares the columns by name. Their order does not matter.
///
/// `target_names` has the target's name for columns that have another one there.
pub fn compare(
    source: &Schema,
    target: &Schema,
    ignore: &[String],
    target_names: &BTreeMap<String, String>,
) -> SchemaDiff {
    let mut diff = SchemaDiff::default();
    let mut found = Vec::new();
    for field in source.fields() {
        let name = field.name();
        let theirs = target_names.get(name).unwrap_or(name);
        found.push(theirs);
        if ignore.contains(name) {
            continue;
        }
        let Ok(other) = target.field_with_name(theirs) else {
            diff.only_source.push(name.clone());
            if is_from_folder(field) {
                diff.from_folders.push(name.clone());
            }
            continue;
        };
        // `04` in the name of a folder is as good a number as a text.
        // And all that a CSV file has can be kept as text.
        let kept = is_guessed(field) && is_text(plain(other.data_type()));
        if kept || are_numbers(field, other) || are_numbers(other, field) {
            diff.same += 1;
            continue;
        }
        let change = change(field.data_type(), other.data_type());
        // The type of a column in a CSV file is only a guess. Numbers are numbers.
        let is_guess = is_guessed(field) || is_guessed(other);
        match change.filter(|change| !(is_guess && *change != Change::Kind)) {
            None => diff.same += 1,
            Some(change) => diff.changed.push(TypeChange {
                column: name.clone(),
                source: field.data_type().clone(),
                target: other.data_type().clone(),
                change,
            }),
        }
    }
    let others = target.fields().iter().map(|field| field.name());
    let others = others.filter(|name| !found.contains(name) && !ignore.contains(name));
    diff.only_target = others.cloned().collect();
    diff
}

impl SchemaDiff {
    /// What is wrong, in words. New columns, types that hold more, and time zones are only so
    /// if `strict`.
    pub fn problems(&self, strict: bool) -> Vec<String> {
        let mut problems = Vec::new();
        let missing = self.only_source.iter();
        let missing: Vec<_> = missing
            .filter(|name| strict || !self.from_folders.contains(name))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            let columns = missing.join(", ");
            problems.push(format!("columns only in the source: {columns}"));
        }
        if strict && !self.only_target.is_empty() {
            let columns = self.only_target.join(", ");
            problems.push(format!("columns only in the target: {columns}"));
        }
        for changed in &self.changed {
            let why = match changed.change {
                Change::Kind => "another kind of data",
                Change::Narrower => "cannot hold every value",
                Change::Wider if strict => "holds more",
                Change::TimeZone if strict => "only one has a time zone",
                Change::Wider | Change::TimeZone => continue,
            };
            let TypeChange {
                column,
                source,
                target,
                ..
            } = changed;
            problems.push(format!(
                "{column}: {source} in the source, {target} in the target ({why})"
            ));
        }
        if self.only_source.len() + self.only_target.len() + self.changed.len() + self.same == 0 {
            problems.push("there are no columns to compare".to_string());
        }
        problems
    }
}

/// `None` if the types hold the same.
fn change(source: &DataType, target: &DataType) -> Option<Change> {
    use DataType::*;
    let (source, target) = (plain(source), plain(target));
    if source == target {
        return None;
    }
    let holds = |yes: bool| Some(if yes { Change::Wider } else { Change::Narrower });
    match (source, target) {
        // A column without any value, of which the type is not known.
        (Null, _) => Some(Change::Wider),
        (a, b) if is_text(a) && is_text(b) => None,
        (a, b) if is_binary(a) && is_binary(b) => match (a, b) {
            (FixedSizeBinary(_), FixedSizeBinary(_)) | (_, FixedSizeBinary(_)) => holds(false),
            (FixedSizeBinary(_), _) => holds(true),
            _ => None,
        },
        (a, b) if a.is_numeric() && b.is_numeric() => holds(number_fits(a, b)),
        (Date32 | Date64, Date32 | Date64) => None,
        (Date32 | Date64, Timestamp(..)) => holds(true),
        (Timestamp(..), Date32 | Date64) => holds(false),
        (Timestamp(a, a_zone), Timestamp(b, b_zone)) => match unit_change(a, b) {
            Some(Change::Narrower) => Some(Change::Narrower),
            _ if a_zone.is_some() != b_zone.is_some() => Some(Change::TimeZone),
            other => other,
        },
        (Time32(a) | Time64(a), Time32(b) | Time64(b)) => unit_change(a, b),
        (Struct(a), Struct(b)) => {
            let all = |a: &Fields, b: &Fields| a.iter().all(|field| b.find(field.name()).is_some());
            if !all(a, b) {
                return Some(Change::Kind);
            }
            let changes = a.iter().filter_map(|field| {
                let (_, other) = b.find(field.name()).expect("just looked");
                change(field.data_type(), other.data_type())
            });
            let more = (!all(b, a)).then_some(Change::Wider);
            changes.chain(more).max_by_key(|change| change.weight())
        }
        (Map(a, _), Map(b, _)) => match (a.data_type(), b.data_type()) {
            // The names of the two parts differ between systems.
            (Struct(a), Struct(b)) if a.len() == b.len() => {
                let pairs = a.iter().zip(b);
                let changes = pairs.filter_map(|(a, b)| change(a.data_type(), b.data_type()));
                changes.max_by_key(|change| change.weight())
            }
            _ => Some(Change::Kind),
        },
        (a, b) => match (item(a), item(b)) {
            (Some(a), Some(b)) => change(a, b),
            _ => Some(Change::Kind),
        },
    }
}

/// The type of the values in a list.
fn item(data_type: &DataType) -> Option<&DataType> {
    use DataType::*;
    match data_type {
        List(item)
        | LargeList(item)
        | ListView(item)
        | LargeListView(item)
        | FixedSizeList(item, _) => Some(item.data_type()),
        _ => None,
    }
}

/// The type of the values themselves, however they are stored.
fn plain(data_type: &DataType) -> &DataType {
    match data_type {
        DataType::Dictionary(_, values) => plain(values),
        DataType::RunEndEncoded(_, values) => plain(values.data_type()),
        other => other,
    }
}

fn is_text(t: &DataType) -> bool {
    matches!(t, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View)
}

fn is_binary(t: &DataType) -> bool {
    use DataType::{Binary, BinaryView, FixedSizeBinary, LargeBinary};
    matches!(t, Binary | LargeBinary | BinaryView | FixedSizeBinary(_))
}

/// Finer than a microsecond counts as a microsecond: most tables hold no more, while databases
/// say nanoseconds of any time.
fn unit_change(source: &TimeUnit, target: &TimeUnit) -> Option<Change> {
    let digits = |unit: &TimeUnit| match unit {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 3,
        TimeUnit::Microsecond | TimeUnit::Nanosecond => 6,
    };
    match digits(source).cmp(&digits(target)) {
        std::cmp::Ordering::Less => Some(Change::Wider),
        std::cmp::Ordering::Equal => None,
        std::cmp::Ordering::Greater => Some(Change::Narrower),
    }
}

/// Whether every value of one type of number is exactly one of the other.
fn number_fits(source: &DataType, target: &DataType) -> bool {
    // Digits before and after the point.
    let decimal = |t: &DataType| match t {
        DataType::Decimal32(p, s)
        | DataType::Decimal64(p, s)
        | DataType::Decimal128(p, s)
        | DataType::Decimal256(p, s) => Some((i32::from(*p) - i32::from(*s), i32::from(*s))),
        _ => None,
    };
    // Bits, without the sign, and whether there is one.
    let whole = |t: &DataType| match t {
        DataType::Int8 => Some((7, true)),
        DataType::Int16 => Some((15, true)),
        DataType::Int32 => Some((31, true)),
        DataType::Int64 => Some((63, true)),
        DataType::UInt8 => Some((8, false)),
        DataType::UInt16 => Some((16, false)),
        DataType::UInt32 => Some((32, false)),
        DataType::UInt64 => Some((64, false)),
        _ => None,
    };
    // Bits, and decimal digits that are always exact.
    let floating = |t: &DataType| match t {
        DataType::Float16 => Some((11, 3)),
        DataType::Float32 => Some((24, 6)),
        DataType::Float64 => Some((53, 15)),
        _ => None,
    };
    // 2^10 is about 10^3.
    let digits = |bits: i32| (f64::from(bits) * std::f64::consts::LOG10_2).floor() as i32;

    if let (Some((a, a_sign)), Some((b, b_sign))) = (whole(source), whole(target)) {
        return a <= b && (b_sign || !a_sign);
    }
    if let (Some((a, _)), Some((b, _))) = (floating(source), floating(target)) {
        return a <= b;
    }
    if let (Some((a, a_after)), Some((b, b_after))) = (decimal(source), decimal(target)) {
        return a <= b && a_after <= b_after;
    }
    if let (Some((a, _)), Some((before, after))) = (whole(source), decimal(target)) {
        return digits(a) < before && after >= 0;
    }
    if let (Some((before, after)), Some((b, _))) = (decimal(source), whole(target)) {
        // A decimal can be negative.
        let has_sign = whole(target).is_some_and(|(_, sign)| sign);
        return has_sign && after <= 0 && before <= digits(b);
    }
    if let (Some((a, _)), Some((b, _))) = (whole(source), floating(target)) {
        return a <= b;
    }
    if let (Some((before, after)), Some((_, b))) = (decimal(source), floating(target)) {
        return before.max(0) + after <= b;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use DataType::*;
    use arrow::datatypes::Field;

    fn list(name: &str, item: DataType) -> DataType {
        List(Field::new(name, item, true).into())
    }

    #[test]
    fn types_that_hold_the_same_are_the_same() {
        let nanos = Timestamp(TimeUnit::Nanosecond, None);
        let micros = Timestamp(TimeUnit::Microsecond, None);
        let words = Dictionary(Box::new(Int32), Box::new(Utf8));
        for (a, b) in [
            (Utf8, LargeUtf8),
            (Date32, Date64),
            (nanos, micros),
            (words, Utf8View),
            (
                list("item", Utf8),
                LargeList(Field::new("element", LargeUtf8, false).into()),
            ),
        ] {
            assert_eq!(change(&a, &b), None, "{a} {b}");
            assert_eq!(change(&b, &a), None, "{b} {a}");
        }
    }

    #[test]
    fn wider_one_way_is_narrower_the_other_way() {
        let millis = Timestamp(TimeUnit::Millisecond, None);
        let micros = Timestamp(TimeUnit::Microsecond, None);
        for (small, large) in [
            (Int32, Int64),
            (UInt8, Int16),
            (Int32, Float64),
            (Int32, Decimal128(10, 0)),
            (Decimal128(9, 0), Int32),
            (Decimal128(10, 2), Decimal128(12, 2)),
            (Decimal128(10, 2), Float64),
            (Float32, Float64),
            (Date32, micros.clone()),
            (millis, micros),
            (FixedSizeBinary(16), Binary),
            (list("item", Int32), list("item", Int64)),
            (
                Struct(vec![Field::new("a", Int32, true)].into()),
                Struct(vec![Field::new("b", Utf8, true), Field::new("a", Int64, true)].into()),
            ),
        ] {
            assert_eq!(
                change(&small, &large),
                Some(Change::Wider),
                "{small} {large}"
            );
            let back = change(&large, &small);
            assert!(
                matches!(back, Some(Change::Narrower | Change::Kind)),
                "{large} {small}"
            );
        }
    }

    #[test]
    fn neither_holds_the_other() {
        for (a, b) in [
            (Int64, Float64),
            (Int8, UInt8),
            (Decimal128(5, 0), UInt32),
            (Decimal128(10, 2), Decimal128(10, 4)),
            (Decimal128(38, 0), Float64),
            (Int64, Decimal128(18, 0)),
        ] {
            assert_eq!(change(&a, &b), Some(Change::Narrower), "{a} {b}");
        }
        assert_eq!(
            change(&Float64, &Decimal128(38, 10)),
            Some(Change::Narrower)
        );
    }

    #[test]
    fn another_kind_and_time_zones() {
        assert_eq!(change(&Int64, &Utf8), Some(Change::Kind));
        assert_eq!(change(&Boolean, &Int8), Some(Change::Kind));
        let zone = Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
        let none = Timestamp(TimeUnit::Nanosecond, None);
        assert_eq!(change(&none, &zone), Some(Change::TimeZone));
    }

    #[test]
    fn columns_by_name() {
        let schema = |columns: &[(&str, DataType)]| {
            let fields = columns.iter().map(|(n, t)| Field::new(*n, t.clone(), true));
            Schema::new(fields.collect::<Vec<_>>())
        };
        let source = schema(&[
            ("OrderID", Int32),
            ("amount", Float64),
            ("note", Utf8),
            ("x", Utf8),
        ]);
        let target = schema(&[("loaded_at", Date32), ("amount", Utf8), ("order_id", Int64)]);
        let names = BTreeMap::from([("OrderID".to_string(), "order_id".to_string())]);
        let diff = compare(&source, &target, &["x".to_string()], &names);
        assert_eq!(diff.only_source, ["note"]);
        assert_eq!(diff.only_target, ["loaded_at"]);
        assert_eq!(diff.changed.len(), 2);
        assert_eq!(
            diff.problems(false),
            [
                "columns only in the source: note",
                "amount: Float64 in the source, Utf8 in the target (another kind of data)",
            ]
        );
        assert_eq!(diff.problems(true).len(), 4);
    }
}
