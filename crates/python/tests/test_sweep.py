"""Every kind of column, stored in every way, with every fault: so that no mix is left out."""

import datetime as dt
import json
import random
import uuid
import warnings
from decimal import Decimal

import lolusom
import pyarrow as pa
import pytest

N = 2000
NAN, INF = float("nan"), float("inf")
WHOLE = [pa.int32(), pa.int64(), pa.uint32(), pa.uint64(), pa.float64()]
WHOLE += [pa.decimal128(12, 0), pa.decimal128(12, 2), pa.decimal256(40, 0), pa.decimal256(40, 2)]
TEXT = [pa.string(), pa.large_string(), pa.string_view()]
TIMES = [pa.timestamp(unit, zone) for unit in ("s", "ms", "us", "ns") for zone in (None, "UTC")]
LIMITS = ["nulls", "values", "distinct", "mean", "spread", "scale"]


def store(values, kind):
    if pa.types.is_dictionary(kind):
        return store(values, kind.value_type).dictionary_encode()
    if kind in TEXT:
        make = str
    elif pa.types.is_floating(kind):
        make = float
    elif pa.types.is_decimal(kind):
        make = lambda v: Decimal(str(v))  # noqa: E731
    elif pa.types.is_timestamp(kind):
        zone = dt.timezone.utc if kind.tz else None
        make = lambda v: dt.datetime(v.year, v.month, v.day, tzinfo=zone)  # noqa: E731
    else:
        make = lambda v: v  # noqa: E731
    return pa.array([None if v is None else make(v) for v in values], kind)


def drift(before, after, kinds, **limits):
    tables = [pa.table({"x": store(v, k)}) for v, k in zip((before, after), kinds, strict=True)]
    profiles = [lolusom.profile(table, top=50) for table in tables]
    # As much is said of a profile that was saved.
    profiles[0] = lolusom.ProfileResult.from_json(profiles[0].to_json())
    return {c.what for c in lolusom.compare_profiles(*profiles, rows=None, **limits).changes}


def part(values, value, share=0.3):
    count = int(share * len(values))
    return [value] * count + values[count:]


@pytest.mark.parametrize("kind", [*WHOLE, *TEXT, pa.dictionary(pa.int32(), pa.string())], ids=str)
def test_ids(kind) -> None:
    rng = random.Random(1)
    before, after = (rng.sample(range(10**6, 10**7), N) for _ in range(2))
    for first in (kind, pa.int64()):
        is_other = first != kind and kind not in WHOLE
        other = {"type"} if is_other else set()
        assert drift(before, after, (first, kind)) == other
        assert "key" in drift(before, after[:-1] + after[:1], (first, kind))
        assert "key" in drift(before, after * 2, (first, kind))
        assert "key" in drift(before, [None, *after[1:]], (first, kind))


@pytest.mark.parametrize("kind", [*WHOLE, *TEXT], ids=str)
def test_dates_as_numbers(kind) -> None:
    rng = random.Random(2)

    def days(month, year=2025):
        return [year * 10000 + month * 100 + rng.randint(1, 28) for _ in range(N)]

    # The next month, one missing, the next year, and a load of one day.
    for before, after in (
        (days(1), days(2)),
        (days(1), [None, *days(2)]),
        (days(12), days(1, 2026)),
        ([20251231] * N, [20260101] * N),
    ):
        assert drift(before, after, (kind, kind)) == set()
    for none in (0, 19000101, 99991231):
        for share in (0.3, 1.0):
            spoiled = part(days(2), none, share)
            told = {"value share"} if share < 1 else {"value share", "value new", "distinct"}
            assert drift(days(1), spoiled, (kind, kind)) & told, (none, share)
        # Not if there were as many before.
        assert drift(part(days(1), none), part(days(2), none), (kind, kind)) == set()


@pytest.mark.parametrize("kind", [pa.date32(), pa.date64(), *TIMES], ids=str)
def test_dates(kind) -> None:
    rng = random.Random(3)
    first = dt.date(2024, 1, 1)
    in_a_row = [[first + dt.timedelta(N * k + i) for i in range(N)] for k in range(2)]
    before, after = in_a_row
    assert drift(before, after, (kind, kind)) == set()
    assert "key" in drift(before, after[:-1] + after[:1], (kind, kind))
    before, after = ([first + dt.timedelta(30 * k + rng.randrange(30)) for _ in range(N)] for k in range(2))
    assert drift(before, after, (kind, kind)) == set()
    for year in (1900, 1970, 2261):
        assert "value share" in drift(before, part(after, dt.date(year, 1, 1)), (kind, kind))


@pytest.mark.parametrize("off", [None, *LIMITS])
def test_no_limit_hides_what_another_one_is_for(off) -> None:
    rng = random.Random(4)
    limits = {off: None} if off else {}
    prices = [[round(rng.lognormvariate(3, 1), 2) for _ in range(N)] for _ in range(2)]
    status = [rng.choices(["new", "paid", "sent", "back"], [4, 3, 2, 1], k=N) for _ in range(2)]
    floats, texts = (pa.float64(),) * 2, (pa.string(),) * 2
    before, after = prices
    assert drift(before, after, floats, **limits) == set()
    assert drift(*status, texts, **limits) == set()
    for spoiled, by in (
        ([None] * N, {"nulls"}),
        (part(after, None), {"nulls"}),
        (part(after, 0), {"values"}),
        (part(after, NAN), set()),
        (part(after, INF), set()),
        ([NAN] * N, set()),
        ([p * 100 for p in after], set()),
        ([p / 1000 for p in after], set()),
        ([-p for p in after], {"mean"}),
    ):
        assert bool(drift(before, spoiled, floats, **limits)) == (off not in by), (spoiled[:2], by)
    for spoiled, by in (
        ([None] * N, {"nulls"}),
        ([""] * N, set()),
        (part(status[1], "N/A"), {"values"}),
        ([s.upper() for s in status[1]], {"values"}),
        ([s + " " for s in status[1]], {"values"}),
    ):
        assert bool(drift(status[0], spoiled, texts, **limits)) == (off not in by), (spoiled[:2], by)


def test_a_key_that_is_not_a_number() -> None:
    for odd in (NAN, INF, -INF):
        check = lolusom.check_key(pa.table({"id": [1.0, 2.0, odd]}), "id")
        assert (check.is_key, check.keys, check.duplicates, check.empty) == (False, 2, 0, 1)
    for kind in WHOLE + TEXT:
        check = lolusom.check_key(pa.table({"id": store([1, 2, 2, None], kind)}), "id")
        assert (check.keys, check.duplicates, check.empty) == (2, 1, 1), kind


def texts(rng):
    def word(least, most):
        return "".join(rng.choices("aeioubcdfghklmnprst", k=rng.randint(least, most)))

    names = [f"{word(3, 9).title()} {word(3, 12).title()}" for _ in range(400)]
    return {
        "names": lambda: f"{word(3, 9).title()} {word(3, 12).title()}",
        "names on orders": lambda: rng.choice(names),
        "emails": lambda: f"{word(2, 9)}.{word(2, 9)}@{word(4, 8)}.com",
        "addresses": lambda: f"{word(4, 12).title()} street {rng.randint(1, 300)}",
        "comments": lambda: " ".join(word(1, 9) for _ in range(int(rng.lognormvariate(2, 1)) + 1)),
        "uuids": lambda: str(uuid.UUID(int=rng.getrandbits(128))),
    }


@pytest.mark.parametrize("name", texts(random.Random(0)))
@pytest.mark.parametrize("kind", [*TEXT, pa.dictionary(pa.int32(), pa.string())], ids=str)
def test_texts(name, kind) -> None:
    """Names and other text without a fixed form, of which each load has others."""
    make = texts(random.Random(5))[name]
    before, after = ([make() for _ in range(N)] for _ in range(2))
    kinds = (kind, kind)
    assert drift(before, after, kinds) == set()
    assert drift(before, after[:300], kinds) == set()
    for some in (600, N):

        def spoil(fault, some=some):
            return [fault(v) if i < some else v for i, v in enumerate(after)]

        assert "spaces" in drift(before, spoil(lambda v: v + " "), kinds)
        assert "spaces" in drift(before, spoil(lambda v: " " + v), kinds)
        assert "capitals" in drift(before, spoil(str.upper), kinds)
    for most in (5, 10):
        assert drift(before, [v[:most] for v in after], kinds) & {"cut off", "length"}
    # Not if it was the same before.
    shout = [[v.upper() + " " for v in values] for values in (before, after)]
    assert drift(*shout, kinds) == set()
    assert {"spaces", "capitals"} <= drift(shout[0], after, kinds)


def test_numbers_in_codes_get_longer() -> None:
    kinds = (pa.string(),) * 2
    codes = [f"SO-{i}" for i in range(9000, 12000)]
    assert drift(codes[:1000], codes[1000:], kinds) == set()
    files = [[f"orders_{n}.csv"] * N for n in (9, 10)]
    assert drift(*files, kinds) == set()


WRITTEN = {
    "iso": "%Y-%m-%d",
    "iso time": "%Y-%m-%d 00:00:00",
    "iso T": "%Y-%m-%dT00:00:00Z",
    "slashes": "%Y/%m/%d",
    "day first": "%d/%m/%Y",
    "month first": "%m/%d/%Y",
    "dots": "%d.%m.%Y",
    "short month": "%d %b %Y",
    "long month": "%d %B %Y",
    "US": "%b %d, %Y",
    "month": "%Y-%m",
}


@pytest.mark.parametrize("written", WRITTEN)
def test_dates_as_text(written) -> None:
    rng = random.Random(4)

    def month(n):
        return [dt.date(2026, n, 1 + rng.randrange(28)) for _ in range(N)]

    def text(days):
        return [day.strftime(WRITTEN[written]) for day in days]

    kinds = (pa.string(), pa.string())
    for n in range(1, 12):
        assert drift(text(month(n)), text(month(n + 1)), kinds) == set(), n
    born = [[dt.date(1940 + rng.randrange(70), 1 + rng.randrange(12), 1) for _ in range(N)] for _ in range(2)]
    assert drift(*map(text, born), kinds) == set()
    for value in (dt.date(1900, 1, 1), dt.date(9999, 12, 31)):
        for share in (0.2, 0.6, 0.9, 1.0):
            assert "value share" in drift(text(month(3)), text(part(month(4), value, share)), kinds), share
        # Also if a few had it already, and then it is no news if as many have it now.
        few = text(part(month(3), value, 0.02))
        assert "value share" in drift(few, text(part(month(4), value, 0.4)), kinds)
        assert drift(few, text(part(month(4), value, 0.02)), kinds) == set()
        assert drift(few, text(month(4)), kinds) == set()


def test_real_dates_of_which_a_few_had_none_already() -> None:
    rng = random.Random(5)
    days = [[dt.date(2026, n, 1 + rng.randrange(28)) for _ in range(N)] for n in (3, 4)]
    none = dt.date(1900, 1, 1)
    for kind in (pa.date32(), pa.timestamp("us"), pa.timestamp("us", "UTC")):
        before = part(days[0], none, 0.02)
        assert drift(before, part(days[1], none, 0.4), (kind, kind)) == {"value share"}
        assert drift(before, part(days[1], none, 0.02), (kind, kind)) == set()


def test_text_that_is_no_date() -> None:
    rng = random.Random(6)
    for make in (
        lambda: f"{rng.randrange(256)}.{rng.randrange(4)}.{rng.randrange(4)}.{rng.randrange(4)}",
        lambda: f"+31 {rng.randrange(10, 14)} {rng.randrange(1000, 1999)}",
        lambda: f"{rng.randrange(1000, 9999)} AB",
        lambda: f"Main Street {rng.randrange(1, 9)}, {rng.randrange(1000, 1999)}",
    ):
        loads = [[make() for _ in range(N)] for _ in range(2)]
        assert drift(*loads, (pa.string(), pa.string())) == set()


@pytest.mark.parametrize("value", [pa.float64(), pa.float32(), pa.decimal128(12, 2), pa.int64()], ids=str)
def test_numbers_in_a_dictionary_are_numbers(value) -> None:
    """As in a pandas category."""
    rng = random.Random(8)
    prices = [[rng.randrange(1, 10**6) for _ in range(N)] for _ in range(2)]
    if not pa.types.is_integer(value):
        prices = [[v / 100 for v in values] for values in prices]
    kind = pa.dictionary(pa.int32(), value)
    plain, packed = (lolusom.profile(pa.table({"x": store(prices[0], k)}))["x"] for k in (value, kind))
    assert (packed.mean, packed.min, packed.max, packed.negative) == (plain.mean, plain.min, plain.max, 0)
    assert packed.data_type.startswith("Dictionary")
    for kinds in ((kind, kind), (value, kind), (kind, value)):
        assert drift(prices[0], prices[1], kinds) == set()
        assert "mean" in drift(prices[0], [round(v * 10, 2) for v in prices[1]], kinds)
    if pa.types.is_floating(value):
        assert "value share" in drift(prices[0], part(prices[1], NAN), (kind, kind))


def test_minus_signs_that_are_gone() -> None:
    rng = random.Random(7)
    kinds = (pa.float64(), pa.float64())
    for share in (0.02, 0.1, 0.4):
        loads = [[rng.random() * 100 * (-1 if rng.random() < share else 1) for _ in range(N)] for _ in range(2)]
        assert drift(*loads, kinds) == set()
        assert "negative" in drift(loads[0], [abs(v) for v in loads[1]], kinds)
    # A few refunds may just not have been there.
    few = [-1.0] * 5 + [rng.random() * 100 for _ in range(N)]
    assert drift(few, [abs(v) for v in few], kinds) == set()
    # A counter that began below zero.
    assert drift(list(range(-500, 1500)), list(range(1500, 3500)), (pa.int64(), pa.int64())) == set()


@pytest.mark.parametrize("kind", [pa.int64(), pa.float64(), pa.decimal128(12, 2)], ids=str)
@pytest.mark.parametrize("rows", [30, 300, N])
def test_all_minus_signs_are_gone(kind, rows) -> None:
    """Costs from -100 to -1 that become 1 to 100 are no counter that goes on."""
    rng = random.Random(9)
    makes = {
        "even": lambda i: rng.randint(1, 100),
        "a few prices": lambda i: rng.choice([5, 10, 20]),
        "close together": lambda i: rng.randint(95, 105),
        "a few large": lambda i: int(rng.lognormvariate(3, 1)) + 1,
        "each once": lambda i: i + 1,
    }
    for name, make in makes.items():
        before, after = ([make(i) for i in range(rows)] for _ in range(2))
        rng.shuffle(after)
        costs = [-v for v in before]
        assert "negative" in drift(costs, after, (kind, kind)), name
        assert "smallest" in drift(after, costs, (kind, kind)), name
        assert "negative" not in drift(costs, [-v for v in after], (kind, kind)), name


def test_months_in_dates_and_in_codes() -> None:
    rng = random.Random(10)
    kinds = (pa.string(), pa.string())

    def load(month, end):
        return [f"{month}{end()}" for _ in range(N)]

    for end in (lambda: f"-{rng.randrange(100, 999)}", lambda: f"-{rng.randrange(1000, 1899)}", lambda: f"{rng.randrange(1, 99)}"):
        for a, b in (("MAR", "DEC"), ("March", "May")):
            assert "form" in drift(load(a, end), load(b, end), kinds)
            assert "form" not in drift(load(a, end), load(a, end), kinds)
    for text in ("{}-26", "{} 2026", "15 {} 2026", "{} 15, 2026", "15-{}-26", "15 {} 2026 10:20:30"):
        for a, b in (("Jan", "Feb"), ("APR", "MAY"), ("May", "June"), ("August", "September")):
            assert drift([text.format(a)] * N, [text.format(b)] * N, kinds) == set(), text


MOMENTS = {
    "date": (pa.date32(), None),
    "time": (pa.timestamp("us"), None),
    "time with a zone": (pa.timestamp("us", "UTC"), None),
    "day as text": (pa.string(), "%Y-%m-%d"),
    "time as text": (pa.string(), "%Y-%m-%d %H:%M:%S"),
    "day first": (pa.string(), "%d/%m/%Y %H:%M"),
    "number": (pa.int64(), "%Y%m%d"),
    "number as text": (pa.string(), "%Y%m%d"),
}


def moments(rng, month, rows):
    start = dt.datetime(2026, month, 1, tzinfo=dt.timezone.utc)
    return [start + dt.timedelta(seconds=rng.randrange(28 * 86400)) for _ in range(rows)]


def as_moments(times, name):
    kind, form = MOMENTS[name]
    if form:
        return [t.strftime(form) if t.year > 999 else t for t in times]
    return times if kind != pa.date32() else [t.date() for t in times]


def moment_drift(before, after, name):
    kind = MOMENTS[name][0]
    make = int if pa.types.is_integer(kind) else (lambda v: v)
    tables = [pa.table({"x": pa.array([make(v) for v in as_moments(t, name)], pa.timestamp("us", "UTC") if kind == pa.timestamp("us") else kind)}) for t in (before, after)]
    if kind == pa.timestamp("us"):
        tables = [table.cast(pa.schema([("x", kind)])) for table in tables]
    profiles = [lolusom.profile(table, top=50) for table in tables]
    return {change.what for change in lolusom.compare_profiles(*profiles).changes}


@pytest.mark.parametrize("name", MOMENTS)
@pytest.mark.parametrize("year", [1753, 1900, 1970, 2020, 2024, 2030, 2050, 2099, 2262, 9999])
def test_more_rows_with_a_date_that_was_there_already(name, year) -> None:
    rng = random.Random(year)
    none = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc)
    for rows in (300, 3000):
        for a, b in ((0, 0.3), (0.03, 0.3), (0.3, 0.9), (0.6, 0.9)):
            before, after = (part(moments(rng, m, rows), none, s) for m, s in ((1, a), (2, b)))
            assert "value share" in moment_drift(before, after, name), (rows, a, b)
        same = [part(moments(rng, m, rows), none, 0.3) for m in (1, 2)]
        assert moment_drift(*same, name) == set(), rows


def test_two_dates_that_stand_for_none_and_a_busy_day() -> None:
    rng = random.Random(12)
    first, last = (dt.datetime(y, m, d, tzinfo=dt.timezone.utc) for y, m, d in ((1900, 1, 1), (2099, 12, 31)))
    for name in MOMENTS:
        def load(month, low, high, one=None, share=0.0):
            times = moments(rng, month, 3000)
            k = [int(3000 * s) for s in (low, high, share)]
            return [first] * k[0] + [last] * k[1] + [one] * k[2] + times[sum(k):]

        assert "value share" in moment_drift(load(1, 0.03, 0.03), load(2, 0.3, 0.03), name), name
        assert "value share" in moment_drift(load(1, 0.03, 0.03), load(2, 0.03, 0.3), name), name
        busy = dt.datetime(2026, 2, 27, tzinfo=dt.timezone.utc)
        assert moment_drift(load(1, 0.03, 0.03), load(2, 0.03, 0.03, busy, 0.3), name) == set(), name


def test_times_as_text_are_no_key_but_days_are() -> None:
    rng = random.Random(13)
    kinds = (pa.string(), pa.string())
    for form in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%d/%m/%Y %H:%M:%S", "%d %b %Y %H:%M:%S"):
        before = sorted({t.strftime(form) for t in moments(rng, 1, N)})
        after = [t.strftime(form) for t in moments(rng, 2, N)]
        assert drift(before, after + after[:1], kinds) == set(), form
    for form in ("%Y-%m-%d", "%Y-%m-%d 00:00:00", "%Y-%m-%dT00:00:00+00:00", "%d/%m/%Y", "%d/%m/%Y 00:00", "%d %b %Y"):
        days = [dt.date(2020, 1, 1) + dt.timedelta(i) for i in range(3000)]
        before, after = ([d.strftime(form) for d in them] for them in (days[:1500], days[1500:]))
        assert "key" in drift(before, after + after[:1], kinds), form
        assert "key" not in drift(before, after, kinds), form
    born = [dt.date(1940, 1, 1) + dt.timedelta(d) for d in rng.sample(range(25000), 1100)]
    for form in ("%Y-%m-%d", "%d/%m/%Y"):
        text = [d.strftime(form) for d in born]
        assert "key" not in drift(text, text[1:] + text[-1:], kinds), form


def test_random_ids_start_with_any_letter() -> None:
    rng = random.Random(14)
    alarms = 0
    for i in range(600):
        loads = [[uuid.UUID(int=rng.getrandbits(128)).hex for _ in range((30, 60, 300)[i % 3])] for _ in "ab"]
        alarms += "small first letters" in drift(*loads, (pa.string(), pa.string()))
    assert alarms == 0


def test_one_check_of_one_column_can_be_left_out() -> None:
    def table(refunds):
        return pa.table({"amount": [-5.0] * refunds + [float(i % 90 + 1) for i in range(N - refunds)], "city": ["A", "B"] * (N // 2)})

    before = lolusom.profile(table(50), top=50)
    after = lolusom.profile(table(0).set_column(1, "city", pa.array(["A", None] * (N // 2))), top=50)

    def whats(**options):
        return {(c.column, c.what) for c in lolusom.compare_profiles(before, after, **options).changes}

    assert whats() >= {("amount", "negative"), ("city", "nulls")}
    assert ("amount", "negative") not in whats(ignore=[("amount", "negative")])
    assert ("city", "nulls") in whats(ignore=[("amount", "negative")])
    assert whats(ignore=["city", ("amount", "negative")]) == set()
    assert whats(ignore=("amount", "city")) == whats(ignore=["amount", "city"]) == set()
    with pytest.raises(ValueError, match="no check 'negatives'|no check \"negatives\""):
        whats(ignore=[("amount", "negatives")])
    with pytest.raises(ValueError, match="put the two in a list"):
        whats(ignore=("amount", "negative"))


DUTCH = "januari februari maart april mei juni juli augustus september oktober november december".split()
FRENCH = "janv. févr. mars avr. mai juin juil. août sept. oct. nov. déc.".split()
ENDINGS = {1: "st", 2: "nd", 3: "rd", 21: "st", 22: "nd", 23: "rd", 31: "st"}
# A form for strftime, or a function.
LONG_DATES = {
    "day of the week": "%a %d %b %Y",
    "in full": "%A, %d %B %Y",
    "US": "%A, %B %d, %Y",
    "ctime": "%a %b %d %H:%M:%S %Y",
    "mail": "%a, %d %b %Y %H:%M:%S +0100",
    "am and pm": "%d %b %Y %I:%M %p",
    "day of the week and numbers": "%a %Y-%m-%d",
    "Oracle": "%d-%b-%y",
    "short year": "%d %b %y",
    "month name and dashes": "%d-%b-%Y",
    "dots in the time": "%d-%m-%Y %H.%M.%S",
    "Oracle time": "%d-%b-%y %I.%M.%S.000000 %p",
    "without signs": "%Y%m%d%H%M%S",
    "without signs, T": "%Y%m%dT%H%M%SZ",
    "without signs, _": "%Y%m%d_%H%M%S",
    "without signs in the time": "%Y-%m-%d %H%M%S",
    "Db2": "%Y-%m-%d-%H.%M.%S",
    "ordinal": lambda t: f"{t.day}{ENDINGS.get(t.day, 'th')} {t:%B %Y}",
    "Dutch": lambda t: f"{t.day} {DUTCH[t.month - 1]} {t.year}",
    "Dutch with a day": lambda t: f"{'ma di wo do vr za zo'.split()[t.weekday()]} {t.day} {DUTCH[t.month - 1][:3]} {t.year}",
    "month": "%b %Y",
    "the time first": "%H:%M %d/%m/%Y",
    "dashes in the time": "%Y-%m-%d-%H-%M-%S",
    "SQL Server": lambda t: f"{t:%b} {t.day:2} {t.year} {t:%I:%M%p}",
    "French": lambda t: f"{t.day} {FRENCH[t.month - 1]} {t.year}",
}


@pytest.mark.parametrize("name", LONG_DATES)
def test_dates_with_names_and_times_without_signs(name) -> None:
    rng = random.Random(15)
    form = LONG_DATES[name]
    write = form if callable(form) else (lambda t: t.strftime(form))
    none = dt.datetime(1900, 1, 1, tzinfo=dt.timezone.utc)
    kinds = (pa.string(), pa.string())
    for month in range(1, 12):
        for rows in (40, 300, 1500):
            before, after = (moments(rng, m, rows) for m in (month, month + 1))
            good = [[write(t) for t in times] for times in (before, after)]
            assert drift(*good, kinds) == set(), (month, rows)
            bad = [write(t) for t in part(after, none)]
            assert "value share" in drift(good[0], bad, kinds), (month, rows)
        # And only that: the other rows are no news. A short year does not tell 1753 from 1953.
        for year in (1753, 1899, 2999, 9999) if callable(form) or "%y" not in form else ():
            bad = [write(t) for t in part(after, none.replace(year=year))]
            assert drift(good[0], bad, kinds) == {"value share"}, (month, year)


def test_a_new_way_to_write_a_date_is_told() -> None:
    rng = random.Random(16)
    kinds = (pa.string(), pa.string())
    forms = ["%Y-%m-%d", "%d/%m/%Y", "%d %b %Y", "%a %d %b %Y"]
    for a in forms:
        for b in forms:
            loads = [[t.strftime(f) for t in moments(rng, m, 1500)] for f, m in ((a, 1), (b, 2))]
            assert ("form" in drift(*loads, kinds)) == (a != b), (a, b)


def test_ids_with_a_date_in_them_can_still_be_a_key() -> None:
    days = [f"2026{m:02}{d:02}" for m in (1, 2, 3) for d in range(1, 29)]
    for kind in (pa.string(), pa.int64()):
        for make in ("{}{:06}", "{}{:04}"):
            ids = [make.format(day, n) for day in days for n in range(1, 41)]
            if kind == pa.int64():
                ids = [int(i) for i in ids]
            half = len(ids) // 2
            assert "key" in drift(ids[:half], ids[half:] + ids[-1:], (kind, kind)), make
            assert "key" not in drift(ids[:half], ids[half:], (kind, kind)), make
    ids = [f"2026-01-{d:02}-ORD-{n:04}" for d in range(1, 29) for n in range(80)]
    assert "key" in drift(ids[:1100], ids[1100:] + ids[-1:], (pa.string(), pa.string()))


def test_ignore_from_a_settings_file() -> None:
    before = lolusom.profile(pa.table({"a": ["x", "y"] * 50, "b": [1, 2] * 50}))
    after = lolusom.profile(pa.table({"a": ["x", None] * 50, "b": [None, 2] * 50}))

    def whats(ignore):
        return {(c.column, c.what) for c in lolusom.compare_profiles(before, after, ignore=ignore).changes}

    rest = whats(None) - {("a", "nulls")}
    assert ("a", "nulls") in whats(None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for settings in ('[["a", "nulls"]]', '[["b", "nulls"], ["a", "nulls"]]', '["b", ["a", "nulls"]]'):
            assert ("a", "nulls") not in whats(json.loads(settings))
        assert whats([("a", "nulls")]) == whats((("a", "nulls"),)) == rest
        assert whats([]) == whats(()) == whats(None)
        assert whats("a") == whats({"a"}) == whats(["a"])
    for wrong in (5, [5], [["a"]], [["a", "nulls", "b"]], {"a": "nulls"}, [None]):
        with pytest.raises(TypeError, match="ignore must be a list of columns, or of pairs"):
            whats(wrong)
    table = pa.table({"id": [1]})
    for compare in (lolusom.compare_schemas, lambda *t, **o: lolusom.compare(*t, key="id", values=True, **o)):
        with pytest.raises(TypeError, match=r"expected the name of a column or a list of names, not \[\['a', 'nulls'\]\]"):
            compare(table, table, ignore=[["a", "nulls"]])


def test_a_name_to_ignore_that_is_not_there() -> None:
    before = lolusom.profile(pa.table({"a": ["x", "y"] * 50}))
    after = lolusom.profile(pa.table({"a": ["x", None] * 50}))
    # One list for many tables is quiet.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for ignore, unknown in ((["nope", "A", "nope"], ["A", "nope"]), ("nope", ["nope"]), (["a"], []), (None, [])):
            result = lolusom.compare_profiles(before, after, ignore=ignore)
            assert result.not_found == unknown
        result = lolusom.compare_profiles(before, after, ignore=["nope", "A"])
        assert result.summary().endswith('ignore: neither side has the columns "A", "nope"')
        with pytest.raises(lolusom.MismatchError, match='neither side has the columns "A", "nope"'):
            result.assert_match()
        good = lolusom.compare_profiles(before, before, ignore=["nope"])
        assert good.matches and good.summary() == "Nothing moved further than its limit."
        good.assert_match()
        table = pa.table({"id": [1]})
        schemas = lolusom.compare_schemas(table, table, ignore=["nope"])
        assert schemas.matches and schemas.not_found == ["nope"]
        schemas = lolusom.compare_schemas(table, pa.table({"x": [1]}), ignore=["nope"])
        with pytest.raises(lolusom.MismatchError, match='neither side has the column "nope"'):
            schemas.assert_match()
    # A pair is for one table.
    with pytest.warns(UserWarning, match='neither side has the column "nope"$'):
        assert lolusom.compare_profiles(before, after, ignore=[["nope", "nulls"], "b"]).not_found == ["b", "nope"]


def id_loads(write, rows, days):
    """Ids that count up from 1 on each day, in a load and in the one of the next days."""
    first = dt.date(2026, 1, 1)
    return [
        [write(first + dt.timedelta(days=start + day), n) for day in range(days) for n in range(1, rows + 1)]
        for start in (0, 31)
    ]


DATE_IDS = {
    "20260131 0042": lambda d, n: f"{d:%Y%m%d}{n:04}",
    "20260131 1042": lambda d, n: f"{d:%Y%m%d}{n + 1000:04}",
    "20260131 000042": lambda d, n: f"{d:%Y%m%d}{n:06}",
    "20260131T0042": lambda d, n: f"{d:%Y%m%d}T{n:04}",
    "2026-01-31 0042": lambda d, n: f"{d} {n:04}",
    "2026-01-31-0042": lambda d, n: f"{d}-{n:04}",
    "2026-01-31-01-42": lambda d, n: f"{d}-{n // 50 + 1:02}-{n % 50:02}",
    "20260131 010042": lambda d, n: f"{d:%Y%m%d}{n // 50 + 1:02}{n:04}",
    "31/01/2026 0042": lambda d, n: f"{d:%d/%m/%Y} {n:04}",
    "31 Jan 2026 0042": lambda d, n: f"{d:%d %b %Y} {n:04}",
    "31-Jan-26 0042": lambda d, n: f"{d:%d-%b-%y} {n:04}",
    "31-01-0042": lambda d, n: f"{d:%d-%m}-{n:04}",
    "0042-01-31": lambda d, n: f"{n:04}-{d:%m-%d}",
    "31-JAN-0042": lambda d, n: f"{d:%d-%b}-{n:04}",
    "INV-JAN-31-0042": lambda d, n: f"INV-{d:%b-%d}-{n:04}",
}


@pytest.mark.parametrize("name", DATE_IDS)
def test_repeats_in_ids_with_a_date(name) -> None:
    # Ids per day from the report of a user: some of these look like a time from the first to the last.
    sizes = [(n, 1) for n in (1000, 1100, 1259, 1300, 2359, 2400, 5000)]
    sizes += [(n, 28) for n in (36, 40, 50, 59, 60, 75, 99, 100, 107, 130, 159, 160)] + [(1100, 5)]
    for rows, days in sizes:
        loads = id_loads(DATE_IDS[name], rows, days)
        kinds = [(pa.string(), str)] + ([(pa.int64(), int)] if name[8:9] == " " else [])
        for kind, make in kinds:
            before, after = ([make(i.replace(" ", "") if kind == pa.int64() or name[8:9] == " " else i) for i in ids] for ids in loads)
            assert "key" not in drift(before, after, (kind, kind)), (rows, days, kind)
            assert "key" in drift(before, after + after[-1:], (kind, kind)), (rows, days, kind)
    before, after = id_loads(DATE_IDS[name], 1100, 1)
    assert "key" in drift(before, after + after[:50], (pa.string(), pa.string()))
    assert "key" in drift(before, after + [None] * 20, (pa.string(), pa.string()))


def test_days_before_1900_without_signs() -> None:
    rng = random.Random(17)
    for none in ("18991230", "18000101", "18990101", "17530101", "19000101", "99991231"):
        for kind, make in ((pa.string(), str), (pa.int64(), int)):
            before, after = ([t.strftime("%Y%m%d") for t in moments(rng, m, 1500)] for m in (3, 4))
            bad = [none if n % 10 < 3 else day for n, day in enumerate(after)]
            loads = [[make(day) for day in days] for days in (before, bad)]
            assert drift(*loads, (kind, kind)) == {"value share"}, (none, kind)


def test_codes_with_a_month() -> None:
    kinds = (pa.string(), pa.string())
    codes = lambda form: [form.format(n) for n in range(1234, 2234)]
    assert drift(codes("INV-MAR-26-{}"), codes("INV-APR-26-{}"), kinds) == set()
    assert drift(codes("INV-MAR-26-{}"), codes("ORD-APR-26-{}"), kinds) == {"form"}
    assert drift(codes("INV-MAR-{}"), codes("INV-APR-{}"), kinds) == {"form"}


def test_a_profile_of_an_older_version_says_what_is_not_checked() -> None:
    names = [f"{a} {b}" for a in ("Anna", "Piet", "Joris") for b in ("Bos", "Smit", "Jansen")] * 100
    table = pa.table({"name": names, "city": names, "price": [float("nan"), *map(float, range(899))]})
    now = lolusom.profile(table, top=5)
    saved = json.loads(now.to_json())
    for column in saved["columns"]:
        for part_of_it in ("shape", "finite"):
            column.pop(part_of_it, None)
    old = lolusom.ProfileResult.from_json(json.dumps(saved))
    for pair in ((old, now), (now, old)):
        with pytest.warns(UserWarning, match=r"how text is written \(name, city\); NaN and infinite numbers \(price\)"):
            result = lolusom.compare_profiles(*pair)
        assert len(result.not_checked) == 2
        assert "Not checked: how text is written" in result.summary()
    with pytest.warns(UserWarning, match=r"written \(city\)\."):
        lolusom.compare_profiles(old, now, ignore=["name", "price"])
    # Of a version that kept the shape, but not all of it.
    saved = json.loads(now.to_json())
    for column in saved["columns"][:2]:
        for part_of_it in ("letters", "quoted", "outlines"):
            column["shape"].pop(part_of_it)
    recent = lolusom.ProfileResult.from_json(json.dumps(saved))
    with pytest.warns(UserWarning, match=r"written \(name, city\)\."):
        lolusom.compare_profiles(recent, now)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = lolusom.ProfileResult.from_json(now.to_json())
        assert lolusom.compare_profiles(again, now).not_checked == []
        ignored = lolusom.compare_profiles(old, now, ignore=["name", "city", "price"])
        assert ignored.not_checked == []
        # Only what was asked for can be missed.
        assert lolusom.compare_profiles(recent, now, values=None).not_checked == []
        checks = [(column, what) for column in ("name", "city") for what in ("letters", "quotes", "form")]
        assert lolusom.compare_profiles(recent, now, ignore=checks).not_checked == []


@pytest.mark.parametrize("kind", [pa.float32(), pa.float64(), pa.dictionary(pa.int32(), pa.float64())], ids=str)
def test_a_key_that_is_nan_is_no_key(kind) -> None:
    def table(values, ids=(1.0, 2.0, NAN, INF, -INF)):
        return pa.table({"id": store(ids, kind), "v": values})

    same, other = table([1, 2, 3, 4, 5]), table([1, 2, 9, 4, 5])
    check = lolusom.check_key(same, "id")
    assert (check.keys, check.empty, check.is_key) == (2, 3, False)
    result = lolusom.compare(same, other, key="id", values=True)
    assert (result.both, result.changed_count, result.matches) == (2, 0, False)
    assert "source: 3 rows have no complete key" in result.summary()
    # As a value, it is one like any other.
    values = pa.table({"id": [1, 2], "v": [NAN, 1.0]})
    assert lolusom.compare(values, values, key="id", values=True).matches


WORDS = "the order was late and customer called about delivery box damaged return please check soon".split()
SWAPPED = {
    "id": (False, lambda rng: str(rng.randrange(10**6, 10**7))),
    "price": (False, lambda rng: f"{rng.uniform(1, 400):.2f}"),
    "phone": (False, lambda rng: f"+31 6 {rng.randrange(10**7, 10**8)}"),
    "address": (False, lambda rng: ".".join(str(rng.randrange(256)) for _ in range(4))),
    "note": (True, lambda rng: " ".join(rng.choices(WORDS, k=rng.randrange(3, 20))).capitalize()),
    "email": (True, lambda rng: f"{rng.choice(WORDS)}.{rng.choice(WORDS)}{rng.randrange(99)}@example.com"),
    "uuid": (True, lambda rng: str(uuid.UUID(int=rng.getrandbits(128)))),
    "chinese": (True, lambda rng: "".join(chr(rng.randrange(0x4E00, 0x4F00)) for _ in range(4))),
}


@pytest.mark.parametrize("rows", [100, 1000, 5000])
def test_text_columns_that_are_swapped(rows) -> None:
    rng = random.Random(rows)
    load = lambda name: [SWAPPED[name][1](rng) for _ in range(rows)]
    for before in SWAPPED:
        assert drift(load(before), load(before), TEXT[:2]) <= {"key"}, before
        for after in SWAPPED:
            if SWAPPED[before][0] != SWAPPED[after][0]:
                assert "letters" in drift(load(before), load(after), TEXT[:2]), (before, after)


def capitals(kind):
    return lambda rng: SWAPPED[kind][1](rng).upper()


CODES = {
    "postcode": lambda rng: f"{rng.randrange(1000, 9999)} {''.join(rng.choices('ABCDEFGH', k=2))}",
    "plate": lambda rng: f"{''.join(rng.choices('ABCDEFGH', k=2))}-{rng.randrange(100, 999)}-{rng.choice('ABCDEFGH')}",
    "iban": lambda rng: f"NL{rng.randrange(10, 99)}BANK{rng.randrange(10**9, 10**10)}",
    "order": lambda rng: f"SO-{rng.randrange(10**6, 10**7)}",
    "uuid": lambda rng: str(uuid.UUID(int=rng.getrandbits(128))).upper(),
    "hash": lambda rng: f"{rng.getrandbits(128):032X}",
    "name": lambda rng: " ".join(rng.choices(WORDS, k=2)).upper(),
    "address": lambda rng: f"{rng.randrange(1, 300)} {rng.choice(WORDS)} street, {rng.choice(WORDS)}".upper(),
    "note": capitals("note"),
    "remark": lambda rng: "".join(rng.choice(WORDS) + rng.choice([" "] * 6 + [", ", ". ", "; "]) for _ in range(12)).upper(),
    "email": capitals("email"),
    "chinese": SWAPPED["chinese"][1],
    "arabic": lambda rng: "".join(chr(rng.randrange(0x627, 0x64A)) for _ in range(rng.randrange(3, 9))),
}


@pytest.mark.parametrize("rows", [100, 1000, 5000])
def test_codes_that_became_other_codes(rows) -> None:
    rng, lasting = random.Random(rows), {"key", "small first letters"}
    load = lambda name: [CODES[name](rng) for _ in range(rows)]
    loads = {name: (load(name), load(name)) for name in CODES}
    for before in CODES:
        for after in CODES:
            found = drift(loads[before][0], loads[after][1], TEXT[:2])
            if before == after:
                assert not found - lasting, before
            else:
                assert found & {"form", "length", "cut off", "value new", "value share"}, (before, after)
    # A part of them.
    mixed = [CODES["iban"](rng) if rng.random() < 0.3 else code for code in loads["postcode"][1]]
    assert "form" in drift(loads["postcode"][0], mixed, TEXT[:2])
    assert "form" not in drift(loads["postcode"][0], mixed, TEXT[:2], ignore=[("x", "form")])


@pytest.mark.parametrize("name", CODES)
def test_good_loads_of_codes_are_quiet(name) -> None:
    rng, told = random.Random(name), 0
    for rows, times in ((30, 40), (100, 40), (300, 20), (12_000, 1)):
        load = lambda rows=rows: [CODES[name](rng) for _ in range(rows)]
        told += sum(bool(drift(load(), load(), TEXT[:2]) - {"key"}) for _ in range(times))
    assert told <= 2


@pytest.mark.parametrize("quotes", ["“{}”", "«{}»", '\\"{}\\"', '"{}'])
def test_text_in_quotes_of_another_kind(quotes) -> None:
    rng = random.Random(3)
    before, after = ([SWAPPED["note"][1](rng) for _ in range(300)] for _ in range(2))
    assert "form" in drift(before, [quotes.format(text) for text in after], TEXT[:2])


@pytest.mark.parametrize("quote", ['"', "'", "`"])
@pytest.mark.parametrize("name", ["note", "email", "chinese"])
def test_text_in_quotes(name, quote) -> None:
    rng = random.Random(2)
    before, after = ([SWAPPED[name][1](rng) for _ in range(300)] for _ in range(2))
    quoted = [f"{quote}{text}{quote}" for text in after]
    assert "quotes" in drift(before, quoted, TEXT[:2])
    assert "quotes" in drift(quoted, before, TEXT[:2])


PRODUCTS = [f"{a} {b}" for a in "Dark Light House Cold Warm Old Red".split() for b in "Roast Blend Brew Bean Cup Mug Tea".split()]


@pytest.mark.parametrize("count", [10, 24, 40, 49])
def test_how_a_few_values_are_written(count) -> None:
    rng, found = random.Random(count), 0
    load = lambda: rng.choices(PRODUCTS[:count], k=200)
    for _ in range(20):
        for change in (str.upper, lambda text: f" {text}"):
            after = [change(text) if rng.random() < 0.25 else text for text in load()]
            found += bool(drift(load(), after, TEXT[:2]))
    assert found >= 36
    # And each of many values can be missing by chance.
    for rows in (100, 300):
        load = lambda rows=rows: rng.choices(PRODUCTS[:count], k=rows)
        assert sum(bool(drift(load(), load(), TEXT[:2])) for _ in range(300)) <= 12


DAY_STYLES = {
    "date": lambda day: day,
    "text": str,
    "slashes": lambda day: f"{day.day:02}/{day.month:02}/{day.year:04}",
    "number": lambda day: day.year * 10000 + day.month * 100 + day.day,
}


@pytest.mark.parametrize("style", DAY_STYLES)
@pytest.mark.parametrize("open_end", [0, 0.6])
def test_a_year_that_is_far_off(style, open_end) -> None:
    rng, write = random.Random(4), DAY_STYLES[style]
    end = dt.date(9999, 12, 31)
    load = lambda month: [end if rng.random() < open_end else dt.date(2026, month, rng.randrange(1, 29)) for _ in range(1000)]
    table = lambda days: lolusom.profile(pa.table({"x": [write(day) for day in days]}), top=50)
    changes = lambda a, b: lolusom.compare_profiles(table(a), table(b)).changes
    assert changes(load(1), load(2)) == []
    for year in (1, 2, 26, 999, 1000, 1900, 2099, 3000):
        one = [dt.date(year, 1, 1) if rng.random() < 0.2 else day for day in load(2)]
        (change,) = changes(load(1), one)
        assert change.what == "value share", year
    # The day is right, and the year has only two digits.
    lost = [day.replace(year=26) if rng.random() < 0.5 and day != end else day for day in load(2)]
    (change,) = [change for change in changes(load(1), lost) if change.what != "distinct"]
    assert (change.what, change.after[:7]) == ("value share", "year 26")


WRONG_YEAR_STYLES = DAY_STYLES | {
    "digits": lambda day: f"{day.year:04}{day.month:02}{day.day:02}",
    "time": lambda day: dt.datetime(day.year, day.month, day.day, 8, 15),
    "time as text": lambda day: f"{day} 08:15:00",
    "14 digits": lambda day: f"{day.year:04}{day.month:02}{day.day:02}081500",
}


@pytest.mark.parametrize("style", WRONG_YEAR_STYLES)
@pytest.mark.parametrize("rows", [100, 1000, 5000])
def test_a_wrong_year_on_any_number_of_days(style, rows) -> None:
    rng, write = random.Random(rows), WRONG_YEAR_STYLES[style]
    profile = lambda days, top: lolusom.profile(pa.table({"x": [write(day) for day in days]}), top=top)
    day_of = lambda year, days: dt.date(year, 1, 1) + dt.timedelta(rng.randrange(days))
    for good_days in (60, 300):
        load = lambda: [day_of(2026, good_days) for _ in range(rows)]
        for top in (5, 50):
            before = profile(load(), top)
            quiet = lolusom.compare_profiles(before, profile(load(), top)).changes
            assert [change.what for change in quiet if change.what != "distinct"] == []
            for year in (26, 226, 1926, 1970):
                for days in (1, 10, 28, 60, 300):
                    after = [day_of(year, days) if rng.random() < 0.3 else day for day in load()]
                    changes = lolusom.compare_profiles(before, profile(after, top)).changes
                    (change,) = [change for change in changes if change.what == "value share"]
                    assert days == 1 or change.after.startswith(f"year {year} "), change
                    share = float(change.after.split()[-1].rstrip("%"))
                    assert abs(share - 100 * sum((day.year == year) for day in after) / rows) < 0.1


NAMES = [(first, last) for first in ("Ann", "Bob", "Chris", "Dana", "Eve") for last in ("Smith", "Jones", "Baker", "Cook")]
DAY = lambda rng, year=2026: dt.date(year, 1, 1) + dt.timedelta(rng.randrange(300))
# Two ways to write the same, of which a load has a part in the second.
TWO_WAYS = {
    "names": (lambda rng: " ".join(rng.choice(NAMES)) + rng.choice(["", "son", "s"]), lambda rng: ", ".join(rng.choice(NAMES)[::-1])),
    "signs": (lambda rng: f"{rng.choice('ABCDEFGH')}{rng.choice('ABCDEFGH')}-{rng.randrange(1000)}", lambda rng: f"{rng.choice('ABCDEFGH')}{rng.choice('ABCDEFGH')}_{rng.randrange(1000)}"),
    "prefix": (lambda rng: f"SO-{rng.randrange(10**6)}", lambda rng: f"PO-{rng.randrange(10**6)}"),
    "codes": (CODES["postcode"], CODES["iban"]),
    "style of dates": (lambda rng: str(DAY(rng)), lambda rng: DAY(rng).strftime("%d/%m/%Y")),
    "year 26": (DAY, lambda rng: DAY(rng, 26)),
    "year 26 as text": (lambda rng: str(DAY(rng)), lambda rng: str(DAY(rng, 26))),
    "year 1926 as text": (lambda rng: str(DAY(rng)), lambda rng: str(DAY(rng, 1926))),
    "year 1026 as a number": (lambda rng: DAY_STYLES["number"](DAY(rng)), lambda rng: DAY_STYLES["number"](DAY(rng, 1026))),
    "no date": (DAY, lambda rng: dt.date(1900, 1, 1)),
}


@pytest.mark.parametrize("name", TWO_WAYS)
def test_a_way_of_writing_that_grows_or_shrinks(name) -> None:
    rng, (usual, other) = random.Random(name), TWO_WAYS[name]
    load = lambda share, rows=1000: [(other if rng.random() < share else usual)(rng) for _ in range(rows)]
    what = {"value share"} if "year" in name or name == "no date" else {"form"}
    for before, after in [(0, 0.2), (0.02, 0.4), (0.04, 0.4), (0.06, 0.4), (0.2, 0.6), (0.3, 1), (1, 0.5), (0.9, 0.1), (0.4, 0.06)]:
        tables = [pa.table({"x": load(share)}) for share in (before, after)]
        changes = lolusom.compare_profiles(*(lolusom.profile(table, top=50) for table in tables)).changes
        # Where there were only a few names, the new ones are told by name.
        few = {"value new"} if name == "names" and before == 1 else set()
        assert (what | few) & {change.what for change in changes}, (before, after)
    # And a steady mix is fine.
    told = 0
    for share in (0.05, 0.1, 0.3, 0.5, 0.9):
        for rows in (100, 300, 1000):
            a, b = load(share, rows), load(share, rows)
            kind = pa.array(a).type
            told += bool(drift(a, b, (kind, kind)) & {"form", "value share"})
    assert told <= 1


def test_what_is_said_of_a_way_of_writing_that_grows() -> None:
    names = lambda share: [f"{last}, {first}" if i % 10 < share else f"{first} {last}" for i in range(1000) for first, last in [NAMES[i * 7 % 20]]]
    profiles = [lolusom.profile(pa.table({"x": names(share)}), top=10) for share in (3, 9)]
    (change,) = lolusom.compare_profiles(*profiles).changes
    assert (change.what, change.before, change.after) == ("form", '"A, A" 30.0%', '"A, A" 90.0%')
    assert 'x: written as "A, A" 90.0%, was 30.0%' in lolusom.compare_profiles(*profiles).summary()


def test_the_day_of_a_load_is_no_date_that_is_gone() -> None:
    rng = random.Random(9)
    for none in (dt.date(1, 1, 1), dt.date(1900, 1, 1), dt.date(1970, 1, 1), dt.date(9999, 12, 31), dt.date(2099, 12, 31)):
        for share in (0.1, 0.5):
            for write in WRONG_YEAR_STYLES.values():
                load = lambda day: [write(none if rng.random() < share else day()) for _ in range(500)]
                for a, b in [
                    (load(lambda: dt.date(2026, 12, 31)), load(lambda: dt.date(2027, 1, 1))),
                    (load(lambda: dt.date(2026, 12, rng.randrange(1, 29))), load(lambda: dt.date(2027, 1, rng.randrange(1, 29)))),
                ]:
                    kind = pa.array(a).type
                    assert not drift(a, b, (kind, kind)) & {"value share", "value new", "value gone"}, (none, share)


def test_a_late_order_or_an_old_date_is_no_wrong_year() -> None:
    rng = random.Random(8)
    loads = {
        "some from last years": lambda: dt.date(2026, 1, 1) + dt.timedelta(rng.randrange(60) - rng.choice([0, 0, 0, 900])),
        "birth dates": lambda: dt.date(1940, 1, 1) + dt.timedelta(rng.randrange(25_000)),
        "history": lambda: dt.date(1500, 1, 1) + dt.timedelta(rng.randrange(180_000)),
        "half without an end": lambda: dt.date(9999, 12, 31) if rng.random() < 0.5 else dt.date(2026, 1, rng.randrange(1, 29)),
        "some without": lambda: dt.date(1, 1, 1) if rng.random() < 0.2 else dt.date(2026, 1, 5),
    }
    for style, write in WRONG_YEAR_STYLES.items():
        for name, day in loads.items():
            for rows in (100, 1000):
                before, after = ([write(day()) for _ in range(rows)] for _ in range(2))
                kind = pa.array(before).type
                assert not drift(before, after, (kind, kind)) & {"value share"}, (style, name)


def test_a_tight_limit_on_rows_is_exact() -> None:
    table = lambda rows: lolusom.profile(pa.table({"x": pa.nulls(rows)}))
    found = lambda a, b, **limits: not lolusom.compare_profiles(table(a), table(b), **limits).matches
    assert found(1000, 1001, rows=0) and found(1000, 1100, rows=0.05) and found(20, 44, rows=0.4)
    assert not found(1000, 1040, rows=0.05) and not found(20, 20, rows=0)
    # What can be chance.
    assert not found(3, 5) and not found(20, 40) and found(20, 60) and found(3, 0)


def test_very_long_decimals_have_statistics() -> None:
    rng = random.Random(5)
    values = [None if rng.random() < 0.1 else Decimal(rng.randrange(-(10**6), 10**6)) / 100 for _ in range(5000)]
    profile = lambda values, kind, **o: lolusom.profile(pa.table({"x": pa.array(values, kind)}), **o)["x"]
    for options in ({}, {"exact_distinct": True}):
        long, short = (profile(values, kind, **options) for kind in (pa.decimal256(60, 2), pa.decimal128(12, 2)))
        for name in ("mean", "std", "q25", "median", "q75"):
            assert getattr(long, name) == pytest.approx(getattr(short, name)), name
        for name in ("nulls", "distinct", "unique", "negative", "not_finite", "min", "max"):
            assert getattr(long, name) == getattr(short, name), name
    kinds = (pa.decimal256(60, 2),) * 2
    times = [None if value is None else value * -100 for value in values]
    assert "std" in drift(values, times, kinds)
