//! Different values that are in order, kept in little room: for a sequence such as 1, 2, 3 only
//! where it starts and how long it is, and otherwise the steps from each to the next, in as few
//! bits as they need. Nothing is lost: [`Ordered::each`] gives every value back.

use std::fmt::Write;

/// A value as a number after some text: `ORD-0042` is 42 after `ORD-`, in 4 digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Place<'a> {
    pub before: &'a str,
    pub number: u64,
    /// How many digits it is written in. Zero for a value that is not text.
    pub digits: u8,
}

impl Place<'_> {
    /// The text that has this place.
    pub fn write(&self, text: &mut String) {
        let (before, number, digits) = (self.before, self.number, usize::from(self.digits));
        text.clear();
        write!(text, "{before}{number:0digits$}").expect("a string takes any text");
    }
}

/// Steps that differ by more bits than this are not worth packing.
const MOST_BITS: u32 = 48;

/// Up to this many digits always fit in a number.
const MOST_DIGITS: usize = 18;

pub struct Ordered {
    pub before: Box<str>,
    pub first: u64,
    pub last: u64,
    pub count: usize,
    /// All are written in this many digits, with zeros in front. Zero if none has those.
    digits: u8,
    /// The smallest step, and by how much each step is larger, in `bits` bits.
    step: u64,
    bits: u32,
    packed: Box<[u64]>,
}

/// Splits a text into a number at the end and what comes before it.
pub fn place_of_text(text: &str) -> Option<Place<'_>> {
    let digits = text.bytes().rev().take(MOST_DIGITS);
    let digits = digits.take_while(u8::is_ascii_digit).count();
    let (before, number) = text.split_at(text.len() - digits);
    Some(Place {
        before,
        number: number.parse().ok()?,
        digits: digits as u8,
    })
}

impl Ordered {
    /// `None` if the values do not all go up, or all go down, or do not differ in only the
    /// number, or if it would take too much room.
    pub fn new<'a>(mut places: impl Iterator<Item = Option<Place<'a>>>) -> Option<Self> {
        let first = places.next()??;
        // Whether a value has zeros in front, and whether all have the same number of digits.
        let mut zeros = has_zeros(&first);
        let mut same_digits = true;
        let mut numbers = vec![first.number];
        let mut down = false;
        for place in places {
            let place = place?;
            let before = numbers[numbers.len() - 1];
            if numbers.len() == 1 {
                down = place.number < before;
            }
            let follows = if down {
                place.number < before
            } else {
                place.number > before
            };
            if !follows || place.before != first.before {
                return None;
            }
            zeros |= has_zeros(&place);
            same_digits &= place.digits == first.digits;
            numbers.push(place.number);
        }
        if zeros && !same_digits {
            return None;
        }
        if down {
            numbers.reverse();
        }

        let steps = || numbers.windows(2).map(|two| two[1] - two[0]);
        let step = steps().min().unwrap_or(0);
        let bits = u64::BITS - (steps().max().unwrap_or(0) - step).leading_zeros();
        if bits > MOST_BITS {
            return None;
        }
        let mut packed = vec![0u64; (bits as usize * (numbers.len() - 1)).div_ceil(64)];
        if bits > 0 {
            for (i, more) in steps().map(|s| s - step).enumerate() {
                let (word, shift) = (i * bits as usize / 64, i * bits as usize % 64);
                packed[word] |= more << shift;
                if shift + bits as usize > 64 {
                    packed[word + 1] |= more >> (64 - shift);
                }
            }
        }
        Some(Ordered {
            before: first.before.into(),
            first: numbers[0],
            last: numbers[numbers.len() - 1],
            count: numbers.len(),
            digits: if zeros { first.digits } else { 0 },
            step,
            bits,
            packed: packed.into(),
        })
    }

    /// The room this takes, in numbers of 8 bytes.
    pub fn room(&self) -> usize {
        size_of::<Self>() / 8 + self.packed.len()
    }

    /// Calls `f` with every value, from low to high.
    pub fn each(&self, mut f: impl FnMut(Place)) {
        let mask = (1 << self.bits) - 1;
        let mut number = self.first;
        for i in 0..self.count {
            f(Place {
                before: &self.before,
                number,
                digits: self.digits,
            });
            if i + 1 == self.count {
                return;
            }
            let mut more = 0;
            if self.bits > 0 {
                let at = i * self.bits as usize;
                let (word, shift) = (at / 64, at % 64);
                more = self.packed[word] >> shift;
                if shift + self.bits as usize > 64 {
                    more |= self.packed[word + 1] << (64 - shift);
                }
            }
            number += self.step + (more & mask);
        }
    }
}

fn has_zeros(place: &Place) -> bool {
    place.digits > 1 && place.number < 10u64.pow(u32::from(place.digits) - 1)
}

/// Whether no value of one can be in another. Puts them in order.
pub fn are_apart(all: &mut [Ordered]) -> bool {
    all.sort_unstable_by(|a, b| (&a.before, a.first).cmp(&(&b.before, b.first)));
    all.windows(2)
        .all(|two| two[0].before != two[1].before || two[0].last < two[1].first)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(values: &[u64]) -> Option<Ordered> {
        Ordered::new(values.iter().map(|&number| {
            Some(Place {
                before: "",
                number,
                digits: 0,
            })
        }))
    }

    fn texts(values: &[&str]) -> Option<Ordered> {
        Ordered::new(values.iter().map(|text| place_of_text(text)))
    }

    fn back(ordered: &Ordered) -> Vec<String> {
        let mut all = Vec::new();
        ordered.each(|p| all.push(format!("{}{:02$}", p.before, p.number, p.digits as usize)));
        all
    }

    #[test]
    fn gives_every_number_back() {
        // Steps of every size, up to the most that is packed.
        for bits in 0..=MOST_BITS {
            let mut values = vec![7u64];
            for i in 0..500u64 {
                let more = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) & ((1 << bits) - 1);
                values.push(values[values.len() - 1] + 3 + more);
            }
            let up = numbers(&values).unwrap();
            let mut all = Vec::new();
            up.each(|p| all.push(p.number));
            assert_eq!(all, values, "{bits} bits");
            values.reverse();
            assert_eq!(back(&numbers(&values).unwrap()), back(&up));
        }
        assert_eq!(numbers(&[u64::MAX - 1, u64::MAX]).unwrap().last, u64::MAX);
        assert_eq!(
            numbers(&(5..9_000).collect::<Vec<_>>())
                .unwrap()
                .packed
                .len(),
            0
        );
    }

    #[test]
    fn needs_values_that_are_in_order() {
        assert!(numbers(&[]).is_none());
        assert!(numbers(&[1, 2, 2]).is_none());
        assert!(numbers(&[1, 3, 2]).is_none());
        assert!(numbers(&[3, 1, 2]).is_none());
        assert!(numbers(&[0, 1, u64::MAX]).is_none());
        assert!(numbers(&[4]).is_some());
    }

    #[test]
    fn gives_every_text_back() {
        for values in [
            &["n8", "n9", "n10", "n11"][..],
            &["ORD-0998", "ORD-0999", "ORD-1000"],
            &["0", "1", "2"],
            &["é-1", "é-2"],
            &["1000000000000000000000001", "1000000000000000000000002"],
        ] {
            assert_eq!(back(&texts(values).unwrap()), values);
        }
        // Not only a number that differs, or not all written alike.
        for values in [
            &["a1", "b2"][..],
            &["a01", "a2"],
            &["a9", "a010"],
            &["a", "b"],
        ] {
            assert!(texts(values).is_none(), "{values:?}");
        }
    }

    #[test]
    fn tells_whether_they_are_apart() {
        let apart = |all: &[&[&str]]| {
            let mut all: Vec<_> = all.iter().map(|values| texts(values).unwrap()).collect();
            are_apart(&mut all)
        };
        assert!(apart(&[&["a5", "a9"], &["a1", "a4"], &["b1", "b9"]]));
        assert!(!apart(&[&["a1", "a5"], &["a5", "a9"]]));
        assert!(!apart(&[&["a1", "a9"], &["a2", "a3"]]));
        // Not the same texts, but that is not looked into here.
        assert!(!apart(&[&["a1", "a2"], &["a01", "a02"]]));
    }
}
