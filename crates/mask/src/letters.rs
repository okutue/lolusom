//! Which characters are replaced, and by which. Written out, as the classes of the standard library
//! change with its version of Unicode, and then tokens would too.

use std::sync::LazyLock;

/// Small letters that have one capital, which leads back to them.
const SMALL: &str = "\
     àáâãäåæçèéêëìíîïðñòóôõöøùúûüýþÿāăąćĉċčďđēĕėęěĝğ\
     ġģĥħĩīĭįĳĵķĺļľŀłńņňŋōŏőœŕŗřśŝşšţťŧũūŭůűųŵŷźżžșț";
const CAPITAL: &str = "\
     ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞŸĀĂĄĆĈĊČĎĐĒĔĖĘĚĜĞ\
     ĠĢĤĦĨĪĬĮĲĴĶĹĻĽĿŁŃŅŇŊŌŎŐŒŔŖŘŚŜŞŠŢŤŦŨŪŬŮŰŲŴŶŹŻŽȘȚ";

/// These have no such capital, and stay.
const STAY: [char; 3] = ['ß', 'ı', 'İ'];

/// Signs that stay, as those of ASCII do. None has a capital.
const SIGNS: &str = "’‘‚“”„‹›«»–—…·•€£¥¢°§ºª™®©¿¡×±";

/// Characters that replace each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Ascii,
    Digit,
    Other,
}

impl Class {
    pub fn size(self) -> u32 {
        match self {
            Class::Ascii => 26,
            Class::Digit => 10,
            Class::Other => 94,
        }
    }

    /// What stands for it in a shape.
    pub fn sign(self) -> char {
        match self {
            Class::Ascii => 'a',
            Class::Digit => '9',
            Class::Other => 'é',
        }
    }
}

/// Where a character is in its class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub class: Class,
    pub at: u32,
    pub is_capital: bool,
}

struct Tables {
    small: Vec<char>,
    capital: Vec<char>,
    /// By code point.
    places: Vec<Option<Place>>,
}

static OTHER: LazyLock<Tables> = LazyLock::new(|| {
    let (small, capital): (Vec<char>, Vec<char>) =
        (SMALL.chars().collect(), CAPITAL.chars().collect());
    let mut places = vec![None; 0x250];
    for (letters, is_capital) in [(&small, false), (&capital, true)] {
        for (at, &letter) in (0..).zip(letters) {
            let class = Class::Other;
            places[letter as usize] = Some(Place {
                class,
                at,
                is_capital,
            });
        }
    }
    Tables {
        small,
        capital,
        places,
    }
});

/// None for a character that is not replaced.
pub fn place(c: char) -> Option<Place> {
    let (class, start, is_capital) = match c {
        'a'..='z' => (Class::Ascii, 'a', false),
        'A'..='Z' => (Class::Ascii, 'A', true),
        '0'..='9' => (Class::Digit, '0', false),
        _ if c.is_ascii() => return None,
        _ => return OTHER.places.get(c as usize).copied().flatten(),
    };
    let at = c as u32 - start as u32;
    Some(Place {
        class,
        at,
        is_capital,
    })
}

/// The character at a place.
pub fn character(place: Place) -> char {
    let from = |start: u8| char::from(start + place.at as u8);
    match (place.class, place.is_capital) {
        (Class::Ascii, false) => from(b'a'),
        (Class::Ascii, true) => from(b'A'),
        (Class::Digit, _) => from(b'0'),
        (Class::Other, false) => OTHER.small[place.at as usize],
        (Class::Other, true) => OTHER.capital[place.at as usize],
    }
}

/// As a small letter, by these tables only.
pub fn small(c: char) -> char {
    match place(c) {
        Some(found) if found.is_capital => character(Place {
            is_capital: false,
            ..found
        }),
        _ => c,
    }
}

/// Whether a text with this character, which is not white space, keeps its shape.
pub fn is_known(c: char) -> bool {
    c.is_ascii() || place(c).is_some() || STAY.contains(&c) || SIGNS.contains(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_are_in_pairs() {
        assert_eq!((OTHER.small.len(), OTHER.capital.len()), (94, 94));
        for (&small_one, &capital) in OTHER.small.iter().zip(&OTHER.capital) {
            assert_eq!(small_one.to_uppercase().collect::<Vec<_>>(), [capital]);
            assert_eq!(capital.to_lowercase().collect::<Vec<_>>(), [small_one]);
        }
        for c in (0..0x250).filter_map(char::from_u32) {
            if let Some(found) = place(c) {
                assert_eq!(character(found), c);
                assert!(found.at < found.class.size());
            }
        }
        assert_eq!(small('É'), 'é');
        assert!(SIGNS.chars().all(|c| is_known(c) && place(c).is_none()));
        assert!(
            SIGNS
                .chars()
                .all(|c| c.to_lowercase().eq([c]) && c.to_uppercase().eq([c]))
        );
        assert!(is_known('ß') && !is_known('д') && !is_known('ễ') && !is_known('½'));
    }
}
