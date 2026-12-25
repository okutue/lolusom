//! The keyed one-to-one replacement that all tokens are made with.
//!
//! A random token of the length of a value would often be that of another value too: of two codes of one
//! letter, one time in 26. So the values of one shape are numbered, and those numbers are put in another
//! order, by a Feistel network with AES-256 as its round function, as in the standard for this (FF1 of NIST
//! SP 800-38G). It is not FF1 itself.

use aws_lc_rs::cipher::{AES_256, EncryptingKey, UnboundCipherKey};
use aws_lc_rs::hmac;

pub type Secret = [u8; 32];

/// The most values of one shape that are numbered.
pub const MOST: u128 = 1 << 127;

const ROUNDS: u8 = 10;

/// HMAC-SHA256.
pub fn derive(secret: &[u8], parts: &[&[u8]]) -> Secret {
    let mut context = hmac::Context::with_key(&hmac::Key::new(hmac::HMAC_SHA256, secret));
    for part in parts {
        context.update(part);
    }
    let mut secret = [0; 32];
    secret.copy_from_slice(context.sign().as_ref());
    secret
}

/// The first 8 bytes as a number.
pub fn number_of(secret: &Secret) -> u64 {
    secret[..8]
        .iter()
        .fold(0, |all, &byte| all << 8 | u64::from(byte))
}

/// The key of all values of one shape.
pub struct Cipher(EncryptingKey);

impl Cipher {
    pub fn new(secret: &Secret) -> Self {
        let key = UnboundCipherKey::new(&AES_256, secret).expect("a key of 32 bytes");
        Cipher(EncryptingKey::ecb(key).expect("a key for AES"))
    }

    fn encrypt(&self, mut block: [u8; 16]) -> u128 {
        self.0.encrypt(&mut block).expect("a whole block");
        u128::from_be_bytes(block)
    }

    /// Another number below `n`, a different one for each. `n` is at most [`MOST`].
    pub fn permute(&self, n: u128, mut x: u128) -> u128 {
        debug_assert!(x < n.max(1) && n <= MOST);
        if n < 2 {
            return x;
        }
        let root = n.isqrt();
        // With a side of 3, half of all orders would never occur.
        let side = (root + u128::from(root * root < n)).max(4);
        loop {
            let (mut left, mut right) = (x / side, x % side);
            for round in 0..ROUNDS {
                let mut block = [0; 16];
                block[0] = round;
                // Below 2^64, as `side` is.
                block[1..9].copy_from_slice(&(right as u64).to_be_bytes());
                (left, right) = (right, (left + self.encrypt(block) % side) % side);
            }
            x = left * side + right;
            // The square is a little larger than `n`: go on until it is inside.
            if x < n {
                return x;
            }
        }
    }

    /// Numbers without a pattern, as many as asked for.
    pub fn stream(&self) -> impl Iterator<Item = u32> + '_ {
        (0u128..).flat_map(|i| {
            let block = self.encrypt(i.to_be_bytes());
            [96, 64, 32, 0].map(|shift| (block >> shift) as u32)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_number_is_given_once() {
        for n in [1u128, 2, 3, 9, 10, 26, 90, 260, 900, 6_760] {
            let cipher = Cipher::new(&derive(b"key", &[&n.to_be_bytes()]));
            let mut all: Vec<u128> = (0..n).map(|x| cipher.permute(n, x)).collect();
            all.sort_unstable();
            assert!(all.into_iter().eq(0..n), "{n}");
        }
    }

    #[test]
    fn all_orders_occur() {
        // As many with an odd number of swaps as with an even one.
        let is_odd = |n: usize, key: u32| {
            let cipher = Cipher::new(&derive(&key.to_be_bytes(), &[b"y"]));
            let order: Vec<_> = (0..n as u128)
                .map(|x| cipher.permute(n as u128, x))
                .collect();
            let pairs = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j)));
            pairs.filter(|&(i, j)| order[i] > order[j]).count() % 2 == 1
        };
        for n in [2, 3, 4, 9, 10] {
            let odd = (0..4000).filter(|&key| is_odd(n, key)).count();
            assert!((1800..2200).contains(&odd), "{n}: {odd}");
        }
    }

    #[test]
    fn the_largest_stay_inside() {
        let cipher = Cipher::new(&[7; 32]);
        for n in [MOST, MOST - 1, (1 << 126) + 1] {
            let ends = (0..200).chain(n - 200..n);
            let mut all: Vec<u128> = ends.map(|x| cipher.permute(n, x)).collect();
            assert!(all.iter().all(|&x| x < n));
            all.sort_unstable();
            all.dedup();
            assert_eq!(all.len(), 400);
        }
    }

    #[test]
    fn all_replacements_are_as_likely() {
        let mut seen = [0; 26];
        for key in 0..26_000u32 {
            let cipher = Cipher::new(&derive(&key.to_be_bytes(), &[b"x"]));
            seen[cipher.permute(26, 3) as usize] += 1;
        }
        // 1000 each, and 6 times what they vary by.
        assert!(seen.iter().all(|n| (800..1200).contains(n)), "{seen:?}");
    }
}
