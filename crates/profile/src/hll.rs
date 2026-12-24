//! HyperLogLog: estimates how many distinct values a column has, in fixed memory.
//!
//! Each value is hashed. The hash picks one of `M` registers, and each register keeps the
//! longest run of leading zero bits it has seen. Long runs are rare, so they hint at how
//! many different hashes went by. Averaging over many registers makes the guess steady.
//! With 65 536 registers (64 KiB), the typical error is about 0.4%.
//!
//! The estimate is worked out as in Otmar Ertl, "New cardinality estimation algorithms for
//! HyperLogLog sketches" (2017): it is right on average for any number of values, where the
//! original formula is off for some.

/// Bits of the hash that pick a register.
const P: u32 = 16;
/// Number of registers.
const M: usize = 1 << P;
/// The longest run a register can hold: the bits left after `P`, and one more.
const LONGEST: usize = 64 - P as usize + 1;

#[derive(Debug, Clone)]
pub struct HyperLogLog {
    registers: Vec<u8>,
}

impl HyperLogLog {
    pub fn new() -> Self {
        HyperLogLog {
            registers: vec![0; M],
        }
    }

    /// Adds a value by its hash, which must have all its bits well mixed.
    pub fn add(&mut self, hash: u64) {
        // The top P bits pick the register; the rest give the run of zeros.
        let index = (hash >> (64 - P)) as usize;
        // The extra 1 bit stops the count at 64 - P + 1 if the rest is all zeros.
        let rest = (hash << P) | (1 << (P - 1));
        let rank = rest.leading_zeros() as u8 + 1;
        if rank > self.registers[index] {
            self.registers[index] = rank;
        }
    }

    /// Adds everything the other has seen.
    pub fn merge(&mut self, other: &Self) {
        for (register, &rank) in self.registers.iter_mut().zip(&other.registers) {
            *register = rank.max(*register);
        }
    }

    pub fn estimate(&self) -> u64 {
        let m = M as f64;
        // How many registers hold each length of run.
        let mut lengths = [0u32; LONGEST + 1];
        for &register in &self.registers {
            lengths[usize::from(register)] += 1;
        }
        let share = |length: usize| f64::from(lengths[length]) / m;
        let mut sum = m * tau(1.0 - share(LONGEST));
        for length in (1..LONGEST).rev() {
            sum = 0.5 * (sum + f64::from(lengths[length]));
        }
        sum += m * sigma(share(0));
        (m * m / (2.0 * std::f64::consts::LN_2 * sum)).round() as u64
    }
}

/// Corrects for the registers that are still empty, given their share. Infinite if all are.
fn sigma(mut x: f64) -> f64 {
    if x == 1.0 {
        return f64::INFINITY;
    }
    let (mut y, mut sum) = (1.0, x);
    loop {
        x *= x;
        let before = sum;
        sum += x * y;
        y += y;
        if sum == before {
            return sum;
        }
    }
}

/// Corrects for the registers that are full, given the share that is not.
fn tau(mut x: f64) -> f64 {
    if x == 0.0 || x == 1.0 {
        return 0.0;
    }
    let (mut y, mut sum) = (1.0, 1.0 - x);
    loop {
        x = x.sqrt();
        let before = sum;
        y *= 0.5;
        sum -= (1.0 - x) * (1.0 - x) * y;
        if sum == before {
            return sum / 3.0;
        }
    }
}

impl Default for HyperLogLog {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distinct::hash_of;

    fn estimate_of(distinct: usize, repeats: usize) -> u64 {
        let mut hll = HyperLogLog::new();
        for _ in 0..repeats {
            for i in 0..distinct {
                hll.add(hash_of(format!("key-{i}").as_str()));
            }
        }
        hll.estimate()
    }

    fn assert_close(estimate: u64, actual: usize, tolerance: f64) {
        let error = (estimate as f64 - actual as f64).abs() / actual as f64;
        assert!(
            error < tolerance,
            "estimate {estimate} vs {actual}: {:.2}% off",
            error * 100.0
        );
    }

    #[test]
    fn empty_is_zero() {
        assert_eq!(HyperLogLog::new().estimate(), 0);
    }

    #[test]
    fn small_counts_are_near_exact() {
        assert_close(estimate_of(1_000, 1), 1_000, 0.01);
    }

    #[test]
    fn repeats_do_not_count_twice() {
        assert_close(estimate_of(5_000, 3), 5_000, 0.02);
    }

    #[test]
    fn parts_put_together_are_the_same_as_the_whole() {
        let (mut whole, mut even, mut odd) = Default::default();
        for i in 0..50_000u64 {
            HyperLogLog::add(&mut whole, hash_of(&i));
            HyperLogLog::add(if i % 2 == 0 { &mut even } else { &mut odd }, hash_of(&i));
        }
        even.merge(&odd);
        assert_eq!(even.registers, whole.registers);
    }

    #[test]
    fn numbers_in_a_row_are_mixed_well() {
        let mut hll = HyperLogLog::new();
        (0..1_000_000u64).for_each(|i| hll.add(hash_of(&i)));
        assert_close(hll.estimate(), 1_000_000, 0.015);
    }

    #[test]
    fn is_right_on_average_for_any_count() {
        for count in [1_000, 100_000, 200_000, 400_000] {
            let errors: Vec<f64> = (0..20u64)
                .map(|run| {
                    let mut hll = HyperLogLog::new();
                    (0..count).for_each(|i| hll.add(hash_of(&(run << 32 | i))));
                    hll.estimate() as f64 / count as f64 - 1.0
                })
                .collect();
            let mean = errors.iter().sum::<f64>() / errors.len() as f64;
            assert!(mean.abs() < 0.003, "{count}: {mean}");
            assert!(
                errors.iter().all(|e| e.abs() < 0.015),
                "{count}: {errors:?}"
            );
        }
    }
}
