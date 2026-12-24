//! Average, spread and quartiles of a column of numbers.

use serde::{Deserialize, Serialize};

/// Statistics of a column of numbers. NaN and infinite values are left out.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NumberStats {
    pub mean: f64,
    /// The sample standard deviation. `None` for fewer than two values.
    pub std: Option<f64>,
    /// A quarter of the values are below this. If the column's distinct values were counted
    /// exactly, so are the quartiles, and they fall between two values where need be. If not,
    /// they are estimates: values from the column, a fraction of a percent of the rows out
    /// of place at most.
    pub q25: f64,
    /// Half of the values are below this.
    pub median: f64,
    /// Three quarters of the values are below this.
    pub q75: f64,
}

/// Running average and spread. The values come in chunks; each chunk's own average is worked
/// out first, and chunks are then combined, which stays accurate however many there are
/// (Chan, Golub and LeVeque).
#[derive(Default)]
pub struct Moments {
    count: f64,
    mean: f64,
    /// Sum of the squared distances from the mean.
    squares: f64,
}

impl Moments {
    pub fn add(&mut self, values: &[f64]) {
        let Some(first) = values.first() else {
            return;
        };
        let count = values.len() as f64;
        // Measured from the first value, so that large numbers close together keep their digits.
        let mean = first + values.iter().map(|v| v - first).sum::<f64>() / count;
        let squares: f64 = values.iter().map(|v| (v - mean) * (v - mean)).sum();

        let total = self.count + count;
        let apart = mean - self.mean;
        self.squares += squares + apart * apart * self.count * count / total;
        self.mean += apart * count / total;
        self.count = total;
    }

    /// The average and the standard deviation; `None` if there were no values.
    pub fn finish(&self) -> Option<(f64, Option<f64>)> {
        let std = (self.count > 1.0).then(|| (self.squares / (self.count - 1.0)).sqrt());
        (self.count > 0.0).then_some((self.mean, std))
    }
}

/// Quartiles from every distinct value and its count: between two values, in proportion, as
/// NumPy, pandas and SQL's `percentile_cont` do.
pub fn exact_quartiles(mut counts: Vec<(f64, u64)>) -> Option<[f64; 3]> {
    counts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total: u64 = counts.iter().map(|(_, count)| count).sum();
    let last = total.checked_sub(1)?;
    // The value at a position, counting from 0, when all values are laid out in order.
    let at = |position: u64| {
        let mut seen = 0;
        for (value, count) in &counts {
            seen += count;
            if position < seen {
                return *value;
            }
        }
        unreachable!("the position is below the total")
    };
    Some([1, 2, 3].map(|quarter| {
        let (whole, rest) = (last * quarter / 4, last * quarter % 4);
        let low = at(whole);
        if rest == 0 {
            return low;
        }
        low + (at(whole + 1) - low) * rest as f64 / 4.0
    }))
}

/// Values a level holds before half of them move up.
const LEVEL: usize = 4096;

/// Estimates quartiles in little memory.
///
/// Values gather in level 0. When a level is full it is sorted, and every second value moves
/// up a level, where each stands for twice as many. A value's place in the order can shift by
/// no more than its weight each time, which adds up to at most 1 / 4096 of the rows per level:
/// about 0.3% for 50 million rows, and in practice less, since the shifts go both ways.
#[derive(Default)]
pub struct Quantiles {
    levels: Vec<Level>,
}

#[derive(Default)]
struct Level {
    values: Vec<f64>,
    /// Whether to move up the second of each pair, not the first. Alternates.
    second: bool,
}

impl Quantiles {
    pub fn add(&mut self, values: &[f64]) {
        self.level(0).values.extend_from_slice(values);
        self.thin_out(0);
    }

    /// Adds a value many times over: once at each level that makes up the number of times.
    pub fn add_times(&mut self, value: f64, times: u64) {
        for level in (0..u64::BITS as usize).filter(|level| (times >> level) & 1 == 1) {
            self.level(level).values.push(value);
            self.thin_out(level);
        }
    }

    fn level(&mut self, level: usize) -> &mut Level {
        while self.levels.len() <= level {
            self.levels.push(Level::default());
        }
        &mut self.levels[level]
    }

    /// Halves this level if it is full, and then the next if that filled it.
    fn thin_out(&mut self, mut level: usize) {
        while self.level(level).values.len() >= LEVEL {
            let Level { values, second } = &mut self.levels[level];
            values.sort_unstable_by(f64::total_cmp);
            // One without a pair stays.
            let left = if values.len() % 2 == 1 {
                values.pop()
            } else {
                None
            };
            let skip = usize::from(*second);
            *second = !*second;
            let half: Vec<f64> = values.iter().skip(skip).step_by(2).copied().collect();
            values.clear();
            values.extend(left);
            level += 1;
            self.level(level).values.extend(half);
        }
    }

    pub fn quartiles(&self) -> Option<[f64; 3]> {
        let mut weighted: Vec<(f64, u64)> = Vec::new();
        for (level, Level { values, .. }) in self.levels.iter().enumerate() {
            weighted.extend(values.iter().map(|&value| (value, 1u64 << level)));
        }
        weighted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let total: u64 = weighted.iter().map(|(_, weight)| weight).sum();
        let (highest, _) = *weighted.last()?;
        Some([0.25, 0.5, 0.75].map(|share| {
            let wanted = total as f64 * share;
            let mut seen = 0;
            for (value, weight) in &weighted {
                seen += weight;
                if seen as f64 >= wanted {
                    return *value;
                }
            }
            highest
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_and_std_do_not_depend_on_the_chunks() {
        // Large numbers close together, where adding up squares would lose all the digits.
        let values: Vec<f64> = (0..1000).map(|i| 1e9 + f64::from(i % 10)).collect();
        for size in [1, 7, 1000] {
            let mut moments = Moments::default();
            values.chunks(size).for_each(|chunk| moments.add(chunk));
            let (mean, std) = moments.finish().unwrap();
            assert!((mean - (1e9 + 4.5)).abs() < 1e-6, "{mean}");
            // Squared distances from 4.5 add up to 82.5 for each ten.
            let expected = (8250.0f64 / 999.0).sqrt();
            assert!((std.unwrap() - expected).abs() < 1e-6, "{std:?}");
        }
    }

    #[test]
    fn one_value_has_no_std_and_none_has_nothing() {
        let mut moments = Moments::default();
        assert_eq!(moments.finish(), None);
        moments.add(&[3.0]);
        assert_eq!(moments.finish(), Some((3.0, None)));
    }

    #[test]
    fn exact_quartiles_fall_between_values() {
        assert_eq!(exact_quartiles(vec![]), None);
        assert_eq!(exact_quartiles(vec![(5.0, 1)]), Some([5.0; 3]));
        // 1 2 3 4, as in NumPy: 1.75, 2.5, 3.25.
        let four = (1..=4).map(|i| (f64::from(i), 1)).collect();
        assert_eq!(exact_quartiles(four), Some([1.75, 2.5, 3.25]));
        // 1 1 1 9
        assert_eq!(
            exact_quartiles(vec![(9.0, 1), (1.0, 3)]),
            Some([1.0, 1.0, 3.0])
        );
    }

    #[test]
    fn estimated_quartiles_are_close_in_any_order() {
        let n = 2_000_000u64;
        // In order, backwards, and jumping about.
        let orders: [fn(u64, u64) -> u64; 3] =
            [|i, _| i, |i, n| n - 1 - i, |i, n| i * 1_234_577 % n];
        for order in orders {
            let mut quantiles = Quantiles::default();
            let values: Vec<f64> = (0..n).map(|i| order(i, n) as f64).collect();
            values.chunks(8192).for_each(|chunk| quantiles.add(chunk));
            let quartiles = quantiles.quartiles().unwrap();
            for (found, share) in quartiles.iter().zip([0.25, 0.5, 0.75]) {
                let off = (found / n as f64 - share).abs();
                assert!(off < 0.003, "{found} for {share}");
            }
        }
    }

    #[test]
    fn adding_many_times_counts_as_many() {
        let mut quantiles = Quantiles::default();
        quantiles.add_times(1.0, 1_000_001);
        quantiles.add_times(2.0, 1_100_000);
        quantiles.add_times(3.0, 3_000_000);
        assert_eq!(quantiles.quartiles(), Some([2.0, 3.0, 3.0]));
    }
}
