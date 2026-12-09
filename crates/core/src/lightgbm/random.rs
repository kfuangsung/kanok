//! LightGBM's random numbers: a linear congruential generator, so that kanok draws the same rows
//! for the bins, the same bags and the same features as LightGBM does from the same seed.

/// LightGBM's `Random`.
#[derive(Debug, Clone)]
pub(super) struct Random {
    x: u32,
}

impl Random {
    pub fn new(seed: i32) -> Self {
        Self { x: seed as u32 }
    }

    fn step(&mut self) -> u32 {
        self.x = self.x.wrapping_mul(214_013).wrapping_add(2_531_011);
        self.x
    }

    fn int16(&mut self) -> i32 {
        ((self.step() >> 16) & 0x7FFF) as i32
    }

    fn int32(&mut self) -> i32 {
        (self.step() & 0x7FFF_FFFF) as i32
    }

    /// In `[lower, upper)`.
    pub fn next_short(&mut self, lower: i32, upper: i32) -> i32 {
        self.int16() % (upper - lower) + lower
    }

    /// In `[lower, upper)`.
    pub fn next_int(&mut self, lower: i32, upper: i32) -> i32 {
        self.int32() % (upper - lower) + lower
    }

    /// In `[0, 1)`, in steps of 2⁻¹⁵.
    pub fn next_float(&mut self) -> f32 {
        self.int16() as f32 / 32768.
    }

    /// `k` of `0..n` in increasing order (all of them if `k == n`, none if `k > n`).
    pub fn sample(&mut self, n: usize, k: usize) -> Vec<usize> {
        if k > n || k == 0 {
            return Vec::new();
        }
        if k == n {
            return (0..n).collect();
        }
        if k > 1 && (k as f64) > n as f64 / (k as f64).log2() {
            let mut out = Vec::with_capacity(k);
            for i in 0..n {
                let prob = (k - out.len()) as f64 / (n - i) as f64;
                if f64::from(self.next_float()) < prob {
                    out.push(i);
                }
            }
            return out;
        }
        let mut chosen = std::collections::BTreeSet::new();
        for r in n - k..n {
            let v = self.next_int(0, r as i32 + 1) as usize;
            if !chosen.insert(v) {
                chosen.insert(r);
            }
        }
        chosen.into_iter().collect()
    }
}

/// The seeds of LightGBM's random parts, derived from `seed` as LightGBM does when it is given.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Seeds {
    pub data: i32,
    pub bagging: i32,
    pub feature_fraction: i32,
}

impl Seeds {
    pub fn new(seed: Option<i32>) -> Self {
        let Some(seed) = seed else {
            return Self {
                data: 1,
                bagging: 3,
                feature_fraction: 2,
            };
        };
        let mut r = Random::new(seed);
        let mut next = || r.next_short(0, i32::from(i16::MAX));
        let data = next();
        let bagging = next();
        let _drop = next();
        let feature_fraction = next();
        Self {
            data,
            bagging,
            feature_fraction,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_is_sorted_and_distinct() {
        let mut r = Random::new(7);
        for (n, k) in [(10, 3), (1000, 999), (100, 50), (5, 5), (3, 4)] {
            let s = r.sample(n, k);
            assert_eq!(s.len(), if k <= n { k } else { 0 });
            assert!(s.windows(2).all(|w| w[0] < w[1]));
            assert!(s.iter().all(|&i| i < n));
        }
    }

    #[test]
    fn floats_are_in_unit_interval() {
        let mut r = Random::new(1);
        assert!(
            (0..1000)
                .map(|_| r.next_float())
                .all(|f| (0. ..1.).contains(&f))
        );
    }
}
