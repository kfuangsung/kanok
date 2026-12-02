//! Rows of the kernel matrix over the active samples, computed on demand with
//! a least-recently-used cache.

use std::rc::Rc;

use rayon::prelude::*;

use super::Kernel;
use crate::KanokError;

/// Work cheaper than this many multiplications stays on one thread.
const PARALLEL_WORK: usize = 64 * 1024;
const CHUNK: usize = 512;

pub(crate) struct KernelRows {
    /// Row-major samples, contiguous.
    x: Vec<f64>,
    n: usize,
    d: usize,
    kernel: Kernel,
    diag: Vec<f64>,
    rows: Vec<Option<Rc<[f64]>>>,
    last_used: Vec<u64>,
    clock: u64,
    cached: usize,
    cache_mb: f64,
}

impl KernelRows {
    pub fn new(x: Vec<f64>, d: usize, kernel: Kernel, cache_mb: f64) -> Result<Self, KanokError> {
        let diag: Vec<f64> = x.chunks(d).map(|r| kernel.eval(r, r)).collect();
        check_finite(&diag)?;
        let n = diag.len();
        Ok(Self {
            x,
            n,
            d,
            kernel,
            diag,
            rows: vec![None; n],
            last_used: vec![0; n],
            clock: 0,
            cached: 0,
            cache_mb,
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn diag(&self) -> &[f64] {
        &self.diag
    }

    /// Rows that fit in the cache; a step needs two.
    fn capacity(&self) -> usize {
        let row_mb = (self.n * size_of::<f64>()) as f64 / (1024. * 1024.);
        ((self.cache_mb / row_mb) as usize).clamp(2, self.n.max(2))
    }

    /// `K(xᵢ, ·)`. `Rc` lets the caller hold two rows while the cache evicts.
    pub fn row(&mut self, i: usize) -> Result<Rc<[f64]>, KanokError> {
        self.clock += 1;
        self.last_used[i] = self.clock;
        if let Some(row) = &self.rows[i] {
            return Ok(row.clone());
        }
        if self.cached >= self.capacity() {
            let oldest = (0..self.n)
                .filter(|&j| self.rows[j].is_some())
                .min_by_key(|&j| self.last_used[j])
                .expect("the cache is not empty");
            self.rows[oldest] = None;
            self.cached -= 1;
        }
        let xi = &self.x[i * self.d..(i + 1) * self.d];
        let mut row = vec![0.; self.n];
        let fill = |out: &mut [f64], xs: &[f64]| {
            for (o, xj) in out.iter_mut().zip(xs.chunks(self.d)) {
                *o = self.kernel.eval(xi, xj);
            }
        };
        if self.n * self.d >= PARALLEL_WORK {
            row.par_chunks_mut(CHUNK)
                .zip(self.x.par_chunks(CHUNK * self.d))
                .for_each(|(out, xs)| fill(out, xs));
        } else {
            fill(&mut row, &self.x);
        }
        check_finite(&row)?;
        let row: Rc<[f64]> = row.into();
        self.rows[i] = Some(row.clone());
        self.cached += 1;
        Ok(row)
    }

    /// Drops every sample not in `keep` (ascending), compacting cached rows.
    pub fn restrict(&mut self, keep: &[usize]) {
        let d = self.d;
        self.x = keep
            .iter()
            .flat_map(|&i| self.x[i * d..(i + 1) * d].iter().copied())
            .collect();
        self.rows = keep
            .iter()
            .map(|&i| {
                let row = self.rows[i].take()?;
                Some(keep.iter().map(|&j| row[j]).collect())
            })
            .collect();
        self.diag = keep.iter().map(|&i| self.diag[i]).collect();
        self.last_used = keep.iter().map(|&i| self.last_used[i]).collect();
        self.cached = self.rows.iter().flatten().count();
        self.n = keep.len();
    }
}

/// `Σⱼ coefⱼ K(xⱼ, aᵢ)` for each row `aᵢ` of `points`, in parallel.
pub(crate) fn kernel_sums(
    kernel: Kernel,
    d: usize,
    points: &[f64],
    support: &[f64],
    coef: &[f64],
) -> Result<Vec<f64>, KanokError> {
    let sums: Vec<f64> = points
        .par_chunks(d)
        .map(|a| {
            support
                .chunks(d)
                .zip(coef)
                .map(|(s, c)| c * kernel.eval(a, s))
                .sum()
        })
        .collect();
    check_finite(&sums)?;
    Ok(sums)
}

fn check_finite(values: &[f64]) -> Result<(), KanokError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(KanokError::Numerical(
            "a kernel value overflowed; scale the features or lower gamma/degree".into(),
        ))
    }
}
