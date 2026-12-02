//! Sequential minimal optimization, with libsvm's second-order working-set
//! selection (Fan, Chen and Lin, 2005) and shrinking.
//!
//! With `F = Kβ + q` the gradient, the optimality (KKT) condition is that no
//! `β` able to grow has a smaller gradient than one able to shrink:
//! `max {−Fᵢ : βᵢ < hiᵢ} + max {Fⱼ : βⱼ > loⱼ} ≤ 0`. Each step takes a pair
//! violating it, moves weight from `j` to `i` (keeping the sum) to the best
//! point along that line inside the box, and updates `F`.
//!
//! *Shrinking*: every so often, samples stuck at a bound and clearly satisfying
//! the condition are set aside, making the steps cheaper. Before finishing, their
//! gradients are recomputed and the condition is checked on every sample, so
//! the result is optimal for the whole problem either way.
//!
//! The problem may have several variables per sample: variable `t` uses kernel
//! row `t mod n` (SVR has two).

use super::Kernel;
use super::rows::{KernelRows, kernel_sums};
use crate::KanokError;

/// Stands in for a curvature that isn't positive (libsvm's `TAU`).
const TAU: f64 = 1e-12;

pub(crate) struct Problem {
    /// Linear term.
    pub q: Vec<f64>,
    /// Box, with `lo ≤ 0 ≤ hi`: the solver starts at `β = 0`.
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    /// Row-major samples with `d` features, contiguous.
    pub x: Vec<f64>,
    pub d: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SolverOptions {
    pub kernel: Kernel,
    pub tol: f64,
    pub max_iter: Option<usize>,
    pub cache_mb: f64,
    pub shrinking: bool,
}

pub(crate) struct Solution {
    pub beta: Vec<f64>,
    pub rho: f64,
    pub n_iter: usize,
    pub converged: bool,
}

/// The variables being optimized: all of them, or those of the active samples.
struct Active {
    /// Sample numbers, ascending.
    samples: Vec<usize>,
    beta: Vec<f64>,
    f: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    rows: KernelRows,
}

pub(crate) fn solve(p: &Problem, o: &SolverOptions) -> Result<Solution, KanokError> {
    let n = p.x.len() / p.d;
    let blocks = p.q.len() / n;
    let mut beta = vec![0.; p.q.len()];
    let mut f = p.q.clone();
    let mut a = Active::all(p, o, &beta, &f)?;
    let mut gains = Vec::new();
    let (mut n_iter, mut unshrunk) = (0, false);
    let period = n.min(1000);
    let mut until_shrink = period + 1;
    let converged = loop {
        if o.shrinking {
            until_shrink -= 1;
            if until_shrink == 0 {
                until_shrink = period;
                let (g_up, g_low) = a.violations();
                // Close to the end, look at everything once more before
                // shrinking further (as libsvm does).
                if !unshrunk && g_up + g_low <= 10. * o.tol {
                    unshrunk = true;
                    a.restore(p, o, &mut beta, &mut f)?;
                }
                a.save(n, &mut beta, &mut f);
                a.shrink(blocks, g_up, g_low);
            }
        }
        match a.step(o, &mut gains, n_iter)? {
            Step::Moved => n_iter += 1,
            Step::Stuck => break false,
            Step::Optimal if a.samples.len() == n => break true,
            Step::Optimal => {
                a.restore(p, o, &mut beta, &mut f)?;
                until_shrink = 2; // if it isn't optimal after all, shrink again soon
            }
        }
    };
    a.restore(p, o, &mut beta, &mut f)?;
    Ok(Solution {
        rho: offset(p, &beta, &f),
        beta,
        n_iter,
        converged,
    })
}

enum Step {
    Moved,
    Optimal,
    /// Out of iterations, or the step is below floating-point resolution.
    Stuck,
}

impl Active {
    fn all(p: &Problem, o: &SolverOptions, beta: &[f64], f: &[f64]) -> Result<Self, KanokError> {
        Ok(Self {
            samples: (0..p.x.len() / p.d).collect(),
            beta: beta.to_vec(),
            f: f.to_vec(),
            lo: p.lo.clone(),
            hi: p.hi.clone(),
            rows: KernelRows::new(p.x.clone(), p.d, o.kernel, o.cache_mb)?,
        })
    }

    /// `max {−F : can grow}` and `max {F : can shrink}`.
    fn violations(&self) -> (f64, f64) {
        (
            max_masked(&self.beta, &self.hi, &self.f, -1.),
            max_masked(&self.lo, &self.beta, &self.f, 1.), // lo < β
        )
    }

    fn step(
        &mut self,
        o: &SolverOptions,
        gains: &mut Vec<f64>,
        n_iter: usize,
    ) -> Result<Step, KanokError> {
        let n = self.rows.n();
        // i: the variable that most wants to grow (last one on ties).
        let g_up = max_masked(&self.beta, &self.hi, &self.f, -1.);
        let Some(i) = (0..self.f.len())
            .rev()
            .find(|&t| -self.f[t] == g_up && self.beta[t] < self.hi[t])
        else {
            return Ok(Step::Optimal);
        };
        let row_i = self.rows.row(i % n)?;

        // j: the partner whose step lowers the objective most.
        let kii = self.rows.diag()[i % n];
        gains.clear();
        let mut g_low = f64::NEG_INFINITY;
        let blocks = self
            .f
            .chunks(n)
            .zip(self.beta.chunks(n))
            .zip(self.lo.chunks(n));
        for ((f, beta), lo) in blocks {
            let kernel = row_i.iter().zip(self.rows.diag());
            let vars = f.iter().zip(beta).zip(lo).zip(kernel);
            gains.extend(vars.map(|(((&f, &beta), &lo), (&kit, &ktt))| {
                let can_shrink = beta > lo;
                g_low = if can_shrink && f > g_low { f } else { g_low };
                let violation = g_up + f;
                let gain = violation * violation / curvature(kii, ktt, kit);
                if can_shrink && violation > 0. {
                    gain
                } else {
                    -1.
                }
            }));
        }
        if g_up + g_low < o.tol {
            return Ok(Step::Optimal);
        }
        let best = gains
            .iter()
            .fold(-1., |m: f64, &g| if g > m { g } else { m });
        let Some(j) = gains.iter().rposition(|&g| g == best && g >= 0.) else {
            return Ok(Step::Optimal);
        };
        if o.max_iter.is_some_and(|m| n_iter >= m) {
            return Ok(Step::Stuck);
        }

        // Move `step` from j to i; landing on a bound sets it exactly.
        let row_j = self.rows.row(j % n)?;
        let a = curvature(kii, self.rows.diag()[j % n], row_i[j % n]);
        let (room_i, room_j) = (self.hi[i] - self.beta[i], self.beta[j] - self.lo[j]);
        let step = ((g_up + self.f[j]) / a).min(room_i).min(room_j);
        let (old_i, old_j) = (self.beta[i], self.beta[j]);
        self.beta[i] = if step == room_i {
            self.hi[i]
        } else {
            old_i + step
        };
        self.beta[j] = if step == room_j {
            self.lo[j]
        } else {
            old_j - step
        };
        let (di, dj) = (self.beta[i] - old_i, self.beta[j] - old_j);
        if di == 0. && dj == 0. {
            return Ok(Step::Stuck);
        }
        for block in self.f.chunks_mut(n) {
            for ((ft, &kit), &kjt) in block.iter_mut().zip(row_i.iter()).zip(row_j.iter()) {
                *ft += di * kit + dj * kjt;
            }
        }
        Ok(Step::Moved)
    }

    /// Sets aside samples whose every variable is at a bound and strictly on
    /// the right side of the current violations.
    fn shrink(&mut self, blocks: usize, g_up: f64, g_low: f64) {
        let n = self.samples.len();
        let idle = |t: usize| {
            let (at_hi, at_lo) = (self.beta[t] >= self.hi[t], self.beta[t] <= self.lo[t]);
            match (at_hi, at_lo) {
                (true, true) => true, // an empty box: the variable can't move
                (true, false) => -self.f[t] > g_up,
                (false, true) => self.f[t] > g_low,
                (false, false) => false,
            }
        };
        let keep: Vec<usize> = (0..n)
            .filter(|&s| !(0..blocks).all(|b| idle(b * n + s)))
            .collect();
        // Rebuilding costs about as much as a few steps: skip tiny gains.
        if keep.len() < 2 || keep.len() as f64 > 0.95 * n as f64 {
            return;
        }
        let pick = |v: &[f64]| -> Vec<f64> {
            v.chunks(n)
                .flat_map(|block| keep.iter().map(|&s| block[s]))
                .collect()
        };
        // The caller saved every β; `restore` recomputes the idle gradients.
        self.beta = pick(&self.beta);
        self.f = pick(&self.f);
        self.lo = pick(&self.lo);
        self.hi = pick(&self.hi);
        self.rows.restrict(&keep);
        self.samples = keep.iter().map(|&s| self.samples[s]).collect();
    }
}

/// `max sign·f` over the variables with `a < b` (`−∞` if none), in
/// independent lanes so that it vectorizes.
fn max_masked(a: &[f64], b: &[f64], f: &[f64], sign: f64) -> f64 {
    let pick = |a: f64, b: f64, f: f64| if a < b { sign * f } else { f64::NEG_INFINITY };
    let ((ca, ra), (cb, rb), (cf, rf)) =
        (a.as_chunks::<8>(), b.as_chunks::<8>(), f.as_chunks::<8>());
    let mut acc = [f64::NEG_INFINITY; 8];
    for ((a, b), f) in ca.iter().zip(cb).zip(cf) {
        for k in 0..8 {
            let v = pick(a[k], b[k], f[k]);
            acc[k] = if v > acc[k] { v } else { acc[k] };
        }
    }
    let rest = ra
        .iter()
        .zip(rb)
        .zip(rf)
        .map(|((&a, &b), &f)| pick(a, b, f));
    acc.into_iter()
        .chain(rest)
        .fold(f64::NEG_INFINITY, f64::max)
}

#[inline]
fn curvature(kii: f64, kjj: f64, kij: f64) -> f64 {
    let a = kii + kjj - 2. * kij;
    if a > 0. { a } else { TAU }
}

/// The offset: the gradient shared by the free variables, or the middle of
/// the interval the bounded ones allow.
fn offset(p: &Problem, beta: &[f64], f: &[f64]) -> f64 {
    let (mut lower, mut upper) = (f64::NEG_INFINITY, f64::INFINITY);
    let (mut sum, mut free) = (0., 0usize);
    for t in 0..beta.len() {
        if beta[t] >= p.hi[t] {
            lower = lower.max(f[t]);
        } else if beta[t] <= p.lo[t] {
            upper = upper.min(f[t]);
        } else {
            sum += f[t];
            free += 1;
        }
    }
    if free > 0 {
        sum / free as f64
    } else {
        (upper + lower) / 2.
    }
}

impl Active {
    /// Writes the active variables back to the full vectors.
    fn save(&self, n: usize, beta: &mut [f64], f: &mut [f64]) {
        let m = self.samples.len();
        for (b, (bs, fs)) in self.beta.chunks(m).zip(self.f.chunks(m)).enumerate() {
            for ((&s, &bv), &fv) in self.samples.iter().zip(bs).zip(fs) {
                beta[b * n + s] = bv;
                f[b * n + s] = fv;
            }
        }
    }

    /// Saves, recomputes the gradients of the samples set aside, and makes
    /// every sample active.
    fn restore(
        &mut self,
        p: &Problem,
        o: &SolverOptions,
        beta: &mut [f64],
        f: &mut [f64],
    ) -> Result<(), KanokError> {
        let n = p.x.len() / p.d;
        self.save(n, beta, f);
        if self.samples.len() == n {
            return Ok(());
        }
        // A sample's variables share its kernel row, so add up their β.
        let coef: Vec<f64> = (0..n)
            .map(|s| beta.iter().skip(s).step_by(n).sum())
            .collect();
        let gather = |idx: &[usize]| -> Vec<f64> {
            idx.iter()
                .flat_map(|&s| p.x[s * p.d..(s + 1) * p.d].iter().copied())
                .collect()
        };
        let support: Vec<usize> = (0..n).filter(|&s| coef[s] != 0.).collect();
        let idle: Vec<usize> = {
            let mut active = vec![false; n];
            self.samples.iter().for_each(|&s| active[s] = true);
            (0..n).filter(|&s| !active[s]).collect()
        };
        let sv_coef: Vec<f64> = support.iter().map(|&s| coef[s]).collect();
        let sums = kernel_sums(o.kernel, p.d, &gather(&idle), &gather(&support), &sv_coef)?;
        for (&s, sum) in idle.iter().zip(sums) {
            for t in (s..beta.len()).step_by(n) {
                f[t] = p.q[t] + sum;
            }
        }
        *self = Self::all(p, o, beta, f)?;
        Ok(())
    }
}
