//! Principal component analysis, the same computation as scikit-learn's `PCA`.
//!
//! PCA finds orthogonal directions (the *components*) along which centered
//! data varies most. With the SVD of the centered data `X − μ = U S Vᵀ`, the
//! components are the rows of `Vᵀ` and each one explains variance
//! `sᵢ² / (n − 1)`. Projecting onto the first `k` components keeps as much of
//! the variance as any `k`-dimensional linear projection can.
//!
//! Three ways to get the components, picked like scikit-learn's `"auto"`:
//!
//! | Solver | When | Cost |
//! |---|---|---|
//! | covariance eigendecomposition | many more samples than features | `O(n d²)` once, then a `d × d` problem |
//! | full SVD (QR, then SVD of `R`) | small data | exact, `O(n d²)` |
//! | randomized SVD (Halko et al.) | only a few components wanted | `O(n d k)` |
//!
//! Signs are fixed as scikit-learn does (`svd_flip(u_based_decision=False)`):
//! in each component the entry of largest magnitude is positive.

use faer::{Mat, MatRef, Side};
use ndarray::{Array1, Array2, ArrayView2, Axis};

use crate::KanokError;
use crate::linalg::{as_faer, gram, orthonormalize, qr_r, standard, tall_svd, to_array2};
use crate::rng::Rng;
use crate::validate::check_features;

mod offload;
pub use offload::Device;

/// How many components to keep.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum NComponents {
    /// `min(n_samples, n_features)` (scikit-learn's `None`).
    #[default]
    All,
    Count(usize),
    /// The fewest components whose explained-variance ratios add up to more
    /// than this fraction, in `(0, 1)`.
    VarianceRatio(f64),
}

/// How to compute the decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SvdSolver {
    /// Pick by shape, as scikit-learn 1.5+ does.
    #[default]
    Auto,
    Full,
    CovarianceEigh,
    Randomized,
}

/// PCA parameters (a builder).
#[derive(Debug, Clone, PartialEq)]
pub struct Pca {
    n_components: NComponents,
    svd_solver: SvdSolver,
    whiten: bool,
    iterated_power: Option<usize>,
    n_oversamples: usize,
    random_state: u64,
}

impl Default for Pca {
    fn default() -> Self {
        Self {
            n_components: NComponents::All,
            svd_solver: SvdSolver::Auto,
            whiten: false,
            iterated_power: None,
            n_oversamples: 10,
            random_state: 0,
        }
    }
}

/// A fitted PCA.
#[derive(Debug, Clone, PartialEq)]
pub struct PcaModel {
    /// `k × d`: one unit-length principal axis per row, by decreasing variance.
    pub components: Array2<f64>,
    /// Variance along each component (`s² / (n − 1)`).
    pub explained_variance: Array1<f64>,
    /// Fraction of the total variance each component explains.
    pub explained_variance_ratio: Array1<f64>,
    pub singular_values: Array1<f64>,
    /// Per-feature mean subtracted before projecting.
    pub mean: Array1<f64>,
    /// Average variance of the dropped components (probabilistic PCA's noise).
    pub noise_variance: f64,
    pub n_samples: usize,
    /// The solver actually used.
    pub solver: SvdSolver,
    pub whiten: bool,
}

impl Pca {
    pub fn new(n_components: NComponents) -> Self {
        Self {
            n_components,
            ..Self::default()
        }
    }

    pub fn svd_solver(mut self, solver: SvdSolver) -> Self {
        self.svd_solver = solver;
        self
    }

    /// Scale projections to unit variance per component (default false).
    pub fn whiten(mut self, whiten: bool) -> Self {
        self.whiten = whiten;
        self
    }

    /// Power iterations of the randomized solver (`None`: 7 if `k < 0.1·min(n, d)`, else 4).
    pub fn iterated_power(mut self, n: Option<usize>) -> Self {
        self.iterated_power = n;
        self
    }

    /// Extra random directions of the randomized solver (default 10).
    pub fn n_oversamples(mut self, n: usize) -> Self {
        self.n_oversamples = n;
        self
    }

    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    /// The solver `Auto` resolves to for an `n × d` input.
    pub fn resolve_solver(&self, n: usize, d: usize) -> SvdSolver {
        if self.svd_solver != SvdSolver::Auto {
            return self.svd_solver;
        }
        let k = match self.n_components {
            NComponents::All => n.min(d) as f64,
            NComponents::Count(k) => k as f64,
            NComponents::VarianceRatio(f) => f,
        };
        if d <= 1000 && n >= 10 * d {
            SvdSolver::CovarianceEigh
        } else if n.max(d) <= 500 {
            SvdSolver::Full
        } else if k >= 1. && k < 0.8 * n.min(d) as f64 {
            SvdSolver::Randomized
        } else {
            SvdSolver::Full
        }
    }

    pub fn fit(&self, x: ArrayView2<f64>) -> Result<PcaModel, KanokError> {
        let (n, d) = x.dim();
        let solver = self.resolve_solver(n, d);
        self.check(x, solver)?;
        let mean = x.mean_axis(Axis(0)).expect("n >= 2");
        let mut model = match solver {
            SvdSolver::Randomized => self.fit_randomized(x, &mean)?,
            _ => self.fit_exact(x, &mean, solver)?,
        };
        model.whiten = self.whiten;
        Ok(model)
    }

    fn check(&self, x: ArrayView2<f64>, solver: SvdSolver) -> Result<(), KanokError> {
        let (n, d) = x.dim();
        if n < 2 || d == 0 {
            return Err(KanokError::InvalidInput(format!(
                "PCA needs at least 2 samples and 1 feature, got shape {:?}",
                x.dim()
            )));
        }
        check_features(x, d)?;
        let min = n.min(d);
        match self.n_components {
            NComponents::Count(k) if k == 0 || k > min => {
                return Err(KanokError::InvalidParameter(format!(
                    "n_components={k} must be between 1 and min(n_samples, n_features)={min}"
                )));
            }
            NComponents::VarianceRatio(f) if !(f > 0. && f < 1.) => {
                return Err(KanokError::InvalidParameter(format!(
                    "a variance-ratio n_components must be in (0, 1), got {f}"
                )));
            }
            NComponents::VarianceRatio(_) if solver == SvdSolver::Randomized => {
                return Err(KanokError::InvalidParameter(
                    "a variance-ratio n_components needs the full or covariance_eigh solver".into(),
                ));
            }
            _ => {}
        }
        Ok(())
    }

    /// Full SVD or covariance eigendecomposition, then keep `k` components.
    fn fit_exact(
        &self,
        x: ArrayView2<f64>,
        mean: &Array1<f64>,
        solver: SvdSolver,
    ) -> Result<PcaModel, KanokError> {
        let (n, d) = x.dim();
        let numerical = |e| KanokError::Numerical(format!("decomposition failed: {e:?}"));
        let (variance, singular, mut vt) = if solver == SvdSolver::CovarianceEigh {
            // C = (XᵀX − n·μμᵀ) / (n − 1), formed from raw X as scikit-learn does.
            let mut c = gram(x);
            for i in 0..d {
                for j in 0..d {
                    c[(i, j)] = (c[(i, j)] - n as f64 * mean[i] * mean[j]) / (n as f64 - 1.);
                }
            }
            let eig = c.self_adjoint_eigen(Side::Lower).map_err(numerical)?;
            // Ascending → descending; tiny negative eigenvalues are rounding.
            let values: Array1<f64> = (0..d)
                .rev()
                .map(|i| eig.S().column_vector()[i].max(0.))
                .collect();
            let u = eig.U();
            let vt = Array2::from_shape_fn((d, d), |(i, j)| u[(j, d - 1 - i)]);
            let singular = values.mapv(|v| (v * (n as f64 - 1.)).sqrt());
            (values, singular, vt)
        } else {
            let centered = &x - mean;
            let (s, vt) = svd_s_vt(as_faer(&standard(centered.view())))?;
            let variance = s.mapv(|v| v * v / (n as f64 - 1.));
            (variance, s, vt)
        };
        flip_signs(&mut vt);
        let total = variance.sum();
        let ratio = &variance / total;
        let k = match self.n_components {
            NComponents::All => n.min(d),
            NComponents::Count(k) => k,
            NComponents::VarianceRatio(f) => {
                // searchsorted(cumsum(ratio), f, side="right") + 1
                let mut acc = 0.;
                let below = ratio
                    .iter()
                    .take_while(|&&r| {
                        acc += r;
                        acc <= f
                    })
                    .count();
                (below + 1).min(ratio.len())
            }
        };
        let noise_variance = if k < n.min(d) {
            variance.slice(ndarray::s![k..]).mean().unwrap_or(0.)
        } else {
            0.
        };
        Ok(PcaModel {
            components: vt.slice(ndarray::s![..k, ..]).to_owned(),
            explained_variance: variance.slice(ndarray::s![..k]).to_owned(),
            explained_variance_ratio: ratio.slice(ndarray::s![..k]).to_owned(),
            singular_values: singular.slice(ndarray::s![..k]).to_owned(),
            mean: mean.clone(),
            noise_variance,
            n_samples: n,
            solver,
            whiten: false,
        })
    }

    fn power_iterations(&self, k: usize, min: usize) -> usize {
        self.iterated_power
            .unwrap_or(if (k as f64) < 0.1 * min as f64 { 7 } else { 4 })
    }

    /// Randomized SVD (scikit-learn's `_randomized_svd` with QR-normalized
    /// power iterations).
    fn fit_randomized(
        &self,
        x: ArrayView2<f64>,
        mean: &Array1<f64>,
    ) -> Result<PcaModel, KanokError> {
        let (n, d) = x.dim();
        let k = match self.n_components {
            NComponents::Count(k) => k,
            _ => n.min(d),
        };
        // M is the centered data in the tall orientation (transposed when there
        // are more features than samples), built in one pass as a column-major
        // faer matrix: faer's products are much faster on that layout.
        let transpose = n < d;
        let m_owned = if transpose {
            Mat::from_fn(d, n, |j, i| x[[i, j]] - mean[j])
        } else {
            Mat::from_fn(n, d, |i, j| x[[i, j]] - mean[j])
        };
        let m = m_owned.as_ref();
        let (rows, cols) = m.shape();
        let l = (k + self.n_oversamples).min(rows.min(cols));
        let n_iter = self.power_iterations(k, n.min(d));

        // Range finder: Q spans (approximately) the top-l column space of M.
        let mut rng = Rng::new(self.random_state);
        let g = Mat::from_fn(cols, l, |_, _| rng.normal());
        let mut q = m * &g;
        for _ in 0..n_iter {
            q = orthonormalize(q.as_ref());
            let z = orthonormalize((m.transpose() * &q).as_ref());
            q = m * &z;
        }
        let q = orthonormalize(q.as_ref());
        // Project and decompose the small l × cols matrix.
        let b = m.transpose() * &q;
        let svd = tall_svd(b.as_ref())?;
        let s = svd.s.slice(ndarray::s![..k]).to_owned();
        let mut vt = if transpose {
            // M = Xᵀ, so X's right singular vectors are M's left ones: Q·Û.
            let u = &q * svd.v;
            Array2::from_shape_fn((k, d), |(i, j)| u[(j, i)])
        } else {
            Array2::from_shape_fn((k, d), |(i, j)| svd.u[(j, i)])
        };
        flip_signs(&mut vt);
        let variance = s.mapv(|v| v * v / (n as f64 - 1.));
        let total = m.squared_norm_l2() / (n as f64 - 1.);
        let noise_variance = if k < n.min(d) {
            (total - variance.sum()) / (n.min(d) - k) as f64
        } else {
            0.
        };
        Ok(PcaModel {
            components: vt,
            explained_variance_ratio: &variance / total,
            explained_variance: variance,
            singular_values: s,
            mean: mean.clone(),
            noise_variance,
            n_samples: n,
            solver: SvdSolver::Randomized,
            whiten: false,
        })
    }
}

/// Singular values and `Vᵀ` of `a` (all `min(n, d)` of them).
fn svd_s_vt(a: MatRef<'_, f64>) -> Result<(Array1<f64>, Array2<f64>), KanokError> {
    let err = |e| KanokError::Numerical(format!("SVD failed: {e:?}"));
    let (n, d) = a.shape();
    if n >= d {
        // a = Q R and R = U S Vᵀ: same S and V, from a d × d problem.
        let svd = qr_r(a).thin_svd().map_err(err)?;
        let s = (0..d).map(|i| svd.S().column_vector()[i]).collect();
        Ok((s, to_array2(svd.V().transpose())))
    } else {
        let svd = a.thin_svd().map_err(err)?;
        let s = (0..n).map(|i| svd.S().column_vector()[i]).collect();
        Ok((s, to_array2(svd.V().transpose())))
    }
}

/// Makes the largest-magnitude entry of each row positive (first one on ties).
fn flip_signs(vt: &mut Array2<f64>) {
    for mut row in vt.rows_mut() {
        let (mut best, mut sign) = (f64::NEG_INFINITY, 1.);
        for &v in row.iter() {
            if v.abs() > best {
                best = v.abs();
                sign = if v < 0. { -1. } else { 1. };
            }
        }
        row.mapv_inplace(|v| v * sign);
    }
}

impl PcaModel {
    pub fn n_components(&self) -> usize {
        self.components.nrows()
    }

    /// Projects `x` onto the components: `(x − μ)·Vᵀ`, scaled to unit
    /// variance per component when whitening.
    pub fn transform(&self, x: ArrayView2<f64>) -> Result<Array2<f64>, KanokError> {
        check_features(x, self.mean.len())?;
        let mut out = (&x - &self.mean).dot(&self.components.t());
        if self.whiten {
            out /= &self.explained_variance.mapv(f64::sqrt);
        }
        Ok(out)
    }

    /// Maps projections back to the original space (exact when all
    /// components are kept).
    pub fn inverse_transform(&self, z: ArrayView2<f64>) -> Result<Array2<f64>, KanokError> {
        check_features(z, self.n_components())?;
        let back = if self.whiten {
            let scale = self.explained_variance.mapv(f64::sqrt).insert_axis(Axis(1));
            z.dot(&(&self.components * &scale))
        } else {
            z.dot(&self.components)
        };
        Ok(back + &self.mean)
    }
}

#[cfg(test)]
mod tests;
