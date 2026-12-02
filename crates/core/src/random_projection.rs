//! Random projections: reduce dimension by multiplying with a random matrix.
//!
//! The Johnson–Lindenstrauss lemma says that `n` points can be mapped to
//! `k = O(log n / ε²)` dimensions by a random linear map while every pairwise
//! distance changes by at most a factor `1 ± ε`, with high probability. Unlike
//! PCA nothing is learned from the data, so fitting is instant and the map
//! works for any data of the same width.
//!
//! Follows scikit-learn's `random_projection` module:
//!
//! | Model | Matrix entries |
//! |---|---|
//! | [`GaussianRandomProjection`] | `N(0, 1/k)` |
//! | [`SparseRandomProjection`] | `±√(1/density)/√k` with probability `density/2` each, else 0 (Achlioptas; Li et al.) |
//!
//! The sparse matrix with the default density `1/√d` keeps the same
//! guarantees while storing and multiplying only about `k·√d` entries.

use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;

use crate::KanokError;
use crate::rng::Rng;
use crate::validate::check_features;

/// The smallest `k` that the Johnson–Lindenstrauss lemma guarantees for
/// `n_samples` points with distortion `eps`: `⌊4 ln n / (ε²/2 − ε³/3)⌋`
/// (scikit-learn's `johnson_lindenstrauss_min_dim`).
pub fn johnson_lindenstrauss_min_dim(n_samples: usize, eps: f64) -> Result<usize, KanokError> {
    if !(eps > 0. && eps < 1.) {
        return Err(KanokError::InvalidParameter(format!(
            "eps must be in (0, 1), got {eps}"
        )));
    }
    if n_samples == 0 {
        return Err(KanokError::InvalidParameter(
            "n_samples must be >= 1".into(),
        ));
    }
    let denominator = eps.powi(2) / 2. - eps.powi(3) / 3.;
    Ok((4. * (n_samples as f64).ln() / denominator) as usize)
}

/// Target dimension.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProjectionDim {
    /// The Johnson–Lindenstrauss bound for the number of samples and this `eps`.
    Auto {
        eps: f64,
    },
    Count(usize),
}

impl Default for ProjectionDim {
    fn default() -> Self {
        Self::Auto { eps: 0.1 }
    }
}

impl ProjectionDim {
    fn resolve(self, n_samples: usize, n_features: usize) -> Result<usize, KanokError> {
        match self {
            Self::Count(0) => Err(KanokError::InvalidParameter(
                "n_components must be >= 1".into(),
            )),
            Self::Count(k) => Ok(k),
            Self::Auto { eps } => {
                let k = johnson_lindenstrauss_min_dim(n_samples, eps)?;
                if k > n_features {
                    return Err(KanokError::InvalidParameter(format!(
                        "eps={eps} and n_samples={n_samples} lead to a target dimension of {k}, \
                         larger than the original space with n_features={n_features}"
                    )));
                }
                Ok(k)
            }
        }
    }
}

fn check_shape(x: ArrayView2<f64>) -> Result<(), KanokError> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(KanokError::InvalidInput(format!(
            "X must have samples and features, got shape {:?}",
            x.dim()
        )));
    }
    Ok(())
}

/// Rows per parallel task when projecting.
const CHUNK: usize = 512;

/// Projection with a dense Gaussian matrix.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GaussianRandomProjection {
    n_components: ProjectionDim,
    random_state: u64,
}

impl GaussianRandomProjection {
    pub fn new(n_components: ProjectionDim) -> Self {
        Self {
            n_components,
            random_state: 0,
        }
    }

    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    /// Draws the matrix for data shaped like `x` (only its shape is used).
    pub fn fit(&self, x: ArrayView2<f64>) -> Result<DenseProjection, KanokError> {
        check_shape(x)?;
        let (n, d) = x.dim();
        let k = self.n_components.resolve(n, d)?;
        let mut rng = Rng::new(self.random_state);
        let scale = 1. / (k as f64).sqrt();
        let components = Array2::from_shape_simple_fn((k, d), || scale * rng.normal());
        Ok(DenseProjection { components })
    }
}

/// A fitted dense projection: `x ↦ x · componentsᵀ`.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseProjection {
    /// `k × d`.
    pub components: Array2<f64>,
}

impl DenseProjection {
    pub fn transform(&self, x: ArrayView2<f64>) -> Result<Array2<f64>, KanokError> {
        check_features(x, self.components.ncols())?;
        let ct = self.components.t();
        let mut out = Array2::zeros((x.nrows(), self.components.nrows()));
        out.axis_chunks_iter_mut(Axis(0), CHUNK)
            .into_par_iter()
            .zip(x.axis_chunks_iter(Axis(0), CHUNK).into_par_iter())
            .for_each(|(mut o, xc)| o.assign(&xc.dot(&ct)));
        Ok(out)
    }
}

/// Fraction of nonzero entries in a sparse projection matrix.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Density {
    /// `1/√d` (Li, Hastie and Church's recommendation; scikit-learn's default).
    #[default]
    Auto,
    /// In `(0, 1]`; `1/3` gives Achlioptas' original matrix.
    Value(f64),
}

/// Projection with a sparse `±s` matrix.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SparseRandomProjection {
    n_components: ProjectionDim,
    density: Density,
    random_state: u64,
}

impl SparseRandomProjection {
    pub fn new(n_components: ProjectionDim) -> Self {
        Self {
            n_components,
            ..Self::default()
        }
    }

    pub fn density(mut self, density: Density) -> Self {
        self.density = density;
        self
    }

    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    /// Draws the matrix for data shaped like `x` (only its shape is used).
    ///
    /// Each row's nonzero columns come from geometric gaps between successes
    /// of independent `density`-coin flips, so drawing costs O(nonzeros), not
    /// O(k·d); this is the same distribution as scikit-learn's
    /// binomial count followed by sampling columns without replacement.
    pub fn fit(&self, x: ArrayView2<f64>) -> Result<SparseProjection, KanokError> {
        check_shape(x)?;
        let (n, d) = x.dim();
        let k = self.n_components.resolve(n, d)?;
        let density = match self.density {
            Density::Auto => 1. / (d as f64).sqrt(),
            Density::Value(p) if p > 0. && p <= 1. => p,
            Density::Value(p) => {
                return Err(KanokError::InvalidParameter(format!(
                    "density must be in (0, 1], got {p}"
                )));
            }
        };
        let value = (1. / density).sqrt() / (k as f64).sqrt();
        let mut rng = Rng::new(self.random_state);
        let mut indptr = Vec::with_capacity(k + 1);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        indptr.push(0);
        let log_q = (1. - density).ln(); // −∞ when density = 1: every column
        for _ in 0..k {
            let mut j = 0usize;
            loop {
                if density < 1. {
                    // Failures before the next success ~ Geometric(density).
                    let u = 1. - rng.next_f64(); // (0, 1]
                    let skip = (u.ln() / log_q).floor();
                    if skip >= (d - j) as f64 {
                        break;
                    }
                    j += skip as usize;
                }
                if j >= d {
                    break;
                }
                indices.push(j);
                data.push(if rng.next_u64() & 1 == 0 {
                    value
                } else {
                    -value
                });
                j += 1;
            }
            indptr.push(indices.len());
        }
        Ok(SparseProjection {
            indptr,
            indices,
            data,
            n_components: k,
            n_features: d,
            density,
        })
    }
}

/// A fitted sparse projection, stored as CSR (`k` rows of `d` columns).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseProjection {
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<f64>,
    pub n_components: usize,
    pub n_features: usize,
    pub density: f64,
}

impl SparseProjection {
    /// The matrix as a dense `k × d` array.
    pub fn to_dense(&self) -> Array2<f64> {
        let mut m = Array2::zeros((self.n_components, self.n_features));
        for r in 0..self.n_components {
            for p in self.indptr[r]..self.indptr[r + 1] {
                m[[r, self.indices[p]]] = self.data[p];
            }
        }
        m
    }

    /// `x · componentsᵀ`, touching only the nonzero entries.
    pub fn transform(&self, x: ArrayView2<f64>) -> Result<Array2<f64>, KanokError> {
        check_features(x, self.n_features)?;
        let mut out = Array2::zeros((x.nrows(), self.n_components));
        out.axis_chunks_iter_mut(Axis(0), CHUNK)
            .into_par_iter()
            .zip(x.axis_chunks_iter(Axis(0), CHUNK).into_par_iter())
            .for_each(|(mut o, xc)| {
                for (mut orow, xrow) in o.rows_mut().into_iter().zip(xc.rows()) {
                    for (r, v) in orow.iter_mut().enumerate() {
                        let (a, b) = (self.indptr[r], self.indptr[r + 1]);
                        *v = self.indices[a..b]
                            .iter()
                            .zip(&self.data[a..b])
                            .map(|(&j, &c)| xrow[j] * c)
                            .sum();
                    }
                }
            });
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
