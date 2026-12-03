//! The randomized solver with its matrix products computed elsewhere, such as on a GPU
//! in single precision.

use faer::{Mat, MatRef, Side};
use ndarray::{Array2, ArrayView2, s};

use super::{NComponents, Pca, PcaModel, SvdSolver, flip_signs};
use crate::KanokError;
use crate::linalg::{as_faer, orthonormalize, standard, tall_svd, to_array2};
use crate::rng::Rng;
use crate::validate::{center, squared_lengths};

/// The matrix products of [`Pca::fit_on`]. The device keeps a matrix `Y`.
pub trait Device {
    type Error: From<KanokError>;

    /// Takes the centered data `X` (`n × d`).
    fn load(&mut self, x: ArrayView2<f64>) -> Result<(), Self::Error>;

    /// `Y = X Z`.
    fn multiply(&mut self, z: ArrayView2<f64>) -> Result<(), Self::Error>;

    /// `Yᵀ Y`.
    fn gram(&mut self) -> Result<Array2<f64>, Self::Error>;

    /// `Y = Y T`.
    fn rotate(&mut self, t: ArrayView2<f64>) -> Result<(), Self::Error>;

    /// `Xᵀ Y`.
    fn back(&mut self) -> Result<Array2<f64>, Self::Error>;
}

impl Pca {
    /// [`Self::fit`] by the randomized solver, with the products computed by `device`.
    ///
    /// The same subspace iteration as on the CPU, always started on the feature side.
    pub fn fit_on<D: Device>(
        &self,
        x: ArrayView2<f64>,
        device: &mut D,
    ) -> Result<PcaModel, D::Error> {
        self.check(x, SvdSolver::Randomized)?;
        let (n, d) = x.dim();
        let min = n.min(d);
        let k = match self.n_components {
            NComponents::Count(k) => k,
            _ => min,
        };
        let l = (k + self.n_oversamples).min(min);
        let (mean, centered) = center(x);
        let total = squared_lengths(centered.view()).sum() / (n as f64 - 1.);
        device.load(centered.view())?;
        drop(centered);

        let mut rng = Rng::new(self.random_state);
        let mut z = Mat::from_fn(d, l, |_, _| rng.normal());
        for _ in 0..self.power_iterations(k, min) {
            z = orthonormalize(z.as_ref());
            z = project(device, z.as_ref())?;
        }
        z = orthonormalize(z.as_ref());
        let b = project(device, z.as_ref())?; // Xᵀ Q
        let svd = tall_svd(b.as_ref())?;
        let s = svd.s.slice(s![..k]).to_owned();
        let mut vt = Array2::from_shape_fn((k, d), |(i, j)| svd.u[(j, i)]);
        flip_signs(&mut vt);
        let variance = s.mapv(|v| v * v / (n as f64 - 1.));
        let noise_variance = if k < min {
            ((total - variance.sum()) / (min - k) as f64).max(0.)
        } else {
            0.
        };
        Ok(PcaModel {
            components: vt,
            explained_variance_ratio: &variance / total,
            explained_variance: variance,
            singular_values: s,
            mean,
            noise_variance,
            n_samples: n,
            solver: SvdSolver::Randomized,
            whiten: self.whiten,
        })
    }
}

/// `Xᵀ Q`, where the columns of `Q` are an orthonormal basis of `X Z`.
///
/// `Q` is found through the small Gram matrix. One pass in single precision handles
/// columns whose lengths differ by about a thousand; what it leaves is smaller, so passes
/// are repeated until the columns are orthonormal.
fn project<D: Device>(device: &mut D, z: MatRef<f64>) -> Result<Mat<f64>, D::Error> {
    device.multiply(to_array2(z).view())?;
    for pass in 0..4 {
        let g = device.gram()?;
        let l = g.nrows();
        let off = g
            .indexed_iter()
            .map(|((i, j), v)| (v - f64::from(i == j)).abs())
            .fold(0., f64::max);
        if pass > 0 && off < 1e-5 {
            break;
        }
        let eig = as_faer(&standard(g.view()))
            .self_adjoint_eigen(Side::Lower)
            .map_err(|e| KanokError::Numerical(format!("decomposition failed: {e:?}")))?;
        let values = eig.S().column_vector();
        let largest = values[l - 1];
        if largest <= 0. {
            break; // X Z = 0
        }
        // Eigenvalues below this are rounding.
        let floor = largest * 1e-6;
        let t = Array2::from_shape_fn((l, l), |(i, j)| {
            eig.U()[(i, j)] / values[j].max(floor).sqrt()
        });
        device.rotate(t.view())?;
    }
    let b = device.back()?;
    Ok(Mat::from_fn(b.nrows(), b.ncols(), |i, j| b[[i, j]]))
}
