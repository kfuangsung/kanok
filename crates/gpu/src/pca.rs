//! PCA: the matrix products of the randomized solver.

use kanok_core::decomposition::{Device, Pca, PcaModel};
use ndarray::{Array2, ArrayView2};

use crate::GpuError;
use crate::rows::Rows;

#[derive(Default)]
struct Products {
    x: Rows,
    y: Rows,
}

impl Device for Products {
    type Error = GpuError;

    fn load(&mut self, x: ArrayView2<f64>) -> Result<(), GpuError> {
        if !x.iter().all(|v| v.abs() <= 1e15) {
            return Err(GpuError::InvalidInput(
                "values are too large for single precision; scale the data".into(),
            ));
        }
        self.x = Rows::upload(x)?;
        Ok(())
    }

    fn multiply(&mut self, z: ArrayView2<f64>) -> Result<(), GpuError> {
        self.y = self.x.multiply(z)?;
        Ok(())
    }

    fn gram(&mut self) -> Result<Array2<f64>, GpuError> {
        self.y.multiply_transposed(&self.y)
    }

    fn rotate(&mut self, t: ArrayView2<f64>) -> Result<(), GpuError> {
        self.y = self.y.multiply(t)?;
        Ok(())
    }

    fn back(&mut self) -> Result<Array2<f64>, GpuError> {
        self.x.multiply_transposed(&self.y)
    }
}

/// Fits `model` by the randomized solver with its products computed on the GPU.
pub fn pca(model: &Pca, x: ArrayView2<f64>) -> Result<PcaModel, GpuError> {
    model.fit_on(x, &mut Products::default())
}
