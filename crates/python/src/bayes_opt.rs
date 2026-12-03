//! Bayesian optimization bindings. Argument handling lives in Python
//! (`kanok/bayes_opt.py`).

use kanok_core::bayes_opt::{Acquisition, BayesOpt, Dimension, Noise};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::value_error;

/// Ask/tell optimizer state.
#[pyclass(name = "BayesOpt", module = "kanok._kanok")]
pub struct PyBayesOpt {
    inner: BayesOpt,
}

#[pymethods]
impl PyBayesOpt {
    /// ``space`` holds ``(low, high, log)``; ``noise=None`` estimates it.
    #[new]
    #[pyo3(signature = (space, *, n_initial_points, acq_func, xi, kappa, noise, random_state))]
    fn new(
        space: Vec<(f64, f64, bool)>,
        n_initial_points: usize,
        acq_func: &str,
        xi: f64,
        kappa: f64,
        noise: Option<f64>,
        random_state: u64,
    ) -> PyResult<Self> {
        let acquisition = match acq_func {
            "ei" => Acquisition::ExpectedImprovement { xi },
            "lcb" => Acquisition::LowerConfidenceBound { kappa },
            other => {
                return Err(PyValueError::new_err(format!(
                    "acq_func must be \"ei\" or \"lcb\", got {other:?}"
                )));
            }
        };
        let space = space
            .into_iter()
            .map(|(low, high, log)| Dimension { low, high, log })
            .collect();
        let inner = BayesOpt::new(space)
            .n_initial_points(n_initial_points)
            .acquisition(acquisition)
            .noise(noise.map_or(Noise::Estimate, Noise::Variance))
            .random_state(random_state);
        inner.check().map_err(value_error)?;
        Ok(Self { inner })
    }

    fn ask(&mut self, py: Python<'_>) -> PyResult<Vec<f64>> {
        let inner = &mut self.inner;
        py.detach(|| inner.ask()).map_err(value_error)
    }

    fn tell(&mut self, x: Vec<f64>, y: f64) -> PyResult<()> {
        self.inner.tell(&x, y).map_err(value_error)
    }
}
