//! C-support vector classification.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

use super::Kernel;
use super::smo::{Problem, SolverOptions, solve};
use crate::KanokError;
use crate::linalg::standard;
use crate::validate::{check_features, check_sample_weight, check_xy};

/// Parameters shared by the SVMs.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SvmParams {
    pub c: f64,
    pub solver: SolverOptions,
}

impl Default for SvmParams {
    fn default() -> Self {
        Self {
            c: 1.,
            solver: SolverOptions {
                kernel: Kernel::Rbf { gamma: 1. },
                tol: 1e-3,
                max_iter: None,
                cache_mb: 200.,
                shrinking: true,
            },
        }
    }
}

impl SvmParams {
    pub fn check(&self) -> Result<(), KanokError> {
        self.solver.kernel.check()?;
        for (name, v) in [
            ("C", self.c),
            ("tol", self.solver.tol),
            ("cache_size", self.solver.cache_mb),
        ] {
            if !(v > 0. && v.is_finite()) {
                return Err(KanokError::InvalidParameter(format!(
                    "{name} must be a finite number > 0, got {v}"
                )));
            }
        }
        Ok(())
    }
}

macro_rules! svm_setters {
    () => {
        /// The kernel (default RBF with `γ = 1`).
        pub fn kernel(mut self, kernel: $crate::svm::Kernel) -> Self {
            self.params.solver.kernel = kernel;
            self
        }

        /// Penalty on margin violations, `> 0` (default 1). Larger fits harder.
        pub fn c(mut self, c: f64) -> Self {
            self.params.c = c;
            self
        }

        /// Stop when the optimality (KKT) violation is below this (default 1e-3).
        pub fn tol(mut self, tol: f64) -> Self {
            self.params.solver.tol = tol;
            self
        }

        /// Most SMO steps per problem (`None`, the default, has no limit).
        pub fn max_iter(mut self, max_iter: Option<usize>) -> Self {
            self.params.solver.max_iter = max_iter;
            self
        }

        /// Memory for cached kernel rows, in MiB (default 200).
        pub fn cache_size_mb(mut self, mb: f64) -> Self {
            self.params.solver.cache_mb = mb;
            self
        }

        /// Set aside samples unlikely to change while solving (default true).
        /// Changes the speed, not the solution.
        pub fn shrinking(mut self, shrinking: bool) -> Self {
            self.params.solver.shrinking = shrinking;
            self
        }
    };
}

pub(super) use svm_setters;

/// Support vector classifier; more than two classes are handled one-vs-one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Svc {
    params: SvmParams,
}

impl Svc {
    pub fn new() -> Self {
        Self::default()
    }

    svm_setters!();

    /// Fits on class labels `0..K` (`K` = largest label + 1).
    pub fn fit(&self, x: ArrayView2<f64>, y: ArrayView1<u32>) -> Result<SvcModel, KanokError> {
        self.fit_weighted(x, y, None)
    }

    /// `sample_weight` scales each sample's `C`; zero drops the sample.
    pub fn fit_weighted(
        &self,
        x: ArrayView2<f64>,
        y: ArrayView1<u32>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<SvcModel, KanokError> {
        let p = &self.params;
        p.check()?;
        check_xy(x, y.mapv(f64::from).view())?;
        if let Some(w) = sample_weight {
            check_sample_weight(w, x.nrows())?;
        }
        let weight = |i: usize| sample_weight.map_or(1., |w| w[i]);
        let n_classes = y.iter().max().map_or(0, |&m| m as usize + 1);
        // Samples of each class, leaving out those with no weight.
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_classes];
        for (i, &c) in y.iter().enumerate() {
            if weight(i) > 0. {
                members[c as usize].push(i);
            }
        }
        if n_classes < 2 || members.iter().any(|m| m.is_empty()) {
            return Err(KanokError::InvalidInput(
                "SVC needs at least 2 classes, each with a sample of positive weight".into(),
            ));
        }

        // One problem per pair of classes a < b; class a is the positive one.
        let mut beta = Array2::<f64>::zeros((n_classes - 1, x.nrows()));
        let mut is_support = vec![false; x.nrows()];
        let (mut intercept, mut n_iter, mut converged) = (Vec::new(), Vec::new(), true);
        for a in 0..n_classes {
            for b in a + 1..n_classes {
                let idx: Vec<usize> = members[a].iter().chain(&members[b]).copied().collect();
                let n_pos = members[a].len();
                let sign = |t: usize| if t < n_pos { 1. } else { -1. };
                let c: Vec<f64> = idx.iter().map(|&i| p.c * weight(i)).collect();
                let m = idx.len();
                let xs = x.select(Axis(0), &idx);
                let problem = Problem {
                    x: standard(xs.view()).iter().copied().collect(),
                    d: x.ncols(),
                    q: (0..m).map(|t| -sign(t)).collect(),
                    lo: (0..m).map(|t| if t < n_pos { 0. } else { -c[t] }).collect(),
                    hi: (0..m).map(|t| if t < n_pos { c[t] } else { 0. }).collect(),
                };
                let s = solve(&problem, &p.solver)?;
                for (t, &i) in idx.iter().enumerate() {
                    // A sample of class a keeps its coefficient against b in row b − 1.
                    beta[[if t < n_pos { b - 1 } else { a }, i]] = s.beta[t];
                    is_support[i] |= s.beta[t] != 0.;
                }
                intercept.push(-s.rho);
                n_iter.push(s.n_iter);
                converged &= s.converged;
            }
        }

        let groups: Vec<Vec<usize>> = members
            .into_iter()
            .map(|m| m.into_iter().filter(|&i| is_support[i]).collect())
            .collect();
        let support: Vec<usize> = groups.concat();
        Ok(SvcModel {
            support_vectors: x.select(Axis(0), &support),
            dual_coef: beta.select(Axis(1), &support),
            n_support: groups.iter().map(Vec::len).collect(),
            support,
            intercept,
            n_iter,
            converged,
            kernel: p.solver.kernel,
            n_features: x.ncols(),
        })
    }
}

/// A fitted classifier, in libsvm's layout.
#[derive(Debug, Clone, PartialEq)]
pub struct SvcModel {
    /// Training rows that are support vectors, grouped by class.
    pub support: Vec<usize>,
    pub support_vectors: Array2<f64>,
    /// `(K − 1) × n_support`. A support vector of class `c` has its coefficient
    /// against class `o` in row `o − 1` if `o > c`, else in row `o`.
    pub dual_coef: Array2<f64>,
    /// One per pair `(0,1), (0,2), …, (1,2), …`.
    pub intercept: Vec<f64>,
    /// Support vectors of each class.
    pub n_support: Vec<usize>,
    /// SMO steps of each pair.
    pub n_iter: Vec<usize>,
    /// Whether every pair reached `tol`.
    pub converged: bool,
    pub kernel: Kernel,
    n_features: usize,
}

/// Rows per parallel prediction task.
const CHUNK: usize = 64;

impl SvcModel {
    pub fn n_classes(&self) -> usize {
        self.n_support.len()
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// One column per pair of classes `a < b`; positive favors `a`.
    pub fn decision_ovo(&self, x: ArrayView2<f64>) -> Result<Array2<f64>, KanokError> {
        check_features(x, self.n_features)?;
        let k = self.n_classes();
        let start: Vec<usize> = self
            .n_support
            .iter()
            .scan(0, |acc, &c| {
                *acc += c;
                Some(*acc - c)
            })
            .collect();
        let xs = standard(x);
        let svs = standard(self.support_vectors.view());
        let svs = svs.as_slice().expect("standard layout");
        let mut out = Array2::zeros((x.nrows(), self.intercept.len()));
        out.axis_chunks_iter_mut(Axis(0), CHUNK)
            .into_par_iter()
            .zip(xs.axis_chunks_iter(Axis(0), CHUNK).into_par_iter())
            .for_each(|(mut out, xc)| {
                let mut kv = vec![0.; self.support.len()];
                for (mut o, xi) in out.rows_mut().into_iter().zip(xc.rows()) {
                    let xi = xi.to_slice().expect("standard layout");
                    for (v, sv) in kv.iter_mut().zip(svs.chunks(self.n_features)) {
                        *v = self.kernel.eval(xi, sv);
                    }
                    let part = |class: usize, row: usize| -> f64 {
                        let r = start[class]..start[class] + self.n_support[class];
                        r.map(|s| self.dual_coef[[row, s]] * kv[s]).sum()
                    };
                    let mut p = 0;
                    for a in 0..k {
                        for b in a + 1..k {
                            o[p] = part(a, b - 1) + part(b, a) + self.intercept[p];
                            p += 1;
                        }
                    }
                }
            });
        Ok(out)
    }

    /// The class of each row: every pair votes, the first class with most
    /// votes wins (libsvm's rule).
    pub fn predict(&self, x: ArrayView2<f64>) -> Result<Array1<usize>, KanokError> {
        let dec = self.decision_ovo(x)?;
        let k = self.n_classes();
        Ok(dec
            .rows()
            .into_iter()
            .map(|row| {
                let mut votes = vec![0usize; k];
                let mut p = 0;
                for a in 0..k {
                    for b in a + 1..k {
                        votes[if row[p] > 0. { a } else { b }] += 1;
                        p += 1;
                    }
                }
                (0..k).fold(0, |best, c| if votes[c] > votes[best] { c } else { best })
            })
            .collect())
    }

    /// One score per class (scikit-learn's `decision_function_shape="ovr"`):
    /// the votes, plus the summed pairwise confidences squeezed into
    /// `(−1/3, 1/3)` so that they only break ties.
    pub fn decision_ovr(&self, x: ArrayView2<f64>) -> Result<Array2<f64>, KanokError> {
        let dec = self.decision_ovo(x)?;
        let k = self.n_classes();
        let mut out = Array2::zeros((dec.nrows(), k));
        for (mut o, row) in out.rows_mut().into_iter().zip(dec.rows()) {
            let mut confidence = vec![0.; k];
            let mut p = 0;
            for a in 0..k {
                for b in a + 1..k {
                    confidence[a] += row[p];
                    confidence[b] -= row[p];
                    // scikit-learn's vote here: class b only if strictly negative.
                    o[if row[p] < 0. { b } else { a }] += 1.;
                    p += 1;
                }
            }
            for (v, c) in o.iter_mut().zip(confidence) {
                *v += c / (3. * (c.abs() + 1.));
            }
        }
        Ok(out)
    }
}
