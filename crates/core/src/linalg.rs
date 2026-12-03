//! Bridge to [faer] for the dense factorizations the models need.
//!
//! Data stays in `ndarray` everywhere else; this module views it as faer
//! matrices (zero-copy when the array is contiguous, row-major) and runs the
//! SVD and Cholesky decompositions.

use faer::linalg::solvers::Solve;
use faer::{Conj, Mat, MatMut, MatRef, Par, Side};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, CowArray, Ix2};

use crate::KanokError;

/// A row-major copy of `x` when it isn't already contiguous, so faer can view it.
pub(crate) fn standard(x: ArrayView2<'_, f64>) -> CowArray<'_, f64, Ix2> {
    if x.is_standard_layout() {
        x.into()
    } else {
        x.as_standard_layout().into_owned().into()
    }
}

/// Views a contiguous row-major array as a faer matrix.
pub(crate) fn as_faer<'a>(x: &'a CowArray<'_, f64, Ix2>) -> MatRef<'a, f64> {
    let data = x.as_slice().expect("standard layout is contiguous");
    MatRef::from_row_major_slice(data, x.nrows(), x.ncols())
}

/// A column vector `y` as an `n × 1` faer matrix.
pub(crate) fn column(y: ArrayView1<'_, f64>) -> Mat<f64> {
    Mat::from_fn(y.len(), 1, |i, _| y[i])
}

/// The first column of a faer matrix as an ndarray vector.
pub(crate) fn to_array1(m: MatRef<'_, f64>) -> Array1<f64> {
    Array1::from_iter((0..m.nrows()).map(|i| m[(i, 0)]))
}

/// A faer matrix as an ndarray matrix.
pub(crate) fn to_array2(m: MatRef<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((m.nrows(), m.ncols()), |(i, j)| m[(i, j)])
}

/// Minimum-norm least-squares solution of `a · w ≈ b`.
///
/// Uses the thin SVD `a = U Σ Vᵀ`, so `w = V Σ⁺ Uᵀ b`. Singular values below
/// `rcond · σ_max` count as zero (the `cond` argument of `scipy.linalg.lstsq`,
/// which scikit-learn sets from `LinearRegression(tol=...)`): rank-deficient,
/// e.g. collinear, inputs get the minimum-norm answer instead of blowing up.
pub(crate) fn lstsq_min_norm(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    rcond: f64,
) -> Result<Array1<f64>, KanokError> {
    let svd_err = |e| KanokError::Numerical(format!("SVD did not converge: {e:?}"));
    if a.nrows() >= a.ncols() {
        // Tall: a = Q R, then the SVD of the small d × d factor R = U Σ Vᵀ, so
        // a = (Q U) Σ Vᵀ and w = V Σ⁺ Uᵀ (Qᵀ b). Same singular values as `a`,
        // much cheaper than an SVD of the whole n × d matrix (LAPACK's
        // least-squares drivers do the same).
        let (r, qtb) = qr_r_and_qt_b(a, b);
        let svd = r.thin_svd().map_err(svd_err)?;
        Ok(pinv_solve(
            svd.U(),
            svd.S().column_vector(),
            svd.V(),
            qtb.as_ref(),
            rcond,
        ))
    } else {
        // Wide: `aᵀ` is a column-major view of the same memory, and if
        // `aᵀ = U' Σ V'ᵀ` then `a = V' Σ U'ᵀ`: same singular values, U and V swapped.
        let svd = a.transpose().thin_svd().map_err(svd_err)?;
        Ok(pinv_solve(
            svd.V(),
            svd.S().column_vector(),
            svd.U(),
            b,
            rcond,
        ))
    }
}

/// Householder QR of a tall `a` (`n ≥ d`): returns `R` (`d × d`) and `Qᵀb`
/// (first `d` entries), without forming `Q`.
///
/// Runs single-threaded on purpose: for narrow matrices (e.g. 10,000 × 100)
/// faer's multithreaded QR measured about 6× slower than sequential on a
/// 16-thread CPU. Calling the low-level routine lets us pick the parallelism
/// per call instead of changing faer's process-wide setting.
fn qr_r_and_qt_b(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::householder;

    let qr = HouseholderQr::new(a);
    let (n, d) = a.shape();
    let mut qtb = b.to_owned();
    let scratch =
        householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<f64>(
            n,
            qr.block,
            qtb.ncols(),
        );
    householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
        qr.basis.as_ref(),
        qr.coeff.as_ref(),
        Conj::No,
        qtb.as_mut(),
        Par::Seq,
        MemStack::new(&mut MemBuffer::new(scratch)),
    );
    let qtb = qtb.get(..d, ..).to_owned();
    (qr.r, qtb)
}

/// `XᵀX` (`d × d`) for row-major `x`, summed over chunks of rows in parallel.
///
/// Each chunk's product runs single-threaded and the chunks are added in
/// order, so the result doesn't depend on the number of threads.
pub(crate) fn gram(x: ArrayView2<'_, f64>) -> Mat<f64> {
    use rayon::prelude::*;

    const CHUNK: usize = 4096;
    let d = x.ncols();
    let xs = standard(x);
    let parts: Vec<Mat<f64>> = xs
        .axis_chunks_iter(ndarray::Axis(0), CHUNK)
        .into_par_iter()
        .map(|c| {
            let cs = standard(c);
            let cf = as_faer(&cs);
            let mut g = Mat::zeros(d, d);
            faer::linalg::matmul::matmul(
                g.as_mut(),
                faer::Accum::Replace,
                cf.transpose(),
                cf,
                1.,
                Par::Seq,
            );
            g
        })
        .collect();
    let mut total = Mat::zeros(d, d);
    for p in &parts {
        total += p;
    }
    total
}

/// The `R` factor (`d × d`) of a tall `a` (`n ≥ d`), single-threaded like
/// [`qr_r_and_qt_b`]: `a` and `R` have the same singular values and right
/// singular vectors, so an SVD of `R` stands in for one of `a`.
pub(crate) fn qr_r(a: MatRef<'_, f64>) -> Mat<f64> {
    HouseholderQr::new(a).r
}

/// An orthonormal basis of the columns of a tall `a`: the thin `Q` (`n × d`).
pub(crate) fn thin_q(a: MatRef<'_, f64>) -> Mat<f64> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::householder;

    let (n, d) = a.shape();
    let qr = HouseholderQr::new(a);
    let mut q = Mat::from_fn(n, d, |i, j| if i == j { 1. } else { 0. });
    let scratch = householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
        n, qr.block, d,
    );
    householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
        qr.basis.as_ref(),
        qr.coeff.as_ref(),
        Conj::No,
        q.as_mut(),
        Par::Seq,
        MemStack::new(&mut MemBuffer::new(scratch)),
    );
    q
}

/// `a = u diag(s) vᵀ`.
pub(crate) struct Svd {
    pub u: Mat<f64>,
    pub s: Array1<f64>,
    pub v: Mat<f64>,
}

/// The thin SVD of a tall `a` through a QR factorization: much faster than `thin_svd` when `n ≫ d`.
pub(crate) fn tall_svd(a: MatRef<'_, f64>) -> Result<Svd, KanokError> {
    let svd = qr_r(a)
        .thin_svd()
        .map_err(|e| KanokError::Numerical(format!("SVD failed: {e:?}")))?;
    let s = (0..a.ncols()).map(|i| svd.S().column_vector()[i]).collect();
    Ok(Svd {
        u: thin_q(a) * svd.U(),
        s,
        v: svd.V().to_owned(),
    })
}

/// An orthonormal basis of the columns of a tall, full-rank `a`.
///
/// Narrow matrices (under 64 columns) use the single-threaded Householder
/// [`thin_q`]. Wider ones use CholeskyQR2 (`R = chol(aᵀa)`, `Q = a R⁻¹`,
/// done twice to restore orthogonality): all large matrix products, so it
/// runs in parallel. In randomized PCA it was faster than Householder for a
/// few hundred columns but slower for ~30. Falls back to Householder if a
/// Cholesky factorization fails (numerically rank-deficient `a`).
pub(crate) fn orthonormalize(a: MatRef<'_, f64>) -> Mat<f64> {
    fn chol_qr(a: MatRef<'_, f64>) -> Option<Mat<f64>> {
        let g = a.transpose() * a;
        let llt = g.llt(Side::Lower).ok()?;
        // Q = a·L⁻ᵀ, i.e. Qᵀ = L⁻¹·aᵀ.
        let mut qt = a.transpose().to_owned();
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(
            llt.L(),
            qt.as_mut(),
            faer::get_global_parallelism(),
        );
        Some(qt.transpose().to_owned())
    }
    if a.ncols() < 64 {
        return thin_q(a);
    }
    chol_qr(a)
        .and_then(|q| chol_qr(q.as_ref()))
        .filter(|q| q.as_ref().norm_max().is_finite())
        .unwrap_or_else(|| thin_q(a))
}

/// A Householder QR of a tall matrix, computed single-threaded.
struct HouseholderQr {
    /// Householder vectors below the diagonal, unit diagonal, zeros above.
    basis: Mat<f64>,
    coeff: Mat<f64>,
    block: usize,
    r: Mat<f64>,
}

impl HouseholderQr {
    fn new(a: MatRef<'_, f64>) -> Self {
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::qr::no_pivoting::factor;

        let (n, d) = a.shape();
        let par = Par::Seq;
        let block = factor::recommended_block_size::<f64>(n, d);
        let mut qr = a.to_owned(); // column-major copy, factored in place
        let mut coeff = Mat::zeros(block, d);
        let scratch = factor::qr_in_place_scratch::<f64>(n, d, block, par, Default::default());
        factor::qr_in_place(
            qr.as_mut(),
            coeff.as_mut(),
            par,
            MemStack::new(&mut MemBuffer::new(scratch)),
            Default::default(),
        );

        // R is the upper triangle; the Householder vectors sit below the diagonal
        // with an implicit 1 on it (faer's convention, see `split_LU`).
        let r = Mat::from_fn(d, d, |i, j| if i <= j { qr[(i, j)] } else { 0. });
        for j in 0..d {
            for i in 0..j {
                qr[(i, j)] = 0.;
            }
            qr[(j, j)] = 1.;
        }
        Self {
            basis: qr,
            coeff,
            block,
            r,
        }
    }
}

/// `V Σ⁺ Uᵀ b`, treating singular values `≤ rcond · σ_max` as zero.
fn pinv_solve(
    u: MatRef<'_, f64>,
    s: faer::ColRef<'_, f64>,
    v: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    rcond: f64,
) -> Array1<f64> {
    let s_max = if s.nrows() == 0 { 0. } else { s[0] };
    let cutoff = rcond * s_max;
    let mut utb = u.transpose() * b; // k × 1
    for i in 0..utb.nrows() {
        utb[(i, 0)] = if s[i] > cutoff {
            utb[(i, 0)] / s[i]
        } else {
            0.
        };
    }
    to_array1((v * &utb).as_ref())
}

/// Solves `a · x = b` for symmetric positive-definite `a` by Cholesky (`a = L Lᵀ`).
///
/// Fails when `a` is not positive definite, and also when it is numerically
/// singular: `(min Lᵢᵢ / max Lᵢᵢ)²`, a cheap estimate of the reciprocal
/// condition number, at or below `n · ε`. Rounding can let a singular matrix
/// (e.g. `XᵀX` with a duplicated column) factor "successfully" with a tiny
/// pivot, and the solution would then be garbage; callers fall back to SVD.
pub(crate) fn cholesky_solve(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<Mat<f64>, KanokError> {
    let llt = a
        .llt(Side::Lower)
        .map_err(|e| KanokError::Numerical(format!("matrix is not positive definite: {e:?}")))?;
    let l = llt.L();
    let (lo, hi) = (0..l.nrows()).fold((f64::INFINITY, 0f64), |(lo, hi), i| {
        let v = l[(i, i)].abs();
        (lo.min(v), hi.max(v))
    });
    if l.nrows() > 0 && (lo / hi).powi(2) <= l.nrows() as f64 * f64::EPSILON {
        return Err(KanokError::Numerical(
            "matrix is numerically singular".into(),
        ));
    }
    Ok(llt.solve(b))
}

/// The Cholesky factor `L` of a symmetric positive-definite `A = L Lᵀ`.
///
/// Unlike [`cholesky_solve`] it accepts numerically singular matrices as long
/// as every pivot is positive: Gaussian process kernel matrices with a tiny
/// jitter normally are.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Cholesky {
    n: usize,
    /// Column-major `L`, zeros above the diagonal.
    l: Vec<f64>,
}

/// Matrices smaller than this are factored on one thread: on 16 threads,
/// factoring and inverting took longer than on one up to about 800 rows.
const CHOLESKY_PAR_MIN: usize = 1024;

fn cholesky_par(n: usize) -> Par {
    if n < CHOLESKY_PAR_MIN {
        Par::Seq
    } else {
        faer::get_global_parallelism()
    }
}

impl Cholesky {
    /// Factors the `n × n` matrix `a` (column-major, lower triangle read).
    pub(crate) fn new(mut a: Vec<f64>, n: usize) -> Result<Self, KanokError> {
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::cholesky::llt::factor;

        assert_eq!(a.len(), n * n);
        // faer compares pivots with zero, and NaN slips through.
        let not_pd = || KanokError::Numerical("matrix is not positive definite".into());
        let par = cholesky_par(n);
        let scratch = factor::cholesky_in_place_scratch::<f64>(n, par, Default::default());
        factor::cholesky_in_place(
            MatMut::from_column_major_slice_mut(&mut a, n, n),
            Default::default(),
            par,
            MemStack::new(&mut MemBuffer::new(scratch)),
            Default::default(),
        )
        .map_err(|_| not_pd())?;
        for j in 0..n {
            a[j * n..j * n + j].fill(0.);
            if !(a[j * n + j] > 0. && a[j * n + j].is_finite()) {
                return Err(not_pd());
            }
        }
        Ok(Self { n, l: a })
    }

    pub(crate) fn l(&self) -> MatRef<'_, f64> {
        MatRef::from_column_major_slice(&self.l, self.n, self.n)
    }

    /// `log det A = 2 Σ log Lᵢᵢ`.
    pub(crate) fn log_det(&self) -> f64 {
        2. * (0..self.n)
            .map(|i| self.l[i * self.n + i].ln())
            .sum::<f64>()
    }

    /// Solves `L v = b` in place for each column of `b` (column-major, `n` rows).
    pub(crate) fn solve_lower(&self, b: &mut [f64], par: Par) {
        let b = MatMut::from_column_major_slice_mut(b, self.n, b.len() / self.n.max(1));
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(self.l(), b, par);
    }

    /// Solves `Lᵀ v = b` in place.
    pub(crate) fn solve_lower_transpose(&self, b: &mut [f64], par: Par) {
        let b = MatMut::from_column_major_slice_mut(b, self.n, b.len() / self.n.max(1));
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(
            self.l().transpose(),
            b,
            par,
        );
    }

    /// Solves `A x = b` in place for one right-hand side.
    pub(crate) fn solve(&self, b: &mut [f64]) {
        self.solve_lower(b, Par::Seq);
        self.solve_lower_transpose(b, Par::Seq);
    }

    /// The lower triangle of `A⁻¹`, column-major (above the diagonal: unspecified).
    pub(crate) fn inverse_lower(&self) -> Vec<f64> {
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::cholesky::llt::inverse;

        let n = self.n;
        let par = cholesky_par(n);
        let mut out = vec![0.; n * n];
        inverse::inverse(
            MatMut::from_column_major_slice_mut(&mut out, n, n),
            self.l(),
            par,
            MemStack::new(&mut MemBuffer::new(inverse::inverse_scratch::<f64>(n, par))),
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn lstsq_exact_and_overdetermined() {
        // y = 2·x0 − x1, exactly.
        let x = array![[1., 0.], [0., 1.], [1., 1.], [2., 1.]];
        let y = array![2., -1., 1., 3.];
        let xs = standard(x.view());
        let w = lstsq_min_norm(as_faer(&xs), column(y.view()).as_ref(), 1e-12).unwrap();
        assert_abs_diff_eq!(w, array![2., -1.], epsilon = 1e-12);
    }

    #[test]
    fn lstsq_collinear_gives_minimum_norm() {
        // Two identical columns: any w0 + w1 = 3 fits; minimum norm is (1.5, 1.5).
        let x = array![[1., 1.], [2., 2.], [3., 3.]];
        let y = array![3., 6., 9.];
        let xs = standard(x.view());
        let w = lstsq_min_norm(as_faer(&xs), column(y.view()).as_ref(), 1e-12).unwrap();
        assert_abs_diff_eq!(w, array![1.5, 1.5], epsilon = 1e-12);
        // Wide (n < d) takes the direct-SVD path: minimum-norm exact fit.
        let x = array![[1., 1., 0.], [0., 1., 1.]];
        let y = array![2., 2.];
        let xs = standard(x.view());
        let w = lstsq_min_norm(as_faer(&xs), column(y.view()).as_ref(), 1e-12).unwrap();
        // Xᵀ (XXᵀ)⁻¹ y with XXᵀ = [[2, 1], [1, 2]].
        assert_abs_diff_eq!(w, array![2. / 3., 4. / 3., 2. / 3.], epsilon = 1e-12);
    }

    #[test]
    fn non_contiguous_input_is_copied() {
        let x = array![[1., 2.], [3., 4.], [5., 6.]];
        let t = x.t(); // column-major view
        let ts = standard(t);
        assert_eq!(to_array2(as_faer(&ts)), t.to_owned());
    }

    #[test]
    fn cholesky_solves_spd_and_rejects_indefinite() {
        let a = array![[4., 2.], [2., 3.]];
        let b = array![[2.], [1.]];
        let (as_, bs) = (standard(a.view()), standard(b.view()));
        let x = cholesky_solve(as_faer(&as_), as_faer(&bs)).unwrap();
        assert_abs_diff_eq!(to_array2(x.as_ref()), array![[0.5], [0.]], epsilon = 1e-12);

        let bad = array![[1., 2.], [2., 1.]];
        let bad_s = standard(bad.view());
        assert!(cholesky_solve(as_faer(&bad_s), as_faer(&bs)).is_err());

        // Singular to within one ulp: it factors, but must be refused.
        let singular = array![[1., 1.], [1., 1. + f64::EPSILON]];
        let sing_s = standard(singular.view());
        assert!(cholesky_solve(as_faer(&sing_s), as_faer(&bs)).is_err());
    }

    #[test]
    fn cholesky_factor_solves_and_inverts() {
        // Sizes on both sides of the threading threshold and faer's block size.
        for n in [1, 3, 70, 1100] {
            // |i − j| decay: symmetric positive definite (an AR(1) covariance),
            // with the known tridiagonal inverse.
            let rho: f64 = 0.6;
            let a = Array2::from_shape_fn((n, n), |(i, j)| rho.powi(i.abs_diff(j) as i32));
            let chol = Cholesky::new(a.iter().copied().collect(), n).unwrap();
            assert_abs_diff_eq!(
                chol.log_det(),
                (n as f64 - 1.) * (1. - rho * rho).ln(),
                epsilon = 1e-9
            );
            let b = Array1::from_shape_fn(n, |i| (i as f64).sin());
            let mut x = b.to_vec();
            chol.solve(&mut x);
            assert_abs_diff_eq!(a.dot(&Array1::from(x)), b, epsilon = 1e-10);
            let l = to_array2(chol.l());
            assert_abs_diff_eq!(l.dot(&l.t()), a, epsilon = 1e-12);
            let inv = chol.inverse_lower();
            let s = 1. / (1. - rho * rho);
            for j in 0..n {
                for i in j..n {
                    let want = match (n, i - j) {
                        (1, _) => 1.,
                        (_, 0) if j == 0 || j == n - 1 => s,
                        (_, 0) => s * (1. + rho * rho),
                        (_, 1) => -s * rho,
                        _ => 0.,
                    };
                    assert_abs_diff_eq!(inv[j * n + i], want, epsilon = 1e-10);
                }
            }
        }
    }

    #[test]
    fn cholesky_factor_accepts_near_singular_but_not_indefinite_or_nan() {
        let near = vec![1., 1., 1., 1. + 1e-10];
        assert!(Cholesky::new(near, 2).is_ok());
        assert!(Cholesky::new(vec![1., 2., 2., 1.], 2).is_err());
        assert!(Cholesky::new(vec![1., 1., 1., 1.], 2).is_err());
        assert!(Cholesky::new(vec![1., f64::NAN, f64::NAN, 1.], 2).is_err());
        assert!(Cholesky::new(vec![f64::INFINITY], 1).is_err());
    }
}
