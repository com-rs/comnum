//! Dense complex linear algebra for the small matrices of MIMO and array processing.
//!
//! The matrices of a MIMO link or of an array are a few antennas wide, so the routines here favour
//! simplicity and accuracy over asymptotic speed: modified Gram–Schmidt with
//! re-orthogonalisation for the QR decomposition, Cholesky for Hermitian positive
//! definite systems, and the one-sided Jacobi method (Hestenes) for the singular value
//! decomposition, which is accurate to the relative precision of the singular values,
//! and the shifted QR iteration on the Hessenberg form for the eigenvalues of a general
//! matrix. Matrices are `ndarray::Array2<C64>` ([`CMat`]).
//!
//! # Model
//!
//! - [`qr`]: $A = Q R$ with $Q^{H} Q = I$ and $R$ upper triangular with a real,
//!   non-negative diagonal ($A$ is $m \times n$, $m \ge n$);
//! - [`cholesky`]: $A = L L^{H}$ with $L$ lower triangular ($A$ Hermitian positive
//!   definite), and the systems of [`solve_hpd`], or of [`solve_cholesky`] with the
//!   factor computed once;
//! - [`svd`]: $A = U \Sigma V^{H}$ with the singular values in decreasing order;
//! - [`solve_tridiagonal`]: a tridiagonal system by the Thomas algorithm;
//! - [`lstsq`], [`nnls`], [`nnls_minimax`]: small real least-squares problems, with
//!   non-negative unknowns and in the minimax sense (the fits of the Raman pump design).
//! - [`eigenvalues`]: the eigenvalues of a general square matrix, $A = Q T Q^{H}$ with $T$
//!   upper triangular (the Schur form, whose diagonal they are), by the Householder
//!   reduction to the Hessenberg form $H = Q_{0}^{H} A Q_{0}$, then the iteration
//!   $H - \mu I = Q R$, $H \leftarrow R Q + \mu I$ (Givens rotations, the Wilkinson shift,
//!   an exceptional shift every 10 iterations), which deflates one eigenvalue at the
//!   bottom of $H$ at a time.
//!
//! # Examples
//! ```
//! use comnum_math::linalg::{matmul, hermitian, svd};
//! use comnum_math::C64;
//! use ndarray::array;
//! let a = array![[C64::new(1.0, 1.0), C64::new(0.5, 0.0)], [C64::new(0.0, -2.0), C64::new(1.0, 0.0)]];
//! let (u, s, v) = svd(&a.view());
//! // U Σ V^H rebuilds A
//! let mut us = u.clone();
//! for (j, sj) in s.iter().enumerate() {
//!     us.column_mut(j).mapv_inplace(|x| x * *sj);
//! }
//! let b = matmul(&us.view(), &hermitian(&v.view()).view());
//! assert!(a.iter().zip(b.iter()).all(|(x, y)| (x - y).norm() < 1e-12));
//! ```
//!
//! # References
//!
//! 1. G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins
//!    University Press, 2013 (Sec. 5.2, 4.2, 8.6; 7.4–7.5 for the eigenvalues).

use crate::{C64, SCALE_FLOOR};
use comnum_core::{Error, Result};
use ndarray::{Array2, ArrayView2, ShapeBuilder};

/// The smallest diagonal pivot of [`cholesky`]: at or below it (or NaN) the matrix is not
/// positive definite.
const MIN_PIVOT: f64 = 1e-300;

/// A dense complex matrix.
pub type CMat = Array2<C64>;

/// The identity of size `n`.
pub fn identity(n: usize) -> CMat {
    Array2::from_shape_fn((n, n), |(i, j)| if i == j { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) })
}

/// The conjugate transpose $A^{H}$.
pub fn hermitian(a: &ArrayView2<'_, C64>) -> CMat {
    a.t().mapv(|x| x.conj())
}

/// The product $A B$.
///
/// # Panics
/// If the inner dimensions differ.
pub fn matmul(a: &ArrayView2<'_, C64>, b: &ArrayView2<'_, C64>) -> CMat {
    a.dot(b)
}

/// The product $A x$ of a matrix and a vector.
///
/// # Panics
/// If `x` does not have one value per column of $A$ (as [`matmul`]); the callers check
/// the shapes of their inputs first.
pub fn matvec(a: &ArrayView2<'_, C64>, x: &[C64]) -> Vec<C64> {
    assert_eq!(x.len(), a.ncols(), "matvec: {} values for a matrix of {} columns", x.len(), a.ncols());
    a.rows().into_iter().map(|r| r.iter().zip(x).map(|(u, v)| u * v).sum()).collect()
}

/// The Gram matrix $A^{H} A$.
pub fn gram(a: &ArrayView2<'_, C64>) -> CMat {
    hermitian(a).dot(a)
}

/// The Cholesky factor $L$ of a Hermitian positive definite matrix, $A = L L^{H}$.
///
/// # Errors
/// [`Error::Shape`] for a non-square matrix, [`Error::Numerical`] if the matrix is not
/// positive definite.
pub fn cholesky(a: &ArrayView2<'_, C64>) -> Result<CMat> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::Shape(format!("Cholesky of a {}×{} matrix", n, a.ncols())));
    }
    let mut l = Array2::<C64>::zeros((n, n));
    for j in 0..n {
        let mut d = a[[j, j]].re;
        for k in 0..j {
            d -= l[[j, k]].norm_sqr();
        }
        if d.is_nan() || d <= MIN_PIVOT {
            return Err(Error::Numerical("the matrix is not positive definite".into()));
        }
        let d = d.sqrt();
        l[[j, j]] = C64::new(d, 0.0);
        for i in j + 1..n {
            let mut s = a[[i, j]];
            for k in 0..j {
                s -= l[[i, k]] * l[[j, k]].conj();
            }
            l[[i, j]] = s / d;
        }
    }
    Ok(l)
}

/// Solve $A X = B$ for a Hermitian positive definite $A$ (by Cholesky).
///
/// # Errors
/// As [`cholesky`], and [`Error::Shape`] if $B$ has another number of rows.
pub fn solve_hpd(a: &ArrayView2<'_, C64>, b: &ArrayView2<'_, C64>) -> Result<CMat> {
    solve_cholesky(&cholesky(a)?.view(), b)
}

/// Solve $L L^{H} X = B$ from the Cholesky factor $L$ of [`cholesky`] (forward, then
/// backward substitution): [`solve_hpd`] with the factor computed once, for systems that
/// share the matrix.
///
/// # Errors
/// [`Error::Shape`] if $B$ has another number of rows than $L$.
///
/// # Examples
/// ```
/// use comnum_math::C64;
/// use comnum_math::linalg::{cholesky, solve_cholesky, solve_hpd};
/// use ndarray::array;
/// let a = array![[C64::new(4.0, 0.0), C64::new(1.0, 1.0)], [C64::new(1.0, -1.0), C64::new(3.0, 0.0)]];
/// let b = array![[C64::new(1.0, 0.0)], [C64::new(0.0, 2.0)]];
/// let l = cholesky(&a.view())?;
/// assert_eq!(solve_cholesky(&l.view(), &b.view())?, solve_hpd(&a.view(), &b.view())?);
/// # Ok::<(), comnum_core::Error>(())
/// ```
pub fn solve_cholesky(l: &ArrayView2<'_, C64>, b: &ArrayView2<'_, C64>) -> Result<CMat> {
    let n = l.nrows();
    if b.nrows() != n {
        return Err(Error::Shape(format!("system of size {n} with {} right-hand rows", b.nrows())));
    }
    let mut x = b.to_owned();
    for c in 0..x.ncols() {
        // forward: L y = b
        for i in 0..n {
            let mut s = x[[i, c]];
            for k in 0..i {
                s -= l[[i, k]] * x[[k, c]];
            }
            x[[i, c]] = s / l[[i, i]];
        }
        // backward: L^H x = y
        for i in (0..n).rev() {
            let mut s = x[[i, c]];
            for k in i + 1..n {
                s -= l[[k, i]].conj() * x[[k, c]];
            }
            x[[i, c]] = s / l[[i, i]];
        }
    }
    Ok(x)
}

/// The inverse of a Hermitian positive definite matrix.
///
/// # Errors
/// As [`cholesky`].
pub fn inverse_hpd(a: &ArrayView2<'_, C64>) -> Result<CMat> {
    solve_hpd(a, &identity(a.nrows()).view())
}

/// $\log_{2} \det A$ of a Hermitian positive definite matrix.
///
/// # Errors
/// As [`cholesky`].
pub fn log2_det_hpd(a: &ArrayView2<'_, C64>) -> Result<f64> {
    let l = cholesky(a)?;
    Ok(2.0 * (0..l.nrows()).map(|i| l[[i, i]].re.log2()).sum::<f64>())
}

/// The thin QR decomposition $A = Q R$ of an $m \times n$ matrix, $m \ge n$.
///
/// Modified Gram–Schmidt with one re-orthogonalisation pass ("twice is enough"); the
/// diagonal of $R$ is real and non-negative. A rank-deficient column gives a zero
/// diagonal entry and a zero column of $Q$.
///
/// # Errors
/// [`Error::Shape`] if $m < n$.
pub fn qr(a: &ArrayView2<'_, C64>) -> Result<(CMat, CMat)> {
    let (m, n) = a.dim();
    if m < n {
        return Err(Error::Shape(format!("thin QR of a {m}×{n} matrix needs m ≥ n")));
    }
    let mut q = a.to_owned();
    let mut r = Array2::<C64>::zeros((n, n));
    let scale = a.iter().map(C64::norm_sqr).sum::<f64>().sqrt().max(SCALE_FLOOR);
    for j in 0..n {
        for _pass in 0..2 {
            for k in 0..j {
                let c: C64 = (0..m).map(|i| q[[i, k]].conj() * q[[i, j]]).sum();
                r[[k, j]] += c;
                for i in 0..m {
                    let qk = q[[i, k]];
                    q[[i, j]] -= c * qk;
                }
            }
        }
        let norm = (0..m).map(|i| q[[i, j]].norm_sqr()).sum::<f64>().sqrt();
        if norm <= 1e-14 * scale {
            r[[j, j]] = C64::new(0.0, 0.0);
            for i in 0..m {
                q[[i, j]] = C64::new(0.0, 0.0);
            }
        } else {
            r[[j, j]] = C64::new(norm, 0.0);
            for i in 0..m {
                q[[i, j]] /= norm;
            }
        }
    }
    Ok((q, r))
}

/// The thin singular value decomposition $A = U \Sigma V^{H}$ by one-sided Jacobi.
///
/// For an $m \times n$ matrix with $k = \min(m, n)$, returns $U$ ($m \times k$), the
/// singular values in decreasing order ($k$ of them) and $V$ ($n \times k$). The
/// columns of $U$ that belong to zero singular values are zero.
pub fn svd(a: &ArrayView2<'_, C64>) -> (CMat, Vec<f64>, CMat) {
    let (m, n) = a.dim();
    if m < n {
        let (u, s, v) = svd(&hermitian(a).view());
        return (v, s, u);
    }
    // column-major working copies: the sweeps run down the columns (same operations in
    // the same order as with rows, so the same results, without the strided accesses)
    let mut w = Array2::<C64>::zeros((m, n).f());
    w.assign(a);
    let mut v = Array2::<C64>::zeros((n, n).f());
    v.assign(&identity(n));
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let alpha: f64 = w.column(p).iter().map(C64::norm_sqr).sum();
                let beta: f64 = w.column(q).iter().map(C64::norm_sqr).sum();
                let gamma: C64 = w.column(p).iter().zip(w.column(q).iter()).map(|(x, y)| x.conj() * y).sum();
                let g = gamma.norm();
                if g <= 1e-15 * (alpha * beta).sqrt() || g == 0.0 {
                    continue;
                }
                rotated = true;
                // make the inner product real by a phase on column q, then rotate
                let phase = (gamma / g).conj();
                let zeta = (beta - alpha) / (2.0 * g);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for mat in [&mut w, &mut v] {
                    for i in 0..mat.nrows() {
                        let xp = mat[[i, p]];
                        let xq = mat[[i, q]] * phase;
                        mat[[i, p]] = xp * c - xq * s;
                        mat[[i, q]] = xp * s + xq * c;
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut order: Vec<(f64, usize)> =
        (0..n).map(|j| (w.column(j).iter().map(C64::norm_sqr).sum::<f64>().sqrt(), j)).collect();
    order.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut u = Array2::<C64>::zeros((m, n));
    let mut vs = Array2::<C64>::zeros((n, n));
    let mut sv = Vec::with_capacity(n);
    let top = order.first().map_or(0.0, |o| o.0);
    for (k, &(sk, j)) in order.iter().enumerate() {
        sv.push(sk);
        vs.column_mut(k).assign(&v.column(j));
        if sk > 1e-14 * top && sk > 0.0 {
            u.column_mut(k).assign(&w.column(j).mapv(|x| x / sk));
        }
    }
    (u, sv, vs)
}

/// The solution of the tridiagonal system `lower[i] u[i-1] + diag[i] u[i] + upper[i]
/// u[i+1] = rhs[i]` (`lower[0]` and the last `upper` unused), by the Thomas algorithm
/// without pivoting: for diagonally dominant systems, as those of cubic splines.
///
/// # Examples
/// ```
/// use comnum_math::{C64, linalg::solve_tridiagonal};
/// // [2 1 0; 1 2 1; 0 1 2] u = [3, 4, 3] has u = [1, 1, 1]
/// let r = [3.0, 4.0, 3.0].map(|v| C64::new(v, 0.0));
/// let u = solve_tridiagonal(&[0.0, 1.0, 1.0], &[2.0; 3], &[1.0, 1.0, 0.0], &r);
/// assert!(u.iter().all(|v| (v - C64::new(1.0, 0.0)).norm() < 1e-15));
/// ```
pub fn solve_tridiagonal(lower: &[f64], diag: &[f64], upper: &[f64], rhs: &[C64]) -> Vec<C64> {
    let n = diag.len();
    let mut c = vec![0.0; n];
    let mut d = vec![C64::new(0.0, 0.0); n];
    for i in 0..n {
        let den = diag[i] - if i > 0 { lower[i] * c[i - 1] } else { 0.0 };
        c[i] = upper[i] / den;
        d[i] = (rhs[i] - if i > 0 { d[i - 1] * lower[i] } else { C64::new(0.0, 0.0) }) / den;
    }
    for i in (0..n.saturating_sub(1)).rev() {
        let next = d[i + 1];
        d[i] -= next * c[i];
    }
    d
}

/// The least-squares solution of a small real system `cols · x = b` by the normal
/// equations and Gaussian elimination with partial pivoting (`None` if singular).
fn real_lstsq(cols: &[&[f64]], b: &[f64]) -> Option<Vec<f64>> {
    let n = cols.len();
    let mut m: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row: Vec<f64> = (0..n).map(|j| cols[i].iter().zip(cols[j]).map(|(u, v)| u * v).sum()).collect();
            row.push(cols[i].iter().zip(b).map(|(u, v)| u * v).sum());
            row
        })
        .collect();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| m[i][k].abs().total_cmp(&m[j][k].abs()))?;
        if m[p][k].abs() < 1e-300 {
            return None;
        }
        m.swap(k, p);
        for i in k + 1..n {
            let f = m[i][k] / m[k][k];
            for j in k..=n {
                m[i][j] -= f * m[k][j];
            }
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|j| m[k][j] * x[j]).sum();
        x[k] = (m[k][n] - s) / m[k][k];
    }
    Some(x)
}

/// Non-negative least squares: the $x \ge 0$ that minimises $\|A x - b\|_{2}$, by the
/// active-set algorithm of Lawson & Hanson (*Solving Least Squares Problems*, 1974,
/// ch. 23): a variable enters the passive set when its gradient is positive, the
/// unconstrained least-squares solution on the passive set is taken when it is
/// positive, otherwise the step stops at the first variable that reaches zero, which
/// leaves the set. `a` is $m \times n$ (rows: observations), `b` has $m$ entries.
///
/// # Errors
/// [`Error::Shape`] when `b` has not as many entries as `a` has rows.
///
/// # Examples
/// ```
/// use comnum_math::linalg::nnls;
/// use ndarray::array;
/// // the unconstrained solution (−1, 2) is clipped to x₁ = 0
/// let a = array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
/// let x = nnls(&a.view(), &[-1.0, 2.0, 1.0])?;
/// assert!(x[0] == 0.0 && (x[1] - 1.5).abs() < 1e-12);
/// # Ok::<(), comnum_core::Error>(())
/// ```
pub fn nnls(a: &ArrayView2<'_, f64>, b: &[f64]) -> Result<Vec<f64>> {
    let (m, n) = a.dim();
    if b.len() != m {
        return Err(Error::Shape(format!("nnls: {} values for a matrix of {m} rows", b.len())));
    }
    let cols: Vec<Vec<f64>> = (0..n).map(|j| a.column(j).to_vec()).collect();
    let mut x = vec![0.0; n];
    let mut passive = vec![false; n];
    let residual =
        |x: &[f64]| -> Vec<f64> { (0..m).map(|i| b[i] - (0..n).map(|j| cols[j][i] * x[j]).sum::<f64>()).collect() };
    let scale = b.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-300);
    for _ in 0..3 * n.max(1) {
        let r = residual(&x);
        let w: Vec<f64> = (0..n).map(|j| cols[j].iter().zip(&r).map(|(u, v)| u * v).sum()).collect();
        let Some(j) = (0..n).filter(|&j| !passive[j] && w[j] > 1e-12 * scale).max_by(|&i, &j| w[i].total_cmp(&w[j]))
        else {
            break;
        };
        passive[j] = true;
        loop {
            let set: Vec<usize> = (0..n).filter(|&j| passive[j]).collect();
            let sub: Vec<&[f64]> = set.iter().map(|&j| cols[j].as_slice()).collect();
            let Some(z) = real_lstsq(&sub, b) else {
                passive[j] = false;
                break;
            };
            if z.iter().all(|v| *v > 0.0) {
                for (q, &j) in set.iter().enumerate() {
                    x[j] = z[q];
                }
                break;
            }
            let alpha = set
                .iter()
                .zip(&z)
                .filter(|(_, v)| **v <= 0.0)
                .map(|(&j, v)| x[j] / (x[j] - v))
                .fold(f64::INFINITY, f64::min);
            for (q, &j) in set.iter().enumerate() {
                x[j] += alpha * (z[q] - x[j]);
                if x[j] <= 1e-15 * scale {
                    x[j] = 0.0;
                    passive[j] = false;
                }
            }
        }
    }
    Ok(x)
}

/// Non-negative minimax fit: the $x \ge 0$ that minimises $\max_{i} |(A x - b)_{i}|$, by
/// Lawson's iteratively reweighted least squares (C. L. Lawson, *Contributions to the
/// theory of linear least maximum approximation*, 1961; J. R. Rice and K. H. Usow, "The
/// Lawson algorithm and extensions," *Math. Comp.* 22, 118–127, 1968): `iters` solves of
/// [`nnls`] with the rows weighted by $\sqrt{w_{i}}$, the weights updated as $w_{i}
/// \leftarrow w_{i} |r_{i}| / \sum_{j} w_{j} |r_{j}|$; the solution with the smallest
/// largest residual is kept.
///
/// # Errors
/// As [`nnls`].
pub fn nnls_minimax(a: &ArrayView2<'_, f64>, b: &[f64], iters: usize) -> Result<Vec<f64>> {
    let (m, n) = a.dim();
    if b.len() != m {
        return Err(Error::Shape(format!("nnls_minimax: {} values for a matrix of {m} rows", b.len())));
    }
    let mut w = vec![1.0 / m.max(1) as f64; m];
    let mut best: Option<(f64, Vec<f64>)> = None;
    for _ in 0..iters.max(1) {
        let mut wa = Array2::<f64>::zeros((m, n));
        let mut wb = vec![0.0; m];
        for i in 0..m {
            let s = w[i].sqrt();
            wb[i] = s * b[i];
            for j in 0..n {
                wa[[i, j]] = s * a[[i, j]];
            }
        }
        let x = nnls(&wa.view(), &wb)?;
        let r: Vec<f64> = (0..m).map(|i| (b[i] - (0..n).map(|j| a[[i, j]] * x[j]).sum::<f64>()).abs()).collect();
        let worst = r.iter().copied().fold(0.0, f64::max);
        if best.as_ref().is_none_or(|(e, _)| worst < *e) {
            best = Some((worst, x));
        }
        let total: f64 = w.iter().zip(&r).map(|(u, v)| u * v).sum();
        if total <= 0.0 {
            break;
        }
        for (u, v) in w.iter_mut().zip(&r) {
            *u *= v / total;
        }
    }
    Ok(best.map_or_else(|| vec![0.0; n], |(_, x)| x))
}

/// The least-squares solution of `a · x = b` for a small real matrix (normal equations
/// and Gaussian elimination with partial pivoting).
///
/// # Errors
/// [`Error::Shape`] when `b` has not as many entries as `a` has rows,
/// [`Error::Numerical`] when the normal equations are singular.
pub fn lstsq(a: &ArrayView2<'_, f64>, b: &[f64]) -> Result<Vec<f64>> {
    let (m, n) = a.dim();
    if b.len() != m {
        return Err(Error::Shape(format!("lstsq: {} values for a matrix of {m} rows", b.len())));
    }
    let cols: Vec<Vec<f64>> = (0..n).map(|j| a.column(j).to_vec()).collect();
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    real_lstsq(&refs, b).ok_or_else(|| Error::Numerical("lstsq: singular normal equations".into()))
}

/// The iterations allowed per eigenvalue before [`eigenvalues`] gives up.
const QR_ITERATIONS_PER_EIGENVALUE: usize = 60;

/// The eigenvalues of the square matrix `a`, in the order of their deflation (see the
/// module): sort them when an order matters.
///
/// # Errors
/// [`Error::Shape`] for a matrix that is not square, [`Error::Numerical`] for a
/// non-finite entry or an iteration that does not converge.
///
/// # Examples
/// ```
/// use comnum_math::linalg::eigenvalues;
/// use comnum_math::C64;
/// use ndarray::array;
/// // the rotation by 0.3 rad has the eigenvalues e^{±0.3j}
/// let (c, s) = (C64::new(0.3f64.cos(), 0.0), C64::new(0.3f64.sin(), 0.0));
/// let mut v = eigenvalues(&array![[c, -s], [s, c]].view())?;
/// v.sort_by(|a, b| a.im.total_cmp(&b.im));
/// assert!((v[0] - C64::from_polar(1.0, -0.3)).norm() < 1e-12);
/// assert!((v[1] - C64::from_polar(1.0, 0.3)).norm() < 1e-12);
/// # Ok::<(), comnum_core::Error>(())
/// ```
pub fn eigenvalues(a: &ArrayView2<'_, C64>) -> Result<Vec<C64>> {
    let n = a.nrows();
    comnum_core::ensure_shape(a.ncols() == n, || format!("the eigenvalues of a {n}×{} matrix", a.ncols()))?;
    if a.iter().any(|z| !z.is_finite()) {
        return Err(Error::Numerical("the eigenvalues of a matrix with a non-finite entry".into()));
    }
    let mut h = a.to_owned();
    hessenberg(&mut h);
    hessenberg_eigenvalues(h)
}

/// Reduce `a` to the upper Hessenberg form in place, $A \leftarrow Q^{H} A Q$, by
/// Householder reflections.
fn hessenberg(a: &mut CMat) {
    let n = a.nrows();
    for k in 0..n.saturating_sub(2) {
        let norm = (k + 1..n).map(|i| a[[i, k]].norm_sqr()).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let x0 = a[[k + 1, k]];
        let phase = if x0.norm() > 0.0 { x0 / x0.norm() } else { C64::new(1.0, 0.0) };
        let mut v: Vec<C64> = (k + 1..n).map(|i| a[[i, k]]).collect();
        v[0] += phase * norm;
        let scale = 2.0 / v.iter().map(C64::norm_sqr).sum::<f64>();
        // A ← (I − 2 v v^H / v^H v) A (I − 2 v v^H / v^H v)
        for j in 0..n {
            let f = v.iter().enumerate().map(|(i, vi)| vi.conj() * a[[k + 1 + i, j]]).sum::<C64>() * scale;
            for (i, vi) in v.iter().enumerate() {
                a[[k + 1 + i, j]] -= vi * f;
            }
        }
        for i in 0..n {
            let f = v.iter().enumerate().map(|(j, vj)| a[[i, k + 1 + j]] * vj).sum::<C64>() * scale;
            for (j, vj) in v.iter().enumerate() {
                a[[i, k + 1 + j]] -= f * vj.conj();
            }
        }
    }
}

/// Whether the subdiagonal entry $h_{k, k-1}$ is negligible next to its diagonal
/// neighbours.
fn negligible(h: &CMat, k: usize) -> bool {
    let near = h[[k, k]].norm() + h[[k - 1, k - 1]].norm();
    h[[k, k - 1]].norm() <= f64::EPSILON * if near > 0.0 { near } else { 1.0 }
}

/// The eigenvalues of the upper Hessenberg matrix `h` by the shifted QR iteration (the
/// companion matrix of [`crate::polynomial::roots`] is one).
pub(crate) fn hessenberg_eigenvalues(mut h: CMat) -> Result<Vec<C64>> {
    let n = h.nrows();
    let mut values = Vec::with_capacity(n);
    let mut hi = n;
    let mut iterations = 0;
    while hi > 0 {
        let last = hi - 1;
        let mut lo = last;
        while lo > 0 && !negligible(&h, lo) {
            lo -= 1;
        }
        if lo == last {
            values.push(h[[last, last]]);
            hi = last;
            iterations = 0;
            continue;
        }
        iterations += 1;
        if iterations > QR_ITERATIONS_PER_EIGENVALUE {
            return Err(Error::Numerical(format!(
                "the QR iteration does not converge after {QR_ITERATIONS_PER_EIGENVALUE} iterations on an eigenvalue"
            )));
        }
        let mu = if iterations % 10 == 0 {
            h[[last, last]] + h[[last, last - 1]].norm() * 0.75
        } else {
            wilkinson_shift(h[[last - 1, last - 1]], h[[last - 1, last]], h[[last, last - 1]], h[[last, last]])
        };
        qr_step(&mut h, lo, last, mu);
    }
    Ok(values)
}

/// The eigenvalue of $\begin{pmatrix} a & b \\ c & d \end{pmatrix}$ nearer $d$.
fn wilkinson_shift(a: C64, b: C64, c: C64, d: C64) -> C64 {
    let half = (a - d) * 0.5;
    let root = (half * half + b * c).sqrt();
    let (x, y) = ((a + d) * 0.5 + root, (a + d) * 0.5 - root);
    if (x - d).norm() < (y - d).norm() { x } else { y }
}

/// One shifted step $H - \mu I = Q R$, $H \leftarrow R Q + \mu I$ on the rows and
/// columns `lo..=hi` of the Hessenberg matrix `h`.
fn qr_step(h: &mut CMat, lo: usize, hi: usize, mu: C64) {
    for k in lo..=hi {
        h[[k, k]] -= mu;
    }
    let mut rotations = Vec::with_capacity(hi - lo);
    for k in lo..hi {
        let (a, b) = (h[[k, k]], h[[k + 1, k]]);
        let r = (a.norm_sqr() + b.norm_sqr()).sqrt();
        let (c, s) = if r > 0.0 { (a / r, b / r) } else { (C64::new(1.0, 0.0), C64::new(0.0, 0.0)) };
        for j in k..=hi {
            let (x, y) = (h[[k, j]], h[[k + 1, j]]);
            h[[k, j]] = c.conj() * x + s.conj() * y;
            h[[k + 1, j]] = -s * x + c * y;
        }
        rotations.push((c, s));
    }
    for (k, (c, s)) in (lo..hi).zip(rotations) {
        for i in lo..=(k + 2).min(hi) {
            let (x, y) = (h[[i, k]], h[[i, k + 1]]);
            h[[i, k]] = x * c + y * s;
            h[[i, k + 1]] = -x * s.conj() + y * c.conj();
        }
    }
    for k in lo..=hi {
        h[[k, k]] += mu;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use comnum_core::rng::Rng;

    #[test]
    #[should_panic(expected = "matvec: 2 values for a matrix of 3 columns")]
    fn matvec_rejects_a_short_vector_instead_of_truncating() {
        let a = Array2::from_elem((2, 3), C64::new(1.0, 0.0));
        let _ = matvec(&a.view(), &[C64::new(1.0, 0.0); 2]);
    }

    fn random(m: usize, n: usize, seed: u64) -> CMat {
        let mut r = Rng::new(seed);
        Array2::from_shape_fn((m, n), |_| r.complex_gaussian())
    }

    fn close(a: &CMat, b: &CMat, tol: f64) -> bool {
        a.dim() == b.dim() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).norm() < tol)
    }

    #[test]
    fn qr_is_orthonormal_and_triangular() {
        for (m, n, seed) in [(4, 4, 1), (6, 3, 2), (8, 8, 3)] {
            let a = random(m, n, seed);
            let (q, r) = qr(&a.view()).unwrap();
            assert!(close(&q.dot(&r), &a, 1e-12));
            assert!(close(&gram(&q.view()), &identity(n), 1e-12));
            for i in 0..n {
                assert!(r[[i, i]].im == 0.0 && r[[i, i]].re >= 0.0);
                for j in 0..i {
                    assert_eq!(r[[i, j]], C64::new(0.0, 0.0));
                }
            }
        }
    }

    #[test]
    fn cholesky_solve_and_inverse() {
        let h = random(6, 4, 4);
        let a = gram(&h.view()) + identity(4).mapv(|x| x * 0.1);
        let l = cholesky(&a.view()).unwrap();
        assert!(close(&l.dot(&hermitian(&l.view())), &a, 1e-12));
        let inv = inverse_hpd(&a.view()).unwrap();
        assert!(close(&a.dot(&inv), &identity(4), 1e-10));
        assert!(cholesky(&(identity(2).mapv(|x| -x)).view()).is_err());
        // log2 det of a diagonal matrix
        let d = Array2::from_diag(&ndarray::arr1(&[C64::new(2.0, 0.0), C64::new(8.0, 0.0)]));
        assert!((log2_det_hpd(&d.view()).unwrap() - 4.0).abs() < 1e-12);
    }

    #[test]
    fn svd_rebuilds_the_matrix_with_orthonormal_factors() {
        for (m, n, seed) in [(4, 4, 5), (6, 2, 6), (2, 5, 7), (8, 8, 8)] {
            let a = random(m, n, seed);
            let (u, s, v) = svd(&a.view());
            let k = m.min(n);
            assert_eq!(s.len(), k);
            assert!(s.windows(2).all(|w| w[0] >= w[1]));
            let mut us = u.clone();
            for (j, sj) in s.iter().enumerate() {
                us.column_mut(j).mapv_inplace(|x| x * *sj);
            }
            assert!(close(&us.dot(&hermitian(&v.view())), &a, 1e-11), "{m}×{n}");
            assert!(close(&gram(&u.view()), &identity(k), 1e-11));
            assert!(close(&gram(&v.view()), &identity(k), 1e-11));
            // Σ s² = ‖A‖_F²
            let f: f64 = a.iter().map(C64::norm_sqr).sum();
            assert!((s.iter().map(|x| x * x).sum::<f64>() - f).abs() < 1e-10 * f);
        }
    }

    #[test]
    fn svd_of_a_rank_one_matrix() {
        let x = random(3, 1, 9);
        let y = random(1, 4, 10);
        let a = x.dot(&y);
        let (_, s, _) = svd(&a.view());
        assert!(s[0] > 1.0 && s[1..].iter().all(|v| *v < 1e-12 * s[0]));
    }

    fn sorted(mut v: Vec<C64>) -> Vec<C64> {
        v.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
        v
    }

    #[test]
    fn the_eigenvalues_of_a_similar_matrix_are_those_of_its_diagonal() {
        // A = S diag(λ) S⁻¹ for a dense S, with two eigenvalues of one modulus
        let lambda = [C64::new(0.5, 0.2), C64::from_polar(1.0, 1.0), C64::new(-1.5, 0.0), C64::from_polar(1.0, -2.0)];
        let s =
            CMat::from_shape_fn((4, 4), |(i, j)| C64::new(1.0 + (i * 3 + j) as f64 * 0.37, ((i + 2 * j) as f64).sin()));
        let sh = hermitian(&s.view());
        let s_inv = matmul(&inverse_hpd(&matmul(&sh.view(), &s.view()).view()).unwrap().view(), &sh.view());
        let d = CMat::from_shape_fn((4, 4), |(i, j)| if i == j { lambda[i] } else { C64::new(0.0, 0.0) });
        let a = matmul(&matmul(&s.view(), &d.view()).view(), &s_inv.view());
        let got = sorted(eigenvalues(&a.view()).unwrap());
        for (g, w) in got.iter().zip(sorted(lambda.to_vec())) {
            assert!((g - w).norm() < 1e-9, "{got:?}");
        }
    }

    #[test]
    fn the_eigenvalues_of_a_triangular_matrix_are_its_diagonal_and_errors_are_typed() {
        let c = |re: f64, im: f64| C64::new(re, im);
        let z = c(0.0, 0.0);
        let t = ndarray::array![
            [c(1.0, 0.0), c(2.0, 1.0), c(0.5, 0.0)],
            [z, c(-2.0, 0.0), c(1.0, 0.0)],
            [z, z, c(0.0, 3.0)]
        ];
        let got = sorted(eigenvalues(&t.view()).unwrap());
        for (g, w) in got.iter().zip([c(-2.0, 0.0), c(0.0, 3.0), c(1.0, 0.0)]) {
            assert!((g - w).norm() < 1e-12, "{got:?}");
        }
        assert_eq!(eigenvalues(&CMat::zeros((0, 0)).view()).unwrap(), vec![]);
        assert!(matches!(eigenvalues(&CMat::zeros((2, 3)).view()), Err(Error::Shape(_))));
        let mut nan = identity(2);
        nan[[0, 1]] = c(f64::NAN, 0.0);
        assert!(matches!(eigenvalues(&nan.view()), Err(Error::Numerical(_))));
    }
}
