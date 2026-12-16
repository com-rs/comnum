//! Polynomials $p(z) = \sum_{k=0}^{n} c_{k} z^{k}$, the slice of their coefficients
//! **lowest power first** (`numpy.polynomial`'s order, the reverse of `numpy.roots`):
//! their value and their roots.
//!
//! - [`evaluate`]: $p(z)$ of complex coefficients by Horner's rule;
//! - [`roots`]: the roots of a polynomial with real coefficients by the Durand–Kerner
//!   iteration (the simultaneous Newton steps of Weierstrass), polished by Newton's
//!   method: the poles of analogue filter prototypes (the reverse Bessel polynomial of a
//!   Bessel filter), small degrees;
//! - [`complex_roots`]: the roots of a polynomial with complex coefficients, the
//!   eigenvalues of its companion matrix by the shifted QR iteration of
//!   [`crate::linalg`] (the method of `numpy.roots`): the general case, any degree
//!   (the polynomial of root-MUSIC).
//!
//! # Model
//!
//! Durand–Kerner, for $c_{n} \ne 0$: the $n$ estimates $z_{i}$ are updated together,
//!
//! $$
//! z_{i} \leftarrow z_{i} - \frac{p(z_{i})/c_{n}}{\prod_{j \ne i}(z_{i} - z_{j})},
//! $$
//!
//! from distinct starting points on a circle, until the largest step is below the
//! tolerance; each root then takes a few Newton steps on $p$ itself.
//!
//! The companion matrix of $p$,
//!
//! $$
//! C = \begin{pmatrix} 0 & & & -c_{0}/c_{n} \\ 1 & \ddots & & -c_{1}/c_{n} \\ & \ddots & 0
//! & \vdots \\ & & 1 & -c_{n-1}/c_{n} \end{pmatrix},
//! $$
//!
//! has the roots of $p$ as eigenvalues and is already of Hessenberg form. Leading
//! coefficients that vanish lower the degree.
//!
//! # Examples
//! ```
//! use comnum_math::polynomial::{complex_roots, evaluate};
//! use comnum_math::C64;
//! // z² + 1 = (z − j)(z + j)
//! let c = [C64::new(1.0, 0.0), C64::new(0.0, 0.0), C64::new(1.0, 0.0)];
//! for z in complex_roots(&c)? {
//!     assert!((z.norm() - 1.0).abs() < 1e-12 && z.re.abs() < 1e-12);
//!     assert!(evaluate(&c, z).norm() < 1e-12);
//! }
//! # Ok::<(), comnum_core::Error>(())
//! ```
//!
//! # References
//! 1. E. Durand, *Solutions numériques des équations algébriques*, vol. 1, Masson, 1960.
//! 2. I. O. Kerner, "Ein Gesamtschrittverfahren zur Berechnung der Nullstellen von
//!    Polynomen," *Numer. Math.* 8, 290–294, 1966.
//! 3. G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins
//!    University Press, 2013, Sec. 7.4.6 (the companion matrix).
//! 4. A. Edelman and H. Murakami, "Polynomial roots from companion matrix eigenvalues,"
//!    *Math. Comp.*, 64(210), 763–776, 1995.

use crate::C64;
use crate::linalg::{CMat, hessenberg_eigenvalues};
use comnum_core::{Error, Result, ensure};

/// The value of $\sum_{k} c_{k} z^{k}$ at `z` (Horner).
fn horner(coeffs: &[f64], z: C64) -> C64 {
    coeffs.iter().rev().fold(C64::new(0.0, 0.0), |acc, &c| acc * z + c)
}

/// The $n$ roots of $\sum_{k=0}^{n} c_{k} x^{k}$ (`coeffs[k]` $= c_{k}$, the constant
/// term first), in no particular order; conjugate pairs come out as such to the
/// tolerance of the iteration ($10^{-12}$ relative, then polished).
///
/// # Errors
/// [`comnum_core::Error::Config`] for a degree below 1 or a zero leading coefficient,
/// [`comnum_core::Error::Numerical`] if the iteration does not converge in 500 steps.
///
/// # Examples
/// ```
/// use comnum_math::polynomial::roots;
/// // x² - 3x + 2 = (x - 1)(x - 2)
/// let mut r: Vec<f64> = roots(&[2.0, -3.0, 1.0])?.iter().map(|z| z.re).collect();
/// r.sort_by(f64::total_cmp);
/// assert!((r[0] - 1.0).abs() < 1e-12 && (r[1] - 2.0).abs() < 1e-12);
/// # Ok::<(), comnum_core::Error>(())
/// ```
pub fn roots(coeffs: &[f64]) -> Result<Vec<C64>> {
    let n = coeffs.len().saturating_sub(1);
    ensure(n >= 1, || "a polynomial of degree 0 has no root".into())?;
    ensure(coeffs[n] != 0.0 && coeffs.iter().all(|c| c.is_finite()), || {
        "the leading coefficient must be finite and non-zero".into()
    })?;
    let monic: Vec<f64> = coeffs.iter().map(|c| c / coeffs[n]).collect();
    // a radius that bounds the roots (Cauchy), starting points spread on it
    let radius = 1.0 + monic[..n].iter().fold(0.0f64, |m, c| m.max(c.abs()));
    let mut z: Vec<C64> = (0..n)
        .map(|i| C64::from_polar(radius * 0.9, 2.0 * std::f64::consts::PI * (i as f64 + 0.25) / n as f64 + 0.4))
        .collect();
    let mut converged = false;
    for _ in 0..500 {
        let mut largest = 0.0f64;
        for i in 0..n {
            let denominator = (0..n).filter(|&j| j != i).fold(C64::new(1.0, 0.0), |d, j| d * (z[i] - z[j]));
            let step = horner(&monic, z[i]) / denominator;
            z[i] -= step;
            largest = largest.max(step.norm() / z[i].norm().max(1.0));
        }
        if largest < 1e-12 {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(Error::Numerical("the roots did not converge".into()));
    }
    // Newton polish on the original polynomial
    let derivative: Vec<f64> = (1..=n).map(|k| k as f64 * coeffs[k]).collect();
    for zi in &mut z {
        for _ in 0..3 {
            let d = horner(&derivative, *zi);
            if d.norm() > 0.0 {
                *zi -= horner(coeffs, *zi) / d;
            }
        }
    }
    Ok(z)
}

/// The relative size below which a leading coefficient counts as zero.
const LEADING_FLOOR: f64 = 1e-14;

/// The value $p(z) = \sum_{k} c_{k} z^{k}$ of the polynomial of the coefficients `c`
/// (lowest power first) at `z`, by Horner's rule; 0 without a coefficient.
pub fn evaluate(c: &[C64], z: C64) -> C64 {
    c.iter().rev().fold(C64::new(0.0, 0.0), |acc, ck| acc * z + ck)
}

/// The roots of the polynomial of the complex coefficients `c` (lowest power first), the
/// eigenvalues of its companion matrix (see the module), as many as its degree once the
/// leading coefficients below $10^{-14}$ of the largest are dropped, in no particular
/// order.
///
/// # Errors
/// [`Error::Config`] for the zero polynomial (no coefficient, or all zero),
/// [`Error::Numerical`] for a coefficient that is not finite or an iteration that does
/// not converge.
pub fn complex_roots(c: &[C64]) -> Result<Vec<C64>> {
    if c.iter().any(|z| !z.is_finite()) {
        return Err(Error::Numerical("the roots of a polynomial with a non-finite coefficient".into()));
    }
    let scale = c.iter().map(|z| z.norm()).fold(0.0, f64::max);
    let Some(degree) = c.iter().rposition(|z| z.norm() > LEADING_FLOOR * scale) else {
        return Err(Error::Config("the roots of the zero polynomial".into()));
    };
    let lead = c[degree];
    let mut companion = CMat::zeros((degree, degree));
    for i in 0..degree {
        companion[[i, degree - 1]] = -c[i] / lead;
        if i + 1 < degree {
            companion[[i + 1, i]] = C64::new(1.0, 0.0);
        }
    }
    hessenberg_eigenvalues(companion)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_roots_of_a_product_of_known_factors_are_found_and_errors_are_reported() {
        // (x - 1)(x - 2)(x² + 1)(x + 3) = x^5 + 0 x^4 - 6 x^3 + ... expand numerically
        let factors: [Vec<f64>; 4] = [vec![-1.0, 1.0], vec![-2.0, 1.0], vec![1.0, 0.0, 1.0], vec![3.0, 1.0]];
        let mut p = vec![1.0];
        for f in &factors {
            let mut q = vec![0.0; p.len() + f.len() - 1];
            for (i, a) in p.iter().enumerate() {
                for (j, b) in f.iter().enumerate() {
                    q[i + j] += a * b;
                }
            }
            p = q;
        }
        let r = roots(&p).unwrap();
        for expected in
            [C64::new(1.0, 0.0), C64::new(2.0, 0.0), C64::new(0.0, 1.0), C64::new(0.0, -1.0), C64::new(-3.0, 0.0)]
        {
            assert!(r.iter().any(|z| (z - expected).norm() < 1e-10), "{expected} missing from {r:?}");
        }
        assert!(roots(&[1.0]).is_err());
        assert!(roots(&[1.0, 0.0]).is_err());
    }

    fn sorted(mut v: Vec<C64>) -> Vec<C64> {
        v.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
        v
    }

    #[test]
    fn the_roots_of_a_product_of_factors_are_its_factors() {
        // (z − 1)(z + 2)(z − j) = z³ + (1 − j) z² + (−2 − j) z + 2j, a zero leading term
        let c = [C64::new(0.0, 2.0), C64::new(-2.0, -1.0), C64::new(1.0, -1.0), C64::new(1.0, 0.0), C64::new(0.0, 0.0)];
        let got = sorted(complex_roots(&c).unwrap());
        assert_eq!(got.len(), 3);
        for (g, w) in got.iter().zip([C64::new(-2.0, 0.0), C64::new(0.0, 1.0), C64::new(1.0, 0.0)]) {
            assert!((g - w).norm() < 1e-12, "{got:?}");
        }
    }

    #[test]
    fn the_roots_of_unity_lie_on_the_circle_and_cancel_the_polynomial() {
        // z^12 − 1: twelve roots of one modulus, the hardest case of the shifts
        let mut c = vec![C64::new(0.0, 0.0); 13];
        c[0] = C64::new(-1.0, 0.0);
        c[12] = C64::new(1.0, 0.0);
        let r = complex_roots(&c).unwrap();
        assert_eq!(r.len(), 12);
        for z in &r {
            assert!((z.norm() - 1.0).abs() < 1e-12 && evaluate(&c, *z).norm() < 1e-11, "{z}");
            let k = z.arg() / (std::f64::consts::PI / 6.0);
            assert!((k - k.round()).abs() < 1e-10, "{z}");
        }
    }

    #[test]
    fn degenerate_polynomials_are_errors_or_have_no_root() {
        assert!(matches!(complex_roots(&[]), Err(Error::Config(_))));
        assert!(matches!(complex_roots(&[C64::new(0.0, 0.0); 3]), Err(Error::Config(_))));
        assert_eq!(complex_roots(&[C64::new(2.0, 0.0)]).unwrap(), vec![]);
        assert!(matches!(complex_roots(&[C64::new(f64::INFINITY, 0.0), C64::new(1.0, 0.0)]), Err(Error::Numerical(_))));
        assert_eq!(evaluate(&[], C64::new(3.0, 0.0)), C64::new(0.0, 0.0));
        assert_eq!(evaluate(&[C64::new(1.0, 0.0), C64::new(2.0, 0.0)], C64::new(3.0, 0.0)), C64::new(7.0, 0.0));
    }
}
