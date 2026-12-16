//! Second- and fourth-order statistics of complex sequences.
//!
//! - [`Moments`]: the moments $\mathbb{E}[r^{2}]$, $\mathbb{E}|r|^{2}$, $\mathbb{E}[r^{4}]$,
//!   $\mathbb{E}[r^{2}|r|^{2}]$ and $\mathbb{E}|r|^{4}$, of a sample (the means) or of a
//!   discrete distribution (the points and their probabilities): the cumulants of the
//!   blind estimators, the M2M4 estimator and the radius of the constant modulus
//!   algorithm all start from them;
//! - [`Correlation`]: the cross-correlation $\sum_{k} a_{k} b_{k}^{*}$ of two sequences
//!   and their energies, with the normalised correlation
//!
//! $$
//! \rho = \frac{\left|\sum_{k} a_{k} b_{k}^{*}\right|}{\sqrt{\sum_{k} |a_{k}|^{2}
//! \sum_{k} |b_{k}|^{2}}} \in [0, 1],
//! $$
//!
//! the quality of a frame synchronisation, the effective SNR of a sequence against
//! another and the test of the singularity of a 2 × 2 equaliser;
//! - [`quantile`] and [`quantiles`]: the quantile of order $p$ of a real sample by
//!   linear interpolation between its order statistics $x_{(0)} \le \dots \le x_{(n-1)}$
//!   (definition 7 of Hyndman and Fan, the default of NumPy and R),
//!
//! $$
//! Q(p) = x_{(i)} + (h - i)\left(x_{(i+1)} - x_{(i)}\right), \qquad h = (n - 1) p, \quad
//! i = \lfloor h \rfloor,
//! $$
//!
//!   the percentiles of a metric over the positions or the realisations;
//! - [`Line`]: the least-squares line $y \approx \bar{y} + a (x - \bar{x})$ through points
//!   $(x_{k}, y_{k})$, $a = \sum_{k} (x_{k} - \bar{x})(y_{k} - \bar{y}) / \sum_{k} (x_{k} -
//!   \bar{x})^{2}$: the trend that a spectral estimate removes, the slope of a response.
//!
//! # Examples
//! ```
//! use comnum_math::C64;
//! use comnum_math::stats::{Correlation, Moments};
//! let a = [C64::new(1.0, 0.0), C64::new(0.0, 1.0)];
//! let m = Moments::sample(&a);
//! assert_eq!((m.m21, m.m42), (1.0, 1.0));
//! assert_eq!(m.m20, C64::new(0.0, 0.0)); // 1 and -1
//! let b: Vec<C64> = a.iter().map(|v| v * C64::new(0.0, 2.0)).collect();
//! assert!((Correlation::between(&a, &b).rho() - 1.0).abs() < 1e-15);
//! ```
//!
//! # References
//!
//! 1. R. J. Hyndman and Y. Fan, "Sample quantiles in statistical packages," *Amer.
//!    Statist.*, 50(4), 361–365, 1996.

use crate::C64;
use comnum_core::{Error, Result, ensure, ensure_shape};

/// The moments of order two and four of a complex random variable $r$ (see the module).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moments {
    /// $\mathbb{E}[r^{2}]$.
    pub m20: C64,
    /// $\mathbb{E}|r|^{2}$.
    pub m21: f64,
    /// $\mathbb{E}[r^{4}]$.
    pub m40: C64,
    /// $\mathbb{E}[r^{2}|r|^{2}]$.
    pub m41: C64,
    /// $\mathbb{E}|r|^{4}$.
    pub m42: f64,
}

impl Moments {
    /// The sample moments of `x`: the sums divided by the number of samples (`NaN`
    /// without a sample).
    pub fn sample(x: &[C64]) -> Moments {
        let n = x.len() as f64;
        let s = Moments::sums(x.iter().map(|&v| (v, 1.0)));
        Moments { m20: s.m20 / n, m21: s.m21 / n, m40: s.m40 / n, m41: s.m41 / n, m42: s.m42 / n }
    }

    /// The moments of the distribution of the points `x` with the probabilities `p` (the
    /// pairs of the shorter of the two).
    pub fn of_distribution(x: &[C64], p: &[f64]) -> Moments {
        Moments::sums(x.iter().copied().zip(p.iter().copied()))
    }

    /// The weighted sums $\sum_{k} w_{k} r_{k}^{2}$, … (a weight of 1 is exact).
    fn sums(rw: impl Iterator<Item = (C64, f64)>) -> Moments {
        let zero = C64::new(0.0, 0.0);
        let mut m = Moments { m20: zero, m21: 0.0, m40: zero, m41: zero, m42: 0.0 };
        for (x, w) in rw {
            let a = x.norm_sqr();
            let x2 = x * x;
            m.m20 += x2 * w;
            m.m21 += a * w;
            m.m40 += x2 * x2 * w;
            m.m41 += x2 * a * w;
            m.m42 += a * a * w;
        }
        m
    }
}

/// The cross-correlation of two sequences and their energies (see the module).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Correlation {
    /// $\sum_{k} a_{k} b_{k}^{*}$.
    pub cross: C64,
    /// $\sum_{k} |a_{k}|^{2}$.
    pub energy_a: f64,
    /// $\sum_{k} |b_{k}|^{2}$.
    pub energy_b: f64,
}

impl Correlation {
    /// The correlation of `a` with `b` (the pairs of the shorter of the two).
    pub fn between(a: &[C64], b: &[C64]) -> Correlation {
        let mut c = Correlation { cross: C64::new(0.0, 0.0), energy_a: 0.0, energy_b: 0.0 };
        for (u, v) in a.iter().zip(b) {
            c.cross += u * v.conj();
            c.energy_a += u.norm_sqr();
            c.energy_b += v.norm_sqr();
        }
        c
    }

    /// The normalised correlation $\rho = |c| / \sqrt{E_{a} E_{b}}$, 0 when a sequence
    /// has no energy.
    pub fn rho(&self) -> f64 {
        if self.energy_a > 0.0 && self.energy_b > 0.0 {
            self.cross.norm() / (self.energy_a * self.energy_b).sqrt()
        } else {
            0.0
        }
    }

    /// Its square $\rho^{2} = |c|^{2} / (E_{a} E_{b})$ (computed as such, not as the square
    /// of [`Correlation::rho`]), 0 when a sequence has no energy.
    pub fn rho_squared(&self) -> f64 {
        if self.energy_a > 0.0 && self.energy_b > 0.0 {
            self.cross.norm_sqr() / (self.energy_a * self.energy_b)
        } else {
            0.0
        }
    }
}

/// The quantile of order `p` of `values` (see the module).
///
/// # Errors
/// [`Error::Shape`] without a value, [`Error::Config`] for `p` outside $[0, 1]$,
/// [`Error::Numerical`] for a value that is NaN.
///
/// # Examples
/// ```
/// use comnum_math::stats::quantile;
/// assert_eq!(quantile(&[4.0, 1.0, 3.0, 2.0], 0.5)?, 2.5);
/// assert_eq!(quantile(&[1.0, 2.0, 3.0, 4.0, 5.0], 0.9)?, 4.6);
/// # Ok::<(), comnum_core::Error>(())
/// ```
pub fn quantile(values: &[f64], p: f64) -> Result<f64> {
    Ok(quantiles(values, &[p])?[0])
}

/// The quantiles of the orders `ps` of `values`, sorting them once (see the module).
///
/// # Errors
/// As [`quantile`], for every order.
///
/// # Examples
/// ```
/// use comnum_math::stats::quantiles;
/// let q = quantiles(&[1.0, 2.0, 3.0, 4.0, 5.0], &[0.0, 0.5, 1.0])?;
/// assert_eq!(q, vec![1.0, 3.0, 5.0]);
/// # Ok::<(), comnum_core::Error>(())
/// ```
pub fn quantiles(values: &[f64], ps: &[f64]) -> Result<Vec<f64>> {
    ensure_shape(!values.is_empty(), || "a quantile needs at least one value".into())?;
    if values.iter().any(|v| v.is_nan()) {
        return Err(Error::Numerical("a quantile of values that hold NaN".into()));
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    ps.iter()
        .map(|&p| {
            ensure((0.0..=1.0).contains(&p), || format!("the order of a quantile must lie in [0, 1], got {p}"))?;
            let h = (v.len() - 1) as f64 * p;
            let i = h.floor() as usize;
            Ok(match v.get(i + 1) {
                Some(next) => v[i] + (h - i as f64) * (next - v[i]),
                None => v[i],
            })
        })
        .collect()
}

/// The least-squares line through points $(x_{k}, y_{k})$ (see the module).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    /// $\bar{x}$, the mean abscissa.
    pub x_mean: f64,
    /// $\bar{y}$, the mean ordinate.
    pub y_mean: f64,
    /// $a$, the slope; 0 when every point has the same abscissa.
    pub slope: f64,
}

impl Line {
    /// The line of the points `(x[k], y[k])` (the pairs of the shorter of the two; NaN
    /// means without a point).
    ///
    /// # Examples
    /// ```
    /// use comnum_math::stats::Line;
    /// let line = Line::fit(&[0.0, 1.0, 2.0], &[1.0, 3.0, 5.0]);
    /// assert_eq!((line.x_mean, line.y_mean, line.slope), (1.0, 3.0, 2.0));
    /// assert_eq!(line.at(4.0), 9.0);
    /// ```
    pub fn fit(x: &[f64], y: &[f64]) -> Line {
        let n = x.len().min(y.len());
        let (x, y) = (&x[..n], &y[..n]);
        let x_mean = x.iter().sum::<f64>() / n as f64;
        let y_mean = y.iter().sum::<f64>() / n as f64;
        let (sxy, sxx) = x.iter().zip(y).fold((0.0, 0.0), |(sxy, sxx), (a, b)| {
            (sxy + (a - x_mean) * (b - y_mean), sxx + (a - x_mean) * (a - x_mean))
        });
        Line { x_mean, y_mean, slope: if sxx > 0.0 { sxy / sxx } else { 0.0 } }
    }

    /// The ordinate $\bar{y} + a (x - \bar{x})$ of the line at `x`.
    pub fn at(&self, x: f64) -> f64 {
        self.y_mean + self.slope * (x - self.x_mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_moments_of_a_sample_are_those_of_its_uniform_distribution() {
        let x: Vec<C64> = (0..7).map(|k| C64::new(f64::from(k) - 3.0, 0.5 * f64::from(k))).collect();
        let s = Moments::sample(&x);
        let d = Moments::of_distribution(&x, &[1.0 / 7.0; 7]);
        assert!((s.m21 - d.m21).abs() < 1e-14 && (s.m42 - d.m42).abs() < 1e-12);
        assert!((s.m40 - d.m40).norm() < 1e-12 && (s.m41 - d.m41).norm() < 1e-12 && (s.m20 - d.m20).norm() < 1e-14);
        let e = |k: i32| x.iter().map(|v| v.norm_sqr().powi(k)).sum::<f64>() / 7.0;
        assert_eq!((s.m21, s.m42), (e(1), e(2)));
    }

    #[test]
    fn the_correlation_is_one_for_proportional_sequences_and_zero_without_energy() {
        let a = [C64::new(1.0, 2.0), C64::new(-0.5, 0.1), C64::new(0.0, -1.0)];
        let b: Vec<C64> = a.iter().map(|v| v * C64::new(-1.5, 0.7)).collect();
        let c = Correlation::between(&a, &b);
        assert!((c.rho() - 1.0).abs() < 1e-15 && (c.rho_squared() - 1.0).abs() < 1e-15);
        let z = Correlation::between(&a, &[C64::new(0.0, 0.0); 3]);
        assert_eq!((z.rho(), z.rho_squared()), (0.0, 0.0));
    }

    #[test]
    fn the_quantiles_interpolate_the_order_statistics_and_check_their_inputs() {
        let v = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
        // NumPy: np.quantile(v, [0, .25, .5, .9, 1]) = [1, 1.75, 3.5, 6.9, 9]
        let q = quantiles(&v, &[0.0, 0.25, 0.5, 0.9, 1.0]).unwrap();
        for (a, b) in q.iter().zip([1.0, 1.75, 3.5, 6.9, 9.0]) {
            assert!((a - b).abs() < 1e-12, "{q:?}");
        }
        assert_eq!(quantile(&[7.0], 0.3).unwrap(), 7.0);
        assert!(matches!(quantile(&[], 0.5), Err(Error::Shape(_))));
        assert!(matches!(quantile(&v, 1.5), Err(Error::Config(_))));
        assert!(matches!(quantile(&[1.0, f64::NAN], 0.5), Err(Error::Numerical(_))));
    }

    #[test]
    fn the_line_of_points_on_a_line_is_that_line() {
        let x = [-1.0, 0.5, 2.0, 7.0];
        let y: Vec<f64> = x.iter().map(|v| 3.0 - 0.5 * v).collect();
        let line = Line::fit(&x, &y);
        assert!((line.slope + 0.5).abs() < 1e-15 && x.iter().zip(&y).all(|(a, b)| (line.at(*a) - b).abs() < 1e-14));
        assert_eq!(Line::fit(&[2.0, 2.0], &[1.0, 3.0]).slope, 0.0);
    }
}
