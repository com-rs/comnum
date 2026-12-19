//! # comnum-math — numerical methods without communication semantics
//!
//! Special functions, quadrature, FFT plans, nearest-point search and the split-step
//! solver of the nonlinear Schrödinger equation. Nothing here knows what a symbol or a
//! channel is: the crates above give these methods their meaning.
//!
//! The generic methods ([`fft`], [`geometry`], [`ils`], [`linalg`], [`polynomial`],
//! [`quadrature`], [`search`], [`sequences`], [`sparse`], [`special`], [`stats`], the root functions
//! and the physical constants) are those of `dspnum-math`, the foundation shared with
//! sennum, re-exported here at their former paths (ADR 0017); the coding, the decision
//! and the fibre ([`bigint`], [`bits`], [`gf2`], [`gf2m`], [`log_domain`], [`nearest`],
//! [`nlse`], [`viterbi`], [`effective_length`], [`nm2hz`]) are defined here.
//!
//! # Contents
//!
//! | Module | Content |
//! |---|---|
//! | [`fft`] | cached FFT plans with the NumPy conventions, `fftfreq` |
//! | [`geometry`] | vectors of the three-dimensional space: scalar product, norm, direction |
//! | [`linalg`] | QR, Cholesky, Hermitian systems, the SVD and the eigenvalues of small complex matrices |
//! | [`polynomial`] | the value and the roots of a polynomial with complex coefficients |
//! | [`sparse`] | the LASSO (ISTA, FISTA, coordinate descent, ADMM, the LARS path) and orthogonal matching pursuit |
//! | [`ils`] | integer least squares on a finite real alphabet: SIC, the Schnorr–Euchner sphere decoder, K-best |
//! | [`nearest`] | [`nearest::Slicer`], the nearest point of a finite set |
//! | [`special`] | special functions: the error function, the Gaussian tail, Fresnel, Bessel, gamma, the exponential integral |
//! | [`quadrature`] | Simpson's rule, the Gauss–Hermite and Gauss–Legendre rules |
//! | [`log_domain`] | `ln(1 + e^x)`, `max*` and the log-sum-exp without overflow |
//! | [`stats`] | the moments of order two and four of a complex sequence, the normalised correlation of two, the quantiles of a sample and its least-squares line |
//! | [`nlse`] | the symmetric split-step Fourier solvers of the scalar NLSE and of the Manakov equation |
//! | [`gf2`] | polynomials and matrices over GF(2) |
//! | [`gf2m`] | the Galois fields $\mathrm{GF}(2^{m})$ of the BCH and Reed–Solomon codes |
//! | [`bigint`] | unsigned integers of arbitrary size, for enumerative coding |
//! | [`bits`] | the Gray code [`gray`], [`gray_inverse`], and the conversions [`bits_to_index`], [`index_to_bits`] (most significant bit first) |
//! | [`search`] | [`bisect`], [`golden_max`], [`argmax`] and [`gcd`] |
//! | [`sequences`] | linear-feedback shift registers, the Gold sequence of 3GPP, spreading codes (m-sequences, Gold, Kasami, Walsh–Hadamard, Barker) and their correlations, Zadoff–Chu sequences |
//!
//! At the root (the functions of [`special`], [`quadrature`] and [`log_domain`] are
//! re-exported there):
//!
//! - the log domain: [`log_sum_exp`] (`ln Σ e^{v_i}`), [`ln_1p_exp`] (`ln(1 + e^x)`),
//!   [`max_star`] (`ln(e^a + e^b)`), all without overflow;
//! - [`C64`]: the complex type of every signal (`num_complex::Complex<f64>`), and
//!   [`cis`], `e^{jθ}`;
//! - decibels: [`db2lin`], [`lin2db`] (power ratios), [`db2amp`], [`amp2db`] (amplitude
//!   ratios), [`dbm2w`], [`w2dbm`], [`db2np`], [`np2db`] (attenuation per unit length),
//!   defined once in `dspnum_core::units` next to the unit newtypes and re-exported here;
//! - [`sinc`], `sin(πx)/(πx)`, [`diric`], the periodic sinc `sin(nx/2)/(n sin(x/2))`, and
//!   [`effective_length`], `(1 - e^{-αL})/α`;
//! - special functions: [`erf`], [`erfc`], [`erfcinv`], [`qfunc`] (the Gaussian tail
//!   `Q(x) = ½ erfc(x/√2)`), its inverse [`qfuncinv`], [`fresnel`] (the Fresnel
//!   integrals $C$ and $S$), [`bessel_j0`], [`bessel_i0e`], [`bessel_k`] and
//!   [`ln_bessel_k`], [`ln_gamma`], [`gamma_p`] (the regularized incomplete gamma
//!   function), [`expint_e1`] (the exponential integral);
//! - [`entropy`], $-\sum_{i} p_{i} \log_{2} p_{i}$;
//! - signal statistics: [`power`] (mean `|x|²`), [`energy`], [`papr_db`];
//! - quadrature: [`simpson`], [`try_simpson`] and [`simpson_weight`] (composite
//!   Simpson's rule), [`gauss_hermite`] (`∫ f(t) e^{-t²} dt`) and [`gauss_legendre`]
//!   (`∫_{-1}^{1} f(t) dt`);
//! - physical constants [`PLANCK`], [`BOLTZMANN`], [`ELEMENTARY_CHARGE`],
//!   [`SPEED_OF_LIGHT`], and [`ZERO_CELSIUS`], the origin of the Celsius scale in kelvin.
//!
//! # Examples
//! ```
//! use comnum_math::*;
//! assert!((db2lin(3.0) - 1.9953).abs() < 1e-4);
//! assert!((dbm2w(0.0) - 1e-3).abs() < 1e-15);
//! assert!((qfunc(0.0) - 0.5).abs() < 1e-7);
//! let z = cis(std::f64::consts::FRAC_PI_2);
//! assert!((z - C64::new(0.0, 1.0)).norm() < 1e-15);
//! ```

pub mod bigint;
pub mod bits;
pub mod gf2;
pub mod gf2m;
pub mod log_domain;
pub mod nearest;
pub mod nlse;
pub mod viterbi;

pub use dspnum_math::{fft, geometry, ils, linalg, polynomial, quadrature, search, sequences, sparse, special, stats};

pub use bits::{bits_to_index, gray, gray_inverse, index_to_bits};
pub use comnum_core::units::{amp2db, db2amp, db2lin, db2np, dbm2w, lin2db, np2db, w2dbm};
pub use log_domain::{Jacobian, ln_1p_exp, log_sum_exp, log_sum_exp_iter, max_star};
pub use quadrature::{
    gauss_chebyshev, gauss_hermite, gauss_legendre, gaussian_nodes, simpson, simpson_weight, trapezoid_uniform,
    try_simpson,
};
pub use search::{argmax, bisect, gcd, golden_max};
pub use special::{
    bessel_i0e, bessel_j0, bessel_k, beta_inc, beta_inv, erf, erfc, erfcinv, expint_e1, fresnel, gamma_p, hermite_h,
    hyp1f2, ln_bessel_k, ln_binomial_pmf, ln_gamma, normal_pdf, qfunc, qfuncinv,
};

pub use comnum_core::C64;
pub use dspnum_math::{
    BOLTZMANN, ELEMENTARY_CHARGE, PLANCK, SPEED_OF_LIGHT, ZERO_CELSIUS, cis, diric, energy, entropy, papr_db, power,
    sinc,
};

/// The floor of the scale (a norm or a span of the data) that relative tolerances are
/// taken against, so that the tolerance of an all-zero input stays positive (the value
/// of `dspnum-math`, private to both).
pub(crate) const SCALE_FLOOR: f64 = 1e-300;

/// The effective length `(1 - e^{-αL})/α` of an attenuation `α` over `length` (`L`
/// itself when `αL` is negligible; a negative `α`, a gain, gives more than `L`).
#[inline]
pub fn effective_length(alpha: f64, length: f64) -> f64 {
    if (alpha * length).abs() < 1e-12 { length } else { (1.0 - (-alpha * length).exp()) / alpha }
}

/// The frequency $f = c / \lambda$ (Hz) of the vacuum wavelength `wavelength_nm` (nm), $c$
/// the [`SPEED_OF_LIGHT`].
///
/// # Examples
/// ```
/// assert!((comnum_math::nm2hz(1550.0) - 193.414e12).abs() < 1e9);
/// ```
#[inline]
pub fn nm2hz(wavelength_nm: f64) -> f64 {
    SPEED_OF_LIGHT / (wavelength_nm * 1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gain_gives_an_effective_length_beyond_the_length() {
        assert!((effective_length(-0.1, 10.0) - (1f64.exp() - 1.0) / 0.1).abs() < 1e-12);
        assert_eq!(effective_length(0.0, 10.0), 10.0);
    }
}
