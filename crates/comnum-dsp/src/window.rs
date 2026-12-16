//! Windows for spectral estimation and filter design.
//!
//! The common windows are sums of cosines,
//!
//! $$
//! w\[k\] = \sum_{j=0}^{J} (-1)^{j} a_{j} \cos\frac{2\pi j k}{P}, \qquad k = 0, \dots, n - 1,
//! $$
//!
//! **periodic** for $P = n$ (the DFT-even window of spectral analysis, whose shifted
//! copies overlap into a constant) and **symmetric** for $P = n - 1$ (filter design,
//! tapers). [`Window`] names them, with the coefficients of Harris (1978, Table 1) and
//! of SciPy; [`cosine_sum`] builds any other set (the windows of a standard).
//!
//! | [`Window`] | $a_{0}, a_{1}, \dots$ | highest sidelobe | ENBW (bins) |
//! |---|---|---|---|
//! | `Rectangular` | 1 | −13.3 dB | 1.00 |
//! | `Hann` | 0.5, 0.5 | −31.5 dB | 1.50 |
//! | `Hamming` | 0.54, 0.46 | −42.7 dB | 1.36 |
//! | `Blackman` | 0.42, 0.5, 0.08 | −58.1 dB | 1.73 |
//! | `BlackmanHarris` | 0.35875, 0.48829, 0.14128, 0.01168 | −92.0 dB | 2.00 |
//! | `FlatTop` | 0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368 | −93 dB | 3.77 |
//!
//! The flat top reads the amplitude of a tone wherever it falls between two bins, within
//! 0.01 dB; the others trade the width of the main lobe for lower sidelobes. The
//! equivalent noise bandwidth [`enbw_bins`] converts a peak of a windowed spectrum into
//! a density; the coherent gain [`coherent_gain`] converts it into an amplitude.
//!
//! [`hann`] is the periodic Hann window $w\[n\] = \sin^{2}(\pi n / N)$, $n = 0, \dots, N-1$,
//! whose 50 % overlapped copies sum to a constant (the choice of Welch's method).
//! [`chebyshev`] is the Dolph–Chebyshev window, whose sidelobes are all at the same
//! level below the main lobe, the narrowest main lobe for that level (Harris 1978,
//! Sec. V-H): the filter of UFMC (Schaich & Wild 2014).
//!
//! # Examples
//! ```
//! use comnum_dsp::window::{hann, Window};
//! let w = hann(8);
//! assert_eq!(w[0], 0.0);
//! assert!((w[4] - 1.0).abs() < 1e-15);
//! // sin² and the sum of cosines agree to the last bits
//! assert!(Window::Hann.periodic(8).iter().zip(&w).all(|(a, b)| (a - b).abs() < 1e-15));
//! let h = Window::Hamming.symmetric(5);
//! assert!((h[0] - 0.08).abs() < 1e-15 && (h[2] - 1.0).abs() < 1e-15);
//! ```
//!
//! # References
//!
//! 1. F. J. Harris, "On the use of windows for harmonic analysis with the discrete
//!    Fourier transform," *Proc. IEEE*, 66(1), 51–83, 1978.
//! 2. G. Heinzel, A. Rüdiger and R. Schilling, "Spectrum and spectral density estimation
//!    by the discrete Fourier transform (DFT), including a comprehensive list of window
//!    functions and some new flat-top windows," Max-Planck-Institut für
//!    Gravitationsphysik, 2002 (the ENBW and the coherent gain, Sec. 7–8).

use comnum_core::{Error, Result};
use comnum_math::C64;
use std::f64::consts::PI;

/// The periodic Hann window of length `n`.
pub fn hann(n: usize) -> Vec<f64> {
    (0..n).map(|i| (PI * i as f64 / n as f64).sin().powi(2)).collect()
}

/// The Dolph–Chebyshev window of length `n` whose sidelobes are `attenuation_db` below
/// its main lobe, normalised to a maximum of 1 (as `scipy.signal.windows.chebwin`): the
/// inverse DFT of the samples $T_{n-1}(x_{0} \cos(\pi k / n))$ of the Chebyshev
/// polynomial, $x_{0} = \cosh(\operatorname{arccosh}(10^{A/20}) / (n - 1))$.
///
/// # Examples
/// ```
/// use comnum_dsp::window::chebyshev;
/// let w = chebyshev(7, 40.0);
/// assert!((w[0] - 0.159_410_69).abs() < 1e-8 && (w[3] - 1.0).abs() < 1e-15);
/// assert!((w[0] - w[6]).abs() < 1e-15);
/// ```
pub fn chebyshev(n: usize, attenuation_db: f64) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let order = (n - 1) as f64;
    let beta = ((comnum_math::db2amp(attenuation_db.abs())).acosh() / order).cosh();
    let odd = n % 2 == 1;
    let p: Vec<C64> = (0..n)
        .map(|k| {
            let x = beta * (PI * k as f64 / n as f64).cos();
            let t = if x > 1.0 {
                (order * x.acosh()).cosh()
            } else if x < -1.0 {
                (if odd { 1.0 } else { -1.0 }) * (order * (-x).acosh()).cosh()
            } else {
                (order * x.acos()).cos()
            };
            if odd { C64::new(t, 0.0) } else { comnum_math::cis(PI * k as f64 / n as f64) * t }
        })
        .collect();
    let w: Vec<f64> = comnum_math::fft::fft(&p).iter().map(|v| v.re).collect();
    let full: Vec<f64> = if odd {
        let half = n.div_ceil(2);
        w[1..half].iter().rev().chain(&w[..half]).copied().collect()
    } else {
        let half = n / 2 + 1;
        w[1..half].iter().rev().chain(&w[1..half]).copied().collect()
    };
    let max = full.iter().copied().fold(f64::MIN, f64::max);
    full.into_iter().map(|v| v / max).collect()
}

/// The sum of cosines $w\[k\] = \sum_{j} a_{j} \cos(2\pi j k / P)$, $k = 0, \dots,
/// n - 1$, the signs carried by the coefficients `a` (see the module): periodic for a
/// period $P = n$, symmetric for $P = n - 1$.
///
/// # Examples
/// ```
/// use comnum_dsp::window::cosine_sum;
/// let hann = cosine_sum(&[0.5, -0.5], 5, 4.0);
/// assert_eq!(hann[0], 0.0);
/// assert!((hann[2] - 1.0).abs() < 1e-15);
/// ```
pub fn cosine_sum(a: &[f64], n: usize, period: f64) -> Vec<f64> {
    (0..n)
        .map(|k| {
            let x = 2.0 * PI * k as f64 / period;
            a.iter().enumerate().map(|(j, aj)| aj * (j as f64 * x).cos()).sum()
        })
        .collect()
}

/// A window of the family of the sums of cosines (see the module for its coefficients).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// The rectangle: no weighting.
    Rectangular,
    /// Hann (raised cosine without pedestal).
    Hann,
    /// Hamming (raised cosine on a pedestal of 0.08).
    Hamming,
    /// Blackman, three terms.
    Blackman,
    /// Blackman–Harris, four terms, −92 dB.
    BlackmanHarris,
    /// The flat top of SciPy and MATLAB (D'Antona and Ferrero), five terms.
    FlatTop,
}

impl Window {
    /// The coefficients $a_{j}$ of the window, signs included (alternating).
    pub fn coefficients(self) -> &'static [f64] {
        match self {
            Window::Rectangular => &[1.0],
            Window::Hann => &[0.5, -0.5],
            Window::Hamming => &[0.54, -0.46],
            Window::Blackman => &[0.42, -0.5, 0.08],
            Window::BlackmanHarris => &[0.35875, -0.48829, 0.14128, -0.01168],
            Window::FlatTop => &[0.215_578_95, -0.416_631_58, 0.277_263_158, -0.083_578_947, 0.006_947_368],
        }
    }

    /// The periodic window of `n` samples, for spectral analysis (period $n$).
    pub fn periodic(self, n: usize) -> Vec<f64> {
        cosine_sum(self.coefficients(), n, n as f64)
    }

    /// The symmetric window of `n` samples, for filter design and tapers (period
    /// $n - 1$; ones for fewer than two samples).
    pub fn symmetric(self, n: usize) -> Vec<f64> {
        if n < 2 {
            return vec![1.0; n];
        }
        cosine_sum(self.coefficients(), n, (n - 1) as f64)
    }

    /// The name of the window, as `from_str` reads it.
    pub fn name(self) -> &'static str {
        match self {
            Window::Rectangular => "rectangular",
            Window::Hann => "hann",
            Window::Hamming => "hamming",
            Window::Blackman => "blackman",
            Window::BlackmanHarris => "blackmanharris",
            Window::FlatTop => "flattop",
        }
    }
}

impl std::str::FromStr for Window {
    type Err = Error;

    /// The names of [`Window::name`] (SciPy's), case-insensitive, with `rect`, `boxcar`
    /// and `hanning`; `-` and `_` are ignored (`blackman-harris`, `flat_top`).
    fn from_str(name: &str) -> Result<Window> {
        let key: String = name.chars().filter(|c| *c != '-' && *c != '_').collect::<String>().to_ascii_lowercase();
        match key.as_str() {
            "rectangular" | "rect" | "boxcar" => Ok(Window::Rectangular),
            "hann" | "hanning" => Ok(Window::Hann),
            "hamming" => Ok(Window::Hamming),
            "blackman" => Ok(Window::Blackman),
            "blackmanharris" => Ok(Window::BlackmanHarris),
            "flattop" => Ok(Window::FlatTop),
            _ => Err(Error::Config(format!(
                "unknown window {name:?}: rectangular, hann, hamming, blackman, blackmanharris or flattop"
            ))),
        }
    }
}

/// The coherent gain $\sum_{k} w\[k\] / n$ of the window `w`: the amplitude of a tone on a
/// bin of its spectrum is $|X_{m}| / (n \cdot \mathrm{CG})$ (0 without a tap).
pub fn coherent_gain(w: &[f64]) -> f64 {
    if w.is_empty() { 0.0 } else { w.iter().sum::<f64>() / w.len() as f64 }
}

/// The equivalent noise bandwidth $n \sum_{k} w\[k\]^{2} / (\sum_{k} w\[k\])^{2}$ of the
/// window `w`, in bins of its DFT (1 for the rectangle; NaN for a window of zero sum).
///
/// # Examples
/// ```
/// use comnum_dsp::window::{enbw_bins, Window};
/// assert!((enbw_bins(&Window::Hann.periodic(64)) - 1.5).abs() < 1e-12);
/// assert_eq!(enbw_bins(&[1.0; 8]), 1.0);
/// ```
pub fn enbw_bins(w: &[f64]) -> f64 {
    let sum = w.iter().sum::<f64>();
    w.len() as f64 * w.iter().map(|v| v * v).sum::<f64>() / (sum * sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use comnum_math::cis;

    #[test]
    #[allow(clippy::unreadable_literal, reason = "the values of SciPy, digit for digit")]
    fn chebyshev_is_that_of_scipy() {
        // scipy.signal.windows.chebwin (SciPy 1.18)
        for (n, at, head) in [
            (8usize, 40.0, [0.14609713, 0.41790422, 0.75944595, 1.0]),
            (43, 40.0, [0.1731554, 0.11451651, 0.14967948, 0.18969298]),
            (74, 60.0, [0.02603358, 0.02045551, 0.02816156, 0.03750065]),
        ] {
            let w = chebyshev(n, at);
            assert_eq!(w.len(), n);
            for (a, b) in w.iter().zip(head) {
                assert!((a - b).abs() < 1e-8, "{n}: {a} vs {b}");
            }
            assert!(w.iter().zip(w.iter().rev()).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }

    const ALL: [Window; 6] =
        [Window::Rectangular, Window::Hann, Window::Hamming, Window::Blackman, Window::BlackmanHarris, Window::FlatTop];

    #[test]
    fn the_symmetric_windows_are_those_of_numpy() {
        // numpy.hanning(7), numpy.hamming(7), numpy.blackman(7)
        for (w, want) in [
            (Window::Hann, [0.0, 0.25, 0.75, 1.0]),
            (Window::Hamming, [0.08, 0.31, 0.77, 1.0]),
            (Window::Blackman, [0.0, 0.13, 0.63, 1.0]),
        ] {
            let got = w.symmetric(7);
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() < 1e-15, "{w:?}: {got:?}");
            }
            assert!(got.iter().zip(got.iter().rev()).all(|(a, b)| (a - b).abs() < 1e-15));
        }
        assert_eq!(Window::Hann.symmetric(1), vec![1.0]);
    }

    #[test]
    fn the_gains_and_bandwidths_are_those_of_harris_and_heinzel() {
        // Harris 1978, Table 1 (1.00, 1.50, 1.36, 1.73, 2.00); the flat top from its coefficients
        for (w, cg, enbw) in [
            (Window::Rectangular, 1.0, 1.0),
            (Window::Hann, 0.5, 1.5),
            (Window::Hamming, 0.54, 1.3628),
            (Window::Blackman, 0.42, 1.7268),
            (Window::BlackmanHarris, 0.35875, 2.0044),
            (Window::FlatTop, 0.215_578_95, 3.7702),
        ] {
            let v = w.periodic(4096);
            assert!((coherent_gain(&v) - cg).abs() < 1e-12, "{w:?}");
            assert!((enbw_bins(&v) - enbw).abs() < 1e-4, "{w:?}: {}", enbw_bins(&v));
        }
    }

    #[test]
    fn the_flat_top_reads_a_tone_between_two_bins_and_names_round_trip() {
        let n = 256;
        let w = Window::FlatTop.periodic(n);
        for offset in [0.0, 0.25, 0.5] {
            let x: Vec<C64> = (0..n).map(|k| cis(2.0 * PI * (20.0 + offset) * k as f64 / n as f64) * w[k]).collect();
            let peak = comnum_math::fft::fft(&x).iter().map(|v| v.norm()).fold(0.0, f64::max);
            let amp = peak / (n as f64 * coherent_gain(&w));
            assert!(comnum_math::amp2db(amp).abs() < 0.01, "{offset}: {amp}");
        }
        for w in ALL {
            assert_eq!(w.name().parse::<Window>().unwrap(), w);
        }
        assert_eq!("Blackman-Harris".parse::<Window>().unwrap(), Window::BlackmanHarris);
        assert!(matches!("kaiser".parse::<Window>(), Err(Error::Config(_))));
    }
}
