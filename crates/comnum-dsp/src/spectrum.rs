//! Spectral estimation: averaged periodograms, cross-spectra and coherence.
//!
//! Two levels, the simple calls and the one with options:
//!
//! - [`psd`]: Welch's estimate of the power spectral density with the defaults (periodic
//!   Hann window, 50 % overlap), centred on the carrier and normalised so that it
//!   integrates to the average power;
//! - [`periodogram`]: the averaged periodogram of non-overlapping segments, without
//!   window (no leakage for segments aligned on the blocks of a cyclic signal);
//! - [`welch`], [`csd`] and [`coherence`], with the options of [`Welch`]: the window and
//!   its length, the hop between segments, the trend removed from each segment
//!   ([`Detrend`]), and the sides of the result ([`Sides`]: centred, or one-sided for a
//!   real signal).
//!
//! The metrics computed from a density (band power, adjacent channel leakage) are in
//! `comnum-metrics`.
//!
//! # Model
//!
//! With $K$ segments $x_{i}$ of length $N$ every $h$ samples, each with its trend removed,
//! and the window $w$, the transforms are
//! $X_{i}\[m\] = \sum_{n} w\[n\]\, x_{i}\[n\]\, e^{-j 2\pi m n / N}$ and
//!
//! $$
//! \hat S_{xx}(f_{m}) = \frac{1}{K f_{s} U} \sum_{i} \bigl| X_{i}\[m\] \bigr|^{2}, \qquad
//! \hat S_{xy}(f_{m}) = \frac{1}{K f_{s} U} \sum_{i} X_{i}\[m\]^{*}\, Y_{i}\[m\], \qquad
//! U = \sum_{n} w\[n\]^{2},
//! $$
//!
//! at $f_{m} = m f_{s} / N$ (the convention of SciPy: $\hat S_{xy}$ is the density of
//! $\mathbb{E}[x^{*}(t)\, y(t + \tau)]$). The magnitude-squared coherence is
//!
//! $$
//! \hat C_{xy}(f_{m}) = \frac{|\hat S_{xy}(f_{m})|^{2}}{\hat S_{xx}(f_{m})\, \hat S_{yy}(f_{m})}
//! \in [0, 1],
//! $$
//!
//! 1 where $y$ is a linear filter of $x$, $1 / (1 + 1/\mathrm{SNR}(f))$ with an
//! independent noise, and about $1/K$ for two independent signals (its bias).
//! [`Sides::Two`] returns the $N$ bins centred ($-f_{s}/2$ first); [`Sides::One`], for
//! real signals, the bins $m = 0, \dots, \lfloor N/2 \rfloor$, each but DC and Nyquist
//! doubled, so that the density still integrates to the power.
//!
//! # Examples
//! ```
//! use comnum_dsp::spectrum::{psd, welch, Detrend, Sides, Welch};
//! use comnum_dsp::window::Window;
//! use comnum_core::rng::Rng;
//! let x = Rng::new(1).complex_noise(1 << 16, 2.0); // white, power 2
//! let (f, s) = psd(&x, 1.0, 256)?;
//! let power: f64 = s.iter().sum::<f64>() * (f[1] - f[0]);
//! assert!((power - 2.0).abs() < 0.05);
//! // the real part, one-sided, Blackman–Harris, linear trend removed
//! let re: Vec<_> = x.iter().map(|v| comnum_math::C64::new(v.re, 0.0)).collect();
//! let options = Welch { detrend: Detrend::Linear, sides: Sides::One, ..Welch::new(Window::BlackmanHarris, 512) };
//! let (f, s) = welch(&re, 1.0, &options)?;
//! assert_eq!((f.len(), f[0]), (257, 0.0));
//! assert!((s.iter().sum::<f64>() * f[1] - 1.0).abs() < 0.05);
//! # Ok::<(), comnum_core::Error>(())
//! ```
//!
//! # References
//!
//! 1. P. D. Welch, "The use of fast Fourier transform for the estimation of power
//!    spectra," *IEEE Trans. Audio Electroacoust.*, 15(2), 70–73, 1967.
//! 2. G. C. Carter, "Coherence and time delay estimation," *Proc. IEEE*, 75(2), 236–255,
//!    1987 (the coherence and its bias).

use crate::window::{Window, hann};
use comnum_core::{Error, Result, ensure, ensure_shape, same_len};
use comnum_math::C64;
use comnum_math::fft;
use comnum_math::stats::Line;

/// What is removed from each segment before its window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Detrend {
    /// Nothing.
    #[default]
    None,
    /// The mean (SciPy's `constant`).
    Mean,
    /// The least-squares line, real and imaginary parts apart (SciPy's `linear`, MATLAB's
    /// `detrend`).
    Linear,
}

impl std::str::FromStr for Detrend {
    type Err = Error;

    /// `none`, `mean` (`constant`) or `linear`, case-insensitive.
    fn from_str(name: &str) -> Result<Detrend> {
        match name.to_ascii_lowercase().as_str() {
            "none" => Ok(Detrend::None),
            "mean" | "constant" => Ok(Detrend::Mean),
            "linear" => Ok(Detrend::Linear),
            _ => Err(Error::Config(format!("unknown detrend {name:?}: none, mean or linear"))),
        }
    }
}

/// The sides of an estimated spectrum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sides {
    /// Every bin, centred on zero frequency (complex baseband signals).
    #[default]
    Two,
    /// The bins from DC to Nyquist, folded (real signals only).
    One,
}

impl std::str::FromStr for Sides {
    type Err = Error;

    /// `two` (`twosided`) or `one` (`onesided`), case-insensitive, `-` ignored.
    fn from_str(name: &str) -> Result<Sides> {
        match name.to_ascii_lowercase().replace('-', "").as_str() {
            "two" | "twosided" => Ok(Sides::Two),
            "one" | "onesided" => Ok(Sides::One),
            _ => Err(Error::Config(format!("unknown sides {name:?}: two or one"))),
        }
    }
}

/// The options of [`welch`], [`csd`] and [`coherence`] (see the module).
///
/// [`Welch::new`] sets the window and the length of the segments, with a hop of half a
/// segment, no detrend and both sides; the struct update syntax changes the others.
///
/// # Examples
/// ```
/// use comnum_dsp::spectrum::{Detrend, Welch};
/// use comnum_dsp::window::Window;
/// let w = Welch { hop: 256, detrend: Detrend::Mean, ..Welch::new(Window::Hamming, 1024) };
/// assert_eq!((w.segment_len(), w.hop), (1024, 256));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Welch {
    /// The taps of the window, as many as the samples of a segment (any taper: one of
    /// [`Window`], [`crate::window::chebyshev`], a window of a standard).
    pub window: Vec<f64>,
    /// The samples between the starts of two segments.
    pub hop: usize,
    /// What is removed from each segment.
    pub detrend: Detrend,
    /// The sides of the result.
    pub sides: Sides,
}

impl Welch {
    /// Segments of `n` samples weighted by the periodic `window`, every `n / 2` samples
    /// (at least 1), without detrend, both sides.
    pub fn new(window: Window, n: usize) -> Welch {
        Welch { window: window.periodic(n), hop: (n / 2).max(1), detrend: Detrend::None, sides: Sides::Two }
    }

    /// The samples $N$ of a segment.
    pub fn segment_len(&self) -> usize {
        self.window.len()
    }

    /// [`Error::Config`] for a segment without a sample, a zero hop, an `fs` that is not
    /// positive or a window of zero energy; [`Error::Shape`] for a signal of `len`
    /// samples shorter than a segment.
    fn check(&self, len: usize, fs: f64) -> Result<()> {
        let n = self.segment_len();
        ensure(n >= 1, || "the segments need at least one sample".into())?;
        ensure(self.hop >= 1, || "the hop between segments must be at least 1".into())?;
        ensure(fs > 0.0, || format!("the sampling rate must be positive, got {fs}"))?;
        ensure(self.window.iter().any(|w| *w != 0.0), || "the window has no energy".into())?;
        ensure_shape(len >= n, || format!("{len} samples for segments of {n}"))
    }

    /// The transforms $X_{i}$ of the segments of `x`, each detrended and windowed.
    fn spectra<'a>(&'a self, x: &'a [C64]) -> impl Iterator<Item = Vec<C64>> + 'a {
        let n = self.segment_len();
        let plan = fft::plan(n);
        let t: Vec<f64> = (0..n).map(|k| k as f64).collect();
        (0..=(x.len() - n) / self.hop).map(move |i| {
            let mut seg = x[i * self.hop..i * self.hop + n].to_vec();
            match self.detrend {
                Detrend::None => {}
                Detrend::Mean => {
                    let mean = seg.iter().sum::<C64>() / n as f64;
                    for v in &mut seg {
                        *v -= mean;
                    }
                }
                Detrend::Linear => {
                    let re = Line::fit(&t, &seg.iter().map(|v| v.re).collect::<Vec<_>>());
                    let im = Line::fit(&t, &seg.iter().map(|v| v.im).collect::<Vec<_>>());
                    for (k, v) in seg.iter_mut().enumerate() {
                        *v -= C64::new(re.at(k as f64), im.at(k as f64));
                    }
                }
            }
            for (s, w) in seg.iter_mut().zip(&self.window) {
                *s *= w;
            }
            plan.forward(&mut seg);
            seg
        })
    }

    /// The frequencies and the values of the bins of `acc` (a sum over `k` segments)
    /// arranged by the sides and scaled to a density.
    fn arrange<T>(&self, acc: &[T], k: usize, fs: f64) -> (Vec<f64>, Vec<T>)
    where
        T: Copy + std::ops::Mul<f64, Output = T>,
    {
        let n = self.segment_len();
        let scale = 1.0 / (k as f64 * fs * self.window.iter().map(|v| v * v).sum::<f64>());
        match self.sides {
            Sides::Two => {
                let half = n / 2;
                let freqs = (0..n).map(|i| (i as f64 - half as f64) * fs / n as f64).collect();
                (freqs, fft::fftshift(acc).into_iter().map(|a| a * scale).collect())
            }
            Sides::One => {
                let last = n / 2;
                let freqs = (0..=last).map(|m| m as f64 * fs / n as f64).collect();
                let folded = (0..=last)
                    .map(|m| {
                        let single = m == 0 || (n % 2 == 0 && m == last);
                        acc[m] * if single { scale } else { 2.0 * scale }
                    })
                    .collect();
                (freqs, folded)
            }
        }
    }
}

/// [`Error::Config`] when a one-sided spectrum is asked of a signal that is not real.
fn check_sides(options: &Welch, x: &[C64]) -> Result<()> {
    ensure(options.sides == Sides::Two || x.iter().all(|v| v.im == 0.0), || {
        "a one-sided spectrum needs a real signal (imaginary parts of zero)".into()
    })
}

/// Welch's power spectral density of `x` sampled at `fs`, with segments of `nfft`
/// samples: the frequencies (centred, increasing) and the density (power per Hz). It is
/// [`welch`] with `Welch::new(Window::Hann, nfft)`, the window computed by [`hann`]
/// (the values of comnum 0.3.1, bit for bit).
///
/// # Errors
/// [`comnum_core::Error::Shape`] if `x` is shorter than one segment,
/// [`comnum_core::Error::Config`] for no sample per segment or an `fs` that is not
/// positive.
pub fn psd(x: &[C64], fs: f64, nfft: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    welch(x, fs, &Welch { window: hann(nfft), ..Welch::new(Window::Rectangular, nfft) })
}

/// The averaged periodogram of non-overlapping segments of `nfft` samples, without
/// window: the frequencies (centred) and the density. Segments aligned on the blocks of
/// a cyclic signal (OFDM without prefix, `nfft` = the block length) have no leakage, so
/// the out-of-band density is the regrowth of a nonlinearity alone.
///
/// # Errors
/// As [`psd`].
pub fn periodogram(x: &[C64], fs: f64, nfft: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    welch(x, fs, &Welch { hop: nfft.max(1), ..Welch::new(Window::Rectangular, nfft) })
}

/// The averaged periodogram $\hat S_{xx}$ of `x` sampled at `fs`, with the `options`
/// (see the module): the frequencies (increasing) and the density.
///
/// # Errors
/// [`comnum_core::Error::Shape`] if `x` is shorter than one segment;
/// [`comnum_core::Error::Config`] for a segment without a sample, a window of zero
/// energy, an `fs` that is not positive, a zero hop, or [`Sides::One`] for a signal that
/// is not real.
pub fn welch(x: &[C64], fs: f64, options: &Welch) -> Result<(Vec<f64>, Vec<f64>)> {
    options.check(x.len(), fs)?;
    check_sides(options, x)?;
    let mut acc = vec![0.0; options.segment_len()];
    let mut k = 0;
    for s in options.spectra(x) {
        for (a, v) in acc.iter_mut().zip(&s) {
            *a += v.norm_sqr();
        }
        k += 1;
    }
    Ok(options.arrange(&acc, k, fs))
}

/// The cross-spectral density $\hat S_{xy}$ of `x` and `y` sampled at `fs`, with the
/// `options` (see the module): the frequencies and the complex density.
///
/// # Errors
/// As [`welch`], and [`comnum_core::Error::Shape`] for signals of different lengths.
///
/// # Examples
/// ```
/// use comnum_dsp::spectrum::{csd, welch, Welch};
/// use comnum_dsp::window::Window;
/// use comnum_core::rng::Rng;
/// let x = Rng::new(3).complex_noise(4096, 1.0);
/// let options = Welch::new(Window::Hann, 128);
/// // the cross-spectrum of a signal with itself is its spectrum
/// let (_, sxx) = csd(&x, &x, 1.0, &options)?;
/// let (_, pxx) = welch(&x, 1.0, &options)?;
/// assert!(sxx.iter().zip(&pxx).all(|(a, b)| (a.re - b).abs() < 1e-12 && a.im.abs() < 1e-12));
/// # Ok::<(), comnum_core::Error>(())
/// ```
pub fn csd(x: &[C64], y: &[C64], fs: f64, options: &Welch) -> Result<(Vec<f64>, Vec<C64>)> {
    same_len(x.len(), y.len(), "the two signals of a cross-spectrum")?;
    options.check(x.len(), fs)?;
    check_sides(options, x)?;
    check_sides(options, y)?;
    let mut acc = vec![C64::new(0.0, 0.0); options.segment_len()];
    let mut k = 0;
    for (a, b) in options.spectra(x).zip(options.spectra(y)) {
        for ((s, u), v) in acc.iter_mut().zip(&a).zip(&b) {
            *s += u.conj() * v;
        }
        k += 1;
    }
    Ok(options.arrange(&acc, k, fs))
}

/// The magnitude-squared coherence $\hat C_{xy}$ of `x` and `y` sampled at `fs`, with
/// the `options` (see the module): the frequencies and the coherence, 0 where a signal
/// has no power.
///
/// # Errors
/// As [`csd`].
///
/// # Examples
/// ```
/// use comnum_dsp::spectrum::{coherence, Welch};
/// use comnum_dsp::window::Window;
/// use comnum_core::rng::Rng;
/// let x = Rng::new(4).complex_noise(8192, 1.0);
/// // a delayed, scaled copy is a linear filter of x
/// let y: Vec<_> = (0..x.len()).map(|k| if k >= 3 { x[k - 3] * 2.0 } else { x[0] * 0.0 }).collect();
/// let (_, c) = coherence(&x, &y, 1.0, &Welch::new(Window::Hann, 256))?;
/// assert!(c.iter().all(|&v| v > 0.95));
/// # Ok::<(), comnum_core::Error>(())
/// ```
pub fn coherence(x: &[C64], y: &[C64], fs: f64, options: &Welch) -> Result<(Vec<f64>, Vec<f64>)> {
    let (freqs, sxy) = csd(x, y, fs, options)?;
    let (_, sxx) = welch(x, fs, options)?;
    let (_, syy) = welch(y, fs, options)?;
    let c = sxy
        .iter()
        .zip(sxx.iter().zip(&syy))
        .map(|(s, (a, b))| if a * b > 0.0 { s.norm_sqr() / (a * b) } else { 0.0 })
        .collect();
    Ok((freqs, c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use comnum_core::rng::Rng;
    use comnum_math::cis;
    use std::f64::consts::PI;

    #[test]
    fn a_tone_lands_in_its_bin_and_aligned_periodograms_do_not_leak() {
        let x: Vec<C64> = (0..8192).map(|n| cis(2.0 * PI * 0.125 * n as f64)).collect();
        let (f, s) = psd(&x, 1.0, 512).unwrap();
        let peak = f[s.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap()];
        assert!((peak - 0.125).abs() < 1e-12);
        assert!((s.iter().sum::<f64>() * (f[1] - f[0]) - 1.0).abs() < 1e-6);
        // aligned on the period of a cyclic signal, the periodogram has no leakage
        let tone: Vec<C64> = (0..4096).map(|n| cis(2.0 * PI * 3.0 * n as f64 / 64.0)).collect();
        let (f, s) = periodogram(&tone, 1.0, 64).unwrap();
        assert!(s.iter().zip(&f).all(|(v, fr)| (*fr - 3.0 / 64.0).abs() < 1e-12 || *v < 1e-25));
    }

    #[test]
    fn psd_and_periodogram_are_welch_with_their_defaults() {
        // the values of comnum 0.3.1, whose `welch` took the window and the hop
        let x = Rng::new(9).complex_noise(3000, 1.5);
        let (f, s) = psd(&x, 2.0, 128).unwrap();
        let (g, t) = welch(&x, 2.0, &Welch::new(Window::Hann, 128)).unwrap();
        // `hann` is sin², `Window::Hann` a sum of cosines: equal to the last bits
        assert_eq!(f, g);
        assert!(s.iter().zip(&t).all(|(a, b)| (a - b).abs() <= 1e-13 * a.abs().max(1e-300)));
        let (_, p) = periodogram(&x, 2.0, 100).unwrap();
        let (_, q) = welch(&x, 2.0, &Welch { hop: 100, ..Welch::new(Window::Rectangular, 100) }).unwrap();
        assert_eq!(p, q);
    }

    #[test]
    fn a_one_sided_density_of_a_real_noise_integrates_to_its_power() {
        let mut rng = Rng::new(5);
        let x: Vec<C64> = (0..1 << 16).map(|_| C64::new(rng.gaussian() * 3.0, 0.0)).collect();
        for n in [256, 255] {
            let (f, s) =
                welch(&x, 10.0, &Welch { sides: Sides::One, ..Welch::new(Window::BlackmanHarris, n) }).unwrap();
            assert_eq!(f.len(), n / 2 + 1);
            // white, variance 9 at 10 Hz: 2 · 9 / 10 per Hz, one-sided
            let mid = s[1..s.len() - 1].iter().sum::<f64>() / (s.len() - 2) as f64;
            assert!((mid / 1.8 - 1.0).abs() < 0.03, "{n}: {mid}");
            assert!((s.iter().sum::<f64>() * f[1] / 9.0 - 1.0).abs() < 0.03, "{n}");
        }
        let complex = Rng::new(1).complex_noise(512, 1.0);
        let one = Welch { sides: Sides::One, ..Welch::new(Window::Hann, 64) };
        assert!(matches!(welch(&complex, 1.0, &one), Err(Error::Config(_))));
    }

    #[test]
    fn detrending_removes_a_line_and_the_options_are_checked() {
        let ramp: Vec<C64> = (0..1024).map(|k| C64::new(2.0 - 0.01 * k as f64, 0.5 + 0.003 * k as f64)).collect();
        let (_, s) = welch(&ramp, 1.0, &Welch { detrend: Detrend::Linear, ..Welch::new(Window::Hann, 128) }).unwrap();
        assert!(s.iter().all(|v| *v < 1e-20), "{:?}", &s[..4]);
        let (_, m) =
            welch(&[C64::new(4.0, -1.0); 256], 1.0, &Welch { detrend: Detrend::Mean, ..Welch::new(Window::Hann, 64) })
                .unwrap();
        assert!(m.iter().all(|v| *v < 1e-25));
        let x = [C64::new(1.0, 0.0); 64];
        assert!(matches!(welch(&x, 1.0, &Welch::new(Window::Hann, 128)), Err(Error::Shape(_))));
        assert!(matches!(welch(&x, 0.0, &Welch::new(Window::Hann, 32)), Err(Error::Config(_))));
        assert!(matches!(welch(&x, 1.0, &Welch { hop: 0, ..Welch::new(Window::Hann, 32) }), Err(Error::Config(_))));
        assert!(matches!(welch(&x, 1.0, &Welch::new(Window::Hann, 0)), Err(Error::Config(_))));
        assert!(matches!(csd(&x, &x[..32], 1.0, &Welch::new(Window::Hann, 16)), Err(Error::Shape(_))));
        assert_eq!("constant".parse::<Detrend>().unwrap(), Detrend::Mean);
        assert_eq!("one-sided".parse::<Sides>().unwrap(), Sides::One);
        assert!("cubic".parse::<Detrend>().is_err() && "three".parse::<Sides>().is_err());
    }

    #[test]
    fn the_coherence_of_a_noisy_copy_is_its_snr_and_of_independent_noises_its_bias() {
        let mut rng = Rng::new(7);
        let n = 1 << 15;
        let x = rng.complex_noise(n, 1.0);
        let w = rng.complex_noise(n, 1.0);
        // y = x + w: C = 1 / (1 + 1 / SNR) = 1/2 at every frequency
        let y: Vec<C64> = x.iter().zip(&w).map(|(a, b)| a + b).collect();
        let options = Welch::new(Window::Hann, 128);
        let (_, c) = coherence(&x, &y, 1.0, &options).unwrap();
        let mean = c.iter().sum::<f64>() / c.len() as f64;
        assert!((mean - 0.5).abs() < 0.02, "{mean}");
        // independent: about 1/K for K segments (511 here, overlapped)
        let (_, c0) = coherence(&x, &w, 1.0, &options).unwrap();
        let mean0 = c0.iter().sum::<f64>() / c0.len() as f64;
        assert!(mean0 < 0.01, "{mean0}");
    }
}
