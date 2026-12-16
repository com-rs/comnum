//! Spectral estimation (Welch's PSD, the averaged periodogram, the cross-spectrum and the
//! coherence with options), the windows and the adjacent-channel leakage ratio.

use crate::{CArr, FArr, IntoPy, carr, count, cvec, farr, fvec};
use comnum::dsp::spectrum::{Detrend, Sides, Welch};
use comnum::dsp::window::{self, Window};
use comnum::metrics::spectrum;
use pyo3::prelude::*;

/// The options of Welch's method from the keywords of `welch`, `csd` and `coherence`.
fn options(
    window: Option<&Bound<'_, PyAny>>,
    n: usize,
    hop: Option<usize>,
    detrend: &str,
    sides: &str,
) -> PyResult<Welch> {
    let taps = match window {
        None => Window::Hann.periodic(n),
        Some(w) => match w.extract::<String>() {
            Ok(name) => name.parse::<Window>().py()?.periodic(n),
            Err(_) => fvec(w)?,
        },
    };
    let mut w = Welch { window: taps, ..Welch::new(Window::Rectangular, n) };
    if let Some(h) = hop {
        w.hop = h;
    }
    w.detrend = detrend.parse::<Detrend>().py()?;
    w.sides = sides.parse::<Sides>().py()?;
    Ok(w)
}

/// Welch's estimate of the power spectral density with its options: the window, the
/// length of the segments, the hop between them, the trend removed from each segment
/// and the sides of the result.
///
/// With :math:`K` segments :math:`x_i` of :math:`N` samples every `hop` samples, each
/// detrended and weighted by the window :math:`w` ([1]_),
///
/// .. math::
///
///     \hat S_{xx}(f_m) = \frac{1}{K f_s U} \sum_i |X_i[m]|^2, \qquad
///     U = \sum_n w[n]^2, \qquad f_m = \frac{m f_s}{N}.
///
/// `sides="two"` returns the :math:`N` bins centred on zero (complex signals);
/// `sides="one"` the bins from DC to Nyquist, doubled but DC and Nyquist (real signals
/// only), so that the density still integrates to the power.
///
/// Args:
///     x (array_like): the signal.
///     fs (float): sampling rate (Hz).
///     window (str | array_like | None): the name of a window (`"hann"` by default,
///         `"hamming"`, `"blackman"`, `"blackmanharris"`, `"flattop"`, `"rectangular"`),
///         taken periodic over `n` samples, or the taps themselves (their number is
///         then the length of the segments).
///     n (int): length of a segment (ignored for taps).
///     hop (int | None): samples between the starts of two segments; half a segment
///         by default.
///     detrend (str): `"none"`, `"mean"` or `"linear"` (the least-squares line, real
///         and imaginary parts apart).
///     sides (str): `"two"` or `"one"`.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: the frequencies (Hz) and the density
///     (power per Hz).
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it), or
///         `sides="one"` on a signal with an imaginary part.
///
/// References:
///     .. [1] P. D. Welch, "The use of fast Fourier transform for the estimation of power
///        spectra," *IEEE Trans. Audio Electroacoust.*, 15(2), 70–73, 1967.
///
/// Examples:
///     >>> import comnum, numpy as np
///     >>> x = np.cos(2 * np.pi * 0.125 * np.arange(4096))
///     >>> f, s = comnum.welch(x, fs=1.0, window="flattop", n=256, sides="one")
///     >>> float(f[np.argmax(s)])
///     0.125
#[pyfunction]
#[pyo3(signature = (x, *, fs=1.0, window=None, n=256, hop=None, detrend="none", sides="two"))]
#[allow(clippy::too_many_arguments, reason = "the keywords of the options")]
fn welch<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    fs: f64,
    window: Option<&Bound<'py, PyAny>>,
    n: usize,
    hop: Option<usize>,
    detrend: &str,
    sides: &str,
) -> PyResult<(FArr<'py>, FArr<'py>)> {
    let v = cvec(x)?;
    let w = options(window, n, hop, detrend, sides)?;
    let (f, s) = py.detach(|| comnum::dsp::spectrum::welch(&v, fs, &w)).py()?;
    Ok((farr(py, f), farr(py, s)))
}

/// The cross-spectral density of two signals by Welch's method, with the options of
/// `welch`: :math:`\hat S_{xy}(f_m) = \frac{1}{K f_s U} \sum_i X_i[m]^* Y_i[m]`, the
/// density of :math:`\mathbb{E}[x^*(t) y(t + \tau)]` (the convention of SciPy).
///
/// Args:
///     x (array_like): the first signal.
///     y (array_like): the second signal, of the same length.
///     fs (float): sampling rate (Hz).
///     window (str | array_like | None): as `welch`.
///     n (int): length of a segment.
///     hop (int | None): samples between the starts of two segments.
///     detrend (str): `"none"`, `"mean"` or `"linear"`.
///     sides (str): `"two"` or `"one"`.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: the frequencies (Hz) and the cross-spectral
///     density (complex128).
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
#[pyfunction]
#[pyo3(signature = (x, y, *, fs=1.0, window=None, n=256, hop=None, detrend="none", sides="two"))]
#[allow(clippy::too_many_arguments, reason = "the keywords of the options")]
fn csd<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    fs: f64,
    window: Option<&Bound<'py, PyAny>>,
    n: usize,
    hop: Option<usize>,
    detrend: &str,
    sides: &str,
) -> PyResult<(FArr<'py>, CArr<'py>)> {
    let (a, b) = (cvec(x)?, cvec(y)?);
    let w = options(window, n, hop, detrend, sides)?;
    let (f, s) = py.detach(|| comnum::dsp::spectrum::csd(&a, &b, fs, &w)).py()?;
    Ok((farr(py, f), carr(py, s)))
}

/// The magnitude-squared coherence of two signals, with the options of `welch`:
///
/// .. math::
///
///     \hat C_{xy}(f) = \frac{|\hat S_{xy}(f)|^2}{\hat S_{xx}(f) \hat S_{yy}(f)} \in [0, 1],
///
/// 1 where `y` is a linear filter of `x`, :math:`1/(1 + 1/\mathrm{SNR}(f))` with an
/// independent noise, about :math:`1/K` for two independent signals (its bias, [1]_).
///
/// Args:
///     x (array_like): the first signal.
///     y (array_like): the second signal, of the same length.
///     fs (float): sampling rate (Hz).
///     window (str | array_like | None): as `welch`.
///     n (int): length of a segment.
///     hop (int | None): samples between the starts of two segments.
///     detrend (str): `"none"`, `"mean"` or `"linear"`.
///     sides (str): `"two"` or `"one"`.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: the frequencies (Hz) and the coherence.
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
///
/// References:
///     .. [1] G. C. Carter, "Coherence and time delay estimation," *Proc. IEEE*, 75(2),
///        236–255, 1987.
#[pyfunction]
#[pyo3(signature = (x, y, *, fs=1.0, window=None, n=256, hop=None, detrend="none", sides="two"))]
#[allow(clippy::too_many_arguments, reason = "the keywords of the options")]
fn coherence<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    fs: f64,
    window: Option<&Bound<'py, PyAny>>,
    n: usize,
    hop: Option<usize>,
    detrend: &str,
    sides: &str,
) -> PyResult<(FArr<'py>, FArr<'py>)> {
    let (a, b) = (cvec(x)?, cvec(y)?);
    let w = options(window, n, hop, detrend, sides)?;
    let (f, s) = py.detach(|| comnum::dsp::spectrum::coherence(&a, &b, fs, &w)).py()?;
    Ok((farr(py, f), farr(py, s)))
}

/// A cosine-sum window by name: rectangular, Hann, Hamming, Blackman, Blackman–Harris or
/// flat top.
///
/// The coefficients are those of Harris ([1]_, Table 1) and of SciPy,
///
/// .. math::
///
///     w[k] = \sum_{j} (-1)^j a_j \cos\frac{2\pi j k}{P}, \qquad k = 0, \dots, n - 1,
///
/// periodic (:math:`P = n`, spectral analysis) or symmetric (:math:`P = n - 1`, filter
/// design, as `numpy.hanning` and its kin).
///
/// Args:
///     name (str): `"rectangular"`, `"hann"`, `"hamming"`, `"blackman"`,
///         `"blackmanharris"` or `"flattop"` (case and `-`/`_` ignored).
///     n (int): length.
///     symmetric (bool): the symmetric form instead of the periodic one.
///
/// Returns:
///     numpy.ndarray: the window (float64).
///
/// Raises:
///     ValueError: for an unknown name or a negative length.
///
/// References:
///     .. [1] F. J. Harris, "On the use of windows for harmonic analysis with the discrete
///        Fourier transform," *Proc. IEEE*, 66(1), 51–83, 1978.
///
/// Examples:
///     >>> import comnum, numpy as np
///     >>> bool(np.allclose(comnum.cosine_window("hann", 8, symmetric=True), np.hanning(8)))
///     True
#[pyfunction]
#[pyo3(signature = (name, n, *, symmetric=false))]
fn cosine_window<'py>(py: Python<'py>, name: &str, n: i64, symmetric: bool) -> PyResult<FArr<'py>> {
    let w = name.parse::<Window>().py()?;
    let n = count(n, "n")?;
    Ok(farr(py, if symmetric { w.symmetric(n) } else { w.periodic(n) }))
}

/// A cosine-sum window of given coefficients, :math:`w[k] = \sum_j (-1)^j a_j
/// \cos(2\pi j k / P)`: the windows of a standard (a flat top of other coefficients).
///
/// Args:
///     a (array_like): the coefficients :math:`a_0, a_1, \dots`.
///     n (int): length.
///     period (float): the period :math:`P` (`n` for the periodic form, `n - 1` for the
///         symmetric one).
///
/// Returns:
///     numpy.ndarray: the window (float64).
///
/// Raises:
///     ValueError: for a negative length.
#[pyfunction]
fn cosine_sum<'py>(py: Python<'py>, a: &Bound<'py, PyAny>, n: i64, period: f64) -> PyResult<FArr<'py>> {
    Ok(farr(py, window::cosine_sum(&fvec(a)?, count(n, "n")?, period)))
}

/// The coherent gain of a window, :math:`\sum_n w[n] / N`: the factor by which it scales
/// the amplitude of a tone.
///
/// Args:
///     w (array_like): the window.
///
/// Returns:
///     float: the coherent gain.
///
/// Raises:
///     ValueError: for values that are not real numbers.
#[pyfunction]
fn coherent_gain(w: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(window::coherent_gain(&fvec(w)?))
}

/// The equivalent noise bandwidth of a window in bins, :math:`N \sum_n w[n]^2 / (\sum_n
/// w[n])^2`: the width of the rectangle that passes the same white noise as its main lobe
/// (1 for the rectangular window, 1.5 for Hann, 2 for Blackman–Harris, 3.77 for the flat
/// top).
///
/// Args:
///     w (array_like): the window.
///
/// Returns:
///     float: the bandwidth in bins.
///
/// Raises:
///     ValueError: for values that are not real numbers.
#[pyfunction]
fn enbw_bins(w: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(window::enbw_bins(&fvec(w)?))
}

/// Welch's power spectral density (periodic Hann window, 50 % overlap), centred.
///
/// The averaged periodogram of windowed segments of [1]_.
///
/// Args:
///     x (array_like): the signal.
///     fs (float): sampling rate (Hz).
///     nfft (int): length of a segment.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: the frequencies (Hz) and the density
///     (power per Hz), which integrates to the average power.
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
///
/// References:
///     .. [1] P. D. Welch, "The use of fast Fourier transform for the estimation of power
///        spectra," *IEEE Trans. Audio Electroacoust.*, 15(2), 70–73, 1967.
#[pyfunction]
#[pyo3(signature = (x, *, fs=1.0, nfft=1024))]
fn psd<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, fs: f64, nfft: usize) -> PyResult<(FArr<'py>, FArr<'py>)> {
    let v = cvec(x)?;
    let (f, s) = py.detach(|| spectrum::psd(&v, fs, nfft)).py()?;
    Ok((farr(py, f), farr(py, s)))
}

/// The averaged periodogram of non-overlapping segments of `nfft` samples (no window):
/// with `nfft` the block length of a cyclic signal (OFDM without prefix), it has no
/// leakage, and its out-of-band part is the regrowth of a nonlinearity.
///
/// Args:
///     x (array_like): the signal.
///     fs (float): sampling rate (Hz).
///     nfft (int): length of a segment.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: the frequencies (Hz) and the density
///     (power per Hz).
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
#[pyfunction]
#[pyo3(signature = (x, *, fs=1.0, nfft=1024))]
fn periodogram<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, fs: f64, nfft: usize) -> PyResult<(FArr<'py>, FArr<'py>)> {
    let v = cvec(x)?;
    let (f, s) = py.detach(|| spectrum::periodogram(&v, fs, nfft)).py()?;
    Ok((farr(py, f), farr(py, s)))
}

/// The adjacent channel leakage ratio (dB) of a density (`psd` or `periodogram`): power
/// in `[-B/2, B/2)` over the larger power of the channels of width `B` centred at
/// `±offset`,
///
/// .. math::
///
///     \mathrm{ACLR} = 10 \log_{10} \frac{P[-B/2, B/2)}{\max\left(P_{-\mathrm{offset}}, P_{+\mathrm{offset}}\right)},
///
/// with :math:`P` the power of the density in a band.
///
/// Args:
///     freqs (array_like): the frequencies of the density (Hz).
///     density (array_like): the density.
///     bandwidth_hz (float): the channel width `B` (Hz).
///     offset_hz (float): the offset of the adjacent channels (Hz).
///
/// Returns:
///     float: the ACLR (dB).
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
#[pyfunction]
fn aclr_db(freqs: &Bound<'_, PyAny>, density: &Bound<'_, PyAny>, bandwidth_hz: f64, offset_hz: f64) -> PyResult<f64> {
    spectrum::aclr_db(&fvec(freqs)?, &fvec(density)?, bandwidth_hz, offset_hz).py()
}

/// Register the bindings of this module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(psd, m)?)?;
    m.add_function(wrap_pyfunction!(periodogram, m)?)?;
    m.add_function(wrap_pyfunction!(welch, m)?)?;
    m.add_function(wrap_pyfunction!(csd, m)?)?;
    m.add_function(wrap_pyfunction!(coherence, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_window, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_sum, m)?)?;
    m.add_function(wrap_pyfunction!(coherent_gain, m)?)?;
    m.add_function(wrap_pyfunction!(enbw_bins, m)?)?;
    m.add_function(wrap_pyfunction!(aclr_db, m)?)?;
    Ok(())
}
