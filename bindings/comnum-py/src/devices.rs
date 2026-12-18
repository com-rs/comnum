//! Noise sources and optoelectronic devices: AWGN, phase noise, lasers, modulators,
//! photodiodes, the 90° hybrid and the coherent receiver.

use crate::rng::PyRng;
use crate::{CArr, FArr, IntoPy, carr, count, cvec, farr, fvec, py_bool};
use comnum::channel::awgn as awgn_ch;
use comnum::dsp::filter::LowPass;
use comnum::hardware::optical::{
    self as devices, DirectlyModulatedLaser, Iqm, Laser, Mzm, Photodiode, Soa, SoaMaterial, SoaStart, WidebandSoa,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Add circular complex Gaussian noise for an SNR of `snr_db` within the bandwidth
/// `bandwidth` of a signal sampled at `fs` (OptiCommPy `awgn`).
///
/// The model [1]_ is
///
/// .. math::
///
///     y[k] = x[k] + n[k], \qquad n[k] \sim \mathcal{CN}(0, \sigma^2), \qquad
///     \sigma^2 = \frac{f_s}{B} \, \frac{P_x}{\mathrm{SNR}},
///
/// with :math:`P_x` the power of the signal: ``power`` when given, else the mean power
/// measured on `x` (OptiCommPy's convention). The ``awgn`` block of a chain uses the
/// expected power of the signal (1 after ``pulse_shape`` of unit-energy symbols): give
/// ``power`` to draw the noise of the block.
///
/// Args:
///     x (array_like): the signal.
///     snr_db (float): the SNR (dB).
///     rng (Rng): the generator.
///     fs (float): sampling rate (Hz).
///     bandwidth_hz (float): the bandwidth :math:`B` of the SNR (Hz); with the default
///         `fs = 1`, `bandwidth_hz = 1`, the SNR is per sample.
///     power (float, optional): the power :math:`P_x` the SNR refers to (default: the
///         mean power of `x`).
///
/// Returns:
///     numpy.ndarray: the noisy signal (complex128).
///
/// Raises:
///     ValueError: for an input that is not an array of numbers of the expected shape.
///
/// References:
///     .. [1] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed.,
///        McGraw-Hill, 2008.
///
/// Examples:
///     >>> import comnum, numpy as np
///     >>> x = np.ones(100_000, dtype=complex)
///     >>> y = comnum.awgn(x, 10.0, comnum.Rng(1))
///     >>> round(comnum.snr_db(y, x))
///     10
#[pyfunction]
#[pyo3(signature = (x, snr_db, rng, *, fs = 1.0, bandwidth_hz = 1.0, power = None))]
fn awgn<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    snr_db: f64,
    mut rng: PyRefMut<'py, PyRng>,
    fs: f64,
    bandwidth_hz: f64,
    power: Option<f64>,
) -> PyResult<CArr<'py>> {
    let x = cvec(x)?;
    let y = match power {
        Some(p) => {
            if !(p.is_finite() && p > 0.0) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("power must be positive, got {p}")));
            }
            let mut y = x;
            awgn_ch::add_noise(&mut y, awgn_ch::snr_noise_variance(p, snr_db, fs, bandwidth_hz), &mut rng.inner);
            y
        }
        None => awgn_ch::awgn(&x, snr_db, fs, bandwidth_hz, &mut rng.inner),
    };
    Ok(carr(py, y))
}

/// Add noise for an :math:`E_b/N_0` of `ebn0_db`, for :math:`b` bits per symbol at
/// :math:`\mathrm{sps}` samples per symbol.
///
/// The model [1]_ is
///
/// .. math::
///
///     y[k] = x[k] + n[k], \qquad n[k] \sim \mathcal{CN}(0, \sigma^2), \qquad
///     \sigma^2 = \frac{P_x \cdot \mathrm{sps}}{b \cdot E_b/N_0},
///
/// with :math:`P_x` the power of the signal: ``power`` when given, its expected power
/// (1 for the points of a normalised constellation), else the mean power measured on
/// `x` (OptiCommPy's convention). Measured on a short vector, the power follows the
/// symbols drawn and the noise with it: with 16 symbols of 16-QAM at 10 dB the BER is
/// 7 % above the exact one; give ``power`` for short vectors. The blocks of a chain
/// (``AwgnEbn0``) use the expected power.
///
/// Args:
///     x (array_like): the signal.
///     ebn0_db (float): :math:`E_b/N_0` (dB).
///     bits_per_symbol (float): information bits per symbol :math:`b` (fractional for a
///         coded or shaped signal).
///     rng (Rng): the generator.
///     sps (float): samples per symbol.
///     power (float, optional): the power :math:`P_x` the noise refers to (default: the
///         mean power of `x`).
///
/// Returns:
///     numpy.ndarray: the noisy signal (complex128).
///
/// Raises:
///     ValueError: for an input that is not an array of numbers of the expected shape.
///
/// References:
///     .. [1] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed.,
///        McGraw-Hill, 2008.
///
/// Examples:
///     >>> import comnum
///     >>> c = comnum.Constellation("qam", 4).normalized()
///     >>> b = comnum.bits(2 * 50_000, comnum.Rng(1))
///     >>> y = comnum.awgn_ebn0(c.map_bits(b), 6.0, 2, comnum.Rng(2))
///     >>> abs(comnum.ber(c.demap_bits(y), b) / comnum.theory_ber(4, 6.0) - 1) < 0.15
///     True
#[pyfunction]
#[pyo3(signature = (x, ebn0_db, bits_per_symbol, rng, *, sps = 1.0, power = None))]
fn awgn_ebn0<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    ebn0_db: f64,
    bits_per_symbol: f64,
    mut rng: PyRefMut<'py, PyRng>,
    sps: f64,
    power: Option<f64>,
) -> PyResult<CArr<'py>> {
    let x = cvec(x)?;
    let y = match power {
        Some(p) => {
            if !(p.is_finite() && p > 0.0) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("power must be positive, got {p}")));
            }
            let mut y = x;
            awgn_ch::add_noise(&mut y, awgn_ch::ebn0_noise_variance(p, ebn0_db, bits_per_symbol, sps), &mut rng.inner);
            y
        }
        None => awgn_ch::awgn_ebn0(&x, ebn0_db, bits_per_symbol, sps, &mut rng.inner),
    };
    Ok(carr(py, y))
}

/// The samples of a receiver whose sampling clock is off by ``ppm`` parts per million.
///
/// Sample :math:`m` is taken at the instant :math:`m (1 + \zeta)` of ``x`` ([1]_,
/// eqs. (12)-(13)):
///
/// .. math::
///
///     y[m] = x\big(m (1 + \zeta)\big), \qquad \zeta = 10^{-6}\, \mathrm{ppm},
///
/// interpolated by the cubic Lagrange kernel, zero beyond the end.
///
/// Args:
///     x (array_like): the samples (complex).
///     ppm (float): the offset of the sampling period, positive for a slower clock.
///
/// Returns:
///     numpy.ndarray: as many samples as ``x`` (complex128).
///
/// Raises:
///     ValueError: for an input that is not an array of numbers.
///
/// References:
///     .. [1] M. Speth, S. A. Fechtel, G. Fock and H. Meyr, "Optimum receiver design for
///        wireless broad-band systems using OFDM — Part I," *IEEE Trans. Commun.*,
///        47(11), 1668–1677, 1999.
#[pyfunction]
fn clock_offset<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, ppm: f64) -> PyResult<CArr<'py>> {
    Ok(carr(py, comnum::hardware::oscillator::sampling_offset(&cvec(x)?, ppm * 1e-6)))
}

/// Wiener phase noise of a laser: a random walk starting at 0 whose increments have
/// the variance :math:`2\pi \Delta\nu / f_s`:
///
/// .. math::
///
///     \phi_{n+1} = \phi_n + \Delta_n, \qquad \Delta_n \sim \mathcal{N}(0, 2\pi \Delta\nu / f_s),
///     \qquad \phi_0 = 0.
///
/// Args:
///     linewidth_hz (float): the linewidth :math:`\Delta\nu` (Hz).
///     n (int): number of samples.
///     fs (float): sampling rate (Hz).
///     rng (Rng): the generator.
///
/// Returns:
///     numpy.ndarray: the phase of every sample (rad).
///
/// Raises:
///     ValueError: for an invalid parameter (the message names it).
#[pyfunction]
fn phase_noise<'py>(
    py: Python<'py>,
    linewidth_hz: f64,
    n: i64,
    fs: f64,
    mut rng: PyRefMut<'py, PyRng>,
) -> PyResult<FArr<'py>> {
    let n = count(n, "n")?;
    Ok(farr(py, comnum::hardware::oscillator::phase_noise(linewidth_hz, n, 1.0 / fs, &mut rng.inner).py()?))
}

/// The field of a laser: power, Wiener phase noise, relative intensity noise and
/// frequency offset (OptiCommPy `basicLaserModel`).
///
/// Sample :math:`k` of the field is
///
/// .. math::
///
///     E[k] = \sqrt{P (1 + r_k)}\, e^{j(\phi_k + 2\pi \Delta f k / f_s)},
///
/// with :math:`\phi_k` the Wiener phase of the linewidth (`phase_noise`), :math:`\Delta f`
/// the frequency offset and :math:`r_k \sim \mathcal{N}(0, \mathrm{rin\_var})` the relative
/// intensity noise, clipped at -1.
///
/// Args:
///     n (int): number of samples.
///     fs (float): sampling rate (Hz).
///     rng (Rng): the generator.
///     power_dbm (float): output power (dBm).
///     linewidth_hz (float): linewidth (Hz).
///     rin_var (float): variance of the relative intensity noise.
///     freq_shift_hz (float): frequency offset (Hz).
///
/// Returns:
///     numpy.ndarray: `n` samples of the field (√W, complex128).
///
/// Raises:
///     ValueError: for a negative count.
#[pyfunction]
#[pyo3(signature = (
    n,
    fs,
    rng,
    *,
    power_dbm = Laser::default().power_dbm,
    linewidth_hz = Laser::default().linewidth_hz,
    rin_var = Laser::default().rin_var,
    freq_shift_hz = Laser::default().freq_shift_hz,
))]
#[allow(clippy::too_many_arguments, reason = "the fields of the laser, by keyword")]
fn laser<'py>(
    py: Python<'py>,
    n: i64,
    fs: f64,
    mut rng: PyRefMut<'py, PyRng>,
    power_dbm: f64,
    linewidth_hz: f64,
    rin_var: f64,
    freq_shift_hz: f64,
) -> PyResult<CArr<'py>> {
    let n = count(n, "n")?;
    Ok(carr(py, Laser { power_dbm, linewidth_hz, rin_var, freq_shift_hz }.field(n, fs, &mut rng.inner).py()?))
}

/// Phase modulator (OptiCommPy `pm`).
///
/// The output field is
///
/// .. math::
///
///     E_{\mathrm{out}} = E\, e^{j\pi u/V_\pi}.
///
/// Args:
///     e (array_like): the optical field (√W).
///     u (array_like): the driving voltage (V), one value per sample.
///     vpi (float): the half-wave voltage :math:`V_\pi` (V).
///
/// Returns:
///     numpy.ndarray: the modulated field (complex128).
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
#[pyfunction]
#[pyo3(signature = (e, u, *, vpi = 2.0))]
fn phase_modulator<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    vpi: f64,
) -> PyResult<CArr<'py>> {
    Ok(carr(py, devices::phase_modulator(&cvec(e)?, &fvec(u)?, vpi).py()?))
}

/// Push-pull Mach–Zehnder modulator (OptiCommPy `mzm`):
///
/// .. math::
///
///     E_{\mathrm{out}} = E \left[ c_I \cos\theta + j c_Q \sin\theta \right], \qquad
///     \theta = \frac{\pi (u + V_b)}{2 V_\pi},
///
/// with the arm coefficients of the extinction ratio,
/// :math:`c_{I,Q} = (\sqrt{1+\gamma} \pm \sqrt{1-\gamma})/2`,
/// :math:`\gamma = 2\sqrt{\mathrm{ER}}/(\mathrm{ER}+1)` (ER linear; :math:`\cos\theta` for
/// an infinite one); the bias :math:`-V_\pi` is the null (carrier suppression), :math:`-V_\pi/2` the
/// quadrature point.
///
/// Args:
///     e (array_like): the optical field (√W).
///     u (array_like): the driving voltage (V), one value per sample.
///     vpi (float): the half-wave voltage :math:`V_\pi` (V).
///     vb (float): the bias voltage :math:`V_b` (V).
///     er_db (float): the extinction ratio (dB).
///
/// Returns:
///     numpy.ndarray: the modulated field (complex128).
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
#[pyfunction]
#[pyo3(signature = (e, u, *, vpi = Mzm::default().vpi, vb = Mzm::default().vb, er_db = Mzm::default().er_db))]
fn mzm<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    vpi: f64,
    vb: f64,
    er_db: f64,
) -> PyResult<CArr<'py>> {
    Ok(carr(py, Mzm { vpi, vb, er_db }.modulate(&cvec(e)?, &fvec(u)?).py()?))
}

/// IQ modulator (OptiCommPy `iqm`): two MZMs driven by :math:`\operatorname{Re} u` and
/// :math:`\operatorname{Im} u` on the halves of the field and recombined with the phase
/// :math:`\pi V_\varphi/V_\pi`.
///
/// Args:
///     e (array_like): the optical field (√W).
///     u (array_like): the complex driving signal (V), one value per sample.
///     vpi (float): the half-wave voltage :math:`V_\pi` of both MZMs (V).
///     vb_i (float): the bias of the in-phase MZM (V).
///     vb_q (float): the bias of the quadrature MZM (V).
///     vphi (float): the voltage of the phase shifter :math:`V_\varphi` (V).
///     er_i_db (float): the extinction ratio of the in-phase MZM (dB).
///     er_q_db (float): the extinction ratio of the quadrature MZM (dB).
///
/// Returns:
///     numpy.ndarray: the modulated field (complex128).
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
#[pyfunction]
#[pyo3(signature = (
    e,
    u,
    *,
    vpi = Iqm::default().vpi,
    vb_i = Iqm::default().vb_i,
    vb_q = Iqm::default().vb_q,
    vphi = Iqm::default().vphi,
    er_i_db = Iqm::default().er_i_db,
    er_q_db = Iqm::default().er_q_db,
))]
#[allow(clippy::too_many_arguments, reason = "the fields of the modulator, by keyword")]
fn iqm<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    vpi: f64,
    vb_i: f64,
    vb_q: f64,
    vphi: f64,
    er_i_db: f64,
    er_q_db: f64,
) -> PyResult<CArr<'py>> {
    let m = Iqm { vpi, vb_i, vb_q, vphi, er_i_db, er_q_db };
    Ok(carr(py, m.modulate(&cvec(e)?, &cvec(u)?).py()?))
}

/// A photodiode (OptiCommPy `photodiode`, with an avalanche gain): responsivity, shot
/// noise, thermal noise, and a low-pass FIR of bandwidth :math:`B`.
///
/// The photocurrent and the variances of the noises are, with the avalanche gain
/// :math:`M` (1 for a p-i-n) and its excess noise factor :math:`F_A(M)`
/// (:func:`excess_noise_factor`, [1]_, eq. (4.4.17)),
///
/// .. math::
///
///     I = M R |E|^2, \qquad \sigma^2_{\mathrm{shot}} = 2 q M^2 F_A (R|E|^2 + I_d) B, \qquad
///     \sigma^2_{\mathrm{th}} = \frac{4 k_B T B}{R_L}.
///
/// Every attribute is readable and writable; `ideal=True` gives :math:`M R|E|^2` without
/// noise nor filter.
///
/// Args:
///     responsivity (float): responsivity (A/W) before the avalanche gain.
///     apd_gain (float): the avalanche gain :math:`M` (1 for a p-i-n photodiode).
///     ionization_ratio (float): the ionisation-coefficient ratio :math:`k_A` of the APD.
///     temperature_k (float): temperature (K).
///     dark_current_a (float): dark current (A).
///     load_ohm (float): load resistance (Ω).
///     bandwidth_hz (float): electrical bandwidth :math:`B` (Hz).
///     n_taps (int): taps of the bandwidth-limiting filter (made odd).
///     filter_kind (str): the filter, `"rect"` or `"gauss"` (see `low_pass_fir`).
///     shot_noise (bool): add shot noise.
///     thermal_noise (bool): add thermal noise.
///     bandwidth_limitation (bool): filter to the bandwidth.
///     ideal (bool): ideal square-law detection (overrides the three flags above).
///
/// Raises:
///     ValueError: for an invalid parameter (the message names it).
///
/// References:
///     .. [1] G. P. Agrawal, *Fiber-Optic Communication Systems*, 3rd ed., Wiley, 2002.
#[pyclass(name = "Photodiode", module = "comnum")]
#[derive(Clone)]
pub struct PyPhotodiode {
    inner: Photodiode,
}

wrapper_methods! {
    PyPhotodiode {
        /// float: Responsivity (A/W) before the avalanche gain (read and write).
        responsivity / set_responsivity: f64,
        /// float: Avalanche gain :math:`M` (1 for a p-i-n) (read and write).
        apd_gain / set_apd_gain: f64,
        /// float: Ionisation-coefficient ratio :math:`k_A` of the APD (read and write).
        ionization_ratio / set_ionization_ratio: f64,
        /// float: Temperature (K) (read and write).
        temperature_k / set_temperature_k: f64,
        /// float: Dark current (A) (read and write).
        dark_current_a / set_dark_current_a: f64,
        /// float: Load resistance (Ω) (read and write).
        load_ohm / set_load_ohm: f64,
        /// float: Electrical bandwidth :math:`B` (Hz) (read and write).
        bandwidth_hz / set_bandwidth_hz: f64,
        /// int: Taps of the bandwidth-limiting filter (made odd) (read and write).
        n_taps / set_n_taps: usize,
        /// bool: Add shot noise (read and write).
        shot_noise / set_shot_noise: bool,
        /// bool: Add thermal noise (read and write).
        thermal_noise / set_thermal_noise: bool,
        /// bool: Filter to the bandwidth (read and write).
        bandwidth_limitation / set_bandwidth_limitation: bool,
        /// bool: Ideal square-law detection (overrides the three flags above) (read and write).
        ideal / set_ideal: bool,
    }

    #[new]
    #[pyo3(signature = (
        *,
        responsivity = Photodiode::default().responsivity,
        apd_gain = Photodiode::default().apd_gain,
        ionization_ratio = Photodiode::default().ionization_ratio,
        temperature_k = Photodiode::default().temperature_k,
        dark_current_a = Photodiode::default().dark_current_a,
        load_ohm = Photodiode::default().load_ohm,
        bandwidth_hz = Photodiode::default().bandwidth_hz,
        n_taps = Photodiode::default().n_taps,
        filter_kind = Photodiode::default().filter.name(),
        shot_noise = Photodiode::default().shot_noise,
        thermal_noise = Photodiode::default().thermal_noise,
        bandwidth_limitation = Photodiode::default().bandwidth_limitation,
        ideal = Photodiode::default().ideal,
    ))]
    #[allow(clippy::too_many_arguments, reason = "one keyword argument per field of the photodiode")]
    fn new(
        responsivity: f64,
        apd_gain: f64,
        ionization_ratio: f64,
        temperature_k: f64,
        dark_current_a: f64,
        load_ohm: f64,
        bandwidth_hz: f64,
        n_taps: usize,
        filter_kind: &str,
        shot_noise: bool,
        thermal_noise: bool,
        bandwidth_limitation: bool,
        ideal: bool,
    ) -> PyResult<Self> {
        Ok(PyPhotodiode {
            inner: Photodiode {
                responsivity,
                apd_gain,
                ionization_ratio,
                temperature_k,
                dark_current_a,
                load_ohm,
                bandwidth_hz,
                n_taps,
                filter: filter_kind.parse().py()?,
                shot_noise,
                thermal_noise,
                bandwidth_limitation,
                ideal,
            },
        })
    }

    /// The photodiode of a data sheet: its load resistance set by the noise-equivalent
    /// power, :math:`R_L = 4 k_B T / (R\,\mathrm{NEP})^2`, so that its thermal noise over
    /// the bandwidth is :math:`(R\,\mathrm{NEP})^2 B`; no dark current, no avalanche
    /// gain, at 25 °C.
    ///
    /// Args:
    ///     responsivity (float): responsivity :math:`R` (A/W).
    ///     nep_w_per_sqrt_hz (float): the noise-equivalent power (W/√Hz).
    ///     bandwidth_hz (float): electrical bandwidth :math:`B` (Hz).
    ///
    /// Returns:
    ///     Photodiode: the photodiode.
    ///
    /// Raises:
    ///     ValueError: unless the three values are finite and positive.
    ///
    /// Examples:
    ///     >>> import comnum
    ///     >>> pd = comnum.Photodiode.of_nep(0.9, 2.5e-12, 100e6)
    ///     >>> pd.dark_current_a
    ///     0.0
    #[staticmethod]
    fn of_nep(responsivity: f64, nep_w_per_sqrt_hz: f64, bandwidth_hz: f64) -> PyResult<Self> {
        Ok(PyPhotodiode { inner: Photodiode::of_nep(responsivity, nep_w_per_sqrt_hz, bandwidth_hz).py()? })
    }

    /// str: The filter, `"rect"` or `"gauss"` (read and write; a name is checked when
    /// it is assigned).
    #[getter]
    fn filter_kind(&self) -> &'static str {
        self.inner.filter.name()
    }

    #[setter]
    fn set_filter_kind(&mut self, value: &str) -> PyResult<()> {
        self.inner.filter = value.parse::<LowPass>().py()?;
        Ok(())
    }

    /// Photocurrent of an optical field (one polarisation).
    ///
    /// Args:
    ///     e (array_like): the field (√W).
    ///     fs (float): sampling rate (Hz).
    ///     rng (Rng): the generator of the noises.
    ///
    /// Returns:
    ///     numpy.ndarray: the photocurrent (A, float64).
    ///
    /// Raises:
    ///     ValueError: if the detector is not ideal and :math:`f_s < 2B`.
    fn detect<'py>(
        &self,
        py: Python<'py>,
        e: &Bound<'py, PyAny>,
        fs: f64,
        mut rng: PyRefMut<'py, PyRng>,
    ) -> PyResult<FArr<'py>> {
        Ok(farr(py, self.inner.detect(&cvec(e)?, fs, &mut rng.inner).py()?))
    }

    /// Photocurrent of an optical power.
    ///
    /// Args:
    ///     p (array_like): the optical power of every sample (W).
    ///     fs (float): sampling rate (Hz).
    ///     rng (Rng): the generator of the noises.
    ///
    /// Returns:
    ///     numpy.ndarray: the photocurrent (A, float64).
    ///
    /// Raises:
    ///     ValueError: for an invalid parameter or input (the message names it).
    fn detect_power<'py>(
        &self,
        py: Python<'py>,
        p: &Bound<'py, PyAny>,
        fs: f64,
        mut rng: PyRefMut<'py, PyRng>,
    ) -> PyResult<FArr<'py>> {
        Ok(farr(py, self.inner.detect_power(&fvec(p)?, fs, &mut rng.inner).py()?))
    }

    fn __repr__(&self) -> String {
        let d = &self.inner;
        format!(
            "comnum.Photodiode(responsivity={}, apd_gain={}, ionization_ratio={}, temperature_k={}, dark_current_a={:e}, \
             load_ohm={}, bandwidth_hz={:e}, n_taps={}, filter_kind='{}', shot_noise={}, thermal_noise={}, \
             bandwidth_limitation={}, ideal={})",
            d.responsivity,
            d.apd_gain,
            d.ionization_ratio,
            d.temperature_k,
            d.dark_current_a,
            d.load_ohm,
            d.bandwidth_hz,
            d.n_taps,
            d.filter.name(),
            py_bool(d.shot_noise),
            py_bool(d.thermal_noise),
            py_bool(d.bandwidth_limitation),
            py_bool(d.ideal)
        )
    }

    fn __getnewargs_ex__<'py>(&self, py: Python<'py>) -> PyResult<((), Bound<'py, PyDict>)> {
        let d = &self.inner;
        let kw = PyDict::new(py);
        kw.set_item("responsivity", d.responsivity)?;
        kw.set_item("apd_gain", d.apd_gain)?;
        kw.set_item("ionization_ratio", d.ionization_ratio)?;
        kw.set_item("temperature_k", d.temperature_k)?;
        kw.set_item("dark_current_a", d.dark_current_a)?;
        kw.set_item("load_ohm", d.load_ohm)?;
        kw.set_item("bandwidth_hz", d.bandwidth_hz)?;
        kw.set_item("n_taps", d.n_taps)?;
        kw.set_item("filter_kind", d.filter.name())?;
        kw.set_item("shot_noise", d.shot_noise)?;
        kw.set_item("thermal_noise", d.thermal_noise)?;
        kw.set_item("bandwidth_limitation", d.bandwidth_limitation)?;
        kw.set_item("ideal", d.ideal)?;
        Ok(((), kw))
    }
}

/// A directly modulated semiconductor laser: the field of a power waveform with the
/// frequency chirp of the carrier-induced index change. After [1]_, Sec. 3.5.3, eqs. (3.5.16)
/// and (3.5.25); the adiabatic term after [2]_.
///
/// The chirp is the sum of a transient term, the logarithmic derivative of the power,
/// and an adiabatic term proportional to it,
///
/// .. math::
///
///     \delta\nu(t) = \frac{\beta_c}{4\pi}\left[\frac{d}{dt}\ln P(t) + \kappa P(t)\right],
///
/// and the field :math:`E = \sqrt{P}\, e^{j\phi}` carries :math:`\phi = -2\pi\int
/// \delta\nu\, dt`, the convention of the fibre models of comnum (where a frequency
/// increase is a decreasing phase, as in Agrawal's :math:`e^{-i\omega_0 t}`): a Gaussian
/// power pulse becomes the chirped Gaussian of chirp parameter :math:`C = -\beta_c`
/// (:func:`gaussian_broadening_factor`), which broadens from the start on standard
/// fibre. The modulation bandwidth is a Gaussian low-pass on the power (0 for none);
/// the relaxation oscillations are not modelled. The power must stay positive (a finite
/// extinction ratio).
///
/// Args:
///     linewidth_enhancement (float): :math:`\beta_c` (4 to 8 for InGaAsP lasers; 0 for
///         no chirp).
///     adiabatic_chirp_hz_w (float): :math:`\kappa` (Hz/W), 0 for the transient chirp alone.
///     bandwidth_hz (float): the 3 dB modulation bandwidth (Hz), 0 for none.
///     n_taps (int): taps of the low-pass filter (made odd).
///
/// Raises:
///     ValueError: for an invalid parameter (the message names it), when a method is
///         called.
///
/// References:
///     .. [1] G. P. Agrawal, *Fiber-Optic Communication Systems*, 3rd ed., Wiley, 2002.
///     .. [2] T. L. Koch, J. E. Bowers, "Nature of wavelength chirping in directly
///        modulated semiconductor lasers," *Electron. Lett.* 20(25–26), 1038–1040, 1984.
///
/// Examples:
///     >>> import comnum, numpy as np
///     >>> dml = comnum.DirectlyModulatedLaser(linewidth_enhancement=5.0)
///     >>> t = (np.arange(400) - 200) / 1e12
///     >>> p = 1e-3 * np.exp(-(t / 50e-12) ** 2) + 1e-6
///     >>> chirp = dml.chirp_hz(p, 1e12)
///     >>> round(float(chirp[150] / (-5.0 / (2 * np.pi) * t[150] / 50e-12**2)), 2)
///     1.0
#[pyclass(name = "DirectlyModulatedLaser", module = "comnum")]
#[derive(Clone)]
pub struct PyDml {
    inner: DirectlyModulatedLaser,
}

wrapper_methods! {
    PyDml {
        /// float: Linewidth enhancement factor :math:`\beta_c` (read and write).
        linewidth_enhancement / set_linewidth_enhancement: f64,
        /// float: Adiabatic chirp coefficient :math:`\kappa` (Hz/W) (read and write).
        adiabatic_chirp_hz_w / set_adiabatic_chirp_hz_w: f64,
        /// float: 3 dB modulation bandwidth (Hz), 0 for none (read and write).
        bandwidth_hz / set_bandwidth_hz: f64,
        /// int: Taps of the low-pass filter (made odd) (read and write).
        n_taps / set_n_taps: usize,
    }

    #[new]
    #[pyo3(signature = (
        *,
        linewidth_enhancement = DirectlyModulatedLaser::default().linewidth_enhancement,
        adiabatic_chirp_hz_w = DirectlyModulatedLaser::default().adiabatic_chirp_hz_w,
        bandwidth_hz = DirectlyModulatedLaser::default().bandwidth_hz,
        n_taps = DirectlyModulatedLaser::default().n_taps,
    ))]
    fn new(linewidth_enhancement: f64, adiabatic_chirp_hz_w: f64, bandwidth_hz: f64, n_taps: usize) -> Self {
        PyDml { inner: DirectlyModulatedLaser { linewidth_enhancement, adiabatic_chirp_hz_w, bandwidth_hz, n_taps } }
    }

    /// The power the laser emits for a drive: the low-pass of its modulation bandwidth.
    ///
    /// Args:
    ///     power_w (array_like): the drive power (W per sample).
    ///     fs (float): the sampling rate (Hz).
    ///
    /// Returns:
    ///     numpy.ndarray: the emitted power (W).
    ///
    /// Raises:
    ///     ValueError: for an invalid parameter or a sampling rate below twice the bandwidth.
    fn emitted_power<'py>(&self, py: Python<'py>, power_w: &Bound<'py, PyAny>, fs: f64) -> PyResult<FArr<'py>> {
        Ok(farr(py, self.inner.emitted_power(&fvec(power_w)?, fs).py()?))
    }

    /// The frequency chirp :math:`\delta\nu` (Hz) of every sample of the emitted power.
    ///
    /// Args:
    ///     power_w (array_like): the drive power (W per sample), positive everywhere.
    ///     fs (float): the sampling rate (Hz).
    ///
    /// Returns:
    ///     numpy.ndarray: the chirp (Hz).
    ///
    /// Raises:
    ///     ValueError: as :meth:`emitted_power`, or a power that is not positive everywhere.
    fn chirp_hz<'py>(&self, py: Python<'py>, power_w: &Bound<'py, PyAny>, fs: f64) -> PyResult<FArr<'py>> {
        Ok(farr(py, self.inner.chirp_hz(&fvec(power_w)?, fs).py()?))
    }

    /// The field :math:`\sqrt{P}\, e^{j\phi}` (√W per sample) of a drive.
    ///
    /// Args:
    ///     power_w (array_like): the drive power (W per sample), positive everywhere.
    ///     fs (float): the sampling rate (Hz).
    ///
    /// Returns:
    ///     numpy.ndarray: the field (complex128).
    ///
    /// Raises:
    ///     ValueError: as :meth:`chirp_hz`.
    fn field<'py>(&self, py: Python<'py>, power_w: &Bound<'py, PyAny>, fs: f64) -> PyResult<CArr<'py>> {
        Ok(carr(py, self.inner.field(&fvec(power_w)?, fs).py()?))
    }

    fn __repr__(&self) -> String {
        let d = &self.inner;
        format!(
            "comnum.DirectlyModulatedLaser(linewidth_enhancement={}, adiabatic_chirp_hz_w={:e}, bandwidth_hz={:e}, n_taps={})",
            d.linewidth_enhancement, d.adiabatic_chirp_hz_w, d.bandwidth_hz, d.n_taps
        )
    }

    fn __getnewargs_ex__<'py>(&self, py: Python<'py>) -> PyResult<((), Bound<'py, PyDict>)> {
        let d = &self.inner;
        let kw = PyDict::new(py);
        kw.set_item("linewidth_enhancement", d.linewidth_enhancement)?;
        kw.set_item("adiabatic_chirp_hz_w", d.adiabatic_chirp_hz_w)?;
        kw.set_item("bandwidth_hz", d.bandwidth_hz)?;
        kw.set_item("n_taps", d.n_taps)?;
        Ok(((), kw))
    }
}

/// A semiconductor optical amplifier (SOA): the lumped gain dynamics of Agrawal and
/// Olsson, with the internal loss of Ó Dúill and Barry.
///
/// The integrated gain :math:`h(t)` recovers in the carrier lifetime :math:`\tau_c` and is
/// depleted by the input power :math:`P_{\mathrm{in}} = |E_{\mathrm{in}}|^2` ([1]_, eq. (7);
/// [2]_, eq. (7); [3]_, eq. (4)):
///
/// .. math::
///
///     \frac{dh}{dt} = \frac{h_0 - h}{\tau_c} -
///     \frac{h}{h - a}\left(e^{h - a} - 1\right)\frac{P_{\mathrm{in}}(t)}{\tau_c P_{\mathrm{sat}}},
///     \qquad
///     E_{\mathrm{out}} = E_{\mathrm{in}}\exp\left\{\tfrac{1}{2}\left(-a + (1 - j\alpha_H)\,h\right)\right\},
///
/// with :math:`a` the internal loss (0: the equation of Agrawal and Olsson, exact whatever
/// the gain profile) and :math:`G_0 = e^{h_0 - a}` the small-signal gain. The gain
/// modulates the phase by :math:`-\alpha_H h/2` (the chirp). Integrated by the fourth-order
/// Runge–Kutta method between the samples from the static gain of the mean input power.
/// Not modelled: the ASE, the gain spectrum, the intraband effects.
///
/// Args:
///     gain_db (float): small-signal gain :math:`G_0` (dB), net of the internal loss.
///     p_sat_dbm (float): saturation power :math:`P_{\mathrm{sat}}` (dBm).
///     carrier_lifetime_s (float): carrier lifetime :math:`\tau_c` (s).
///     linewidth_enhancement (float): Henry factor :math:`\alpha_H` (0 for no chirp).
///     internal_loss_db (float): internal loss :math:`a` (dB), 0 for Agrawal and Olsson.
///
/// Raises:
///     ValueError: for an invalid parameter (the message names it), when a method is
///         called.
///
/// References:
///     .. [1] A. Ghazisaeidi, "Theory of coherent WDM systems using in-line semiconductor
///        optical amplifiers," *J. Lightwave Technol.* 37(17), 4188–4200, 2019.
///     .. [2] S. P. Ó Dúill, L. P. Barry, "Improved reduced models for single-pass and
///        reflective semiconductor optical amplifiers," *Opt. Commun.* 334, 170–173, 2015.
///     .. [3] H. Hafermann, "Wideband Gaussian noise model of nonlinear distortions from
///        semiconductor optical amplifiers," *J. Lightwave Technol.* 44(6), 2060–2075, 2026.
///
/// Examples:
///     >>> import comnum, numpy as np
///     >>> soa = comnum.Soa()   # G0 = 10 dB, Psat = 24 dBm, tau_c = 100 ps, alpha_H = 5
///     >>> p_out = comnum.dbm2w(24.0)
///     >>> g = soa.gain_at_output_power(p_out)
///     >>> round(float(comnum.lin2db(g)), 2)
///     6.61
///     >>> y = soa.amplify(np.full(64, np.sqrt(p_out / g)), fs=100e9)
///     >>> round(float(abs(y[-1]) ** 2 / p_out), 9)
///     1.0
#[pyclass(name = "Soa", module = "comnum")]
#[derive(Clone)]
pub struct PySoa {
    inner: Soa,
}

wrapper_methods! {
    PySoa {
        /// float: Small-signal gain :math:`G_0` (dB) (read and write).
        gain_db / set_gain_db: f64,
        /// float: Saturation power :math:`P_{\mathrm{sat}}` (dBm) (read and write).
        p_sat_dbm / set_p_sat_dbm: f64,
        /// float: Carrier lifetime :math:`\tau_c` (s) (read and write).
        carrier_lifetime_s / set_carrier_lifetime_s: f64,
        /// float: Henry factor :math:`\alpha_H` (read and write).
        linewidth_enhancement / set_linewidth_enhancement: f64,
        /// float: Internal loss :math:`a` (dB) (read and write).
        internal_loss_db / set_internal_loss_db: f64,
    }

    #[new]
    #[pyo3(signature = (
        *,
        gain_db = Soa::default().gain_db,
        p_sat_dbm = Soa::default().p_sat_dbm,
        carrier_lifetime_s = Soa::default().carrier_lifetime_s,
        linewidth_enhancement = Soa::default().linewidth_enhancement,
        internal_loss_db = Soa::default().internal_loss_db,
    ))]
    fn new(gain_db: f64, p_sat_dbm: f64, carrier_lifetime_s: f64, linewidth_enhancement: f64, internal_loss_db: f64) -> Self {
        PySoa { inner: Soa { gain_db, p_sat_dbm, carrier_lifetime_s, linewidth_enhancement, internal_loss_db } }
    }

    /// Amplify a field: every sample multiplied by
    /// :math:`\exp\{\frac{1}{2}(-a + (1 - j\alpha_H) h_k)\}`.
    ///
    /// Args:
    ///     x (array_like): the field (√W per sample).
    ///     fs (float): the sampling rate (Hz).
    ///
    /// Returns:
    ///     numpy.ndarray: the amplified field (complex128).
    ///
    /// Raises:
    ///     ValueError: for an invalid parameter, a sampling rate that is not positive or a
    ///         sample that is not finite.
    fn amplify<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>, fs: f64) -> PyResult<CArr<'py>> {
        let v = cvec(x)?;
        Ok(carr(py, py.detach(|| self.inner.amplify(&v, fs)).py()?))
    }

    /// The integrated gain :math:`h_k` (Np) seen by every sample of an input power.
    ///
    /// Args:
    ///     power_w (array_like): the input power (W per sample).
    ///     fs (float): the sampling rate (Hz).
    ///
    /// Returns:
    ///     numpy.ndarray: :math:`h_k` (Np); the power gain is :math:`e^{h_k - a}`.
    ///
    /// Raises:
    ///     ValueError: as :meth:`amplify`, or a negative power.
    fn integrated_gain<'py>(&self, py: Python<'py>, power_w: &Bound<'py, PyAny>, fs: f64) -> PyResult<FArr<'py>> {
        let p = fvec(power_w)?;
        Ok(farr(py, py.detach(|| self.inner.integrated_gain(&p, fs)).py()?))
    }

    /// The static power gain of a constant input power.
    ///
    /// Args:
    ///     p_in_w (float): the input power (W).
    ///
    /// Returns:
    ///     float: the gain (linear).
    ///
    /// Raises:
    ///     ValueError: for an invalid parameter or a negative power.
    fn steady_state_gain(&self, p_in_w: f64) -> PyResult<f64> {
        self.inner.steady_state_gain(p_in_w).py()
    }

    /// The static power gain at an output power, without internal loss: the root of
    /// :math:`G = G_0 \exp\{-(1 - 1/G) P_{\mathrm{out}}/P_{\mathrm{sat}}\}` (Hafermann 2026, eq. (27)).
    ///
    /// Args:
    ///     p_out_w (float): the output power (W).
    ///
    /// Returns:
    ///     float: the gain (linear).
    ///
    /// Raises:
    ///     ValueError: for an invalid parameter, an internal loss or a negative power.
    fn gain_at_output_power(&self, p_out_w: f64) -> PyResult<f64> {
        self.inner.gain_at_output_power(p_out_w).py()
    }

    /// The nonlinear noise-to-signal ratio of every channel of an ideal Nyquist-WDM signal,
    /// the Gaussian noise model of Hafermann (2026, eq. (14)), for
    /// :math:`B\tau_c \gg 1` and without internal loss:
    ///
    /// .. math::
    ///
    ///     \mathrm{NSR}_{\mathrm{NL}} = \frac{1}{4}(1 + \alpha_H^2)
    ///     \frac{(P_{\mathrm{out}}/P_{\mathrm{sat}})^2}{1 + P_{\mathrm{out}}/P_{\mathrm{sat}}}
    ///     \left(1 - \frac{1}{G}\right)^2 \frac{1}{2B\tau_c}.
    ///
    /// Args:
    ///     p_out_w (float): the total output power (W).
    ///     bandwidth_hz (float): the bandwidth :math:`B` of the signal (Hz).
    ///
    /// Returns:
    ///     float: :math:`\mathrm{NSR}_{\mathrm{NL}}` (linear).
    ///
    /// Raises:
    ///     ValueError: as :meth:`gain_at_output_power`, or a bandwidth that is not positive.
    fn nonlinear_nsr(&self, p_out_w: f64, bandwidth_hz: f64) -> PyResult<f64> {
        self.inner.nonlinear_nsr(p_out_w, bandwidth_hz).py()
    }

    fn __repr__(&self) -> String {
        let d = &self.inner;
        format!(
            "comnum.Soa(gain_db={}, p_sat_dbm={}, carrier_lifetime_s={:e}, linewidth_enhancement={}, internal_loss_db={})",
            d.gain_db, d.p_sat_dbm, d.carrier_lifetime_s, d.linewidth_enhancement, d.internal_loss_db
        )
    }

    fn __getnewargs_ex__<'py>(&self, py: Python<'py>) -> PyResult<((), Bound<'py, PyDict>)> {
        let d = &self.inner;
        let kw = PyDict::new(py);
        kw.set_item("gain_db", d.gain_db)?;
        kw.set_item("p_sat_dbm", d.p_sat_dbm)?;
        kw.set_item("carrier_lifetime_s", d.carrier_lifetime_s)?;
        kw.set_item("linewidth_enhancement", d.linewidth_enhancement)?;
        kw.set_item("internal_loss_db", d.internal_loss_db)?;
        Ok(((), kw))
    }
}

/// A wideband semiconductor optical amplifier: the classical segmented model of Morel and
/// Sharaiha, driven by a bias current.
///
/// The amplifier is cut into sections of uniform carrier density :math:`N_k`, each following
/// the rate equation ([1]_, eqs. (23), (29))
///
/// .. math::
///
///     \frac{dN_k}{dt} = \frac{I}{q L w d} - (A N_k + B N_k^2 + C N_k^3) -
///     R_{\mathrm{sig}} - R_{\mathrm{ase}},
///
/// with the stimulated recombination of the signals and of the ASE pseudo-modes, the
/// material gain polynomial of Leuthold in :math:`N` and :math:`\lambda` ([2]_), the
/// confinement and losses linear in :math:`N` and :math:`\lambda`, and the gain compression
/// of carrier heating and spectral hole burning. Each envelope crosses a section with the
/// net gain :math:`e^{g_n L_s/2}`, its slope and curvature in frequency, and the phase of
/// the linewidth enhancement factor :math:`\alpha_H` and of carrier heating. The defaults
/// are Table I of [1]_ with the Auger coefficient :math:`9.754\times 10^{-41}`
/// m\ :sup:`6`/s (Table I prints :math:`10^{-39}`, which leaves no gain at 150 mA).
/// Simplifications: uniform current injection, retarded time (no group delay), the ASE
/// transport frozen at the starting steady state. Pulses of about 1 ps need 64 sections.
///
/// Args:
///     current_a (float): bias current (A).
///     sections (int): number of sections.
///     ase_modes (int): number of ASE pseudo-modes (0 for no ASE).
///     ase_min_wavelength_m (float): shortest wavelength of the pseudo-modes (m).
///     ase_max_wavelength_m (float): longest wavelength of the pseudo-modes (m).
///     linewidth_enhancement (float): :math:`\alpha_H` (not given in [1]_).
///     gain_dispersion (bool): whether the envelope sees the gain slope and curvature.
///     start (str): ``"mean_power"`` (the steady state of the mean power, for data) or
///         ``"first_sample"`` (that of the first sample, for an isolated pulse).
///     material (dict, optional): material parameters to change, by name (see
///         :attr:`material`).
///
/// Raises:
///     ValueError: for an invalid parameter or an unknown material name.
///
/// References:
///     .. [1] P. Morel, A. Sharaiha, "Wideband time-domain transfer matrix model
///        equivalent circuit for short pulse propagation in semiconductor optical
///        amplifiers," *IEEE J. Quantum Electron.* 45(2), 103–116, 2009.
///     .. [2] J. Leuthold, M. Mayer, J. Eckner, G. Guekos, H. Melchior, C. Zellweger,
///        "Material gain of bulk 1.55 µm InGaAsP/InP semiconductor optical amplifiers
///        approximated by a polynomial model," *J. Appl. Phys.* 87(1), 618–620, 2000.
///
/// Examples:
///     >>> import comnum, numpy as np
///     >>> soa = comnum.WidebandSoa()   # Table I of Morel and Sharaiha, 150 mA
///     >>> s = soa.steady_state([1e-6], [1570e-9])
///     >>> round(float(comnum.lin2db(s["gains"][0])), 1)
///     18.0
///     >>> y = soa.amplify(np.full(32, 1e-3 + 0j), fs=1e12, wavelength_m=1570e-9)
///     >>> round(float(abs(y[20]) ** 2 / 1e-6 / s["gains"][0]), 6)
///     1.0
#[pyclass(name = "WidebandSoa", module = "comnum")]
#[derive(Clone)]
pub struct PyWidebandSoa {
    inner: WidebandSoa,
}

#[pymethods]
impl PyWidebandSoa {
    #[new]
    #[pyo3(signature = (
        *,
        current_a = 0.15,
        sections = 8,
        ase_modes = 25,
        ase_min_wavelength_m = 1400e-9,
        ase_max_wavelength_m = 1700e-9,
        linewidth_enhancement = 5.0,
        gain_dispersion = true,
        start = "mean_power",
        material = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        current_a: f64,
        sections: usize,
        ase_modes: usize,
        ase_min_wavelength_m: f64,
        ase_max_wavelength_m: f64,
        linewidth_enhancement: f64,
        gain_dispersion: bool,
        start: &str,
        material: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut m = SoaMaterial::morel_2009();
        if let Some(d) = material {
            for (k, v) in d.iter() {
                m.set(&k.extract::<String>()?, v.extract::<f64>()?).py()?;
            }
        }
        let inner = WidebandSoa {
            material: m,
            current_a,
            sections,
            ase_modes,
            ase_min_wavelength_m,
            ase_max_wavelength_m,
            linewidth_enhancement,
            gain_dispersion,
            start: SoaStart::parse(start).py()?,
        };
        inner.check().py()?;
        Ok(PyWidebandSoa { inner })
    }

    /// float: Bias current (A).
    #[getter]
    fn current_a(&self) -> f64 {
        self.inner.current_a
    }

    /// int: Number of sections.
    #[getter]
    fn sections(&self) -> usize {
        self.inner.sections
    }

    /// dict: The material parameters by name (SI units).
    #[getter]
    fn material<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for name in SoaMaterial::NAMES {
            d.set_item(*name, self.inner.material.get(name))?;
        }
        Ok(d)
    }

    /// Amplify one envelope carried at one wavelength.
    ///
    /// Args:
    ///     x (array_like): the envelope (√W per sample).
    ///     fs (float): the sampling rate (Hz).
    ///     wavelength_m (float): the carrier wavelength (m).
    ///
    /// Returns:
    ///     numpy.ndarray: the amplified envelope (complex128).
    ///
    /// Raises:
    ///     ValueError: for a sampling rate that is not positive, a sample that is not
    ///         finite, or an input power the current cannot sustain.
    fn amplify<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>, fs: f64, wavelength_m: f64) -> PyResult<CArr<'py>> {
        let v = cvec(x)?;
        Ok(carr(py, py.detach(|| self.inner.amplify(&v, fs, wavelength_m)).py()?))
    }

    /// Amplify several envelopes, each at its own wavelength, that share the carriers (two
    /// polarisations are two signals at one wavelength).
    ///
    /// Args:
    ///     signals (list[array_like]): the envelopes (√W per sample), of one length.
    ///     wavelengths_m (array_like): the carrier wavelength of every signal (m).
    ///     fs (float): the sampling rate (Hz).
    ///
    /// Returns:
    ///     list[numpy.ndarray]: the amplified envelopes.
    ///
    /// Raises:
    ///     ValueError: as :meth:`amplify`, or signals of different lengths.
    fn amplify_signals<'py>(
        &self,
        py: Python<'py>,
        signals: Vec<Bound<'py, PyAny>>,
        wavelengths_m: &Bound<'py, PyAny>,
        fs: f64,
    ) -> PyResult<Vec<CArr<'py>>> {
        let mut v = signals.iter().map(cvec).collect::<PyResult<Vec<_>>>()?;
        let l = fvec(wavelengths_m)?;
        py.detach(|| self.inner.apply_signals(&mut v, &l, fs)).py()?;
        Ok(v.into_iter().map(|x| carr(py, x)).collect())
    }

    /// The steady state under continuous signals.
    ///
    /// Args:
    ///     p_in_w (array_like): the input power of every signal (W).
    ///     wavelengths_m (array_like): the wavelength of every signal (m).
    ///
    /// Returns:
    ///     dict: ``carrier_density_m3`` (per section), ``gains`` (linear, per signal),
    ///     ``ase_wavelengths_m``, ``ase_forward_w`` and ``ase_backward_w`` (per pseudo-mode),
    ///     ``ase_mode_width_hz``.
    ///
    /// Raises:
    ///     ValueError: for invalid powers or wavelengths, or no convergence.
    fn steady_state<'py>(
        &self,
        py: Python<'py>,
        p_in_w: &Bound<'py, PyAny>,
        wavelengths_m: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (p, l) = (fvec(p_in_w)?, fvec(wavelengths_m)?);
        let s = py.detach(|| self.inner.steady_state(&p, &l)).py()?;
        let d = PyDict::new(py);
        d.set_item("carrier_density_m3", farr(py, s.carrier_density_m3))?;
        d.set_item("gains", farr(py, s.gains))?;
        d.set_item("ase_wavelengths_m", farr(py, s.ase_wavelengths_m))?;
        d.set_item("ase_forward_w", farr(py, s.ase_forward_w))?;
        d.set_item("ase_backward_w", farr(py, s.ase_backward_w))?;
        d.set_item("ase_mode_width_hz", s.ase_mode_width_hz)?;
        Ok(d)
    }

    /// The net modal gain :math:`g_n = \Gamma g_m - \alpha` (1/m), uncompressed (Morel and
    /// Sharaiha 2009, eq. (37)).
    ///
    /// Args:
    ///     carrier_density_m3 (float): :math:`N` (1/m\ :sup:`3`).
    ///     wavelength_m (float): :math:`\lambda` (m).
    ///
    /// Returns:
    ///     float: :math:`g_n` (1/m).
    fn net_gain_per_m(&self, carrier_density_m3: f64, wavelength_m: f64) -> f64 {
        self.inner.material.net_gain_per_m(carrier_density_m3, wavelength_m)
    }

    /// The material gain :math:`g_m(N, \lambda)` (1/m), Leuthold's polynomial (Morel
    /// and Sharaiha 2009, eq. (38)).
    ///
    /// Args:
    ///     carrier_density_m3 (float): :math:`N` (1/m\ :sup:`3`).
    ///     wavelength_m (float): :math:`\lambda` (m).
    ///
    /// Returns:
    ///     float: :math:`g_m` (1/m).
    fn material_gain_per_m(&self, carrier_density_m3: f64, wavelength_m: f64) -> f64 {
        self.inner.material.material_gain_per_m(carrier_density_m3, wavelength_m)
    }

    fn __repr__(&self) -> String {
        let d = &self.inner;
        format!(
            "comnum.WidebandSoa(current_a={}, sections={}, ase_modes={}, linewidth_enhancement={}, gain_dispersion={}, start={:?})",
            d.current_a,
            d.sections,
            d.ase_modes,
            d.linewidth_enhancement,
            if d.gain_dispersion { "True" } else { "False" },
            d.start.name()
        )
    }

    fn __getnewargs_ex__<'py>(&self, py: Python<'py>) -> PyResult<((), Bound<'py, PyDict>)> {
        let d = &self.inner;
        let kw = PyDict::new(py);
        kw.set_item("current_a", d.current_a)?;
        kw.set_item("sections", d.sections)?;
        kw.set_item("ase_modes", d.ase_modes)?;
        kw.set_item("ase_min_wavelength_m", d.ase_min_wavelength_m)?;
        kw.set_item("ase_max_wavelength_m", d.ase_max_wavelength_m)?;
        kw.set_item("linewidth_enhancement", d.linewidth_enhancement)?;
        kw.set_item("gain_dispersion", d.gain_dispersion)?;
        kw.set_item("start", d.start.name())?;
        kw.set_item("material", self.material(py)?)?;
        Ok(((), kw))
    }
}

fn photodiode_or_ideal(pd: Option<&PyPhotodiode>) -> Photodiode {
    pd.map_or_else(Photodiode::ideal, |p| p.inner.clone())
}

/// Balanced detection: the difference of the photocurrents of two photodiodes,
///
/// .. math::
///
///     i = i(E_1) - i(E_2).
///
/// Args:
///     e1 (array_like): the field on the first photodiode (√W).
///     e2 (array_like): the field on the second photodiode (√W).
///     fs (float): sampling rate (Hz).
///     rng (Rng): the generator of the noises.
///     photodiode (Photodiode, optional): the photodiodes (ideal by default).
///
/// Returns:
///     numpy.ndarray: the photocurrent (A, float64).
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
#[pyfunction]
#[pyo3(signature = (e1, e2, fs, rng, *, photodiode = None))]
fn balanced_photodiode<'py>(
    py: Python<'py>,
    e1: &Bound<'py, PyAny>,
    e2: &Bound<'py, PyAny>,
    fs: f64,
    mut rng: PyRefMut<'py, PyRng>,
    photodiode: Option<&PyPhotodiode>,
) -> PyResult<FArr<'py>> {
    let pd = photodiode_or_ideal(photodiode);
    Ok(farr(py, devices::balanced_photodiode(&cvec(e1)?, &cvec(e2)?, &pd, fs, &mut rng.inner).py()?))
}

/// The 90° optical hybrid (OptiCommPy `hybrid_2x4_90deg`): the four outputs
///
/// .. math::
///
///     \frac{E_s - E_{lo}}{2}, \quad \frac{j(E_s + E_{lo})}{2}, \quad
///     \frac{jE_s - E_{lo}}{2}, \quad \frac{-E_s + jE_{lo}}{2}.
///
/// Args:
///     es (array_like): the signal field (√W).
///     elo (array_like): the field of the local oscillator (√W).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]: the four
///     output fields.
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
#[pyfunction]
#[allow(clippy::type_complexity, reason = "the four output fields of the hybrid")]
fn hybrid_2x4<'py>(
    py: Python<'py>,
    es: &Bound<'py, PyAny>,
    elo: &Bound<'py, PyAny>,
) -> PyResult<(CArr<'py>, CArr<'py>, CArr<'py>, CArr<'py>)> {
    let [a, b, c, d] = devices::hybrid_2x4(&cvec(es)?, &cvec(elo)?).py()?;
    Ok((carr(py, a), carr(py, b), carr(py, c), carr(py, d)))
}

/// Single-polarisation coherent receiver (OptiCommPy `coherentReceiver`): the hybrid
/// and two balanced photodiodes. With ideal photodiodes its output is
///
/// .. math::
///
///     i = R\, E_s E_{lo}^*.
///
/// Args:
///     es (array_like): the signal field (√W).
///     elo (array_like): the field of the local oscillator (√W).
///     fs (float): sampling rate (Hz).
///     rng (Rng): the generator of the noises.
///     photodiode (Photodiode, optional): the photodiodes (ideal by default).
///
/// Returns:
///     numpy.ndarray: the in-phase and quadrature photocurrents as one complex signal
///     (A).
///
/// Raises:
///     ValueError: for an invalid parameter or input (the message names it).
#[pyfunction]
#[pyo3(signature = (es, elo, fs, rng, *, photodiode = None))]
fn coherent_receiver<'py>(
    py: Python<'py>,
    es: &Bound<'py, PyAny>,
    elo: &Bound<'py, PyAny>,
    fs: f64,
    mut rng: PyRefMut<'py, PyRng>,
    photodiode: Option<&PyPhotodiode>,
) -> PyResult<CArr<'py>> {
    let pd = photodiode_or_ideal(photodiode);
    Ok(carr(py, devices::coherent_receiver(&cvec(es)?, &cvec(elo)?, &pd, fs, &mut rng.inner).py()?))
}

/// Register the bindings of this module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPhotodiode>()?;
    m.add_class::<PyDml>()?;
    m.add_class::<PySoa>()?;
    m.add_class::<PyWidebandSoa>()?;
    for f in [
        wrap_pyfunction!(awgn, m)?,
        wrap_pyfunction!(awgn_ebn0, m)?,
        wrap_pyfunction!(phase_noise, m)?,
        wrap_pyfunction!(clock_offset, m)?,
        wrap_pyfunction!(laser, m)?,
        wrap_pyfunction!(phase_modulator, m)?,
        wrap_pyfunction!(mzm, m)?,
        wrap_pyfunction!(iqm, m)?,
        wrap_pyfunction!(balanced_photodiode, m)?,
        wrap_pyfunction!(hybrid_2x4, m)?,
        wrap_pyfunction!(coherent_receiver, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
