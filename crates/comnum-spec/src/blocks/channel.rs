//! Channels and impairments of one or several streams: noise, phase noise, frequency offset, linear channels, IQ imbalance, converters.

use super::schema::ParamType;
use super::{Block, Extension, Frame};
use comnum_channel::awgn::{ebn0_noise_variance, snr_noise_variance};
use comnum_core::Error;
use comnum_core::Result;
use comnum_core::ensure;
use comnum_core::rng::Rng;
use comnum_dsp::filter;
use comnum_hardware::converter::{Adc, Dac, Quantizer};
use comnum_hardware::iq;
use comnum_hardware::oscillator::{PhaseOrigin, frequency_offset, increment_sd, sampling_offset, wiener_phase};
use comnum_math::C64;
use comnum_math::cis;
use serde::Deserialize;
use serde_json::Value as Json;
use std::f64::consts::PI;

/// The blocks of this module: their documentation and their builders.
pub(super) fn blocks() -> Vec<Extension> {
    vec![
        builtin!(
            WirelessChannel,
            "awgn",
            "Add white Gaussian noise for an SNR in a bandwidth.",
            AwgnSpec,
            needs[Samples],
            gives[Noise],
            model r"$$
                y[n] = x[n] + w[n], \qquad w[n] \sim \mathcal{CN}(0, \sigma^{2}), \qquad
                \sigma^{2} = \frac{f_{s}}{B}\, \frac{P}{\mathrm{SNR}},
                $$
                with $P$ the power of the signal (reference signal: its expected power when the
                transmitter declared it, else the measured one; unit: $1/n_{\mathrm{sps}}$, the power
                of unit-energy symbols), $B$ the noise bandwidth (the symbol rate by default) and
                $f_{s}$ the sampling rate; the same variance on every antenna.",
            |q, _, _| Ok(Box::new(Awgn::new(&q))),
        ),
        builtin!(
            WirelessChannel, "awgn_ebn0",
            "Add white Gaussian noise for an E_b/N_0 (matched-filter definition), on the expected power of the signal.",
            AwgnEbn0,
            needs [Samples, Constellation],
            gives [Noise],
            model r"$$
                y[n] = x[n] + w[n], \qquad w[n] \sim \mathcal{CN}(0, \sigma^{2}), \qquad
                \sigma^{2} = \frac{P\, n_{\mathrm{sps}}}{b\, E_{b}/N_{0}},
                $$
                with $P$ the expected power of the signal (summed over the antennas),
                $n_{\mathrm{sps}}$ the samples per symbol and $b$ the information bits per symbol:
                $R \log_{2} M$ for a code of rate $R$, the entropy of the source for a shaped
                constellation.",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Hardware, "phase_noise", "Wiener phase noise.", PhaseNoiseSpec, needs [Samples], gives [],
            model r"$$
                y[n] = x[n]\, e^{j\phi[n]}, \qquad \phi[n] = \phi[n-1] + \Delta[n], \qquad
                \Delta[n] \sim \mathcal{N}(0, \sigma^{2}), \qquad \sigma^{2} = \frac{2\pi\, \Delta\nu}{f_{s}},
                $$
                a Wiener process of linewidth $\Delta\nu$ (or of the increment standard deviation
                $\sigma$ given), starting at $\phi[0] = 0$ (origin zero) or at $\phi[0] = \Delta[0]$
                (origin step); one oscillator for every antenna.",
            |q, _, _| Ok(Box::new(PhaseNoise::new(&q)?)),
        ),
        builtin!(
            Hardware, "cfo", "Carrier frequency offset.", CfoSpec, needs [Samples], gives [],
            model r"$$
                y[n] = x[n]\, e^{j\omega (n - n_{c})}, \qquad \omega = \frac{2\pi\, \Delta f}{f_{s}},
                $$
                with $n_{c} = 0$, or $n_{c} = N/2$ for a block of $N$ samples whose phase is zero at
                its middle (centred).",
            |q, _, _| Ok(Box::new(Cfo::new(&q)?)),
        ),
        builtin!(
            Hardware, "clock_offset", "Sampling clock offset: the samples at m (1 + ζ) T (cubic interpolation).", ClockOffsetSpec,
            needs [Samples], gives [],
            model r"$$
                y[m] = x\big(m\, (1 + \zeta)\big), \qquad \zeta = \mathrm{ppm} \times 10^{-6},
                $$
                the samples of a receiver whose sampling period is $(1 + \zeta)\, T$ (Speth et al.
                1999), interpolated between the samples of $x$ by the cubic Lagrange kernel, zero
                beyond the end of the block.",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            WirelessChannel, per_polarization "fir", "Linear channel with complex taps.", FirSpec, needs [Samples], gives [],
            model r"$$
                y[n] = \sum_{k=0}^{K-1} h[k]\, x[n-k],
                $$
                causal: the output keeps the delay of the taps and the length of the input; centred:
                the taps are centred on the samples, the delay $(K-1)/2$ removed (OptiCommPy
                firFilter).",
            |q, _, _| Ok(Box::new(Fir::new(&q)?)),
        ),
        builtin!(
            Hardware, per_polarization "rx_iq", "Receiver IQ imbalance [Re y; Im y] = T [Re x; Im x].", RxIq, needs [Samples], gives [],
            model r"$$
                \begin{bmatrix} \Re\, y[n] \\ \Im\, y[n] \end{bmatrix} =
                \begin{bmatrix} t_{00} & t_{01} \\ t_{10} & t_{11} \end{bmatrix}
                \begin{bmatrix} \Re\, x[n] \\ \Im\, x[n] \end{bmatrix},
                $$
                a real matrix on the in-phase and quadrature components of every sample (Schenk 2008,
                ch. 4); the identity is no imbalance.",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Hardware, per_polarization "tx_iq", "Transmitter IQ imbalance y = x + β x*.", TxIq, needs [Samples], gives [],
            model r"$$
                y[n] = x[n] + \beta\, x^{*}[n],
                $$
                the image of the signal with the coefficient $\beta$ of the IQ modulator ($\beta = 0$:
                no imbalance; Schenk 2008, ch. 4).",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Hardware, per_polarization "adc",
            "Analogue-to-digital converter: front-end bandwidth, clock jitter, ENOB noise and uniform quantisation with clipping.",
            AdcSpec,
            needs[Samples],
            gives[],
            model r"On each of the in-phase and quadrature components, in this order: a Gaussian low-pass
                filter of 3 dB bandwidth $B$ (the front end), the sampling jitter
                $x(t_{n}) + \delta_{n}\, x'(t_{n})$ with $\delta_{n} \sim \mathcal{N}(0, \sigma_{j}^{2})$,
                white noise of variance $\frac{\Delta^{2}}{12}\, (4^{N - \mathrm{ENOB}} - 1)$, then the
                uniform mid-rise quantiser of $N$ bits and full scale $A$,
                $$
                q(x) = \mathrm{clip}\!\left(\Delta \left(\left\lfloor x/\Delta \right\rfloor + \tfrac{1}{2}\right),\;
                -A + \tfrac{\Delta}{2},\; A - \tfrac{\Delta}{2}\right), \qquad \Delta = \frac{2A}{2^{N}},
                $$
                with $A$ the full scale given, or the loading factor times the RMS value of one
                dimension (the factor that minimises the error of a Gaussian input by default).",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Hardware, per_polarization "dac",
            "Digital-to-analogue converter: uniform quantisation with clipping and output bandwidth.",
            DacSpec,
            needs[Samples],
            gives[],
            model r"On each of the in-phase and quadrature components, the uniform mid-rise quantiser of
                $N$ bits and full scale $A$,
                $$
                q(x) = \mathrm{clip}\!\left(\Delta \left(\left\lfloor x/\Delta \right\rfloor + \tfrac{1}{2}\right),\;
                -A + \tfrac{\Delta}{2},\; A - \tfrac{\Delta}{2}\right), \qquad \Delta = \frac{2A}{2^{N}},
                $$
                then a Gaussian low-pass filter of 3 dB bandwidth $B$ (the output); $A$ is the full
                scale given, or the loading factor times the RMS value of one dimension. The samples
                stay at the rate of the signal (no zero-order hold).",
            |q, _, _| Ok(Box::new(q)),
        ),
    ]
}

// ----------------------------------------------------------------------- channels

block_params! {
    struct AwgnSpec {
        snr_db: f64 [required] "dB", "signal-to-noise ratio";
        reference: NoiseReference ["signal"] one_of ["signal", "unit"],
            "signal: the power of the signal, expected when the transmitter knows it, else measured (OptiCommPy); unit: E_s = 1 whatever the samples, σ² = 10^(-SNR/10) per symbol";
        bandwidth_hz: Option<f64> [absent "symbol rate"] "Hz" > 0, "noise bandwidth B: σ² = (f_s/B) P / SNR";
    }
}

/// The power the SNR of `awgn` refers to.
#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum NoiseReference {
    /// The power of the signal: its expected power when the blocks that produced it
    /// declared it ([`Frame::signal_power`]), else the measured one.
    Signal,
    /// Unit-energy symbols.
    Unit,
}

impl ParamType for NoiseReference {
    fn schema() -> Json {
        String::schema()
    }
}

struct Awgn {
    snr_db: f64,
    unit: bool,
    bandwidth: Option<f64>,
}

impl Awgn {
    fn new(p: &AwgnSpec) -> Awgn {
        Awgn { snr_db: p.snr_db, unit: p.reference == NoiseReference::Unit, bandwidth: p.bandwidth_hz }
    }
}

impl Block for Awgn {
    fn apply(&self, s: &mut Frame, rng: &mut Rng) -> Result<()> {
        let b = self.bandwidth.unwrap_or(s.symbol_rate);
        // the power of the samples (that of the channel output before fading, if any)
        let p = if self.unit { 1.0 / s.sps } else { s.reference_power() };
        add_noise(s, snr_noise_variance(p, self.snr_db, s.fs(), b), rng);
        Ok(())
    }
}

/// Add complex white noise of variance `noise_var` to every antenna and record it.
fn add_noise(s: &mut Frame, noise_var: f64, rng: &mut Rng) {
    for v in s.streams_mut() {
        comnum_channel::awgn::add_noise(v, noise_var, rng);
    }
    s.channel.noise_var = Some(noise_var);
}

block_params! {
    struct AwgnEbn0 {
        ebn0_db: f64 [required] "dB", "E_b/N_0";
    }
}

impl Block for AwgnEbn0 {
    fn apply(&self, s: &mut Frame, rng: &mut Rng) -> Result<()> {
        // information bits per symbol: log2 M times the code rate, or the entropy of a
        // shaped source
        let b = match (s.coding.code_rate, &s.pmf) {
            (Some(r), _) => s.constellation("awgn_ebn0")?.bits_per_symbol() as f64 * r,
            (None, Some(p)) => comnum_metrics::entropy(p),
            (None, None) => s.constellation("awgn_ebn0")?.bits_per_symbol() as f64,
        };
        // the power of the samples over every antenna, before fading if any (that of
        // comnum_channel::awgn::awgn_ebn0 for a single stream)
        let p = s.reference_power();
        add_noise(s, ebn0_noise_variance(p, self.ebn0_db, b, s.sps), rng);
        Ok(())
    }
}

block_params! {
    struct PhaseNoiseSpec {
        linewidth_hz: Option<f64> [absent] "Hz" >= 0, "laser linewidth, increments of variance 2πΔν/f_s";
        sigma_rad: Option<f64> [absent] "rad" >= 0, "increment standard deviation per sample, instead of the linewidth";
        origin: String ["zero"] one_of ["zero", "step"],
            "zero: φ[0] = 0, the first sample is not rotated (OptiCommPy); step: φ[0] = Δ[0], the first sample is rotated too";
    }
}

struct PhaseNoise {
    linewidth_hz: Option<f64>,
    sigma_rad: Option<f64>,
    origin: PhaseOrigin,
}

impl PhaseNoise {
    fn new(p: &PhaseNoiseSpec) -> Result<PhaseNoise> {
        ensure(p.linewidth_hz.is_some() != p.sigma_rad.is_some(), || {
            "phase_noise: give linewidth_hz or sigma_rad".into()
        })?;
        let origin = p.origin.parse().map_err(|e: Error| e.context("phase_noise"))?;
        Ok(PhaseNoise { linewidth_hz: p.linewidth_hz, sigma_rad: p.sigma_rad, origin })
    }
}

impl Block for PhaseNoise {
    fn apply(&self, s: &mut Frame, rng: &mut Rng) -> Result<()> {
        let sd = match (self.linewidth_hz, self.sigma_rad) {
            (Some(lw), _) => increment_sd(lw, s.fs())?,
            (_, Some(sg)) => sg,
            _ => 0.0,
        };
        let rot: Vec<C64> = wiener_phase(sd, s.samples.len(), self.origin, rng).into_iter().map(cis).collect();
        // one oscillator for every antenna
        for x in s.streams_mut() {
            for (v, r) in x.iter_mut().zip(&rot) {
                *v *= r;
            }
        }
        Ok(())
    }
}

block_params! {
    struct CfoSpec {
        offset_hz: Option<f64> [absent] "Hz", "offset";
        omega_rad: Option<f64> [absent] "rad/sample", "offset per sample, instead of offset_hz";
        centred: bool [false], "phase zero at the middle of the block, e^{jω(n - N/2)}, instead of the first sample";
    }
}

struct Cfo {
    offset_hz: Option<f64>,
    omega_rad: Option<f64>,
    centred: bool,
}

impl Cfo {
    fn new(p: &CfoSpec) -> Result<Cfo> {
        ensure(p.offset_hz.is_some() != p.omega_rad.is_some(), || "cfo: give offset_hz or omega_rad".into())?;
        Ok(Cfo { offset_hz: p.offset_hz, omega_rad: p.omega_rad, centred: p.centred })
    }
}

impl Block for Cfo {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let w = self.omega_rad.unwrap_or_else(|| 2.0 * PI * self.offset_hz.unwrap_or(0.0) / s.fs());
        for x in s.streams_mut() {
            frequency_offset(x, w, self.centred);
        }
        Ok(())
    }
}

block_params! {
    struct ClockOffsetSpec {
        ppm: f64 [required] "ppm", "the relative offset ζ = (T' - T)/T of the sampling period of the receiver, positive for a slower clock";
    }
}

impl Block for ClockOffsetSpec {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        for x in s.streams_mut() {
            let y = sampling_offset(x, self.ppm * 1e-6);
            x.copy_from_slice(&y);
        }
        Ok(())
    }
}

block_params! {
    struct FirSpec {
        h: Vec<ComplexNumber> [required], "taps, [[re, im], …] or real numbers";
        alignment: Alignment ["causal"] one_of ["causal", "centred", "centered"],
            "causal: y[n] = Σ h[k] x[n-k], the delay of the taps kept; centred: the taps centred on the samples (OptiCommPy firFilter)";
    }
}

/// The alignment of the output of `fir` on its input.
#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Alignment {
    /// $y\[n\] = \sum_{k} h\[k\] x\[n-k\]$.
    Causal,
    /// Centred on the middle tap (OptiCommPy `firFilter`).
    #[serde(alias = "centered")]
    Centred,
}

impl ParamType for Alignment {
    fn schema() -> Json {
        String::schema()
    }
}

json_param! {
    /// A complex number: `[re, im]` or a real number.
    ComplexNumber,
    serde_json::json!({"anyOf": [{"type": "number"}, {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}]})
}

struct Fir {
    h: Vec<C64>,
    causal: bool,
}

/// Parse a complex number written as `[re, im]` or a real number.
pub(crate) fn complex(v: &Json) -> Result<C64> {
    match v {
        Json::Number(n) => Ok(C64::new(n.as_f64().unwrap_or(f64::NAN), 0.0)),
        Json::Array(a) if a.len() == 2 => match (a[0].as_f64(), a[1].as_f64()) {
            (Some(r), Some(i)) => Ok(C64::new(r, i)),
            _ => Err(Error::Config(format!("a complex number is [re, im], got {v}"))),
        },
        other => Err(Error::Config(format!("a complex number is [re, im] or a real number, got {other}"))),
    }
}

impl Fir {
    fn new(p: &FirSpec) -> Result<Fir> {
        ensure(!p.h.is_empty(), || "fir: h needs at least one tap".into())?;
        let h = p.h.iter().map(|v| complex(&v.0)).collect::<Result<Vec<_>>>()?;
        Ok(Fir { h, causal: p.alignment == Alignment::Causal })
    }
}

impl Block for Fir {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        s.samples = if self.causal {
            let mut y = filter::convolve_full(&self.h, &s.samples);
            y.truncate(s.samples.len());
            y
        } else {
            filter::fir_filter_complex(&self.h, &s.samples)
        };
        Ok(())
    }
}

block_params! {
    struct RxIq {
        t: [f64; 4] [required], "row-major real 2×2 matrix [t00, t01, t10, t11]";
    }
}

impl Block for RxIq {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let t = self.t;
        iq::RxIq { t: [[t[0], t[1]], [t[2], t[3]]] }.apply(&mut s.samples);
        Ok(())
    }
}

block_params! {
    struct TxIq {
        beta: [f64; 2] [required], "[re, im] of β";
    }
}

impl Block for TxIq {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        iq::TxIq { beta: C64::new(self.beta[0], self.beta[1]) }.apply(&mut s.samples);
        Ok(())
    }
}

// ---------------------------------------------------------------------- converters

block_params! {
    struct AdcSpec {
        bits: u32 [required] "bits" >= 1, "resolution N (1 to 24)";
        full_scale: Option<f64> [absent "loading × RMS"] > 0, "full scale A of each dimension (levels ±(A - Δ/2), Δ = 2A/2^N)";
        loading: Option<f64> [absent "optimal for a Gaussian input"] > 0,
            "full scale in RMS values of one dimension of the samples (an automatic gain control)";
        enob: Option<f64> [absent "bits"] > 0, "effective number of bits (≤ bits)";
        jitter_s: f64 [0.0] "s" >= 0, "RMS sampling-clock jitter";
        bandwidth_hz: Option<f64> [absent "unlimited"] "Hz" > 0, "3 dB bandwidth of the front end (Gaussian)";
    }
}

impl Block for AdcSpec {
    fn apply(&self, s: &mut Frame, rng: &mut Rng) -> Result<()> {
        let quantizer = Quantizer::for_signal(self.bits, self.full_scale, self.loading, &s.samples)
            .map_err(|e| e.context("adc"))?;
        let adc = Adc { quantizer, enob: self.enob, jitter_s: self.jitter_s, bandwidth_hz: self.bandwidth_hz };
        s.samples = adc.convert(&s.samples, s.fs(), rng).map_err(|e| e.context("adc"))?;
        Ok(())
    }
}

block_params! {
    struct DacSpec {
        bits: u32 [required] "bits" >= 1, "resolution N (1 to 24)";
        full_scale: Option<f64> [absent "loading × RMS"] > 0, "full scale A of each dimension";
        loading: Option<f64> [absent "optimal for a Gaussian input"] > 0,
            "full scale in RMS values of one dimension of the samples";
        bandwidth_hz: Option<f64> [absent "unlimited"] "Hz" > 0, "3 dB bandwidth of the output (Gaussian)";
    }
}

impl Block for DacSpec {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let quantizer = Quantizer::for_signal(self.bits, self.full_scale, self.loading, &s.samples)
            .map_err(|e| e.context("dac"))?;
        let dac = Dac { quantizer, hold: 1, bandwidth_hz: self.bandwidth_hz };
        s.samples = dac.convert(&s.samples, s.fs()).map_err(|e| e.context("dac"))?;
        Ok(())
    }
}
