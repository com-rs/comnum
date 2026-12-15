//! Receiver DSP: shaping and matched filtering, resampling and decimation, clock recovery, adaptive equalisation, carrier recovery, frame synchronisation.

use super::channel::{ComplexNumber, complex};
use super::schema::ParamType;
use super::{Block, Extension, Frame, NumberOrList, part, per_pol};
use comnum_core::Error;
use comnum_core::Result;
use comnum_core::ensure;
use comnum_core::rng::Rng;
use comnum_dsp::adaptive::UpdateRule;
use comnum_dsp::equalizer::Algorithm;
use comnum_dsp::equalizer::Singularity;
use comnum_dsp::equalizer::dfe::Dfe;
use comnum_dsp::equalizer::mlse::Mlse;
use comnum_dsp::equalizer::{AdaptiveEqualizer, EqualizerOutput};
use comnum_dsp::filter;
use comnum_dsp::filter::PulseShape;
use comnum_dsp::resample;
use comnum_dsp::signal;
use comnum_dsp::sync::carrier;
use comnum_dsp::sync::frame;
use comnum_dsp::sync::timing::GardnerLoop;
use comnum_math::C64;
use comnum_math::dbm2w;
use serde::Deserialize;
use serde_json::Value as Json;
use std::f64::consts::{FRAC_PI_2, PI};

/// The blocks of this module: their documentation and their builders.
pub(super) fn blocks() -> Vec<Extension> {
    vec![
        builtin!(
            Waveform, per_polarization "pulse_shape",
            "Upsample and filter with a transmit pulse, then normalise to unit power (the expected power of symbols of known energy, else the measured one).",
            PulseSpec,
            needs [Samples],
            gives [],
            model r"$$
                y[n] = a \sum_{k} s[k]\, g[n - k\, n_{\mathrm{sps}}],
                $$
                the symbols upsampled by $n_{\mathrm{sps}}$ and filtered by the pulse $g$ (rect, NRZ,
                RZ, raised cosine or root raised cosine of the roll-off and the number of taps given),
                then scaled to unit power: $a = \sqrt{n_{\mathrm{sps}} / (E_{s} \sum_{n} g^{2}[n])}$ for
                symbols of known energy $E_{s}$, by the measured power otherwise.",
            |q, _, _| Ok(Box::new(PulseShaping::new(&q)?)),
        ),
        builtin!(
            Receiver, "normalize", "Scale the samples to a mean power.", Normalize, needs [Samples], gives [],
            model r"$$
                y[n] = \sqrt{\frac{P}{\overline{|x|^{2}}}}\; x[n],
                $$
                with $\overline{|x|^{2}}$ the mean power of the samples over all the streams and $P$
                the target power (1 W, or power_dbm).",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Receiver, per_polarization "resample",
            "Band-limited resampling of the block (FFT) to a number of samples per symbol.",
            Resample,
            needs [Samples],
            gives [],
            model r"Band-limited resampling by the FFT of the block: the spectrum is zero-padded or
                truncated to the new number of samples, $N' = N\, n_{\mathrm{sps}}' / n_{\mathrm{sps}}$,
                so that the sampling rate becomes $f_{s}\, n_{\mathrm{sps}}' / n_{\mathrm{sps}}$ without
                distortion of the band kept.",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Receiver, per_polarization "matched_filter",
            "Filter with a receive pulse at the current samples per symbol.",
            MatchedSpec,
            needs [Samples],
            gives [],
            model r"$$
                y[n] = \sum_{k} g[k]\, x[n - k],
                $$
                the receive pulse $g$ at the samples per symbol of the signal (real and symmetric: the
                matched filter of the transmit pulse of the same kind), the delay of the taps removed
                (OptiCommPy firFilter).",
            |q, _, _| Ok(Box::new(MatchedFilter::new(q)?)),
        ),
        builtin!(
            Receiver, per_polarization "decimate", "Reduce the samples per symbol.", DecimateSpec, needs [Samples], gives [],
            model r"$$
                y[k] = x[k\, D + \delta], \qquad D = n_{\mathrm{sps}} / n_{\mathrm{sps}}',
                $$
                with the sampling phase $\delta$ of largest variance among the $D$ phases
                (max_variance, OptiCommPy decimate) or the offset given.",
            |q, _, _| Ok(Box::new(Decimate::new(&q))),
        ),
        builtin!(
            Receiver, per_polarization "gardner", "Gardner clock recovery at 2 samples per symbol.", Gardner, needs [Samples], gives [],
            model r"At two samples per symbol, the timing error of every symbol,
                $$
                e = \Re\{x_{1}^{*}\, (x_{2} - x_{0})\}
                \quad \text{or, for Nyquist pulses,} \quad
                e = |x_{1}|^{2} \left(|x_{0}|^{2} - |x_{2}|^{2}\right),
                $$
                with $x_{0}$, $x_{2}$ the samples at the symbol instants and $x_{1}$ the one between,
                goes through the proportional-integral filter $u_{k} = k_{p}\, e_{k} + k_{i} \sum_{i \le k} e_{i}$,
                which moves the fractional instant of a cubic Lagrange interpolator (OptiCommPy
                gardnerClockRecovery); the samples are normalised to unit power first.",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Receiver, "adaptive_equalizer",
            "Adaptive FIR equaliser, output at 1 sample per symbol; the n × n butterfly over the polarisations or antennas.",
            EqualizerSpec,
            needs [Samples, Constellation],
            gives [],
            model r"$$
                y_{m}[k] = \sum_{N=1}^{n} \sum_{t=0}^{L-1} h_{m,N}[t]\, x_{N}[k\, n_{\mathrm{sps}} + t], \qquad
                h_{m,N} \leftarrow h_{m,N} + \mu\, e_{m}[k]\, x_{N}^{*},
                $$
                the $n \times n$ butterfly of FIR filters of $L$ taps, one output per symbol
                (OptiCommPy mimoAdaptEqualizer), adapted by the stochastic gradient of the error of
                the algorithm: cma, $e = (R - |y|^{2})\, y$ with $R = \mathbb{E}|s|^{4} / \mathbb{E}|s|^{2}$
                (Godard); rde, $e = (\hat{R}^{2} - |y|^{2})\, y$ with $\hat{R}$ the constellation radius
                nearest to $|y|$; nlms, $e = (s - y) / \|x\|^{2}$ on the transmitted symbols; dd-lms,
                $e = \hat{s} - y$ on the decisions. The update_rule keeps the step constant (lms),
                normalises it by $\|x\|^{2}$ (nlms) or applies it to the sign of the error (sign).",
            |q, label, _| Ok(Box::new(Equalizer::new(&q, label)?)),
        ),
        builtin!(
            Receiver, per_polarization "dfe",
            "Decision-feedback equaliser (a feedforward FIR on the samples, a feedback FIR on the decisions), output at 1 sample per symbol; records mse (the mean squared error of the last half of the block).",
            DfeSpec,
            needs [Samples, Constellation],
            gives [],
            model r"$$
                y_{k} = \sum_{t=0}^{N_{f}-1} f_{t}\, x[k\, n_{\mathrm{sps}} + t] - \sum_{j=1}^{N_{b}} b_{j}\, \hat{s}_{k-j},
                $$
                a feedforward FIR on the samples and a feedback FIR on the past decisions $\hat{s}$
                (the nearest constellation point, or the transmitted symbol during the training
                symbols), both adapted by the stochastic gradient of $e_{k} = \hat{s}_{k} - y_{k}$ with
                the step $\mu$ (Proakis & Salehi, Sec. 9.5; Austin 1967).",
            |q, label, _| Ok(Box::new(DfeBlock::new(&q, label)?)),
        ),
        builtin!(
            Receiver, per_polarization "mlse",
            "Maximum-likelihood sequence detection over the given symbol-spaced channel taps (Viterbi on the trellis of the channel memory), at 1 sample per symbol: the output is the decided constellation points.",
            MlseSpec,
            needs [Samples, Constellation],
            gives [],
            model r"$$
                \hat{\mathbf{s}} = \arg\min_{\mathbf{s}} \sum_{k} \left| r_{k} - \sum_{l=0}^{L-1} h_{l}\, s_{k-l} \right|^{2},
                $$
                the maximum-likelihood sequence over the $L$ symbol-spaced taps given, by the Viterbi
                algorithm on the trellis of the $M^{L-1}$ states of the channel memory (Forney 1972).",
            |q, _, _| Ok(Box::new(MlseBlock::new(&q)?)),
        ),
        builtin!(
            Receiver, per_polarization "foe",
            "Frequency-offset estimation by the M-th power and correction; records foe_hz.",
            FoeSpec,
            needs [Samples],
            gives [],
            model r"$$
                \hat{f} = \frac{1}{M} \arg\max_{f} \left| \sum_{n} x^{M}[n]\, e^{-j 2\pi f n / f_{s}} \right|, \qquad
                y[n] = x[n]\, e^{-j 2\pi \hat{f} n / f_{s}},
                $$
                the $M$-th power removes the modulation of a constellation with an $M$-fold symmetry
                (QAM: $M = 4$); the peak of the periodogram is refined between the bins by a
                golden-section search (refined), else limited to the bin spacing $f_{s} / (M N)$
                (OptiCommPy fourthPowerFOE).",
            |q, label, _| Ok(Box::new(Foe { p: q, label })),
        ),
        builtin!(
            Receiver, per_polarization "bps",
            "Blind phase search, unwrapped with a period of π/2, and correction.",
            Bps,
            needs [Samples, Constellation],
            gives [],
            model r"$$
                \hat{\varphi}[n] = \arg\min_{\varphi_{b}} \sum_{k=-N}^{N}
                \left| x[n+k]\, e^{-j\varphi_{b}} - D\!\left(x[n+k]\, e^{-j\varphi_{b}}\right) \right|^{2}, \qquad
                \varphi_{b} = \frac{b}{B}\, \frac{\pi}{2}, \quad b = 0, \dots, B-1,
                $$
                the blind phase search of Pfau, Hoffmann and Noé (2009): the test phase whose
                derotated samples are nearest to the constellation over the window of $2N+1$ symbols,
                $D(\cdot)$ the nearest point; the estimate is unwrapped with a period of $\pi/2$ and
                removed, $y[n] = x[n]\, e^{-j\hat{\varphi}[n]}$. A rotation by a multiple of $\pi/2$
                remains (frame_sync or differential coding resolves it).",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Receiver, per_polarization "viterbi", "Viterbi–Viterbi phase estimation and correction.", Viterbi, needs [Samples], gives [],
            model r"$$
                \hat{\theta}[n] = \frac{1}{M} \arg \sum_{k=-N/2}^{N/2} x^{M}[n+k], \qquad
                y[n] = x[n]\, e^{-j\left(\hat{\theta}[n] + \pi/M\right)},
                $$
                the Viterbi–Viterbi estimate over a centred window of $N$ symbols, unwrapped with a
                period of $2\pi/M$, $\pi/M$ the reference phase of QPSK and square QAM (whose $M$-th
                moment is negative). A rotation by a multiple of $2\pi/M$ remains.",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Receiver, per_polarization "ddpll", "Decision-directed phase-locked loop.", Ddpll, needs [Samples, Constellation], gives [],
            model r"A decision-directed phase-locked loop (OptiCommPy ddpll): the derotated sample
                $y[n] = x[n]\, e^{-j\hat{\theta}[n]}$ and its decision $\hat{s}[n]$ give the error
                $$
                e[n] = \Im\!\left(y[n]\, \hat{s}^{*}[n]\right),
                $$
                filtered by the proportional-integral loop filter of time constants $\tau_{1}$,
                $\tau_{2}$ (discretised by the bilinear transform at the symbol rate) and integrated
                by a VCO of gain $K_{v}$ into the next phase $\hat{\theta}[n+1]$.",
            |q, _, _| Ok(Box::new(q)),
        ),
        builtin!(
            Receiver, "frame_sync",
            "Delay and rotation on known symbols, output aligned on the transmitted symbols; records delay and quality.",
            FrameSyncSpec,
            needs [Samples, Symbols],
            gives [],
            |q, label, _| Ok(Box::new(FrameSync { p: q, label })),
        ),
    ]
}

block_params! {
    /// A pulse: the parameters shared by `pulse_shape`, `matched_filter` and `wdm_tx`.
    #[derive(Clone, Debug)]
    pub(super) struct PulseSettings {
        kind: String ["rrc"] one_of ["rect", "nrz", "rc", "rrc", "rz"], "the pulse";
        rolloff: f64 [0.1] >= 0 <= 1, "roll-off of rc and rrc";
        n_taps: usize [1025] >= 1, "taps of rc and rrc (odd: on the sampling instants)";
    }
}

impl PulseSettings {
    /// The taps of the pulse at `sps` samples per symbol.
    pub(super) fn taps(&self, sps: usize) -> Result<Vec<f64>> {
        ensure(sps >= 1, || "sps must be positive".into())?;
        filter::pulse_shape(PulseShape::from_name(&self.kind, self.rolloff)?, sps, self.n_taps)
    }
}

block_params! {
    struct PulseSpec {
        pulse: PulseSettings [flatten], "the transmit pulse";
        sps: usize [2] >= 1, "samples per symbol";
    }
}

struct PulseShaping {
    taps: Vec<f64>,
    sps: usize,
}

impl PulseShaping {
    fn new(p: &PulseSpec) -> Result<PulseShaping> {
        Ok(PulseShaping { taps: p.pulse.taps(p.sps)?, sps: p.sps })
    }
}

impl Block for PulseShaping {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let k = s.int_sps("pulse_shape")?;
        ensure(k == 1, || "pulse_shape expects symbols (1 sample per symbol)".into())?;
        let shaped = filter::upfirdn(&self.taps, &s.samples, self.sps, 1);
        s.sps = self.sps as f64;
        match s.nominal_power() {
            // symbols of known energy E_s: the filtered train has the power
            // E_s ||h||^2 / sps per sample (away from its ends); scaled to 1
            Some(es) => {
                let p = es * self.taps.iter().map(|h| h * h).sum::<f64>() / self.sps as f64;
                let a = 1.0 / p.sqrt();
                s.samples = shaped.into_iter().map(|v| v * a).collect();
                s.set_nominal_power(1.0);
            }
            // otherwise the measured power, as the samples come
            None => s.samples = signal::pnorm(&shaped),
        }
        Ok(())
    }
}

block_params! {
    struct Normalize {
        power_dbm: Option<f64> [absent "unit power"] "dBm", "mean power";
    }
}

impl Block for Normalize {
    /// Every sample divided by the RMS value over all the streams (as
    /// `comnum_dsp::signal::pnorm` for one stream), then multiplied by the amplitude of
    /// the power.
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let a = self.power_dbm.map_or(1.0, |p| dbm2w(p).sqrt());
        let rms = s.mean_power().sqrt();
        s.streams_mut().flatten().for_each(|v| *v = if rms == 0.0 { *v * a } else { *v / rms * a });
        Ok(())
    }
}

block_params! {
    struct MatchedSpec {
        pulse: PulseSettings [flatten], "the receive pulse";
    }
}

/// The matched filter: its taps at the samples per symbol of the signal.
struct MatchedFilter(PulseSettings);

impl MatchedFilter {
    fn new(p: MatchedSpec) -> Result<MatchedFilter> {
        p.pulse.taps(2)?;
        Ok(MatchedFilter(p.pulse))
    }
}

impl Block for MatchedFilter {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let sps = s.int_sps("matched_filter")?;
        let h = self.0.taps(sps)?;
        s.samples = filter::fir_filter(&h, &s.samples);
        Ok(())
    }
}

block_params! {
    struct DecimateSpec {
        sps_out: usize [1] >= 1, "output samples per symbol";
        method: DecimationMethod ["max_variance"] one_of ["max_variance", "offset"],
            "max_variance (OptiCommPy decimate) or offset";
        offset: usize [0], "sampling phase of the offset method";
    }
}

/// The sampling phase of `decimate`.
#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DecimationMethod {
    /// The phase of maximum variance (OptiCommPy `decimate`).
    MaxVariance,
    /// A given phase.
    Offset,
}

impl ParamType for DecimationMethod {
    fn schema() -> Json {
        String::schema()
    }
}

struct Decimate {
    sps_out: usize,
    offset: Option<usize>,
}

impl Decimate {
    fn new(p: &DecimateSpec) -> Decimate {
        let offset = match p.method {
            DecimationMethod::MaxVariance => None,
            DecimationMethod::Offset => Some(p.offset),
        };
        Decimate { sps_out: p.sps_out, offset }
    }
}

impl Block for Decimate {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let sps = s.int_sps("decimate")?;
        ensure(sps % self.sps_out == 0, || format!("decimate: {} does not divide {sps}", self.sps_out))?;
        let n = s.samples.len() / sps * sps;
        s.samples.truncate(n);
        s.samples = match self.offset {
            None => resample::decimate(&s.samples, sps, self.sps_out)?,
            Some(o) => resample::downsample(&s.samples, sps / self.sps_out, o),
        };
        s.sps = self.sps_out as f64;
        Ok(())
    }
}

block_params! {
    struct Gardner {
        kp: f64 [1e-3], "proportional gain";
        ki: f64 [1e-6], "integral gain";
        nyquist: bool [true], "detector for Nyquist pulses";
    }
}

impl Block for Gardner {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        ensure(s.int_sps("gardner")? == 2, || "gardner needs 2 samples per symbol".into())?;
        let g = GardnerLoop { kp: self.kp, ki: self.ki, nyquist: self.nyquist, max_ppm: 500.0 };
        let mut y = g.run(&signal::pnorm(&s.samples))?.signal;
        y.truncate(y.len() / 2 * 2);
        s.samples = y;
        Ok(())
    }
}

block_params! {
    struct EqualizerSpec {
        algorithm: Schedule ["cma"], "cma, rde, nlms, dd-lms, or a schedule [[algorithm, symbols], …]";
        n_taps: usize [15] >= 1, "taps";
        mu: NumberOrList [1e-3] > 0,
            "step size, or one per stage of the schedule (the last one holds for the following stages)";
        passes: usize [1] >= 1, "passes over the block";
        update_rule: Option<String> [absent] one_of ["lms", "nlms", "sign"],
            "the update rule of every stage instead of that of its algorithm: sign for the sign-error update";
        kikuchi: Option<usize> [absent],
            "2 × 2: Kikuchi's initialisation against the singularity, output 0 alone during this number of symbols, then output 1 as its unitary complement; records correlation and singular";
    }
}

json_param! {
    /// The algorithm of `adaptive_equalizer`: a name, or a schedule of stages.
    Schedule,
    serde_json::json!({"anyOf": [
        {"type": "string"},
        {"type": "array", "items": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer", "minimum": 0}], "minItems": 2, "maxItems": 2}}
    ]})
}

struct Equalizer {
    schedule: Vec<(Algorithm, usize)>,
    n_taps: usize,
    mu: Vec<f64>,
    passes: usize,
    singularity: Singularity,
    update_rule: Option<UpdateRule>,
    label: String,
}

impl Equalizer {
    fn new(p: &EqualizerSpec, label: String) -> Result<Equalizer> {
        let schedule = match &p.algorithm.0 {
            Json::String(a) => vec![(a.parse()?, usize::MAX)],
            Json::Array(steps) => steps
                .iter()
                .map(|st| match st {
                    Json::Array(pair) if pair.len() == 2 => match (pair[0].as_str(), pair[1].as_u64()) {
                        (Some(a), Some(n)) => Ok((a.parse()?, n as usize)),
                        _ => Err(Error::Config(format!("a schedule step is [algorithm, symbols], got {st}"))),
                    },
                    _ => Err(Error::Config(format!("a schedule step is [algorithm, symbols], got {st}"))),
                })
                .collect::<Result<_>>()?,
            other => return Err(Error::Config(format!("algorithm must be a name or a schedule, got {other}"))),
        };
        let singularity = p.kikuchi.map_or(Singularity::None, Singularity::Kikuchi);
        let mu: Vec<f64> = match &p.mu.0 {
            Json::Array(v) => v
                .iter()
                .map(|x| x.as_f64().ok_or_else(|| Error::Config("adaptive_equalizer: mu must be numbers".into())))
                .collect::<Result<_>>()?,
            v => vec![v.as_f64().ok_or_else(|| Error::Config("adaptive_equalizer: mu must be a number".into()))?],
        };
        ensure(!mu.is_empty() && mu.iter().all(|m| *m > 0.0), || {
            "adaptive_equalizer: mu must be positive step sizes".into()
        })?;
        let update_rule = p.update_rule.as_deref().map(str::parse).transpose()?;
        Ok(Equalizer { schedule, n_taps: p.n_taps, mu, passes: p.passes, singularity, update_rule, label })
    }
}

impl Block for Equalizer {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let sps = s.int_sps("adaptive_equalizer")?;
        let eq = AdaptiveEqualizer {
            n_taps: self.n_taps,
            sps,
            mu: self.mu[0],
            stage_mu: self.mu.clone(),
            schedule: self.schedule.clone(),
            passes: self.passes,
            singularity: self.singularity,
            update_rule: self.update_rule,
        };
        let c = s.constellation("adaptive_equalizer")?.clone();
        // every polarisation (or antenna) is a mode of the butterfly
        let n = s.n_streams();
        let needs_ref = self.schedule.iter().any(|(a, _)| *a == Algorithm::Nlms);
        let reference: Vec<Vec<C64>> = if needs_ref {
            (0..n).map(|i| part(&s.symbols, i, n, "symbols")).collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let x: Vec<Vec<C64>> = s.streams().map(|v| signal::pnorm(v)).collect();
        let out = eq.run(&x, if needs_ref { Some(&reference) } else { None }, c.points())?;
        if let Some(rho) = out.output_correlation() {
            s.record(&self.label, "correlation", rho);
            s.record(&self.label, "singular", f64::from(u8::from(rho > EqualizerOutput::SINGULAR_CORRELATION)));
        }
        s.set_streams(out.symbols);
        s.sps = 1.0;
        Ok(())
    }
}

block_params! {
    struct DfeSpec {
        n_feedforward: usize [7] >= 1, "taps of the feedforward filter";
        n_feedback: usize [2], "taps of the feedback filter (0: a linear equaliser)";
        mu: f64 [1e-3] > 0, "step size";
        training: usize [0] "symbols", "symbols decided from the transmitted ones before the decisions drive the adaptation (capped at the symbols of the frame)";
        update_rule: String ["lms"] one_of ["lms", "nlms", "sign"], "the update rule of both filters";
    }
}

struct DfeBlock {
    /// The equaliser, its `sps` and `training` set per frame.
    eq: Dfe,
    label: String,
}

impl DfeBlock {
    fn new(p: &DfeSpec, label: String) -> Result<DfeBlock> {
        let eq = Dfe {
            n_feedforward: p.n_feedforward,
            n_feedback: p.n_feedback,
            sps: 1,
            mu: p.mu,
            rule: p.update_rule.parse()?,
            training: p.training,
        };
        Ok(DfeBlock { eq, label })
    }
}

impl Block for DfeBlock {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let eq = Dfe { sps: s.int_sps("dfe")?, training: self.eq.training.min(s.symbols.len()), ..self.eq.clone() };
        let x = signal::pnorm(&s.samples);
        let out = eq.run(&x, Some(&s.symbols), s.constellation("dfe")?.points())?;
        let half = out.error.len() / 2;
        let mse = out.error[half..].iter().sum::<f64>() / (out.error.len() - half).max(1) as f64;
        s.record(&self.label, "mse", mse);
        s.samples = out.symbols;
        s.sps = 1.0;
        Ok(())
    }
}

block_params! {
    struct MlseSpec {
        taps: Vec<ComplexNumber> [required], "the symbol-spaced channel taps the detector assumes, [[re, im], …] or real numbers";
    }
}

struct MlseBlock {
    taps: Vec<C64>,
}

impl MlseBlock {
    fn new(p: &MlseSpec) -> Result<MlseBlock> {
        Ok(MlseBlock { taps: p.taps.iter().map(|v| complex(&v.0)).collect::<Result<_>>()? })
    }
}

impl Block for MlseBlock {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        ensure(s.sps == 1.0, || format!("mlse needs 1 sample per symbol, got {}", s.sps))?;
        let c = s.constellation("mlse")?.clone();
        let det = Mlse::new(&self.taps, c.points())?;
        let idx = det.detect(&signal::pnorm(&s.samples))?;
        s.samples = idx.iter().map(|&i| c.points()[i]).collect();
        Ok(())
    }
}

block_params! {
    struct FoeSpec {
        m: u32 [4] >= 1, "rotational symmetry";
        refined: bool [true], "refine the periodogram peak between the bins";
    }
}

struct Foe {
    p: FoeSpec,
    label: String,
}

impl Block for Foe {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let fs = s.fs();
        let fo = if self.p.refined {
            carrier::fourth_power_foe_refined(&s.samples, fs, self.p.m)?
        } else {
            carrier::fourth_power_foe(&s.samples, fs, self.p.m)?
        };
        s.samples = signal::freq_shift(&s.samples, -fo, fs);
        s.record(&self.label, "foe_hz", fo);
        Ok(())
    }
}

block_params! {
    struct Bps {
        n: usize [35] "symbols", "half window";
        b: usize [64] >= 1, "test phases";
    }
}

impl Block for Bps {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let pts = s.constellation("bps")?.points().to_vec();
        let z = signal::pnorm(&s.samples);
        let theta = carrier::unwrap(&carrier::bps(&z, self.n, &pts, self.b)?, FRAC_PI_2);
        s.samples = carrier::derotate(&z, &theta, 1.0)?;
        Ok(())
    }
}

block_params! {
    struct Viterbi {
        n: usize [35] "symbols", "window";
        m: u32 [4] >= 1, "power";
    }
}

impl Block for Viterbi {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let theta = carrier::viterbi_viterbi(&s.samples, self.n, self.m)?;
        s.samples = carrier::derotate(&s.samples, &theta, 1.0)?;
        Ok(())
    }
}

block_params! {
    struct Ddpll {
        kv: f64 [0.1], "VCO gain";
        tau1_s: f64 [1.0 / (2.0 * PI * 10e6) => "1/(2π 10 MHz)"] "s" > 0, "loop-filter time constant";
        tau2_s: f64 [1.0 / (2.0 * PI * 10e6) => "1/(2π 10 MHz)"] "s" > 0, "loop-filter time constant";
    }
}

impl Block for Ddpll {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let pts = s.constellation("ddpll")?.points().to_vec();
        let z = signal::pnorm(&s.samples);
        let theta = carrier::ddpll(&z, 1.0 / s.symbol_rate, self.kv, self.tau1_s, self.tau2_s, &pts, None)?;
        s.samples = carrier::derotate(&z, &theta, 1.0)?;
        Ok(())
    }
}

block_params! {
    struct FrameSyncSpec {
        start: usize [0], "first known symbol";
        length: usize [512] >= 1, "number of known symbols";
        max_delay: usize [64] "symbols", "largest delay searched";
        symmetry: u32 [4], "rotational symmetry of the constellation; 0 removes the exact phase";
        exclude: bool [true], "exclude the known symbols from the metrics";
    }
}

struct FrameSync {
    p: FrameSyncSpec,
    label: String,
}

impl Block for FrameSync {
    fn apply(&self, s: &mut Frame, rng: &mut Rng) -> Result<()> {
        if !s.layout.polarisations || s.n_streams() != 2 {
            return self.single(s);
        }
        // the order of the outputs of a blind 2 × 2 equaliser is arbitrary: keep the
        // order whose known symbols correlate best, then synchronise each polarisation
        s.require_one_sps("frame_sync")?;
        let p = &self.p;
        let n = s.symbols.len() / 2;
        let symmetry = if p.symmetry == 0 { None } else { Some(p.symmetry) };
        let q = |z: &[C64], pol: usize| {
            frame::frame_sync(z, &s.symbols[pol * n..(pol + 1) * n], p.start..p.start + p.length, p.max_delay, symmetry)
                .map_or(0.0, |r| r.quality)
        };
        let direct = q(&s.samples, 0) + q(&s.antennas[0], 1);
        let swapped = q(&s.samples, 1) + q(&s.antennas[0], 0);
        let swap = swapped > direct;
        if swap {
            std::mem::swap(&mut s.samples, &mut s.antennas[0]);
        }
        s.record(&self.label, "pol_swap", f64::from(u8::from(swap)));
        per_pol(s, rng, &|sub, _| self.single(sub))
    }
}

impl FrameSync {
    fn single(&self, s: &mut Frame) -> Result<()> {
        s.require_one_sps("frame_sync")?;
        let p = &self.p;
        let range = p.start..p.start + p.length;
        let symmetry = if p.symmetry == 0 { None } else { Some(p.symmetry) };
        let r = frame::frame_sync(&s.samples, &s.symbols, range.clone(), p.max_delay, symmetry)?;
        let len_in = s.samples.len() as isize;
        s.samples = frame::align(&s.samples, r.delay, r.rotation, s.symbols.len());
        // the symbols whose received sample falls outside the block are excluded
        for (i, e) in s.excluded.iter_mut().enumerate() {
            let k = i as isize + r.delay;
            if k < 0 || k >= len_in {
                *e = true;
            }
        }
        if p.exclude {
            let n = s.excluded.len();
            for i in range.filter(|&i| i < n) {
                s.excluded[i] = true;
            }
        }
        s.record(&self.label, "delay", r.delay as f64);
        s.record(&self.label, "quality", r.quality);
        Ok(())
    }
}

block_params! {
    struct Resample {
        sps: f64 [2.0] > 0, "output samples per symbol";
    }
}

impl Block for Resample {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let n = s.samples.len() as f64 * self.sps / s.sps;
        // a rate that a typing error makes huge is refused before the block is allocated
        ensure(n.is_finite() && n <= 1e9, || {
            format!("resample: {} samples at {} per symbol would become {n:e} samples", s.samples.len(), self.sps)
        })?;
        let n_out = n.round() as usize;
        s.samples = resample::resample_fft(&s.samples, n_out);
        s.sps = self.sps;
        Ok(())
    }
}
