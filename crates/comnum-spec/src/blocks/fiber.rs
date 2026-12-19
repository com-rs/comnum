//! Single-polarisation fibre propagation and its compensation: linear fibre, split-step Fourier, EDFA, dispersion compensation, digital back-propagation.

use super::{Block, BuildContext, Extension, FIBER_DOC, FiberSpec, Frame, Mapping, NameOr};
use comnum_channel::optical::fiber::FiberParams;
use comnum_channel::optical::fiber::linear_fiber_channel;
use comnum_channel::optical::fiber::{Amplification, Precision, Ssfm};
use comnum_core::Error;
use comnum_core::Result;
use comnum_core::ensure;
use comnum_core::rng::Rng;
use comnum_dsp::compensation::cd;
use comnum_dsp::compensation::dbp::{NonlinearLength, power_filter};
use comnum_hardware::optical::edfa::Edfa;
use comnum_hardware::optical::{Soa, SoaStart, WidebandSoa};
use comnum_math::nlse::{NonlinearStep, StepDistribution, StepRule};
use serde_json::Value as Json;

/// The blocks of this module: their documentation and their builders.
pub(super) fn blocks() -> Vec<Extension> {
    vec![
        builtin!(
            OpticalChannel, per_polarization "fiber",
            "Linear fibre (loss and dispersion, OptiCommPy linearFiberChannel).",
            FiberBlock,
            needs [Samples],
            gives [],
            model r"$$
                A(L, \omega) = A(0, \omega)\, \exp\!\left(-\frac{\alpha}{2}\, L + j\, \frac{\beta_{2}}{2}\, \omega^{2} L\right),
                $$
                the loss and the chromatic dispersion of a length $L$, exact in the frequency domain
                on the block (OptiCommPy linearFiberChannel), $\alpha$ the power attenuation and
                $\beta_{2}$ the group-velocity dispersion of the fibre; compensate_loss multiplies by
                $e^{\alpha L / 2}$.",
            |q, _, ctx| {
                let fiber = ctx.fiber(fiber_json(q.fiber.as_ref()))?;
                let length_km = q.length_km.unwrap_or(fiber.total_km());
                Ok(Box::new(LinearFiber { length_km, fiber, compensate: q.compensate_loss }))
            },
        ),
        builtin!(
            OpticalChannel, per_polarization "ssfm", "Split-step Fourier propagation over the link, one polarisation.", SsfmBlock, needs [Samples], gives [],
            model r"The nonlinear Schrödinger equation of one polarisation,
                $$
                \frac{\partial A}{\partial z} = -\frac{\alpha}{2}\, A
                - j\, \frac{\beta_{2}}{2}\, \frac{\partial^{2} A}{\partial t^{2}} + j\, \gamma\, |A|^{2} A,
                $$
                solved span by span by the symmetric split-step Fourier method: a half linear step in
                the frequency domain, the nonlinear phase $\gamma\, |A|^{2}\, h$ over the step $h$ (the
                power at the middle of the step; effective_length, $\gamma\, |A|^{2}\, L_{\mathrm{eff}}(h)$
                with the power at its start, Optilux; trapezoidal, the mean of the powers at both ends,
                OptiCommPy), a half linear step; after every span an EDFA with ASE, an ideal gain
                $e^{\alpha L_{\mathrm{span}}}$ or nothing.",
            |q, _, ctx| Ok(Box::new(SplitStep::new(&q, ctx)?)),
        ),
        builtin!(
            OpticalChannel, per_polarization "edfa", "Erbium-doped fibre amplifier with ASE, flat over its C or L band; a carrier outside the band is refused.", EdfaBlock, needs [Samples], gives [],
            model r"$$
                y[n] = \sqrt{G}\, x[n] + w[n], \qquad w[n] \sim \mathcal{CN}(0, N_{\mathrm{ASE}}\, f_{s}), \qquad
                N_{\mathrm{ASE}} = (G - 1)\, n_{\mathrm{sp}}\, h f_{c}, \qquad
                n_{\mathrm{sp}} = \frac{G\, \mathrm{NF} - 1}{2\, (G - 1)},
                $$
                the amplified spontaneous emission of one polarisation over the simulation bandwidth
                $f_{s}$ (Essiambre et al. 2010, eq. (54)), drawn independently on every polarisation;
                the carrier $f_{c}$ must lie in the band of the amplifier, C (1530–1565 nm) or L
                (1565–1625 nm) of ITU-T G.Sup39.",
            |q, _, _| {
                let edfa = Edfa { gain_db: q.gain_db, nf_db: q.nf_db, fc_hz: q.fc_hz, band: q.band.parse()? };
                edfa.check()?;
                Ok(Box::new(EdfaStage(edfa)))
            },
        ),
        builtin!(
            OpticalChannel, "soa", "Semiconductor optical amplifier: the lumped gain dynamics of Agrawal and Olsson, with its chirp (no ASE), one gain for both polarisations.", SoaBlock, needs [Samples], gives [],
            model r"$$
                \frac{dh}{dt} = \frac{h_{0} - h}{\tau_{c}} -
                \frac{h}{h - a}\left(e^{h - a} - 1\right)\frac{|x(t)|^{2}}{\tau_{c} P_{\mathrm{sat}}},
                \qquad
                y[n] = x[n]\, \exp\left\{\tfrac{1}{2}\left(-a + (1 - j\alpha_{H})\, h_{n}\right)\right\},
                $$
                the integrated gain $h$ of the amplifier, recovering in the carrier lifetime
                $\tau_{c}$ and depleted by the input power, with the saturation power $P_{\mathrm{sat}}$,
                the Henry factor $\alpha_{H}$, the internal loss $a$ and the small-signal gain
                $G_{0} = e^{h_{0} - a}$ (Ghazisaeidi 2019, eqs. (7)-(8); Ó Dúill and Barry 2015,
                eqs. (7), (9)), integrated between the samples from the static gain of the mean
                input power; on a dual-polarisation link $|x(t)|^{2}$ is the total power of the two
                polarisations and the gain multiplies both (a polarisation-insensitive amplifier).",
            |q, _, _| {
                let soa = Soa {
                    gain_db: q.gain_db,
                    p_sat_dbm: q.p_sat_dbm,
                    carrier_lifetime_s: q.carrier_lifetime_s,
                    linewidth_enhancement: q.linewidth_enhancement,
                    internal_loss_db: q.internal_loss_db,
                };
                soa.check()?;
                Ok(Box::new(SoaStage(soa)))
            },
        ),
        builtin!(
            OpticalChannel, "wideband_soa", "Wideband SOA of Morel and Sharaiha: carrier rate equation in sections, Leuthold gain spectrum, ASE saturation, gain compression (no ASE noise).", WidebandSoaBlock, needs [Samples], gives [],
            model r"$$
                \frac{dN_{k}}{dt} = \frac{I}{q L w d} - \left(A N_{k} + B N_{k}^{2} + C N_{k}^{3}\right) -
                R_{\mathrm{sig}} - R_{\mathrm{ase}},
                \qquad
                y = e^{\frac{1}{2} g_{n} L_{s}} e^{j\phi}\left[x + j a \dot{x} - \left(\tfrac{a^{2}}{2} + b\right)\ddot{x}\right]
                $$
                in each of the sections $k$ of length $L_{s}$, with the carrier density $N_{k}$, the
                stimulated recombination of the signal and of the ASE pseudo-modes, the net gain
                $g_{n}(N, \lambda) = \Gamma g_{m} - \alpha$ of the Leuthold polynomial compressed by
                carrier heating and spectral hole burning, its slope $a$ and curvature $b$ in
                frequency and the phase $\phi$ of the linewidth enhancement factor (Morel and
                Sharaiha 2009, eqs. (23)-(52), Table I with the Auger coefficient
                $9.754\times 10^{-41}$ m^6/s); on a dual-polarisation link the two polarisations are
                two signals at one wavelength.",
            |q, _, _| {
                let soa = WidebandSoa {
                    current_a: q.current_ma * 1e-3,
                    sections: q.sections,
                    ase_modes: q.ase_modes,
                    linewidth_enhancement: q.linewidth_enhancement,
                    gain_dispersion: q.gain_dispersion,
                    start: SoaStart::parse(&q.start)?,
                    ..WidebandSoa::default()
                };
                soa.check()?;
                Ok(Box::new(WidebandSoaStage(soa, q.wavelength_nm * 1e-9)))
            },
        ),
        builtin!(
            Receiver, per_polarization "cdc", "Chromatic-dispersion compensation in the frequency domain.", CdcBlock, needs [Samples], gives [],
            model r"$$
                Y(\omega) = X(\omega)\, e^{-j\, \beta_{2}\, \omega^{2} L / 2},
                $$
                the inverse of the dispersion of a length $L$ of the fibre (the link of the
                specification, its whole length by default), exact on the block, taken periodic.",
            |q, _, ctx| {
                let fiber = ctx.fiber(fiber_json(q.fiber.as_ref()))?;
                Ok(Box::new(Cdc { length_km: q.length_km.unwrap_or(fiber.total_km()), fiber }))
            },
        ),
        builtin!(
            Receiver, per_polarization "dbp", "Digital back-propagation by the split-step method.", DbpBlock, needs [Samples], gives [],
            model r"The split-step solution of the nonlinear Schrödinger equation with the coefficients
                negated ($-\beta_{2}$, $-\gamma$, the loss restored), span by span from the receiver,
                in symmetric steps whose nonlinear phase is
                $$
                \xi\, \gamma\, |A|^{2}\, L_{\mathrm{eff}}(\delta), \qquad
                L_{\mathrm{eff}}(\delta) = \frac{2 \sinh(\alpha \delta / 2)}{\alpha},
                $$
                the effective length of a step of length $\delta$ (nonlinear_length effective; step:
                $\delta$ itself), $\xi$ the nonlinear_scale (Ip & Kahn 2008); the steps of a span are
                uniform or logarithmic (Bosco et al. 2000; Zhang et al. 2013). With steps_per_link the
                whole link is back-propagated in equal lossless steps, each carrying the phase
                $\xi\, \gamma\, |A|^{2}\, s\, L_{\mathrm{eff}}$ of its $s$ spans, the power filtered by
                Gaussian taps when power_filter_taps is above 1 (Rafique et al. 2011, eq. (2); Häger &
                Pfister 2021, eq. (9)).",
            |q, _, ctx| Ok(Box::new(Dbp::new(&q, ctx)?)),
        ),
    ]
}

/// The fibre of a block as given, merged over that of the specification by the context.
pub(super) fn fiber_json(f: Option<&Mapping<FiberSpec>>) -> Option<&Json> {
    f.map(|m| &m.value)
}

block_params! {
    struct FiberBlock {
        fiber: Option<Mapping<FiberSpec>> [absent "spec fiber"], FIBER_DOC;
        length_km: Option<f64> [absent "total"] "km" >= 0, "length; the whole link by default";
        compensate_loss: bool [true], "restore the power with an ideal gain e^(αL/2)";
    }
}

struct LinearFiber {
    fiber: FiberParams,
    length_km: f64,
    compensate: bool,
}

impl Block for LinearFiber {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        let mut y = linear_fiber_channel(&s.samples, &self.fiber, self.length_km, s.fs());
        if self.compensate {
            let g = (self.fiber.alpha_np_km() / 2.0 * self.length_km).exp();
            for v in &mut y {
                *v *= g;
            }
        }
        s.samples = y;
        Ok(())
    }
}

block_params! {
    /// The amplifiers after every span: the parameters shared by `ssfm` and `manakov`.
    pub(super) struct AmplifierSettings {
        amplification: NameOr<super::context::AmplificationSpec> ["edfa"],
            "edfa (gain αL, ASE), ideal (noiseless gain), none, or the mapping {raman: {…}} of a lumped Raman amplifier (the fibre of the module with its raman pumps, edfa_nf_db for the hybrid module); with fiber.raman, the amplifier restores every frequency";
        noise: bool [true], "draw the ASE of the EDFAs and the spontaneous Raman noise";
    }
}

impl AmplifierSettings {
    /// The amplification after every span.
    pub(super) fn amplification(&self) -> Result<Amplification> {
        BuildContext::amplification(self.amplification.json())
    }

    /// Whether the amplifiers and the Raman pumps add their noise.
    pub(super) fn noise(&self) -> bool {
        self.noise
    }
}

block_params! {
    struct SsfmBlock {
        fiber: Option<Mapping<FiberSpec>> [absent "spec fiber"], FIBER_DOC;
        step_km: f64 [1.0] "km" > 0, "step";
        steps_per_span: Option<usize> [absent] >= 1, "this number of logarithmic steps per span instead of step_km (Bosco et al. 2000, eq. (6): every step carries the same integrated power, short at the start of the span; double precision)";
        amplifiers: AmplifierSettings [flatten], "the amplifiers after every span";
        precision: String ["f64"] one_of ["f64", "f32"],
            "f64, or f32 (about twice as fast, relative error about 1e-6 √steps; not with Raman)";
        nonlinear_step: String ["midpoint"] one_of ["midpoint", "effective_length", "trapezoidal"],
            "the nonlinear phase of a step: the power at its middle (OptiCommPy's ssfm), Optilux's power at the start of the nonlinear block over the effective length of the step, or the trapezoidal mean of the power at its ends (OptiCommPy's manakovSSF, iterated); f64 only for the last two";
        check_sampling: bool [true], "refuse a signal whose sampling rate or block cannot hold the four-wave mixing and the walk-off of the link (Musetti et al. 2018, Appendix B)";
    }
}

struct SplitStep {
    ssfm: Ssfm,
    noise: bool,
    precision: Precision,
}

impl SplitStep {
    fn new(q: &SsfmBlock, ctx: &BuildContext) -> Result<SplitStep> {
        let fiber = ctx.fiber(fiber_json(q.fiber.as_ref()))?;
        let ssfm = Ssfm {
            fiber,
            step_km: q.step_km,
            amplification: q.amplifiers.amplification()?,
            raman: ctx.raman(fiber_json(q.fiber.as_ref()))?,
            rule: q.steps_per_span.map(StepRule::Logarithmic),
            nonlinear: q.nonlinear_step.parse().map_err(|e: Error| e.context("ssfm"))?,
            check_sampling: q.check_sampling,
        };
        let precision: Precision = q.precision.parse().map_err(|e: Error| e.context("ssfm"))?;
        ensure(!(precision == Precision::F32 && ssfm.raman.is_some()), || {
            "ssfm: the Raman amplification is simulated in double precision only".into()
        })?;
        ensure(!(precision == Precision::F32 && ssfm.rule.is_some()), || {
            "ssfm: the logarithmic steps (steps_per_span) are simulated in double precision only".into()
        })?;
        ensure(!(precision == Precision::F32 && ssfm.nonlinear != NonlinearStep::Midpoint), || {
            "ssfm: only the midpoint nonlinear step is simulated in single precision".into()
        })?;
        Ok(SplitStep { ssfm, noise: q.amplifiers.noise(), precision })
    }
}

impl Block for SplitStep {
    fn apply(&self, s: &mut Frame, rng: &mut Rng) -> Result<()> {
        let rng = if self.noise { Some(rng) } else { None };
        let fs = s.fs();
        self.ssfm.propagate_with(&mut s.samples, fs, rng, self.precision)?;
        Ok(())
    }
}

block_params! {
    struct EdfaBlock {
        gain_db: f64 [required] "dB", "gain";
        nf_db: f64 [4.5] "dB", "noise figure";
        fc_hz: f64 [193.1e12] "Hz" > 0, "carrier frequency";
        band: String ["C"] one_of ["C", "L"], "the band of the amplifier: C (1530–1565 nm) or L (1565–1625 nm)";
    }
}

struct EdfaStage(Edfa);

impl Block for EdfaStage {
    fn apply(&self, s: &mut Frame, rng: &mut Rng) -> Result<()> {
        let fs = s.fs();
        self.0.apply(&mut s.samples, fs, rng)
    }
}

block_params! {
    struct SoaBlock {
        gain_db: f64 [10.0] "dB" > 0, "small-signal gain, net of the internal loss";
        p_sat_dbm: f64 [24.0] "dBm", "saturation power";
        carrier_lifetime_s: f64 [100e-12] "s" > 0, "carrier lifetime";
        linewidth_enhancement: f64 [5.0], "linewidth enhancement (Henry) factor";
        internal_loss_db: f64 [0.0] "dB" >= 0, "internal loss of the waveguide";
    }
}

struct SoaStage(Soa);

impl Block for SoaStage {
    fn apply(&self, s: &mut Frame, _rng: &mut Rng) -> Result<()> {
        let fs = s.fs();
        let mut streams = s.take_streams();
        let result = self.0.apply_polarisations(&mut streams, fs);
        s.set_streams(streams);
        result
    }
}

block_params! {
    struct WidebandSoaBlock {
        current_ma: f64 [150.0] "mA" >= 0, "bias current";
        wavelength_nm: f64 [1550.0] "nm" > 0, "carrier wavelength of the signal";
        sections: usize [8] >= 1, "sections of uniform carrier density (about 64 for 1-ps pulses)";
        ase_modes: usize [25] "modes", "ASE pseudo-modes from 1400 to 1700 nm (0 for no ASE)";
        linewidth_enhancement: f64 [5.0], "linewidth enhancement factor of the carrier-induced phase";
        gain_dispersion: bool [true], "the slope and curvature of the gain spectrum";
        start: String ["mean_power"] one_of ["mean_power", "first_sample"], "starting state: the steady state of the mean power or of the first sample";
    }
}

struct WidebandSoaStage(WidebandSoa, f64);

impl Block for WidebandSoaStage {
    fn apply(&self, s: &mut Frame, _rng: &mut Rng) -> Result<()> {
        let fs = s.fs();
        let mut streams = s.take_streams();
        let wavelengths = vec![self.1; streams.len()];
        let result = self.0.apply_signals(&mut streams, &wavelengths, fs);
        s.set_streams(streams);
        result
    }
}

// ------------------------------------------------------------------------ receiver

block_params! {
    struct CdcBlock {
        fiber: Option<Mapping<FiberSpec>> [absent "spec fiber"], FIBER_DOC;
        length_km: Option<f64> [absent "total"] "km", "compensated length";
    }
}

struct Cdc {
    fiber: FiberParams,
    length_km: f64,
}

impl Block for Cdc {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        s.samples = cd::cdc(&s.samples, self.fiber.beta2_s2_km(), self.length_km, s.fs());
        Ok(())
    }
}

block_params! {
    struct DbpBlock {
        fiber: Option<Mapping<FiberSpec>> [absent "spec fiber"], FIBER_DOC;
        steps_per_span: usize [1] >= 1, "symmetric steps per span";
        step_distribution: String ["uniform"] one_of ["uniform", "logarithmic", "modified_logarithmic"],
            "the steps of a span: equal, logarithmic (Bosco et al. 2000: every step carries the same integrated power of the forward span; better with 2 to 8 steps per span, worse with many), or modified logarithmic (Zhang et al. 2013: the attenuation times step_factor)";
        step_factor: f64 [0.4] > 0, "the adjusting factor of the modified logarithmic steps (0.4 recommended by Zhang et al. 2013)";
        nonlinear_length: String ["effective"] one_of ["effective", "step"],
            "the nonlinear length of a coarse step: its effective length (the power integrated over the step) or the step itself (the midpoint rule of Häger & Pfister 2021)";
        amplification: String ["edfa"] one_of ["edfa", "ideal", "none"], "the amplification of the forward link";
        nonlinear: bool [true], "false: linear back-propagation (dispersion compensation and loss)";
        nonlinear_scale: f64 [1.0] >= 0, "ξ: multiplies the nonlinear phase (optimised DBP with few steps, Ip & Kahn 2008)";
        steps_per_link: Option<usize> [absent] >= 1, "this number of equal steps for the whole link instead of steps_per_span, a step covering several spans (or part of one; Rafique et al. 2011): lossless steps, the amplifiers restoring the loss of their span";
        power_filter_taps: usize [1] >= 1, "the taps of a Gaussian filter on the power of every nonlinear step (odd; 1: the instantaneous power): the weighted DBP of Rafique et al. 2011, eq. (2), the enhanced split step of Häger & Pfister 2021, eq. (9)";
        power_filter_sigma: Option<f64> [absent] > 0, "the standard deviation of the Gaussian filter on the power (samples), with power_filter_taps above 1";
    }
}

/// The `dbp` block: the back-propagation, built once with the specification.
struct Dbp(comnum_dsp::compensation::dbp::Dbp);

impl Dbp {
    fn new(q: &DbpBlock, ctx: &BuildContext) -> Result<Dbp> {
        let mut fiber = ctx.fiber(fiber_json(q.fiber.as_ref()))?;
        if !q.nonlinear {
            fiber.gamma_w_km = 0.0;
        }
        let ssfm = Ssfm {
            fiber,
            step_km: 1.0,
            amplification: q.amplification.parse()?,
            raman: None,
            rule: None,
            nonlinear: NonlinearStep::Midpoint,
            check_sampling: true,
        };
        let parse = |e: Error| e.context("dbp");
        Ok(Dbp(comnum_dsp::compensation::dbp::Dbp {
            distribution: q.step_distribution.parse::<StepDistribution>().map_err(parse)?.with_factor(q.step_factor),
            nonlinear_length: q.nonlinear_length.parse::<NonlinearLength>().map_err(parse)?,
            steps_per_link: q.steps_per_link,
            power_filter: power_filter(q.power_filter_taps, q.power_filter_sigma).map_err(parse)?,
            ..ssfm.dbp(q.steps_per_span, q.nonlinear_scale)
        }))
    }
}

impl Block for Dbp {
    fn apply(&self, s: &mut Frame, _: &mut Rng) -> Result<()> {
        s.samples = self.0.run(&s.samples, s.fs())?;
        Ok(())
    }
}
