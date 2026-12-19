//! The lumped (discrete) Raman amplifier: a short pumped fibre module after every span,
//! alone or in front of an EDFA (the hybrid module).
//!
//! # What the literature models
//!
//! A discrete Raman amplifier (DRA) is a few kilometres of fibre of small effective area
//! and high gain efficiency (dispersion-compensating fibre, $C_{R} \approx 3$ 1/(W·km),
//! or highly nonlinear fibre), pumped at one or several wavelengths, in a module between
//! two spans (Headley & Agrawal 2005, ch. 4; Bromage 2004, Sec. II-D and V; Islam 2002,
//! Sec. II). The first modules were dispersion-compensating fibres made lossless by
//! their pumps (Emori, Akasaka & Namiki 1998) and then high-gain dispersion-compensating
//! Raman amplifiers (Lewis, Chernikov & Taylor 2000). The references agree on what the
//! model of such a module must cover:
//!
//! - **its own fibre**: length $L_{m}$, attenuation at the signals and at the pumps,
//!   dispersion (the module compensates that of the span) and effective area, all
//!   different from those of the transmission fibre;
//! - **its pumps**, co- or counter-propagating, and the **gain spectrum** of its glass,
//!   from which the coupled power equations of the module give its **net gain**
//!   $G_{k} = P_{k}(L_{m})/P_{k}(0)$, a function of the frequency, and its on-off gain
//!   $G_{k} e^{\alpha_{k} L_{m}}$; in the small-signal limit with one undepleted pump
//!   (Bromage 2004, eq. (3)),
//!
//!   $$
//!   G_{\mathrm{on\text{-}off}} = \exp\left(C_{R} P_{p} L_{\mathrm{eff},p}\right),
//!   \qquad L_{\mathrm{eff},p} = \frac{1 - e^{-\alpha_{p} L_{m}}}{\alpha_{p}},
//!   $$
//!
//!   and the depletion of the pump by a strong signal, which the equations keep (Islam
//!   2002, Fig. 3: 20 mW of signal in 5.64 km of DCF);
//! - **its noise figure**, from the spontaneous Raman scattering of its pumps (Bromage
//!   2004, eqs. (4) and (9)), applied to the module alone:
//!
//!   $$
//!   \mathrm{NF}_{k} = \frac{N_{k}}{h f_{k} G_{k}} + \frac{1}{G_{k}},
//!   $$
//!
//!   with $N_{k}$ the spontaneous noise of one polarisation at the output of the module;
//!   unlike a distributed amplifier, whose effective noise figure is negative, a module
//!   has a noise figure above the 3 dB quantum limit, as an EDFA (Headley & Agrawal
//!   2005, ch. 4; Islam 2002, Sec. II-A);
//! - **double Rayleigh backscattering**, the multiple-path interference that limits the
//!   gain of a long module of high gain (Bromage 2004, Sec. V-A; Hansen et al. 1998;
//!   Islam 2002, Fig. 6(b), for the DK-40 and DK-80 modules), counted with the
//!   Rayleigh coupling of the module fibre ([`Raman::rayleigh_db_km`], larger in DCF
//!   than in transmission fibre);
//! - an optional **EDFA stage** (the hybrid Raman/EDFA module), whose gain brings the
//!   signals back to their launch power and whose ASE is that of [`edfa`](comnum_hardware::optical::edfa);
//! - the **Kerr nonlinearity of the module fibre**: a DCF module carries the signals
//!   at a power that grows along it in a fibre of small area, and its self- and
//!   cross-phase modulation and four-wave mixing are measurable (Iqbal et al. 2019,
//!   the nonlinear noise of a dual-stage DRA).
//!
//! # What this module does
//!
//! [`LumpedRaman`] is a variant of the amplification after every span,
//! [`Amplification::Raman`]. In the split-step solvers ([`super::super::fiber::Ssfm`],
//! [`super::super::manakov::ManakovSsfm`], [`super::super::pmd::ManakovPmd`]) the field
//! leaving a span propagates through the module fibre with the same engine as the
//! spans: the dispersion of the module, its Kerr effect with its own $\gamma$, and the
//! power profile of the solved coupled equations in place of the loss (as the Raman
//! spans of [`super`]). The module fibre is simulated with its Kerr nonlinearity (set
//! `gamma_w_km` to 0 for a linear module), since the references above measure it. At the
//! end of the module the spontaneous noise of its pumps and the multiple-path
//! interference of its double Rayleigh backscattering are added; then, with
//! [`LumpedRaman::edfa_nf_db`], the EDFA restores every frequency to its launch power
//! and adds its ASE where its gain exceeds 1 (the gain-flattened EDFA of the Raman
//! spans); without it the module is alone, and the signals leave with its net gain.
//!
//! In the GN model ([`super::super::gn::GnModel::lumped`]) the module is linear: its gain
//! and its noise enter the ASE and the multiple-path interference of every span, its
//! nonlinear interference is left out (a split-step simulation includes it), and its
//! dispersion does not change the coherent accumulation of the NLI of the spans. The GN
//! model needs the launch power restored after every span, so there the module has an
//! EDFA.
//!
//! In the words of ITU-T G.665 (11/2025) the module is a *discrete Raman amplifier*
//! (clause 3.2.1.2, Figure 6: the reference points $A_{i}$ and $A_{o}$ are its input
//! and output), whose characteristics are those of a discrete optical amplifier of ITU-T
//! G.661: its gain is the net gain [`RamanProfile::net_gain_db`] between the two ends of
//! the module fibre and its noise figure is [`RamanProfile::noise_figure_db`]; the on-off
//! gain is "applicable to distributed Raman amplifiers" (clause 3.2.3.1, note), and the
//! literature of the modules quotes it as the gain of the pumped fibre against its
//! passive loss ([`RamanProfile::on_off_gain_db`]). The multipath interference of the
//! module is [`RamanProfile::mpi_db`] (clause 3.2.5.1).
//!
//! Left out, with the reason: the polarisation dependence of the Raman gain (the pumps
//! are taken depolarised, as in every Raman computation of the library); the gain
//! saturation beyond the depletion of the pumps that the coupled equations already
//! give; isolators and multi-stage modules (two modules in series are two links);
//! the Rayleigh backscattering of the pumps.
//!
//! # Examples
//! ```
//! use comnum_channel::optical::fiber::{Amplification, FiberParams, Ssfm};
//! use comnum_channel::optical::raman::{Direction, LumpedRaman, Raman, RamanGain, RamanPump};
//! use comnum_math::{db2np, nm2hz};
//! // the DCF module of Bromage 2004: 5 km, C_R = 3.2 /(W km), 0.4 dB/km at the signal and
//! // 0.7 at the pump, 250 mW of counter-pump: 10 dB of net gain on a weak signal
//! let dcf = FiberParams { span_km: 5.0, alpha_db_km: 0.4, d_ps_nm_km: -100.0, gamma_w_km: 5.0, ..FiberParams::default() };
//! let pump = RamanPump { alpha_db_km: Some(0.7), ..RamanPump::at_wavelength(1450.0, 0.25, Direction::Counter) };
//! let raman = Raman {
//!     pumps: vec![pump],
//!     gain: RamanGain::flat(3.2, 80.0, nm2hz(1450.0))?,
//!     isrs: false,
//!     ..Raman::default()
//! };
//! let module = LumpedRaman::new(dcf, raman);
//! let p = module.profile(&[(nm2hz(1550.0), 1e-9)])?;
//! assert!((p.net_gain_db(0) - 9.93).abs() < 0.05);
//! // after every span of the link, the module then an EDFA of 4.5 dB that restores the
//! // launch power
//! let link = Ssfm { amplification: Amplification::Raman(module.with_edfa(4.5)), ..Ssfm::new(FiberParams::default(), 1.0) };
//! # let _ = link;
//! # Ok::<(), comnum_core::Error>(())
//! ```
//!
//! # References
//!
//! 1. J. Bromage, "Raman amplification for fiber communications systems," *J. Lightw.
//!    Technol.*, 22(1), 79–93, 2004.
//! 2. M. N. Islam, "Raman amplifiers for telecommunications," *IEEE J. Sel. Topics
//!    Quantum Electron.*, 8(3), 548–559, 2002.
//! 3. S. Namiki, Y. Emori and A. Oguri, "Discrete Raman amplifiers," ch. 4 of C. Headley
//!    and G. P. Agrawal (eds.), *Raman Amplification in Fiber Optical Communication
//!    Systems*, Academic Press, 2005.
//! 4. Y. Emori, Y. Akasaka and S. Namiki, "Broadband lossless DCF using Raman
//!    amplification pumped by multichannel WDM laser diodes," *Electron. Lett.*, 34(22),
//!    2145–2146, 1998.
//! 5. A. S. Y. Lewis, S. V. Chernikov and J. R. Taylor, "Broadband high-gain dispersion
//!    compensating Raman amplifier," *Electron. Lett.*, 36(16), 1355–1356, 2000.
//! 6. P. B. Hansen, L. Eskildsen, A. J. Stentz, T. A. Strasser et al., "Rayleigh
//!    scattering limitations in distributed Raman pre-amplifiers," *IEEE Photon. Technol.
//!    Lett.*, 10(1), 159–161, 1998.
//! 7. M. A. Iqbal, M. A. Z. Al-Khateeb, L. Krzczanowicz, I. D. Phillips, P. Harper and
//!    W. Forysiak, "Linear and nonlinear noise characterisation of dual stage broadband
//!    discrete Raman amplifiers," *J. Lightw. Technol.*, 37(14), 3679–3688, 2019.

use super::{Raman, RamanProfile};
use crate::optical::fiber::{Amplification, FiberParams};
use comnum_core::rng::Rng;
use comnum_core::{Result, ensure};
use comnum_math::C64;
use comnum_math::nlse::{FieldGain, ManakovSplitStep, Medium, NonlinearStep, PropagationOptions, StepRule};

/// A lumped Raman amplifier: a pumped fibre module after every span, alone or in front
/// of an EDFA (see the module).
#[derive(Clone, Debug, PartialEq)]
pub struct LumpedRaman {
    /// The fibre of the module: its length `span_km`, attenuation, dispersion,
    /// nonlinear coefficient and carrier (`n_spans` and `nf_db` are not used).
    pub fiber: FiberParams,
    /// Its pumps, gain spectrum, effective area, temperature and Rayleigh coupling;
    /// the loss of the pumps is that of the module fibre unless a pump has its own.
    pub raman: Raman,
    /// The noise figure (dB) of the EDFA after the module, which restores every
    /// frequency to its launch power (the hybrid module); `None` leaves the module alone.
    pub edfa_nf_db: Option<f64>,
    /// The step (km) of the split step inside the module.
    pub step_km: f64,
}

impl LumpedRaman {
    /// The module of the fibre `fiber` (its length `span_km`) pumped by `raman`, alone,
    /// with steps of 100 m.
    pub fn new(fiber: FiberParams, raman: Raman) -> LumpedRaman {
        LumpedRaman { fiber, raman, edfa_nf_db: None, step_km: 0.1 }
    }

    /// The same module followed by an EDFA of noise figure `nf_db` that restores the
    /// launch power.
    pub fn with_edfa(self, nf_db: f64) -> LumpedRaman {
        LumpedRaman { edfa_nf_db: Some(nf_db), ..self }
    }

    fn check(&self) -> Result<()> {
        ensure(self.step_km > 0.0 && self.step_km.is_finite(), || {
            format!("lumped raman: step_km must be positive, got {}", self.step_km)
        })?;
        ensure(self.edfa_nf_db.is_none_or(|nf| nf.is_finite() && nf >= 3.0), || {
            format!("lumped raman: the EDFA noise figure must be at least 3 dB, got {:?}", self.edfa_nf_db)
        })
    }

    /// The power profiles of the module for the `signals` at its input (absolute
    /// frequency in Hz, power in W): its net gain ([`RamanProfile::net_gain_db`]),
    /// on-off gain, noise figure ([`RamanProfile::noise_figure_db`]), spontaneous noise
    /// and double Rayleigh backscattering.
    ///
    /// # Errors
    /// As [`Raman::solve`].
    pub fn profile(&self, signals: &[(f64, f64)]) -> Result<RamanProfile> {
        self.check()?;
        self.raman.solve(&self.fiber, signals)
    }

    /// The module on the polarisations `fields` (√W, sampled at `fs`) leaving a span:
    /// the split step through the module fibre with the profile of its pumps, its
    /// spontaneous noise and multiple-path interference, then the EDFA, whose power gain
    /// at every bin (FFT order) is `span_restore` (the gain that restores the loss of the
    /// span) times the inverse of the net gain of the module, with its ASE where that
    /// gain exceeds 1; the noise is drawn from `rng`, none without one.
    ///
    /// # Errors
    /// As [`Raman::solve`] and the split-step engine.
    pub(crate) fn apply(
        &self,
        fields: &mut [&mut [C64]],
        fs: f64,
        span_restore: &[f64],
        mut rng: Option<&mut Rng>,
    ) -> Result<()> {
        self.check()?;
        let n = fields.first().map_or(0, |f| f.len());
        if n == 0 {
            return Ok(());
        }
        let views: Vec<&[C64]> = fields.iter().map(|f| &**f).collect();
        let span = self.raman.field_span(&self.fiber, &views, fs)?;
        let medium = Medium { alpha_np_km: 0.0, ..self.fiber.medium() };
        let engine = ManakovSplitStep {
            rule: StepRule::Fixed(self.step_km),
            nonlinear: NonlinearStep::Midpoint,
            ..ManakovSplitStep::new(medium)
        };
        let gain = |z0: f64, z1: f64, out: &mut [f64]| span.field_gain(z0, z1, out);
        let options = PropagationOptions { gain: Some(&gain as FieldGain<'_>), birefringence: None };
        engine.run_fields(fields, self.fiber.span_km, fs, &options)?;
        let restoring = self.edfa_nf_db.map(|nf| {
            let g: Vec<f64> = span.restoring_gain().iter().zip(span_restore).map(|(m, s)| m * s).collect();
            (g, Some(nf))
        });
        let pols = fields.len();
        for f in fields.iter_mut() {
            span.amplify_with(f, fs, pols, restoring.as_ref().map(|(g, nf)| (g.as_slice(), *nf)), rng.as_deref_mut());
        }
        Ok(())
    }
}

impl Amplification {
    /// The lumped Raman module of this amplification, if it is one.
    pub fn lumped(&self) -> Option<&LumpedRaman> {
        match self {
            Amplification::Raman(m) => Some(m),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optical::fiber::{Ssfm, linear_fiber_channel};
    use crate::optical::gn::{GnModel, WdmSpectrum};
    use crate::optical::manakov::ManakovSsfm;
    use crate::optical::raman::{Direction, RamanGain, RamanPump};
    use comnum_core::signal::DualPol;
    use comnum_hardware::optical::edfa::ase_density;
    use comnum_math::{bisect, db2lin, db2np, dbm2w, fft, lin2db, nm2hz};

    /// A dispersion-compensating module: `length_km`, `alpha_s`/`alpha_p` (dB/km),
    /// the gain efficiency `c_r` (1/(W·km)) and one counter-pump of `pump_w` at `pump_nm`.
    fn dcf(length_km: f64, alpha_s: f64, alpha_p: f64, c_r: f64, pump_nm: f64, pump_w: f64) -> LumpedRaman {
        let fiber = FiberParams { span_km: length_km, alpha_db_km: alpha_s, ..FiberParams::default() };
        let pump =
            RamanPump { alpha_db_km: Some(alpha_p), ..RamanPump::at_wavelength(pump_nm, pump_w, Direction::Counter) };
        let raman = Raman {
            pumps: vec![pump],
            gain: RamanGain::flat(c_r, 80.0, nm2hz(pump_nm)).unwrap(),
            aeff_um2: 80.0,
            isrs: false,
            ..Raman::default()
        };
        LumpedRaman::new(fiber, raman)
    }

    fn tone(n: usize, fs: f64, f: f64, p: f64) -> Vec<C64> {
        let k = (f / fs * n as f64).round();
        (0..n).map(|t| C64::from_polar(p.sqrt(), 2.0 * std::f64::consts::PI * k * t as f64 / n as f64)).collect()
    }

    fn tone_power(x: &[C64], fs: f64, f: f64) -> f64 {
        let n = x.len();
        let k = ((f / fs * n as f64).round() as i64).rem_euclid(n as i64) as usize;
        fft::fft(x)[k].norm_sqr() / (n * n) as f64
    }

    #[test]
    fn without_pumps_the_module_is_the_linear_fibre_of_the_module() {
        // a lossless, linear span followed by an unpumped module of 5 km of DCF: the
        // field is that of the linear channel of the module (its loss and dispersion)
        let span = FiberParams { alpha_db_km: 0.0, gamma_w_km: 0.0, span_km: 10.0, ..FiberParams::default() };
        let mut module = dcf(5.0, 0.4, 0.7, 3.0, 1450.0, 0.0);
        module.fiber.d_ps_nm_km = -100.0;
        module.fiber.gamma_w_km = 0.0;
        let fs = 64e9;
        let x = crate::optical::fiber::tests::signal(1024, 3, 1e-3);
        let link = Ssfm {
            amplification: Amplification::Raman(module.clone()),
            check_sampling: false,
            ..Ssfm::new(span.clone(), 5.0)
        };
        let y = crate::optical::fiber::tests::propagated(&link, &x, fs, None);
        let expected = linear_fiber_channel(&linear_fiber_channel(&x, &span, 10.0, fs), &module.fiber, 5.0, fs);
        let err = y.iter().zip(&expected).map(|(u, v)| (u - v).norm()).fold(0.0, f64::max);
        assert!(err < 1e-12, "{err}");
        // with the EDFA the launch power is restored: the loss of the span (none) and of
        // the module (2 dB)
        let hybrid = Ssfm { amplification: Amplification::Raman(module.with_edfa(4.5)), ..link };
        let z = crate::optical::fiber::tests::propagated(&hybrid, &x, fs, None);
        let p = |v: &[C64]| v.iter().map(C64::norm_sqr).sum::<f64>() / v.len() as f64;
        assert!((p(&z) / p(&x) - 1.0).abs() < 1e-9, "{} vs {}", p(&z), p(&x));
    }

    #[test]
    fn bromage_2004_dcf_module_eq_3_net_gain() {
        // Bromage 2004, Sec. II-B: 5 km of DCF, C_R = 3.2 /(W km), 0.4 dB/km at the signal
        // and 0.7 at the pump, 250 mW: the on-off gain is exp(C_R P L_eff,p) for a weak
        // signal, 11.9 dB, and the net gain 9.9 dB (the paper's 10 dB)
        let module = dcf(5.0, 0.4, 0.7, 3.2, 1450.0, 0.25);
        let fs = nm2hz(1550.0);
        let p = module.profile(&[(fs, 1e-9)]).unwrap();
        let a_p = db2np(0.7);
        let l_eff = (1.0 - (-a_p * 5.0).exp()) / a_p;
        let on_off = 10.0 * std::f64::consts::LOG10_E * 3.2 * 0.25 * l_eff;
        assert!((p.on_off_gain_db(0) - on_off).abs() < 1e-3, "{} vs {on_off}", p.on_off_gain_db(0));
        assert!((p.net_gain_db(0) - (on_off - 2.0)).abs() < 1e-3);
        assert!((p.net_gain_db(0) - 10.0).abs() < 0.1, "{}", p.net_gain_db(0));
        // the noise figure of the module is above the quantum limit, and finite
        assert!(p.noise_figure_db(0) > 3.0 && p.noise_figure_db(0) < 10.0, "{}", p.noise_figure_db(0));
        // the split step applies that gain to a weak tone through a lossless span
        let span = FiberParams {
            alpha_db_km: 0.0,
            gamma_w_km: 0.0,
            d_ps_nm_km: 0.0,
            span_km: 1.0,
            fc_hz: fs,
            ..FiberParams::default()
        };
        let mut module = module;
        module.fiber.d_ps_nm_km = 0.0;
        module.fiber.gamma_w_km = 0.0;
        module.fiber.fc_hz = fs;
        let (rate, n) = (64e9, 4096);
        let x = tone(n, rate, 0.0, 1e-9);
        let link = Ssfm { amplification: Amplification::Raman(module), check_sampling: false, ..Ssfm::new(span, 1.0) };
        let y = crate::optical::fiber::tests::propagated(&link, &x, rate, None);
        let measured = lin2db(tone_power(&y, rate, 0.0) / tone_power(&x, rate, 0.0));
        assert!((measured - p.net_gain_db(0)).abs() < 1e-6, "{measured} vs {}", p.net_gain_db(0));
    }

    #[test]
    fn islam_2002_fig_3_depleted_dcf_module() {
        // Islam 2002, Fig. 3(a): 20 mW at 1529.5 nm in 5.64 km of DCF (0.472 dB/km, 0.63 at
        // the pump, 13.5 dB/(W km)), a pump at 1433 nm of 0.6 and 1.0 W: 310 and 630 mW of
        // output read on the figure, within 6 % (validation/tests/fiber/islam2002.rs)
        let fs = nm2hz(1529.5);
        for (pump_w, read_mw) in [(0.6, 310.0), (1.0, 630.0)] {
            let mut module = dcf(5.64, 0.472, 0.63, db2np(13.5), 1433.0, pump_w);
            module.fiber.fc_hz = fs;
            module.fiber.gamma_w_km = 0.0;
            module.fiber.d_ps_nm_km = 0.0;
            let p = module.profile(&[(fs, 20e-3)]).unwrap();
            let out_mw = 20.0 * db2lin(p.net_gain_db(0));
            assert!((out_mw / read_mw - 1.0).abs() < 0.06, "{pump_w} W: {out_mw} mW vs {read_mw}");
            // the same through the link: a CW tone of 20 mW after a lossless span
            let span = FiberParams {
                alpha_db_km: 0.0,
                gamma_w_km: 0.0,
                d_ps_nm_km: 0.0,
                span_km: 1.0,
                fc_hz: fs,
                ..FiberParams::default()
            };
            let (rate, n) = (32e9, 1024);
            let x = tone(n, rate, 0.0, 20e-3);
            let link =
                Ssfm { amplification: Amplification::Raman(module), check_sampling: false, ..Ssfm::new(span, 1.0) };
            let y = crate::optical::fiber::tests::propagated(&link, &x, rate, None);
            let measured = 1e3 * tone_power(&y, rate, 0.0);
            assert!((measured / out_mw - 1.0).abs() < 1e-6, "{measured} vs {out_mw}");
        }
    }

    #[test]
    fn the_gn_model_counts_the_module_as_an_edfa_of_its_noise_figure() {
        // one span of 80 km (16 dB) and a DCF module whose pump is set so that its net gain
        // restores the span loss: the SNR of the GN model is that of the EDFA link whose
        // noise figure is the noise figure of the module (the module is linear in the GN
        // model, and the EDFA of the hybrid module has nothing to restore)
        let fiber = FiberParams { span_km: 80.0, n_spans: 1, ..FiberParams::default() };
        let spectrum = WdmSpectrum::uniform(vec![-50e9, 0.0, 50e9], dbm2w(-20.0), 32e9, 0.1);
        let fs = fiber.fc_hz;
        let module = |pump_w: f64| {
            let mut m = dcf(5.0, 0.4, 0.7, 3.2, 1450.0, pump_w);
            m.fiber.fc_hz = fs;
            m
        };
        let signals: Vec<(f64, f64)> =
            spectrum.freqs_hz.iter().zip(&spectrum.powers_w).map(|(f, p)| (fs + f, p / db2lin(16.0))).collect();
        // the module gains 0.001 dB more than the span loses, so that the EDFA of the
        // hybrid module has nothing to add (its ASE formula has no value at a gain of 1)
        let gain = |w: f64| module(w).profile(&signals).unwrap().net_gain_db(1);
        let pump = bisect(|w| gain(w) < 16.001, 0.05, 1.0, 60);
        let profile = module(pump).profile(&signals).unwrap();
        assert!((profile.net_gain_db(1) - 16.001).abs() < 1e-6);
        let nf_db = profile.noise_figure_db(1);
        let hybrid = GnModel { lumped: Some(module(pump).with_edfa(4.5)), ..GnModel::new(fiber.clone()) };
        let edfa = GnModel::new(FiberParams { nf_db, ..fiber.clone() });
        let (a, b) = (hybrid.snr(&spectrum, 1).unwrap(), edfa.snr(&spectrum, 1).unwrap());
        assert!((lin2db(a) - lin2db(b)).abs() < 0.01, "{} vs {} dB", lin2db(a), lin2db(b));
        // the ASE of the module is its noise figure applied to its net gain, (G NF - 1) h f
        let ase = hybrid.ase_psd_channel(&spectrum, 1).unwrap();
        let expected = 2.0 * ase_density(db2lin(16.0), db2lin(nf_db), fs);
        assert!((ase / expected - 1.0).abs() < 1e-3, "{ase} vs {expected}");
        assert!((ase / (profile.ase_psd[1] * db2lin(-0.001)) - 1.0).abs() < 1e-9);
        // the NLI is that of the span alone
        assert_eq!(hybrid.nli_psd(&spectrum, 0.0).unwrap(), edfa.nli_psd(&spectrum, 0.0).unwrap());
        // the GN model needs the launch power restored
        let alone = GnModel { lumped: Some(module(pump)), ..GnModel::new(fiber) };
        assert!(alone.snr(&spectrum, 1).is_err());
    }

    #[test]
    fn the_hybrid_module_restores_the_launch_power_and_adds_the_noise_of_both_stages() {
        // 80 km of lossy linear fibre, a module of 5 dB of net gain and its EDFA: the
        // output power of a tone is the input power, and the noise of a silent field is
        // the Raman noise of the module times the EDFA gain plus the ASE of the EDFA
        let fiber = FiberParams { gamma_w_km: 0.0, d_ps_nm_km: 0.0, span_km: 80.0, ..FiberParams::default() };
        let fs = fiber.fc_hz;
        let mut module = dcf(5.0, 0.4, 0.7, 3.2, 1450.0, 0.15);
        module.fiber.gamma_w_km = 0.0;
        module.fiber.d_ps_nm_km = 0.0;
        module.fiber.fc_hz = fs;
        let module = module.with_edfa(5.0);
        let (rate, n) = (32e9, 1 << 15);
        let x = tone(n, rate, 0.0, 1e-3);
        let link = Ssfm {
            amplification: Amplification::Raman(module.clone()),
            check_sampling: false,
            ..Ssfm::new(fiber.clone(), 10.0)
        };
        let y = crate::optical::fiber::tests::propagated(&link, &x, rate, None);
        assert!((tone_power(&y, rate, 0.0) / 1e-3 - 1.0).abs() < 1e-9);
        let silent = vec![C64::new(0.0, 0.0); n];
        let z = crate::optical::fiber::tests::propagated(&link, &silent, rate, Some(&mut Rng::new(11)));
        let var = z.iter().map(C64::norm_sqr).sum::<f64>() / n as f64;
        let p = module.profile(&[(fs, 1e-30)]).unwrap();
        let g = db2lin(16.0 - p.net_gain_db(0));
        assert!(g > 1.0);
        let expected = (0.5 * p.ase_psd[0] * g + ase_density(g, db2lin(5.0), fs)) * rate;
        assert!((var / expected - 1.0).abs() < 0.03, "{var} vs {expected}");
        // the same module on both polarisations of the Manakov solver
        let manakov = ManakovSsfm {
            amplification: Amplification::Raman(module),
            check_sampling: false,
            rule: StepRule::Fixed(10.0),
            ..ManakovSsfm::new(fiber)
        };
        let mut u = DualPol::new(x.clone(), x.iter().map(|v| v * 0.5).collect()).unwrap();
        manakov.propagate(&mut u, rate, None).unwrap();
        assert!((tone_power(&u.x, rate, 0.0) / 1e-3 - 1.0).abs() < 1e-9);
        assert!((tone_power(&u.y, rate, 0.0) / 0.25e-3 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn invalid_modules_are_rejected() {
        let good = dcf(5.0, 0.4, 0.7, 3.2, 1450.0, 0.25);
        assert!(good.profile(&[(nm2hz(1550.0), 1e-3)]).is_ok());
        assert!(LumpedRaman { step_km: 0.0, ..good.clone() }.profile(&[(nm2hz(1550.0), 1e-3)]).is_err());
        assert!(good.clone().with_edfa(2.0).profile(&[(nm2hz(1550.0), 1e-3)]).is_err());
        assert!(Amplification::Raman(good).lumped().is_some() && Amplification::Edfa.lumped().is_none());
    }
}
