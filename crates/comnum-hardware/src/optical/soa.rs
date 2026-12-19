//! A semiconductor optical amplifier (SOA): the lumped gain dynamics of Agrawal and Olsson,
//! with the internal loss of Ó Dúill and Barry, its static gain curve and the Gaussian
//! noise model of its nonlinear distortion (Hafermann).
//!
//! # Model
//!
//! The gain of the amplifier follows the carriers, which recover to their unsaturated
//! density in the carrier lifetime $\tau_{c}$ and are depleted by the amplified power.
//! Integrated over the length of the amplifier, the material gain is one number, the
//! integrated gain $h(t) = \int_{0}^{L} g(z, t)\, dz$ (Np of power), whose evolution is
//! driven by the input power $P_{\mathrm{in}}(t) = |E_{\mathrm{in}}(t)|^{2}$ (\[1\], eq. (7);
//! \[2\], eq. (7); \[3\], eq. (4)):
//!
//! $$
//! \frac{dh}{dt} = \frac{h_{0} - h}{\tau_{c}} -
//! \frac{h}{h - a}\, \left(e^{h - a} - 1\right) \frac{P_{\mathrm{in}}(t)}{\tau_{c} P_{\mathrm{sat}}},
//! \qquad
//! E_{\mathrm{out}}(t) = E_{\mathrm{in}}(t)\, \exp\left\{\tfrac{1}{2}\left(-a + (1 - j\alpha_{H})\, h(t)\right)\right\},
//! $$
//!
//! with $P_{\mathrm{sat}}$ the saturation power, $\alpha_{H}$ the linewidth enhancement
//! (Henry) factor, $a = \alpha_{\mathrm{loss}} L$ the internal loss (Np) and $h_{0}$ the
//! unsaturated integrated gain, so that the small-signal gain is
//! $G_{0} = e^{h_{0} - a}$ ([`Soa::gain_db`]). Without internal loss ($a = 0$) the
//! depletion term is $(e^{h} - 1) P_{\mathrm{in}} / (\tau_{c} P_{\mathrm{sat}})$, the
//! equation of Agrawal and Olsson, exact whatever the profile of the gain along the
//! amplifier; with the loss, the gain is taken uniform along the amplifier (\[2\], Sec. II),
//! which \[2\] finds within 1 dB of a 40-section model at 28 dB of gain. The gain modulates
//! the phase: $\arg(E_{\mathrm{out}}/E_{\mathrm{in}}) = -\frac{\alpha_{H}}{2}\, h$, the
//! chirp of the amplifier.
//!
//! Static gain. For a constant input power the gain is the root of
//! $h_{0} - h = \frac{h}{h - a}(e^{h - a} - 1)\, P_{\mathrm{in}}/P_{\mathrm{sat}}$
//! ([`Soa::steady_state_gain`]); without internal loss, against the output power,
//! $h = h_{0} - (1 - e^{-h})\, P_{\mathrm{out}}/P_{\mathrm{sat}}$, the gain curve
//! $G = G_{0} \exp\{-(1 - 1/G)\, P_{\mathrm{out}}/P_{\mathrm{sat}}\}$ (\[3\], eqs. (27),
//! (30); [`Soa::gain_at_output_power`]).
//!
//! Small-signal response. About a constant input power, the gain fluctuation is a
//! first-order low-pass of the input-power fluctuation, of time constant
//! $\tau_{c} / (1 + P_{\mathrm{out}}/P_{\mathrm{sat}})$ without internal loss (\[3\],
//! eqs. (37)–(40); \[1\], eqs. (38)–(39) to first order in $1/P_{\mathrm{sat}}$).
//!
//! Nonlinear noise. For a Gaussian input of flat spectrum over the bandwidth $B$ (ideal
//! Nyquist WDM), the nonlinear noise-to-signal ratio of every channel at the output is,
//! for $B \tau_{c} \gg 1$ and without internal loss (\[3\], eq. (14);
//! [`Soa::nonlinear_nsr`]),
//!
//! $$
//! \mathrm{NSR}_{\mathrm{NL}} = \frac{1}{4}\left(1 + \alpha_{H}^{2}\right)
//! \frac{1}{1 + P_{\mathrm{out}}/P_{\mathrm{sat}}}
//! \left(\frac{P_{\mathrm{out}}}{P_{\mathrm{sat}}}\right)^{2}
//! \left(1 - \frac{1}{G}\right)^{2} \frac{1}{2 B \tau_{c}},
//! $$
//!
//! with $G$ the gain at the output power $P_{\mathrm{out}}$ (\[3\] finds it within 0.1 dB
//! of the simulation of the model for $B\tau_{c} \gtrsim 100$, 0.8 dB above it for one
//! channel at $P_{\mathrm{out}} = P_{\mathrm{sat}}$).
//!
//! Not modelled: the amplified spontaneous emission, the spectrum of the gain, the
//! intraband effects (carrier heating, spectral hole burning) and the reflections.
//!
//! Band. The model has no wavelength: its gain, saturation power and Henry factor are
//! those of the device at the carrier of the signal, read on its data sheet, and a SOA
//! covers the band its material is grown for (the O band as well as the C band). The
//! gain against the wavelength is that of [`super::WidebandSoa`]; an amplifier whose model
//! is valid in one band only, as the EDFA, refuses a carrier outside it (ADR 0018).
//!
//! # Numerics
//!
//! [`Soa::integrated_gain`] integrates the gain equation by the classical fourth-order
//! Runge–Kutta method between the samples, the input power interpolated linearly between
//! them, in sub-steps short enough for the fastest recovery,
//! $\Delta t\, (1 + G_{0}' \max P_{\mathrm{in}}/P_{\mathrm{sat}})/\tau_{c} \le 1/2$
//! with $G_{0}' = e^{h_{0}}$. The integration starts from the static gain of the mean input
//! power: the transient of the switching on is not simulated.
//!
//! # Examples
//! ```
//! use comnum_hardware::optical::Soa;
//! use comnum_math::{C64, dbm2w, lin2db};
//! let soa = Soa::default(); // G0 = 10 dB, Psat = 24 dBm, τc = 100 ps, αH = 5
//! // a continuous wave at the saturation power out: the static gain curve
//! let p_out = dbm2w(24.0);
//! let g = soa.gain_at_output_power(p_out)?;
//! assert!((lin2db(g) - 6.61).abs() < 0.01);
//! // the time-domain model reaches it for the input power p_out / g
//! let e = vec![C64::new((p_out / g).sqrt(), 0.0); 64];
//! let y = soa.amplify(&e, 100e9)?;
//! assert!((y[63].norm_sqr() / p_out - 1.0).abs() < 1e-9);
//! // the nonlinear noise of 20 channels of 75 GHz at that power (Hafermann, Fig. 6)
//! let nsr = soa.nonlinear_nsr(p_out, 1.5e12)?;
//! assert!((lin2db(nsr) + 21.79).abs() < 0.01);
//! # Ok::<(), comnum_core::Error>(())
//! ```
//!
//! # References
//! 1. A. Ghazisaeidi, "Theory of coherent WDM systems using in-line semiconductor optical
//!    amplifiers," *J. Lightwave Technol.* 37(17), 4188–4200, 2019, eqs. (7)–(8), (38)–(39)
//!    (after G. P. Agrawal, N. A. Olsson, "Self-phase modulation and spectral broadening of
//!    optical pulses in semiconductor laser amplifiers," *IEEE J. Quantum Electron.* 25(11),
//!    2297–2306, 1989).
//! 2. S. P. Ó Dúill, L. P. Barry, "Improved reduced models for single-pass and reflective
//!    semiconductor optical amplifiers," *Opt. Commun.* 334, 170–173, 2015, eqs. (7), (9).
//! 3. H. Hafermann, "Wideband Gaussian noise model of nonlinear distortions from
//!    semiconductor optical amplifiers," *J. Lightwave Technol.* 44(6), 2060–2075, 2026,
//!    eqs. (4), (9), (14), (27), (30), (37)–(40).

use comnum_core::{Result, ensure, ensure_shape};
use comnum_math::search::regula_falsi;
use comnum_math::{C64, cis, dbm2w};
use std::f64::consts::LN_10;

/// A semiconductor optical amplifier (see the module).
#[derive(Clone, Debug, PartialEq)]
pub struct Soa {
    /// Small-signal (unsaturated) gain $G_{0} = e^{h_{0} - a}$ (dB), net of the internal loss.
    pub gain_db: f64,
    /// Saturation power $P_{\mathrm{sat}}$ (dBm).
    pub p_sat_dbm: f64,
    /// Carrier lifetime $\tau_{c}$ (s).
    pub carrier_lifetime_s: f64,
    /// Linewidth enhancement (Henry) factor $\alpha_{H}$ (0 for no chirp).
    pub linewidth_enhancement: f64,
    /// Internal loss $a = \alpha_{\mathrm{loss}} L$ of the waveguide (dB), 0 for the model of
    /// Agrawal and Olsson.
    pub internal_loss_db: f64,
}

impl Default for Soa {
    /// The amplifier of Hafermann 2025, Fig. 9: $G_{0} = 10$ dB, $P_{\mathrm{sat}} = 24$ dBm,
    /// $\tau_{c} = 100$ ps, $\alpha_{H} = 5$, no internal loss.
    fn default() -> Self {
        Soa {
            gain_db: 10.0,
            p_sat_dbm: 24.0,
            carrier_lifetime_s: 100e-12,
            linewidth_enhancement: 5.0,
            internal_loss_db: 0.0,
        }
    }
}

/// $(e^{x} - 1)/x$, 1 at $x = 0$.
pub(crate) fn expm1_ratio(x: f64) -> f64 {
    if x.abs() < 1e-8 { 1.0 + x / 2.0 } else { x.exp_m1() / x }
}

impl Soa {
    /// Validate the parameters.
    ///
    /// # Errors
    /// [`comnum_core::Error::Config`] for a gain that is not positive, an internal loss that
    /// is negative, a carrier lifetime that is not positive, or a value that is not finite.
    pub fn check(&self) -> Result<()> {
        ensure(self.gain_db > 0.0 && self.gain_db.is_finite(), || {
            format!("the small-signal gain of the SOA must be positive, got {} dB", self.gain_db)
        })?;
        ensure(self.internal_loss_db >= 0.0 && self.internal_loss_db.is_finite(), || {
            format!("the internal loss of the SOA must be non-negative, got {} dB", self.internal_loss_db)
        })?;
        ensure(self.carrier_lifetime_s > 0.0 && self.carrier_lifetime_s.is_finite(), || {
            format!("the carrier lifetime must be positive, got {} s", self.carrier_lifetime_s)
        })?;
        ensure(self.p_sat_dbm.is_finite() && self.linewidth_enhancement.is_finite(), || {
            "the saturation power and the linewidth enhancement factor must be finite".into()
        })
    }

    /// The internal loss $a$ (Np of power).
    fn loss_np(&self) -> f64 {
        self.internal_loss_db * LN_10 / 10.0
    }

    /// The unsaturated integrated gain $h_{0} = \ln G_{0} + a$ (Np).
    fn h0(&self) -> f64 {
        self.gain_db * LN_10 / 10.0 + self.loss_np()
    }

    /// $\frac{dh}{dt}$ at the integrated gain `h` for the input power `p` relative to
    /// $P_{\mathrm{sat}}$.
    fn rate(&self, h: f64, p: f64, h0: f64, a: f64) -> f64 {
        (h0 - h - h * expm1_ratio(h - a) * p) / self.carrier_lifetime_s
    }

    /// The static integrated gain for the input power `p` relative to $P_{\mathrm{sat}}$.
    fn static_h(&self, p: f64) -> f64 {
        let (h0, a) = (self.h0(), self.loss_np());
        if p <= 0.0 {
            return h0;
        }
        regula_falsi(|h| h0 - h - h * expm1_ratio(h - a) * p, 0.0, h0, 1e-15, 1e-14, 400)
    }

    /// The static power gain $e^{h - a}$ (linear) of a constant input power `p_in_w` (W):
    /// the root of $h_{0} - h = \frac{h}{h - a}(e^{h - a} - 1)\, P_{\mathrm{in}}/P_{\mathrm{sat}}$
    /// (see the module).
    ///
    /// # Errors
    /// [`comnum_core::Error::Config`] for invalid parameters or a power that is negative or
    /// not finite.
    pub fn steady_state_gain(&self, p_in_w: f64) -> Result<f64> {
        self.check()?;
        ensure(p_in_w >= 0.0 && p_in_w.is_finite(), || {
            format!("the input power must be non-negative, got {p_in_w} W")
        })?;
        Ok((self.static_h(p_in_w / dbm2w(self.p_sat_dbm)) - self.loss_np()).exp())
    }

    /// The static power gain $G$ (linear) at the output power `p_out_w` (W), without
    /// internal loss: the root of $h = h_{0} - (1 - e^{-h})\, P_{\mathrm{out}}/P_{\mathrm{sat}}$,
    /// $G = e^{h}$ (Hafermann 2025, eqs. (27), (30)).
    ///
    /// # Errors
    /// [`comnum_core::Error::Config`] for invalid parameters, an internal loss (the curve is
    /// that of the model without it) or a power that is negative or not finite.
    pub fn gain_at_output_power(&self, p_out_w: f64) -> Result<f64> {
        self.check()?;
        ensure(self.internal_loss_db == 0.0, || {
            "the gain curve against the output power is that of an SOA without internal loss".into()
        })?;
        ensure(p_out_w >= 0.0 && p_out_w.is_finite(), || {
            format!("the output power must be non-negative, got {p_out_w} W")
        })?;
        let (h0, q) = (self.h0(), p_out_w / dbm2w(self.p_sat_dbm));
        if q == 0.0 {
            return Ok(h0.exp());
        }
        Ok(regula_falsi(|h| h0 - h - q * (-(-h).exp_m1()), 0.0, h0, 1e-15, 1e-14, 400).exp())
    }

    /// The integrated gain $h(t)$ (Np) seen by every sample of the input power `power_w`
    /// (W) sampled at `fs` (see the module, "Numerics"): the gain of the sample `k` is
    /// $e^{h_{k} - a}$, the integration starting from the static gain of the mean power.
    ///
    /// # Errors
    /// [`comnum_core::Error::Config`] for invalid parameters, a sampling rate that is not
    /// positive or a power that is negative or not finite.
    pub fn integrated_gain(&self, power_w: &[f64], fs: f64) -> Result<Vec<f64>> {
        self.check()?;
        ensure(fs > 0.0 && fs.is_finite(), || format!("the sampling rate {fs} Hz must be positive"))?;
        ensure(power_w.iter().all(|p| *p >= 0.0 && p.is_finite()), || {
            "the input power must be non-negative and finite".into()
        })?;
        let Some(&first) = power_w.first() else {
            return Ok(Vec::new());
        };
        let p_sat = dbm2w(self.p_sat_dbm);
        let (h0, a, tau) = (self.h0(), self.loss_np(), self.carrier_lifetime_s);
        let p_max = power_w.iter().fold(first, |m, p| m.max(*p)) / p_sat;
        let mean = power_w.iter().sum::<f64>() / power_w.len() as f64 / p_sat;
        let substeps = ((1.0 + h0.exp() * p_max) / (fs * tau) / 0.5).ceil().max(1.0) as usize;
        let dt = 1.0 / (fs * substeps as f64);
        let mut h = self.static_h(mean);
        let mut out = Vec::with_capacity(power_w.len());
        for (k, &p) in power_w.iter().enumerate() {
            out.push(h);
            let Some(&next) = power_w.get(k + 1) else { break };
            let (p0, dp) = (p / p_sat, (next - p) / p_sat / substeps as f64);
            for m in 0..substeps {
                let pa = p0 + dp * m as f64;
                let (pm, pb) = (pa + dp / 2.0, pa + dp);
                let k1 = self.rate(h, pa, h0, a);
                let k2 = self.rate(h + dt / 2.0 * k1, pm, h0, a);
                let k3 = self.rate(h + dt / 2.0 * k2, pm, h0, a);
                let k4 = self.rate(h + dt * k3, pb, h0, a);
                h += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            }
        }
        Ok(out)
    }

    /// Amplify the field `e` (√W) sampled at `fs`: every sample multiplied by
    /// $\exp\{\frac{1}{2}(-a + (1 - j\alpha_{H}) h_{k})\}$ with $h_{k}$ of
    /// [`Soa::integrated_gain`].
    ///
    /// # Errors
    /// As [`Soa::integrated_gain`], and [`comnum_core::Error::Config`] for a sample that is
    /// not finite.
    pub fn amplify(&self, e: &[C64], fs: f64) -> Result<Vec<C64>> {
        let mut out = e.to_vec();
        self.apply(&mut out, fs)?;
        Ok(out)
    }

    /// [`Soa::amplify`] in place.
    ///
    /// # Errors
    /// As [`Soa::amplify`].
    pub fn apply(&self, e: &mut [C64], fs: f64) -> Result<()> {
        let power: Vec<f64> = e.iter().map(C64::norm_sqr).collect();
        let h = self.integrated_gain(&power, fs)?;
        self.scale(e, &h);
        Ok(())
    }

    /// Amplify the polarisations `streams` (√W, one vector each, of one length) of one
    /// field sampled at `fs` by a polarisation-insensitive amplifier: one gain, depleted by
    /// the total power $\sum_{i} |E_{i}|^{2}$, applied to every polarisation.
    ///
    /// # Errors
    /// As [`Soa::amplify`], and [`comnum_core::Error::Shape`] for streams of different
    /// lengths.
    pub fn apply_polarisations(&self, streams: &mut [Vec<C64>], fs: f64) -> Result<()> {
        let n = streams.first().map_or(0, Vec::len);
        ensure_shape(streams.iter().all(|x| x.len() == n), || {
            "the polarisations of an SOA must have one length".into()
        })?;
        let power: Vec<f64> = (0..n).map(|k| streams.iter().map(|x| x[k].norm_sqr()).sum()).collect();
        let h = self.integrated_gain(&power, fs)?;
        for x in streams.iter_mut() {
            self.scale(x, &h);
        }
        Ok(())
    }

    /// Multiply every sample of `e` by $\exp\{\frac{1}{2}(-a + (1 - j\alpha_{H}) h_{k})\}$.
    fn scale(&self, e: &mut [C64], h: &[f64]) {
        let (a, alpha) = (self.loss_np(), self.linewidth_enhancement);
        for (v, &hk) in e.iter_mut().zip(h) {
            *v *= ((hk - a) / 2.0).exp() * cis(-alpha * hk / 2.0);
        }
    }

    /// The nonlinear noise-to-signal ratio (linear) of every channel of an ideal Nyquist-WDM
    /// signal of total output power `p_out_w` (W) over the bandwidth `bandwidth_hz`, the
    /// Gaussian noise model of Hafermann 2025, eq. (14) (see the module): valid for
    /// $B\tau_{c} \gg 1$, without internal loss.
    ///
    /// # Errors
    /// As [`Soa::gain_at_output_power`], and [`comnum_core::Error::Config`] for a bandwidth
    /// that is not positive.
    pub fn nonlinear_nsr(&self, p_out_w: f64, bandwidth_hz: f64) -> Result<f64> {
        ensure(bandwidth_hz > 0.0 && bandwidth_hz.is_finite(), || {
            format!("the bandwidth must be positive, got {bandwidth_hz} Hz")
        })?;
        let g = self.gain_at_output_power(p_out_w)?;
        let q = p_out_w / dbm2w(self.p_sat_dbm);
        let alpha = self.linewidth_enhancement;
        let compression = (1.0 - 1.0 / g) * (1.0 - 1.0 / g);
        Ok((1.0 + alpha * alpha) / 4.0 / (1.0 + q) * (q * q) * compression
            / (2.0 * bandwidth_hz * self.carrier_lifetime_s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use comnum_core::Error;
    use comnum_core::rng::Rng;
    use comnum_math::lin2db;
    use std::f64::consts::PI;

    const NP_TO_DB: f64 = 10.0 / LN_10;

    /// Ó Dúill and Barry 2015, Table I: $h_{0} = 10.5$, $a = 4$ (Np), 28.2 dB of gain.
    fn oduill_table_1() -> Soa {
        Soa {
            gain_db: 6.5 * NP_TO_DB,
            p_sat_dbm: 10.0,
            carrier_lifetime_s: 100e-12,
            linewidth_enhancement: 5.0,
            internal_loss_db: 4.0 * NP_TO_DB,
        }
    }

    /// One of `k` equal sections of `soa`: $h_{0}/k$ and $a/k$.
    fn section(soa: &Soa, k: usize) -> Soa {
        Soa { gain_db: soa.gain_db / k as f64, internal_loss_db: soa.internal_loss_db / k as f64, ..soa.clone() }
    }

    /// A field of Gaussian samples of mean power `p` (W).
    fn gaussian_field(n: usize, p: f64, seed: u64) -> Vec<C64> {
        let mut rng = Rng::new(seed);
        (0..n).map(|_| rng.complex_gaussian() * p.sqrt()).collect()
    }

    #[test]
    fn the_static_gain_satisfies_the_gain_curves_of_hafermann() {
        let soa = Soa { gain_db: 20.0, ..Soa::default() };
        let p_sat = dbm2w(soa.p_sat_dbm);
        let h0 = 20.0 / NP_TO_DB;
        for p_in_dbm in [-20.0, 0.0, 10.0, 20.0] {
            let p_in = dbm2w(p_in_dbm);
            let g = soa.steady_state_gain(p_in).unwrap();
            let p_out = g * p_in;
            // eq. (26): ln(Pout/Pin) + (Pout - Pin)/Psat = h0
            assert!((g.ln() + (p_out - p_in) / p_sat - h0).abs() < 1e-12, "{p_in_dbm} dBm");
            // eq. (27): the same gain from the output side
            assert!((soa.gain_at_output_power(p_out).unwrap() / g - 1.0).abs() < 1e-12, "{p_in_dbm} dBm");
        }
        assert!((soa.steady_state_gain(0.0).unwrap() - 100.0).abs() < 1e-9);
        // Hafermann, Sec. IV-A: more than 4 dB of compression at Pout = Psat (6.61 dB from 10)
        let g = Soa::default().gain_at_output_power(dbm2w(24.0)).unwrap();
        assert!((g - 4.58).abs() < 5e-3, "{g}");
    }

    #[test]
    fn a_continuous_wave_is_amplified_by_the_static_gain_and_chirped_by_minus_alpha_h_over_two() {
        for soa in [Soa::default(), oduill_table_1()] {
            let p_in = dbm2w(soa.p_sat_dbm - 12.0);
            let y = soa.amplify(&vec![C64::new(p_in.sqrt(), 0.0); 200], 50e9).unwrap();
            let g = soa.steady_state_gain(p_in).unwrap();
            for v in &y {
                assert!((v.norm_sqr() / p_in / g - 1.0).abs() < 1e-12);
            }
            // the phase is -αH/2 h with h = ln G + a
            let h = g.ln() + soa.internal_loss_db / NP_TO_DB;
            assert!((y[0] / y[0].norm() * cis(soa.linewidth_enhancement * h / 2.0)).arg().abs() < 1e-12);
        }
    }

    #[test]
    fn the_gain_follows_the_input_power_through_the_low_pass_of_hafermann_eq_40() {
        // a small modulation of the input power at f: the gain fluctuation is
        // -(G - 1)/(1 + Pout/Psat) · δP/Psat · 1/(1 + j 2π f τ_eff), τ_eff = τc/(1 + Pout/Psat)
        let soa = Soa::default();
        let (fs, p_sat) = (1e12, dbm2w(soa.p_sat_dbm));
        let p_in = dbm2w(12.0);
        let g = soa.steady_state_gain(p_in).unwrap();
        let q = g * p_in / p_sat;
        let tau_eff = soa.carrier_lifetime_s / (1.0 + q);
        let depth = 1e-4;
        for f in [1e9, 2e9, 5e9] {
            let n = (40.0 * fs / f) as usize; // 40 periods
            let power: Vec<f64> = (0..n).map(|k| p_in * (1.0 + depth * (2.0 * PI * f * k as f64 / fs).cos())).collect();
            let h = soa.integrated_gain(&power, fs).unwrap();
            // the response over the last 20 periods, against cos and sin
            let (start, h_mean) = (n / 2, h[n / 2..].iter().sum::<f64>() / (n - n / 2) as f64);
            let (mut c, mut s) = (0.0, 0.0);
            for (k, hk) in h.iter().enumerate().skip(start) {
                let w = 2.0 * PI * f * k as f64 / fs;
                c += (hk - h_mean) * w.cos();
                s += (hk - h_mean) * w.sin();
            }
            let m = (n - start) as f64 / 2.0;
            let measured = C64::new(c / m, s / m);
            let expected = -(g - 1.0) / (1.0 + q) * depth * p_in / p_sat / C64::new(1.0, -2.0 * PI * f * tau_eff);
            assert!((measured / expected - 1.0).norm() < 2e-3, "{f} Hz: {measured} against {expected}");
        }
    }

    #[test]
    fn without_internal_loss_the_lumped_model_is_exact_whatever_the_number_of_sections() {
        // Agrawal and Olsson: the integrated equation is exact for any gain profile, so four
        // sections in cascade amplify a modulated field as one (Ó Dúill and Barry, Sec. II).
        // Each section interpolates its own input power linearly between the samples: the
        // two agree to the second order in the sampling interval.
        let soa = Soa { gain_db: 20.0, ..Soa::default() };
        let error = |fs: f64| -> f64 {
            let f = 2e9;
            let n = (10.0 * fs / f) as usize;
            let e: Vec<C64> = (0..n)
                .map(|k| C64::new((dbm2w(8.0) * (1.0 + 0.8 * (2.0 * PI * f * k as f64 / fs).cos())).sqrt(), 0.0))
                .collect();
            let one = soa.amplify(&e, fs).unwrap();
            let mut four = e.clone();
            for _ in 0..4 {
                section(&soa, 4).apply(&mut four, fs).unwrap();
            }
            // after five periods: every section starts from its own static gain
            one[n / 2..].iter().zip(&four[n / 2..]).map(|(a, b)| (a / b - 1.0).norm()).fold(0.0, f64::max)
        };
        let (coarse, fine) = (error(200e9), error(400e9));
        assert!(coarse < 1e-4, "{coarse}");
        assert!(fine < coarse / 3.5, "{coarse} then {fine}");
    }

    #[test]
    fn with_internal_loss_one_section_is_within_one_db_of_forty_as_in_oduill_and_barry_fig_2() {
        // Ó Dúill and Barry 2015, Fig. 2 (p. 2) and Table I: one section against 40, a
        // continuous wave from -40 to 10 dBm, at most 1.0 dB apart (at about 0 dBm); three
        // sections within 0.12 dB
        let soa = oduill_table_1();
        let cascade = |k: usize, p_in: f64| -> f64 {
            let s = section(&soa, k);
            (0..k).fold(p_in, |p, _| p * s.steady_state_gain(p).unwrap())
        };
        let (mut d1, mut d3, mut at) = (0.0f64, 0.0f64, 0.0);
        for i in 0..=50 {
            let p_in = dbm2w(-40.0 + i as f64);
            let reference = lin2db(cascade(40, p_in));
            let e1 = (lin2db(cascade(1, p_in)) - reference).abs();
            if e1 > d1 {
                (d1, at) = (e1, -40.0 + i as f64);
            }
            d3 = d3.max((lin2db(cascade(3, p_in)) - reference).abs());
        }
        assert!((0.95..1.05).contains(&d1) && (-2.0..=2.0).contains(&at), "D(1) = {d1} dB at {at} dBm");
        assert!(d3 < 0.12, "D(3) = {d3} dB");
        // the unsaturated gain of Table I: 6.5 Np = 28.2 dB
        assert!((lin2db(soa.steady_state_gain(0.0).unwrap()) - 28.23).abs() < 0.01);
    }

    #[test]
    fn the_nonlinear_noise_is_the_gaussian_noise_model_of_hafermann_eq_14() {
        // Hafermann 2025, Fig. 6: τc = 100 ps, αH = 5, G0 = 10 dB, 20 channels over 1.5 THz;
        // the GN lines read -49.12 dB at Pout = Psat - 15.71 dB and -21.79 dB at Psat
        let soa = Soa { p_sat_dbm: 20.0, ..Soa::default() };
        for (offset_db, read_db) in [(-15.71, -49.12), (-8.07, -34.46), (0.0, -21.79)] {
            let nsr = soa.nonlinear_nsr(dbm2w(20.0 + offset_db), 1.5e12).unwrap();
            assert!((lin2db(nsr) - read_db).abs() < 0.1, "{offset_db} dB: {}", lin2db(nsr));
        }
        // the curve is a function of Pout/Psat only (the offset of the three curves of Fig. 6)
        let a = Soa { p_sat_dbm: 22.0, ..Soa::default() }.nonlinear_nsr(dbm2w(19.0), 1.5e12).unwrap();
        let b = Soa { p_sat_dbm: 24.0, ..Soa::default() }.nonlinear_nsr(dbm2w(21.0), 1.5e12).unwrap();
        assert!((a / b - 1.0).abs() < 1e-12);
        // 1/B and (1 + αH²)
        let base = soa.nonlinear_nsr(dbm2w(18.0), 1.5e12).unwrap();
        assert!((soa.nonlinear_nsr(dbm2w(18.0), 3e12).unwrap() / base - 0.5).abs() < 1e-12);
        let no_chirp = Soa { linewidth_enhancement: 0.0, ..soa.clone() }.nonlinear_nsr(dbm2w(18.0), 1.5e12).unwrap();
        assert!((base / no_chirp - 26.0).abs() < 1e-9);
    }

    #[test]
    fn the_two_polarisations_share_the_gain_of_their_total_power() {
        let soa = Soa::default();
        let x = gaussian_field(300, dbm2w(10.0), 4);
        let y = gaussian_field(300, dbm2w(10.0), 5);
        let mut both = vec![x.clone(), y.clone()];
        soa.apply_polarisations(&mut both, 100e9).unwrap();
        // one gain for both: the ratio output/input is the same on the two polarisations
        for k in 0..300 {
            assert!((both[0][k] / x[k] - both[1][k] / y[k]).norm() < 1e-12);
        }
        // a polarisation without power is the single-polarisation amplifier
        let mut alone = vec![x.clone(), vec![C64::new(0.0, 0.0); 300]];
        soa.apply_polarisations(&mut alone, 100e9).unwrap();
        assert_eq!(alone[0], soa.amplify(&x, 100e9).unwrap());
        assert!(matches!(soa.apply_polarisations(&mut [x, vec![C64::new(0.0, 0.0); 2]], 1e9), Err(Error::Shape(_))));
    }

    #[test]
    fn the_integration_is_deterministic_and_rejects_invalid_inputs() {
        let soa = Soa::default();
        let e = gaussian_field(64, 1e-2, 9);
        assert_eq!(soa.amplify(&e, 100e9).unwrap(), soa.amplify(&e, 100e9).unwrap());
        assert_eq!(soa.amplify(&[], 100e9).unwrap(), Vec::<C64>::new());
        let config = |r: Result<Vec<C64>>| matches!(r, Err(Error::Config(_)));
        assert!(config(soa.amplify(&e, 0.0)));
        assert!(config(Soa { gain_db: 0.0, ..Soa::default() }.amplify(&e, 1e9)));
        assert!(config(Soa { carrier_lifetime_s: -1.0, ..Soa::default() }.amplify(&e, 1e9)));
        assert!(config(Soa { internal_loss_db: -1.0, ..Soa::default() }.amplify(&e, 1e9)));
        assert!(config(soa.amplify(&[C64::new(f64::NAN, 0.0)], 1e9)));
        assert!(matches!(oduill_table_1().gain_at_output_power(1e-3), Err(Error::Config(_))));
        assert!(matches!(soa.nonlinear_nsr(1e-3, 0.0), Err(Error::Config(_))));
    }
}
