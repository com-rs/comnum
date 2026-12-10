//! The transfer of the relative intensity noise (RIN) of a Raman pump to the signal:
//! the frequency response from the pump power fluctuations to the signal power
//! fluctuations of a co- or counter-pumped amplifier.
//!
//! # Model
//!
//! The pump of a Raman amplifier is a laser whose power fluctuates, and stimulated
//! Raman scattering is fast enough (sub-picosecond) for every fluctuation of the pump
//! to modulate the gain of the signal; what limits the transfer is the averaging of the
//! pump fluctuations that a slice of the signal sees along the fibre (Fludger, Handerek
//! & Mears 2001; Bromage 2004, Sec. V-E). With the RIN of a wave the power spectral
//! density of its fluctuations over the square of its mean power, the signal RIN is the
//! pump RIN through a transfer function (Bromage 2004, eq. (17)),
//!
//! $$
//! \mathrm{RIN}_{s}(f) = H(f)\\, \mathrm{RIN}_{p}(f).
//! $$
//!
//! $H(f)$ follows from the coupled power equations of [`super`] with one undepleted
//! pump of launch power $P_{0}$, loss $\alpha_{p}$ and gain efficiency $C$ on a signal
//! of negligible power (the small-signal regime of Bromage 2004, eqs. (3)–(5)), the pump
//! power modulated by a small index $m$ at the frequency $f$: $P_{p}(0, t) = P_{0}
//! \left[1 + m \cos(2 \pi f t)\right]$. A slice of signal that leaves the fibre at $t$
//! was at $z$ at $t - (L - z)/v_{s}$ and met there the pump slice launched at
//! $t - (L - z)/v_{s} - z/v_{p}$ (co-propagating pump) or $t - (L - z)/v_{s} - (L -
//! z)/v_{p}$ (counter-propagating pump, launched at $z = L$). Its logarithmic gain,
//! $\ln G = -\alpha_{s} L + C \int_{0}^{L} P_{p}(z, \cdot)\\, dz$, is modulated by
//!
//! $$
//! \delta(f) = C P_{0} \left| \int_{0}^{L} e^{-\alpha_{p} u} e^{-i 2 \pi f \tau u}\\, du \right|
//! = C P_{0} \left| \frac{1 - e^{-(\alpha_{p} + i 2 \pi f \tau) L}}{\alpha_{p} + i 2 \pi f \tau} \right|,
//! $$
//!
//! with $\tau$ the delay per unit length between the two waves: the walk-off of
//! chromatic dispersion $\tau_{\mathrm{co}} = 1/v_{s} - 1/v_{p} = \int_{\lambda_{p}}^{\lambda_{s}}
//! D(\lambda)\\, d\lambda$ for a co-propagating pump (a few hundred ps/km), the sum of
//! the inverse group velocities $\tau_{\mathrm{counter}} = 1/v_{s} + 1/v_{p} \approx 2
//! n_{g}/c$ for a counter-propagating one (about 10 µs/km). For a small modulation the
//! signal power is modulated by the same $\delta$, so that
//!
//! $$
//! H(f) = \frac{\delta(f)^{2}}{m^{2}} \Big/ \frac{1}{1}
//! = \left(\frac{\ln G_{\mathrm{on\text{-}off}}}{L_{\mathrm{eff},p}}\right)^{2}
//! \left| \frac{1 - e^{-(\alpha_{p} + i 2 \pi f \tau) L}}{\alpha_{p} + i 2 \pi f \tau} \right|^{2},
//! \qquad L_{\mathrm{eff},p} = \frac{1 - e^{-\alpha_{p} L}}{\alpha_{p}},
//! $$
//!
//! where $C P_{0} = \ln G_{\mathrm{on\text{-}off}}/L_{\mathrm{eff},p}$ by Bromage 2004,
//! eq. (5). Its limits:
//!
//! - at zero frequency, $H(0) = (\ln G_{\mathrm{on\text{-}off}})^{2}$ for both
//!   directions: $20 \log_{10}(\ln G_{\mathrm{on\text{-}off}})$ in dB, 7.2 dB for 10 dB
//!   of on-off gain (the plateau of Bromage 2004, Fig. 16);
//! - for a long fibre ($\alpha_{p} L \gg 1$), a first-order low-pass $H(f) = H(0) /
//!   \left[1 + (2 \pi f \tau/\alpha_{p})^{2}\right]$ of 3-dB corner frequency
//!   $f_{c} = \alpha_{p}/(2 \pi \tau)$, 20 dB per decade beyond: about 1 kHz
//!   counter-pumped and tens of MHz co-pumped, the two numbers of Bromage 2004, Sec.
//!   V-E, for 100 km of non-zero dispersion fibre;
//! - for a short fibre the response has dips at the frequencies $f = k/(\tau L)$ where
//!   an integer number of cycles of the pump fluctuation fits in the fibre, as the 5 km
//!   of dispersion-compensating fibre of Bromage 2004, Fig. 16.
//!
//! The model keeps the assumptions of the closed form: one pump, undepleted, a signal
//! that does not saturate the gain, a modulation index small enough for the exponential
//! of the gain to be linearised, loss and group velocities constant along the fibre,
//! and no Rayleigh backscattering of the pump. Fludger, Handerek & Mears 2001 derive the
//! same transfer function from the same equations and extend it to pump depletion by
//! the signal; their text was not available to check the present equations against its
//! numbering (the card `validation/readings/fludger2001.md` is `unverified`), and the
//! limits above are checked against Bromage 2004, Sec. V-E and Fig. 16, which cite it.
//!
//! # Examples
//! ```
//! use comnum_channel::optical::raman::{Direction, RinTransfer};
//! // Bromage 2004, Fig. 16: 100 km of NZDF, 0.25 dB/km at the 1450 nm pump, D = 4.5
//! // ps/(nm km) and D' = 0.045 ps/(nm² km) at the 1550 nm signal, 10 dB of on-off gain
//! let co = RinTransfer::co_pumped(10.0, 100.0, 0.25, RinTransfer::walk_off_s_km(4.5, 0.045, 1550.0, 1450.0));
//! let counter = RinTransfer::counter_pumped(10.0, 100.0, 0.25, RinTransfer::counter_delay_s_km(1.468));
//! assert!((co.transfer_db(1.0)? - 7.24).abs() < 0.01);
//! // the corner frequencies: 40 MHz co-pumped, 1 kHz counter-pumped
//! assert!((co.corner_hz() / 40e6 - 1.0).abs() < 0.05);
//! assert!((counter.corner_hz() / 1e3 - 1.0).abs() < 0.1);
//! assert!(counter.transfer_db(1e6)? < co.transfer_db(1e6)? - 40.0);
//! # Ok::<(), comnum_core::Error>(())
//! ```
//!
//! # References
//!
//! 1. C. R. S. Fludger, V. Handerek and R. J. Mears, "Pump to signal RIN transfer in
//!    Raman fiber amplifiers," *J. Lightw. Technol.*, 19(8), 1140–1148, 2001 (and the
//!    correction, 20(2), 316, 2002).
//! 2. J. Bromage, "Raman amplification for fiber communications systems," *J. Lightw.
//!    Technol.*, 22(1), 79–93, 2004, Sec. V-E and Fig. 16.

use super::Direction;
use comnum_core::{Result, ensure};
use comnum_math::{C64, SPEED_OF_LIGHT, db2np, lin2db};

/// The pump-to-signal RIN transfer function of a Raman amplifier with one undepleted
/// pump (see the module).
#[derive(Clone, Debug, PartialEq)]
pub struct RinTransfer {
    /// The direction of the pump with respect to the signal.
    pub direction: Direction,
    /// The on-off gain of the signal (dB).
    pub on_off_gain_db: f64,
    /// The length of the pumped fibre (km).
    pub length_km: f64,
    /// The attenuation of the pump (dB/km).
    pub alpha_p_db_km: f64,
    /// The delay per unit length between the signal and the pump (s/km): the walk-off
    /// $\int_{\lambda_{p}}^{\lambda_{s}} D\\, d\lambda$ for a co-propagating pump
    /// ([`RinTransfer::walk_off_s_km`]), $1/v_{s} + 1/v_{p}$ for a counter-propagating
    /// one ([`RinTransfer::counter_delay_s_km`]); its sign does not matter.
    pub delay_s_km: f64,
}

impl RinTransfer {
    /// A co-pumped amplifier of `on_off_gain_db` over `length_km` of fibre of pump loss
    /// `alpha_p_db_km`, the signal and the pump walking off by `walk_off_s_km` per km.
    pub fn co_pumped(on_off_gain_db: f64, length_km: f64, alpha_p_db_km: f64, walk_off_s_km: f64) -> RinTransfer {
        RinTransfer { direction: Direction::Co, on_off_gain_db, length_km, alpha_p_db_km, delay_s_km: walk_off_s_km }
    }

    /// A counter-pumped amplifier of `on_off_gain_db` over `length_km` of fibre of pump
    /// loss `alpha_p_db_km`, the signal and the pump closing at `delay_s_km` per km
    /// ($1/v_{s} + 1/v_{p}$).
    pub fn counter_pumped(on_off_gain_db: f64, length_km: f64, alpha_p_db_km: f64, delay_s_km: f64) -> RinTransfer {
        RinTransfer { direction: Direction::Counter, on_off_gain_db, length_km, alpha_p_db_km, delay_s_km }
    }

    /// The walk-off per unit length (s/km) between a signal at `signal_nm` and a pump at
    /// `pump_nm` from the dispersion `d_ps_nm_km` and its slope `slope_ps_nm2_km` given
    /// at the signal wavelength, $\int_{\lambda_{p}}^{\lambda_{s}} \left[D + S (\lambda -
    /// \lambda_{s})\right] d\lambda = D\\, \Delta\lambda - S\\, \Delta\lambda^{2}/2$ with
    /// $\Delta\lambda = \lambda_{s} - \lambda_{p}$: 225 ps/km for the NZDF of Bromage
    /// 2004, Fig. 16 (4.5 and 0.045 at 1550 nm, pump at 1450 nm).
    pub fn walk_off_s_km(d_ps_nm_km: f64, slope_ps_nm2_km: f64, signal_nm: f64, pump_nm: f64) -> f64 {
        let dl = signal_nm - pump_nm;
        (d_ps_nm_km * dl - slope_ps_nm2_km * dl * dl / 2.0) * 1e-12
    }

    /// The closing delay per unit length (s/km) of a counter-propagating pump, $1/v_{s} +
    /// 1/v_{p} = 2 n_{g}/c$ for the group index `group_index` of the fibre (1.468 for
    /// silica at 1550 nm: 9.79 µs/km); the walk-off of dispersion is negligible against it.
    pub fn counter_delay_s_km(group_index: f64) -> f64 {
        2.0 * group_index / SPEED_OF_LIGHT * 1e3
    }

    fn check(&self) -> Result<()> {
        ensure(self.length_km > 0.0 && self.length_km.is_finite(), || {
            format!("rin transfer: length_km must be positive, got {}", self.length_km)
        })?;
        ensure(self.alpha_p_db_km >= 0.0 && self.alpha_p_db_km.is_finite(), || {
            format!("rin transfer: alpha_p_db_km must be non-negative, got {}", self.alpha_p_db_km)
        })?;
        ensure(self.on_off_gain_db.is_finite() && self.delay_s_km.is_finite(), || {
            "rin transfer: the on-off gain and the delay must be finite".into()
        })
    }

    /// $C P_{0} = \ln G_{\mathrm{on\text{-}off}} / L_{\mathrm{eff},p}$ (1/km).
    fn gain_rate_km(&self) -> f64 {
        let a = db2np(self.alpha_p_db_km);
        let l_eff = if a > 0.0 { (1.0 - (-a * self.length_km).exp()) / a } else { self.length_km };
        db2np(self.on_off_gain_db) / l_eff
    }

    /// The transfer $H(f)$ at `f_hz`, linear ($\mathrm{RIN}_{s}/\mathrm{RIN}_{p}$).
    ///
    /// # Errors
    /// [`comnum_core::Error::Config`] for a non-positive length or a negative loss.
    pub fn transfer(&self, f_hz: f64) -> Result<f64> {
        self.check()?;
        let a = db2np(self.alpha_p_db_km);
        let s = C64::new(a, 2.0 * std::f64::consts::PI * f_hz * self.delay_s_km.abs());
        let l = self.length_km;
        let integral = if s.norm() * l < 1e-9 { l } else { ((C64::new(1.0, 0.0) - (-s * l).exp()) / s).norm() };
        let d = self.gain_rate_km() * integral;
        Ok(d * d)
    }

    /// $10 \log_{10} H(f)$ at `f_hz` (dB).
    ///
    /// # Errors
    /// As [`RinTransfer::transfer`].
    pub fn transfer_db(&self, f_hz: f64) -> Result<f64> {
        Ok(lin2db(self.transfer(f_hz)?))
    }

    /// The transfer at every frequency of `f_hz` (dB).
    ///
    /// # Errors
    /// As [`RinTransfer::transfer`].
    pub fn transfer_db_at(&self, f_hz: &[f64]) -> Result<Vec<f64>> {
        f_hz.iter().map(|f| self.transfer_db(*f)).collect()
    }

    /// The transfer at zero frequency, $20 \log_{10}(\ln G_{\mathrm{on\text{-}off}})$ (dB).
    pub fn dc_db(&self) -> f64 {
        lin2db(db2np(self.on_off_gain_db).powi(2))
    }

    /// The 3-dB corner frequency of the long-fibre limit, $\alpha_{p}/(2 \pi \tau)$ (Hz);
    /// infinite without delay or loss.
    pub fn corner_hz(&self) -> f64 {
        db2np(self.alpha_p_db_km) / (2.0 * std::f64::consts::PI * self.delay_s_km.abs())
    }

    /// The 3-dB corner frequency of the transfer itself (Hz): the lowest frequency where
    /// $H(f) = H(0)/2$, found by bisection on a logarithmic grid from 1 Hz to 1 THz
    /// (`None` when the transfer does not fall by 3 dB in that range).
    ///
    /// # Errors
    /// As [`RinTransfer::transfer`].
    pub fn corner_measured_hz(&self) -> Result<Option<f64>> {
        let h0 = self.transfer(0.0)?;
        let target = h0 / 2.0;
        let mut lo = 0.0_f64;
        let mut hi = None;
        let mut f = 1.0;
        while f <= 1e12 {
            if self.transfer(f)? < target {
                hi = Some(f);
                break;
            }
            lo = f;
            f *= 1.1;
        }
        let Some(mut hi) = hi else { return Ok(None) };
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if self.transfer(mid)? < target {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Ok(Some(0.5 * (lo + hi)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nzdf(direction: Direction) -> RinTransfer {
        match direction {
            Direction::Co => {
                RinTransfer::co_pumped(10.0, 100.0, 0.25, RinTransfer::walk_off_s_km(4.5, 0.045, 1550.0, 1450.0))
            }
            Direction::Counter => {
                RinTransfer::counter_pumped(10.0, 100.0, 0.25, RinTransfer::counter_delay_s_km(1.468))
            }
        }
    }

    #[test]
    fn at_zero_frequency_the_transfer_is_the_log_of_the_on_off_gain_in_both_directions() {
        for d in [Direction::Co, Direction::Counter] {
            let t = nzdf(d);
            assert!((t.transfer_db(0.0).unwrap() - t.dc_db()).abs() < 1e-9);
            assert!((t.dc_db() - 20.0 * (10f64.ln()).log10()).abs() < 1e-12);
        }
        assert!((nzdf(Direction::Co).dc_db() - 7.24).abs() < 0.01);
    }

    #[test]
    fn the_counter_pumped_transfer_is_far_below_the_co_pumped_one_above_its_corner() {
        let co = nzdf(Direction::Co);
        let counter = nzdf(Direction::Counter);
        for f in [1e4, 1e5, 1e6, 1e7] {
            assert!(counter.transfer_db(f).unwrap() < co.transfer_db(f).unwrap() - 20.0, "{f}");
        }
        // 20 dB per decade beyond the corner
        let a = counter.transfer_db(1e5).unwrap();
        let b = counter.transfer_db(1e6).unwrap();
        assert!((a - b - 20.0).abs() < 0.1, "{a} {b}");
    }

    #[test]
    fn the_long_fibre_corner_frequencies_are_those_of_bromage_2004_sec_v_e() {
        let co = nzdf(Direction::Co);
        let counter = nzdf(Direction::Counter);
        assert!((RinTransfer::walk_off_s_km(4.5, 0.045, 1550.0, 1450.0) - 225e-12).abs() < 1e-15);
        assert!((co.corner_hz() / 40.7e6 - 1.0).abs() < 0.01, "{}", co.corner_hz());
        assert!((counter.corner_hz() / 936.0 - 1.0).abs() < 0.01, "{}", counter.corner_hz());
        // the closed form of the corner is that of the response for alpha_p L = 5.8
        for t in [&co, &counter] {
            let m = t.corner_measured_hz().unwrap().unwrap();
            assert!((m / t.corner_hz() - 1.0).abs() < 0.01, "{m} vs {}", t.corner_hz());
        }
    }

    #[test]
    fn a_short_fibre_has_dips_where_an_integer_number_of_cycles_fits_in_it() {
        // a lossless fibre: |sin(pi f tau L)/(pi f tau)|^2, zero at f = k/(tau L)
        let t = RinTransfer::co_pumped(10.0, 5.0, 0.0, 1.5e-8);
        let f1 = 1.0 / (1.5e-8 * 5.0);
        assert!(t.transfer(f1).unwrap() < 1e-20 * t.transfer(0.0).unwrap());
        assert!(t.transfer(1.5 * f1).unwrap() > 1e-3 * t.transfer(0.0).unwrap());
        // with loss the dips are finite but present
        let t = RinTransfer::co_pumped(10.0, 5.0, 0.51, 1.5e-8);
        assert!(t.transfer_db(f1).unwrap() < t.transfer_db(0.5 * f1).unwrap() - 10.0);
        assert!(t.transfer_db(1.5 * f1).unwrap() > t.transfer_db(f1).unwrap() + 5.0);
    }

    #[test]
    fn invalid_parameters_are_errors() {
        assert!(RinTransfer::co_pumped(10.0, 0.0, 0.25, 1e-10).transfer(0.0).is_err());
        assert!(RinTransfer::co_pumped(10.0, 10.0, -0.25, 1e-10).transfer(0.0).is_err());
        assert!(RinTransfer::co_pumped(f64::NAN, 10.0, 0.25, 1e-10).transfer(0.0).is_err());
    }
}
