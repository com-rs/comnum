//! The erbium-doped fibre amplifier (EDFA): a flat gain over its band and the amplified
//! spontaneous emission (ASE) (OptiCommPy `optic.models.devices.edfa`).
//!
//! # Model
//!
//! An ideal EDFA of gain $G$ and noise figure $F$ multiplies the field by $\sqrt{G}$ and
//! adds the ASE, a white circular complex Gaussian noise of power spectral density, in
//! each polarisation,
//!
//! $$
//! N_{\mathrm{ASE}} = (G - 1)\, n_{\mathrm{sp}}\, h f_{c}, \qquad
//! n_{\mathrm{sp}} = \frac{G F - 1}{2 (G - 1)}
//! $$
//!
//! (\[1\], eq. (54)), with $h$ Planck's constant and $f_{c}$ the carrier. Over a
//! simulation bandwidth equal to the sampling rate $f_{s}$, the noise variance per sample
//! is $N_{\mathrm{ASE}} f_{s}$; the noise is drawn independently in each polarisation.
//!
//! # Band
//!
//! Erbium amplifies around 1.55 µm only. An amplifier is built for the C band
//! (1530–1565 nm) or the L band (1565–1625 nm), the bands of \[2\] ([`ErbiumBand`]), and
//! the model holds inside its band alone: [`Edfa::check`] refuses a carrier outside it
//! (`Error::Config`), so that a link at 1310 nm or 850 nm cannot be amplified by an EDFA.
//! Inside the band the gain is flat: its spectrum (the ripple, the tilt over a WDM comb)
//! is not modelled.
//!
//! # Examples
//! ```
//! use comnum_hardware::optical::edfa::{Edfa, ErbiumBand};
//! use comnum_core::rng::Rng;
//! use comnum_math::{C64, nm2hz};
//! let amp = Edfa { gain_db: 20.0, ..Edfa::default() };
//! let mut y = vec![C64::new(1e-3, 0.0); 100_000];
//! amp.apply(&mut y, 32e9, &mut Rng::new(1)).unwrap();
//! let noise: f64 = y.iter().map(|v| (v - C64::new(1e-2, 0.0)).norm_sqr()).sum::<f64>() / y.len() as f64;
//! assert!((noise / amp.noise_variance(32e9) - 1.0).abs() < 0.02);
//! // the same amplifier at 1310 nm is refused; an L-band one takes 1600 nm
//! assert!(Edfa { fc_hz: nm2hz(1310.0), ..amp.clone() }.check().is_err());
//! assert!(Edfa { fc_hz: nm2hz(1600.0), band: ErbiumBand::L, ..amp }.check().is_ok());
//! ```
//!
//! # References
//!
//! 1. R.-J. Essiambre, G. Kramer, P. J. Winzer, G. J. Foschini and B. Goebel, "Capacity
//!    limits of optical fiber networks", *J. Lightw. Technol.*, 28(4), 2010.
//! 2. ITU-T, *Optical system design and engineering considerations*, G-series
//!    Recommendations, Supplement 39, 2016: the spectral bands of single-mode fibre
//!    systems (O, E, S, C, L, U).

use comnum_core::rng::Rng;
use comnum_core::{Error, Result, ensure};
use comnum_math::{C64, PLANCK, db2lin, nm2hz};

/// The ASE power spectral density of one polarisation (W/Hz) of an amplifier of power
/// gain `gain` and noise figure `nf` (both linear) at the frequency `freq_hz`,
///
/// $$
/// N_{\mathrm{ASE}} = (G - 1)\\, n_{sp}\\, h f, \qquad n_{sp} = \frac{G F - 1}{2 (G - 1)}
/// $$
///
/// (Essiambre et al. 2010, Eq. (54)), in the order of operations of OptiCommPy's `edfa`.
/// The one formula of [`Edfa::ase_psd`], of the GN model with Raman amplification and of
/// the amplifier after a Raman-pumped span (`comnum_channel::optical`); a gain of 1 has
/// no ASE only in the limit, so the callers skip it.
///
/// # Examples
/// ```
/// use comnum_hardware::optical::edfa::{Edfa, ase_density};
/// use comnum_math::db2lin;
/// let amp = Edfa::default();
/// assert_eq!(ase_density(db2lin(amp.gain_db), db2lin(amp.nf_db), amp.fc_hz), amp.ase_psd());
/// ```
pub fn ase_density(gain: f64, nf: f64, freq_hz: f64) -> f64 {
    (gain - 1.0) * ((gain * nf - 1.0) / (2.0 * (gain - 1.0))) * PLANCK * freq_hz
}

/// The band of an erbium-doped amplifier, as defined by ITU-T G.Sup39: the C band
/// (conventional, 1530–1565 nm) or the L band (long, 1565–1625 nm).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ErbiumBand {
    /// The C band, 1530–1565 nm (195.9–191.6 THz).
    #[default]
    C,
    /// The L band, 1565–1625 nm (191.6–184.5 THz).
    L,
}

impl ErbiumBand {
    /// The vacuum wavelengths (nm) of the edges of the band, shortest first.
    ///
    /// # Examples
    /// ```
    /// use comnum_hardware::optical::edfa::ErbiumBand;
    /// assert_eq!(ErbiumBand::C.wavelengths_nm(), (1530.0, 1565.0));
    /// assert_eq!(ErbiumBand::L.wavelengths_nm(), (1565.0, 1625.0));
    /// ```
    pub fn wavelengths_nm(self) -> (f64, f64) {
        match self {
            ErbiumBand::C => (1530.0, 1565.0),
            ErbiumBand::L => (1565.0, 1625.0),
        }
    }

    /// The frequencies (Hz) of the edges of the band, lowest first:
    /// $f = c / \lambda$ of [`ErbiumBand::wavelengths_nm`].
    pub fn frequencies_hz(self) -> (f64, f64) {
        let (short, long) = self.wavelengths_nm();
        (nm2hz(long), nm2hz(short))
    }

    /// Whether the frequency `f_hz` lies in the band, its edges included.
    pub fn contains(self, f_hz: f64) -> bool {
        let (lo, hi) = self.frequencies_hz();
        (lo..=hi).contains(&f_hz)
    }

    /// The band that contains the frequency `f_hz` (the C band at their common edge),
    /// `None` outside both.
    ///
    /// # Examples
    /// ```
    /// use comnum_hardware::optical::edfa::ErbiumBand;
    /// use comnum_math::nm2hz;
    /// assert_eq!(ErbiumBand::of_frequency(193.1e12), Some(ErbiumBand::C));
    /// assert_eq!(ErbiumBand::of_frequency(nm2hz(1590.0)), Some(ErbiumBand::L));
    /// assert_eq!(ErbiumBand::of_frequency(nm2hz(1310.0)), None);
    /// ```
    pub fn of_frequency(f_hz: f64) -> Option<ErbiumBand> {
        [ErbiumBand::C, ErbiumBand::L].into_iter().find(|b| b.contains(f_hz))
    }

    /// The name of the band, `C` or `L`.
    pub fn name(self) -> &'static str {
        match self {
            ErbiumBand::C => "C",
            ErbiumBand::L => "L",
        }
    }
}

impl std::str::FromStr for ErbiumBand {
    type Err = Error;

    /// `C` or `L` (case-insensitive).
    fn from_str(s: &str) -> Result<ErbiumBand> {
        match s.to_ascii_uppercase().as_str() {
            "C" => Ok(ErbiumBand::C),
            "L" => Ok(ErbiumBand::L),
            _ => Err(Error::Config(format!("the band of an EDFA is C or L, got {s:?}"))),
        }
    }
}

/// An ideal EDFA: a flat gain over its band and white ASE (see the module).
#[derive(Clone, Debug, PartialEq)]
pub struct Edfa {
    /// Gain (dB, > 0).
    pub gain_db: f64,
    /// Noise figure (dB, at least 3 dB, the quantum limit).
    pub nf_db: f64,
    /// Carrier frequency (Hz), inside [`Edfa::band`].
    pub fc_hz: f64,
    /// The band the amplifier is built for.
    pub band: ErbiumBand,
}

impl Default for Edfa {
    /// 20 dB gain, 4.5 dB noise figure at 193.1 THz, in the C band.
    fn default() -> Self {
        Edfa { gain_db: 20.0, nf_db: 4.5, fc_hz: 193.1e12, band: ErbiumBand::C }
    }
}

impl Edfa {
    /// Spontaneous-emission factor $n_{\mathrm{sp}} = (G F - 1)/(2(G - 1))$.
    pub fn n_sp(&self) -> f64 {
        let g = db2lin(self.gain_db);
        (g * db2lin(self.nf_db) - 1.0) / (2.0 * (g - 1.0))
    }

    /// ASE power spectral density $(G - 1) n_{\mathrm{sp}} h f_{c}$ (W/Hz), one
    /// polarisation ([`ase_density`]).
    pub fn ase_psd(&self) -> f64 {
        ase_density(db2lin(self.gain_db), db2lin(self.nf_db), self.fc_hz)
    }

    /// ASE variance per sample $\mathbb{E}|w|^{2}$ at the sampling rate `fs` (W).
    pub fn noise_variance(&self, fs: f64) -> f64 {
        self.ase_psd() * fs
    }

    /// Check that the carrier lies in the band of the amplifier.
    ///
    /// # Errors
    /// [`Error::Config`] for a carrier outside [`Edfa::band`], with the band that
    /// contains it if it is the other one.
    pub fn check_band(&self) -> Result<()> {
        if self.band.contains(self.fc_hz) {
            return Ok(());
        }
        let (short, long) = self.band.wavelengths_nm();
        let nm = 1e9 * comnum_math::SPEED_OF_LIGHT / self.fc_hz;
        let hint = match ErbiumBand::of_frequency(self.fc_hz) {
            Some(other) => format!("; it is in the {} band: an amplifier of that band takes it", other.name()),
            None => "; an erbium-doped amplifier covers the C band (1530–1565 nm) or the L band (1565–1625 nm)".into(),
        };
        Err(Error::Config(format!(
            "EDFA: the carrier {nm:.1} nm ({:.2} THz) is outside its {} band ({short}–{long} nm){hint}",
            self.fc_hz / 1e12,
            self.band.name()
        )))
    }

    /// Check the parameters: a positive gain, a noise figure of at least 3 dB and a
    /// carrier in the band ([`Edfa::check_band`]).
    ///
    /// # Errors
    /// [`Error::Config`] for a gain that is not positive, a noise figure below 3 dB or a
    /// carrier outside the band.
    pub fn check(&self) -> Result<()> {
        ensure(self.gain_db > 0.0, || format!("EDFA gain must be positive, got {} dB", self.gain_db))?;
        ensure(self.nf_db >= 3.0, || format!("EDFA noise figure must be at least 3 dB, got {}", self.nf_db))?;
        self.check_band()
    }

    /// Amplify one polarisation sampled at `fs`, in place.
    ///
    /// # Errors
    /// As [`Edfa::check`].
    pub fn apply(&self, x: &mut [C64], fs: f64, rng: &mut Rng) -> Result<()> {
        self.check()?;
        let g = db2lin(self.gain_db).sqrt();
        for v in x.iter_mut() {
            *v *= g;
        }
        let sd = self.noise_variance(fs).sqrt();
        for v in x.iter_mut() {
            *v += rng.complex_gaussian() * sd;
        }
        Ok(())
    }

    /// Amplify in place without noise (an ideal, noiseless gain).
    ///
    /// # Errors
    /// As [`Edfa::check_band`].
    pub fn apply_noiseless(&self, x: &mut [C64]) -> Result<()> {
        self.check_band()?;
        let g = db2lin(self.gain_db).sqrt();
        for v in x.iter_mut() {
            *v *= g;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The EDFA, the GN model with Raman amplification and the amplifier after a
    /// Raman-pumped span wrote the formula three times: the EDFA is bit-identical, the
    /// two others, `(G F - 1) h f` for both polarisations and `(G F - 1)/2 · h f` for one,
    /// differ by the rounding of the factor `(G - 1)/(G - 1)`.
    #[test]
    fn ase_density_is_the_former_formulas() {
        let mut worst: f64 = 0.0;
        for gain_db in [0.01, 0.5, 3.0, 10.0, 16.0, 20.0, 25.3, 40.0] {
            for nf_db in [3.0, 4.5, 5.0, 7.2] {
                for f in [186e12, 193.1e12, 196.7e12] {
                    let amp = Edfa { gain_db, nf_db, fc_hz: f, band: ErbiumBand::of_frequency(f).unwrap_or_default() };
                    let (g, nf) = (db2lin(gain_db), db2lin(nf_db));
                    assert_eq!(ase_density(g, nf, f), (g - 1.0) * amp.n_sp() * PLANCK * f);
                    let gn = (g * nf - 1.0) * PLANCK * f;
                    let raman = (g * nf - 1.0) / 2.0 * PLANCK * f;
                    worst = worst.max((2.0 * ase_density(g, nf, f) / gn - 1.0).abs());
                    worst = worst.max((ase_density(g, nf, f) / raman - 1.0).abs());
                }
            }
        }
        assert!(worst < 1e-15, "{worst}");
    }

    /// `apply` gives the samples of the former `v √G + w σ`, one complex Gaussian draw
    /// per sample, bit for bit.
    #[test]
    fn the_noise_is_that_of_the_former_inline_draws() {
        let amp = Edfa { gain_db: 17.3, nf_db: 5.1, ..Edfa::default() };
        let x: Vec<C64> = (0..257).map(|k| C64::new((k as f64).sin() * 1e-3, (k as f64 * 0.3).cos() * 1e-3)).collect();
        let mut y = x.clone();
        amp.apply(&mut y, 64e9, &mut Rng::new(12)).unwrap();
        let (g, s) = (db2lin(amp.gain_db).sqrt(), amp.noise_variance(64e9).sqrt());
        let mut rng = Rng::new(12);
        let former: Vec<C64> = x.iter().map(|&v| v * g + rng.complex_gaussian() * s).collect();
        assert_eq!(y, former);
    }

    /// The bands are those of ITU-T G.Sup39; the EDFA refuses a carrier outside its band
    /// and names the band that contains it.
    #[test]
    fn an_edfa_refuses_a_carrier_outside_its_band() {
        use comnum_math::nm2hz;
        for (nm, band) in [(1530.0, Some(ErbiumBand::C)), (1550.0, Some(ErbiumBand::C)), (1565.0, Some(ErbiumBand::C))]
        {
            assert_eq!(ErbiumBand::of_frequency(nm2hz(nm)), band, "{nm} nm");
        }
        for (nm, band) in [
            (1566.0, Some(ErbiumBand::L)),
            (1625.0, Some(ErbiumBand::L)),
            (1310.0, None),
            (1529.0, None),
            (1626.0, None),
            (850.0, None),
        ] {
            assert_eq!(ErbiumBand::of_frequency(nm2hz(nm)), band, "{nm} nm");
        }
        let c = Edfa::default();
        assert!(c.check().is_ok());
        let o = Edfa { fc_hz: nm2hz(1310.0), ..c.clone() };
        let err = o.check().unwrap_err().to_string();
        assert!(err.contains("1310.0 nm") && err.contains("C band"), "{err}");
        let mut x = vec![C64::new(1e-3, 0.0); 8];
        assert!(o.apply(&mut x, 32e9, &mut Rng::new(1)).is_err());
        assert!(o.apply_noiseless(&mut x).is_err());
        assert_eq!(x, vec![C64::new(1e-3, 0.0); 8], "a refused amplifier leaves the field");
        let l = Edfa { fc_hz: nm2hz(1600.0), ..c.clone() };
        assert!(l.check().unwrap_err().to_string().contains("in the L band"));
        assert!(Edfa { band: ErbiumBand::L, ..l }.check().is_ok());
        assert_eq!("l".parse::<ErbiumBand>().unwrap(), ErbiumBand::L);
        assert!("O".parse::<ErbiumBand>().is_err());
    }
}
