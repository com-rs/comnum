//! A wideband semiconductor optical amplifier: the classical segmented model of Morel and
//! Sharaiha, a carrier-density rate equation in each section, the material gain polynomial
//! of Leuthold, the amplified spontaneous emission (ASE) in pseudo-modes and the gain
//! compression of the intraband effects.
//!
//! # Model
//!
//! The amplifier, of length $L$, width $w$ and thickness $d$, is cut into $M$ sections of
//! length $L_{s} = L/M$ in which the carrier density $N_{k}$ is uniform. Driven by the
//! current $I$, it follows (\[1\], eqs. (23), (24), (27), (29))
//!
//! $$
//! \frac{dN_{k}}{dt} = \frac{I}{q L w d} - \left(A N_{k} + B N_{k}^{2} + C N_{k}^{3}\right) -
//! R_{\mathrm{sig}} - R_{\mathrm{ase}},
//! \qquad
//! R_{\mathrm{sig}} = \sum_{i} \frac{g^{(c)}_{m}(N_{k}, \lambda_{i})}{h \nu_{i}}
//! \frac{\Gamma P_{i}}{w d} \frac{e^{g_{n} L_{s}} - 1}{g_{n} L_{s}},
//! $$
//!
//! with $P_{i}$ the power of signal $i$ entering the section (its intensity in the active
//! region taken as $\Gamma P_{i}/(w d)$, the form of the classical models: \[1\] writes the
//! envelope in $\sqrt{\mathrm{W/m^{2}}}$ without stating the area) and $R_{\mathrm{ase}}$ the
//! same term for the ASE pseudo-modes plus the spontaneous emission generated in the
//! section (\[1\], eq. (28)). The material gain is the polynomial of Leuthold (\[1\], eq. (38);
//! \[2\]),
//!
//! $$
//! g_{m}(N, \lambda) = g_{p}(N)\left(3\kappa^{2} + 2\kappa^{3}\right),\quad
//! \kappa = \frac{\lambda - \lambda_{z}(N)}{\lambda_{z}(N) - \lambda_{p}(N)},
//! $$
//!
//! zero beyond $\lambda_{z}$, with $g_{p} = a_{0}(N - N_{0}) + a_{0} a_{1} N_{0} e^{-N/N_{0}}$ and
//! $\lambda_{p}$, $\lambda_{z}$ quadratic in $N - N_{0}$; the net modal gain is
//! $g_{n} = \Gamma g_{m} - \alpha$ with the confinement $\Gamma$ and the losses $\alpha$ linear
//! in $N$ and $\lambda$ (\[1\], eqs. (37)–(41)). The intraband effects compress the gain,
//! $g^{(c)}_{m} = g_{m} / (1 + \sum_{i} \epsilon_{i}(\lambda) S_{i})$, with $S_{i}$ the photon
//! density of signal $i$ and $\epsilon_{i}(\lambda) = \epsilon_{\mathrm{CH}} +
//! \epsilon_{\mathrm{SHB}} \lambda_{i} \mathscr{G}_{\Delta\lambda_{\mathrm{SHB}}}(\lambda - \lambda_{i})$
//! (\[1\], eqs. (47)–(51)).
//!
//! The ASE is a set of pseudo-modes of width $\Delta\nu$ between two wavelengths, carried as
//! intensities in both directions, $\mathscr{I}_{\mathrm{out}} = e^{g_{n} L_{s}}
//! \mathscr{I}_{\mathrm{in}} + \mathscr{I}_{\mathrm{sp}}$, $\mathscr{I}_{\mathrm{sp}} =
//! \frac{\Gamma}{w d} h\nu \frac{e^{g_{n} L_{s}} - 1}{g_{n}} 2 \Gamma \Delta\nu\, g'_{m}$, with the
//! spontaneous gain coefficient $g'_{m}$ of \[1\], eq. (42) (\[1\], eqs. (19)–(21)).
//!
//! In the time domain each signal envelope $E_{i}$ (√W) crosses a section as (\[1\], eq.
//! (36), in the convention of comnum, where a baseband frequency $\Omega$ is the optical
//! frequency $\omega_{i} - \Omega$)
//!
//! $$
//! E_{\mathrm{out}} = e^{\frac{1}{2} g^{(c)}_{n} L_{s}} e^{j\phi}
//! \left[E_{\mathrm{in}} + j a \frac{dE_{\mathrm{in}}}{dt} - \left(\frac{a^{2}}{2} + b\right)
//! \frac{d^{2}E_{\mathrm{in}}}{dt^{2}}\right],
//! \quad a = \frac{L_{s}}{2}\frac{\partial g^{(c)}_{n}}{\partial\omega},\;
//! b = \frac{L_{s}}{4}\frac{\partial^{2} g^{(c)}_{n}}{\partial\omega^{2}},
//! $$
//!
//! the second-order expansion of $e^{\frac{1}{2} g_{n}(\omega) L_{s}}$ around the carrier (the gain
//! slope and curvature; valid for pulses longer than about 1 ps), and the phase
//! $\phi = -\frac{\alpha_{H}}{2} \Gamma g_{m} L_{s} + \frac{\alpha_{\mathrm{CH}}}{2} \Gamma
//! \epsilon_{\mathrm{CH}} S\, g^{(c)}_{m} L_{s}$: the carrier-induced index change through the
//! linewidth enhancement factor $\alpha_{H}$ (the index parameters of \[1\], eq. (43), are not
//! published) and the carrier-heating term of \[1\], eq. (52).
//!
//! Departures from \[1\], each stated: the current is injected uniformly, $I/M$ per section
//! (no diode equivalent circuit, eqs. (30)–(31)); the time is retarded by the group delay
//! $L n_{g}/c$ (the signals travel forward only, their delays are equal); the ASE entering
//! each section is that of the starting steady state ([`SoaStart`]; its transport is not
//! dynamic, while its stimulated recombination follows $N_{k}(t)$); the phase uses
//! $\alpha_{H}$. The Auger coefficient of Table I of \[1\], $9.754\times 10^{-39}$
//! $\mathrm{m^{6}\,s^{-1}}$, gives $-36$ dB of gain at 150 mA; [`SoaMaterial::morel_2009`]
//! takes $9.754 \times 10^{-41}$, which gives 18.4 dB at 1570 nm and a gain peak at 1542 nm,
//! as the figures of \[1\] show (a unit slip assumed).
//!
//! # Numerics
//!
//! The steady state alternates forward and backward sweeps (signals and forward ASE, then
//! backward ASE), each carrier density the root of its rate equation (Illinois
//! regula falsi), until the densities change by less than $10^{-11}$ relative. In the time
//! domain the densities are integrated section after section by the classical fourth-order
//! Runge–Kutta method between the samples, the input powers interpolated linearly, in
//! sub-steps short enough for the local differential rate; the derivatives of the envelope
//! are central differences.
//!
//! # Examples
//! ```
//! use comnum_hardware::optical::WidebandSoa;
//! use comnum_math::{C64, lin2db};
//! let soa = WidebandSoa::default(); // Morel and Sharaiha 2009, Table I, 150 mA
//! let s = soa.steady_state(&[1e-6], &[1570e-9])?;
//! assert!(lin2db(s.gains[0]) > 15.0);
//! let e = vec![C64::new(1e-3, 0.0); 32];
//! let y = soa.amplify(&e, 1e12, 1570e-9)?;
//! assert!((y[20].norm_sqr() / e[20].norm_sqr() / s.gains[0] - 1.0).abs() < 1e-6);
//! # Ok::<(), comnum_core::Error>(())
//! ```
//!
//! # References
//! 1. P. Morel, A. Sharaiha, "Wideband time-domain transfer matrix model equivalent circuit
//!    for short pulse propagation in semiconductor optical amplifiers," *IEEE J. Quantum
//!    Electron.* 45(2), 103–116, 2009, eqs. (19)–(52), Table I.
//! 2. J. Leuthold, M. Mayer, J. Eckner, G. Guekos, H. Melchior, C. Zellweger, "Material gain of
//!    bulk 1.55 µm InGaAsP/InP semiconductor optical amplifiers approximated by a polynomial
//!    model," *J. Appl. Phys.* 87(1), 618–620, 2000.

use super::soa::expm1_ratio;
use comnum_core::{Error, Result, ensure, ensure_shape};
use comnum_math::search::regula_falsi;
use comnum_math::{C64, ELEMENTARY_CHARGE, PLANCK, SPEED_OF_LIGHT, cis};
use std::f64::consts::{LN_2, PI};

macro_rules! material {
    ($( $(#[$doc:meta])* $f:ident = $v:expr; )*) => {
        /// The material and geometry of a bulk SOA (see the module), SI units.
        #[derive(Clone, Debug, PartialEq)]
        pub struct SoaMaterial {
            $( $(#[$doc])* pub $f: f64, )*
        }

        impl SoaMaterial {
            /// The names of the parameters, as [`SoaMaterial::set`] takes them.
            pub const NAMES: &'static [&'static str] = &[$(stringify!($f)),*];

            /// The SOA of Morel and Sharaiha 2009, Table I, with the Auger coefficient
            /// $C = 9.754\times 10^{-41}$ $\mathrm{m^{6}\,s^{-1}}$ (see the module) and the group index
            /// 4.2 of their Appendix A-C.
            pub fn morel_2009() -> SoaMaterial {
                SoaMaterial { $( $f: $v, )* }
            }

            /// Set the parameter `name` (one of [`SoaMaterial::NAMES`]).
            ///
            /// # Errors
            /// [`comnum_core::Error::Config`] for an unknown name.
            pub fn set(&mut self, name: &str, value: f64) -> Result<()> {
                match name {
                    $( stringify!($f) => self.$f = value, )*
                    _ => return Err(Error::Config(format!("unknown SOA material parameter `{name}` (one of {})", Self::NAMES.join(", ")))),
                }
                Ok(())
            }

            /// The parameter `name`, `None` for an unknown name.
            pub fn get(&self, name: &str) -> Option<f64> {
                match name {
                    $( stringify!($f) => Some(self.$f), )*
                    _ => None,
                }
            }
        }
    };
}

material! {
    /// Active region length $L$ (m).
    length_m = 500e-6;
    /// Active region width $w$ (m).
    width_m = 2e-6;
    /// Active region thickness $d$ (m).
    thickness_m = 300e-9;
    /// Active region losses $\alpha_{0}$ at $N_{0}$, $\lambda_{0}$ (1/m).
    loss_active_per_m = 21692.0;
    /// Confinement region losses $\alpha_{c}$ (1/m).
    loss_cladding_per_m = 497.0;
    /// Losses at optical defaults $\alpha_{s}$ (1/m).
    loss_scattering_per_m = 395.0;
    /// Differential active losses $\alpha_{N}$ (m²).
    loss_carrier_m2 = 1.139e-21;
    /// Spectral active losses $\alpha_{\lambda}$ (1/m²).
    loss_wavelength_per_m2 = 0.0;
    /// Reference confinement factor $\Gamma_{0}$.
    confinement = 0.3;
    /// Differential confinement $\Gamma_{N}$ (m³).
    confinement_carrier_m3 = 9.914e-28;
    /// Spectral confinement $\Gamma_{\lambda}$ (1/m).
    confinement_wavelength_per_m = 10028.0;
    /// Transparency carrier density $N_{0}$ (1/m³).
    transparency_density_m3 = 6.5e23;
    /// Differential peak gain $a_{0}$ (m²).
    gain_a0_m2 = 2.617e-20;
    /// Convergence parameter $a_{1}$.
    gain_a1 = 1.2;
    /// Gain peak wavelength at $N_{0}$, $\lambda_{0}$ (m).
    peak_wavelength_m = 1617e-9;
    /// First-order shift of the peak $b_{0}$ (m⁴).
    peak_b0_m4 = -3.783e-32;
    /// Second-order shift of the peak $b_{1}$ (m⁷).
    peak_b1_m7 = 2.017e-57;
    /// Zero-gain wavelength at $N_{0}$, $\lambda_{z0}$ (m).
    zero_wavelength_m = 1662e-9;
    /// First-order shift of the zero-gain wavelength $z_{0}$ (m⁴).
    zero_z0_m4 = 1.02e-32;
    /// Second-order shift of the zero-gain wavelength $z_{1}$ (m⁷).
    zero_z1_m7 = 4.012e-57;
    /// Spontaneous emission coefficient $K_{g}$.
    spontaneous_kg = 2.775;
    /// Shift of the spontaneous emission peak $\Delta\lambda_{se}$ (m).
    spontaneous_shift_m = -34.4e-9;
    /// Carrier-heating compression $\epsilon_{\mathrm{CH}}$ (m³).
    compression_ch_m3 = 0.3e-23;
    /// Linewidth enhancement factor of carrier heating $\alpha_{\mathrm{CH}}$.
    alpha_ch = 1.0;
    /// Spectral-hole-burning compression $\epsilon_{\mathrm{SHB}}$ (m³).
    compression_shb_m3 = 0.7e-23;
    /// FWHM of spectral hole burning $\Delta\lambda_{\mathrm{SHB}}$ (m).
    shb_width_m = 30e-9;
    /// Linear recombination $A$ (1/s).
    recombination_a_per_s = 2.302e8;
    /// Bimolecular recombination $B$ (m³/s).
    recombination_b_m3_s = 3.124e-18;
    /// Auger recombination $C$ (m⁶/s); Table I prints $9.754\times 10^{-39}$ (see the module).
    recombination_c_m6_s = 9.754e-41;
    /// Group index $n_{g}$.
    group_index = 4.2;
}

impl Default for SoaMaterial {
    /// [`SoaMaterial::morel_2009`].
    fn default() -> Self {
        SoaMaterial::morel_2009()
    }
}

impl SoaMaterial {
    /// Validate the parameters.
    ///
    /// # Errors
    /// [`comnum_core::Error::Config`] for a value that is not finite, a dimension, a density,
    /// a confinement or a group index that is not positive, or a zero-gain wavelength not
    /// above the peak wavelength.
    pub fn check(&self) -> Result<()> {
        for name in Self::NAMES {
            let v = self.get(name).unwrap_or(f64::NAN);
            ensure(v.is_finite(), || format!("the SOA material parameter `{name}` must be finite, got {v}"))?;
        }
        ensure(self.length_m > 0.0 && self.width_m > 0.0 && self.thickness_m > 0.0, || {
            "the dimensions of the active region must be positive".into()
        })?;
        ensure(self.transparency_density_m3 > 0.0 && self.group_index > 0.0, || {
            "the transparency density and the group index must be positive".into()
        })?;
        ensure(self.confinement > 0.0 && self.confinement <= 1.0, || {
            format!("the confinement factor must lie in (0, 1], got {}", self.confinement)
        })?;
        ensure(self.zero_wavelength_m > self.peak_wavelength_m, || {
            "the zero-gain wavelength must lie above the gain peak".into()
        })
    }

    /// The peak gain $g_{p}(N)$ (1/m), \[1\] eq. (38).
    pub fn peak_gain_per_m(&self, n: f64) -> f64 {
        let n0 = self.transparency_density_m3;
        self.gain_a0_m2 * (n - n0) + self.gain_a0_m2 * self.gain_a1 * n0 * (-n / n0).exp()
    }

    /// The wavelengths $(\lambda_{p}(N), \lambda_{z}(N))$ (m) of the gain peak and of zero gain.
    pub fn gain_wavelengths_m(&self, n: f64) -> (f64, f64) {
        let x = n - self.transparency_density_m3;
        (
            self.peak_wavelength_m + self.peak_b0_m4 * x + self.peak_b1_m7 * x * x,
            self.zero_wavelength_m + self.zero_z0_m4 * x + self.zero_z1_m7 * x * x,
        )
    }

    /// The material gain $g_{m}(N, \lambda)$ (1/m), \[1\] eq. (38).
    pub fn material_gain_per_m(&self, n: f64, wavelength_m: f64) -> f64 {
        let (lp, lz) = self.gain_wavelengths_m(n);
        cubic_gain(self.peak_gain_per_m(n), wavelength_m, lp, lz)
    }

    /// The spontaneous emission gain coefficient $g'_{m}(N, \lambda)$ (1/m), \[1\] eq. (42).
    pub fn spontaneous_gain_per_m(&self, n: f64, wavelength_m: f64) -> f64 {
        let (lp, lz) = self.gain_wavelengths_m(n);
        let lse = lp + self.spontaneous_shift_m;
        let l = if wavelength_m < lse { 2.0 * lse - wavelength_m } else { wavelength_m };
        self.spontaneous_kg * cubic_gain(self.peak_gain_per_m(n), l, lse, lz)
    }

    /// The confinement factor $\Gamma(N, \lambda)$, \[1\] eq. (39).
    pub fn confinement_factor(&self, n: f64, wavelength_m: f64) -> f64 {
        self.confinement
            + self.confinement_carrier_m3 * (n - self.transparency_density_m3)
            + self.confinement_wavelength_per_m * (wavelength_m - self.peak_wavelength_m)
    }

    /// The internal losses $\alpha(N, \lambda)$ (1/m), \[1\] eqs. (40)–(41).
    pub fn loss_per_m(&self, n: f64, wavelength_m: f64) -> f64 {
        let gamma = self.confinement_factor(n, wavelength_m);
        let active = self.loss_active_per_m
            + self.loss_carrier_m2 * (n - self.transparency_density_m3)
            + self.loss_wavelength_per_m2 * (wavelength_m - self.peak_wavelength_m);
        gamma * active + (1.0 - gamma) * self.loss_cladding_per_m + self.loss_scattering_per_m
    }

    /// The net modal gain $g_{n} = \Gamma g_{m} - \alpha$ (1/m), uncompressed, \[1\] eq. (37).
    pub fn net_gain_per_m(&self, n: f64, wavelength_m: f64) -> f64 {
        self.confinement_factor(n, wavelength_m) * self.material_gain_per_m(n, wavelength_m)
            - self.loss_per_m(n, wavelength_m)
    }

    /// The non-stimulated recombination $A N + B N^{2} + C N^{3}$ (1/(m³ s)), \[1\] eq. (29).
    pub fn recombination_m3_s(&self, n: f64) -> f64 {
        self.recombination_a_per_s * n + self.recombination_b_m3_s * n * n + self.recombination_c_m6_s * n * n * n
    }

    /// The compression denominator $1 + \sum_{i} \epsilon_{i}(\lambda) S_{i}$, \[1\] eqs. (47), (50)–(51).
    fn compression(&self, wavelength_m: f64, signals_m: &[f64], photons_m3: &[f64]) -> f64 {
        let w = self.shb_width_m;
        let mut d = 1.0;
        for (&li, &s) in signals_m.iter().zip(photons_m3) {
            let x = (wavelength_m - li) / w;
            let shape = 2.0 * LN_2.sqrt() / (w * PI.sqrt()) * (-4.0 * LN_2 * x * x).exp();
            d += (self.compression_ch_m3 + self.compression_shb_m3 * li * shape) * s;
        }
        d
    }
}

/// $g_{p}(3\kappa^{2} + 2\kappa^{3})$ of \[1\] eq. (38), zero above `lz`.
fn cubic_gain(gp: f64, l: f64, lp: f64, lz: f64) -> f64 {
    if l > lz {
        return 0.0;
    }
    let k = (l - lz) / (lz - lp);
    gp * (3.0 * k * k + 2.0 * k * k * k)
}

/// $(e^{x} - 1 - x)/x^{2}$, 1/2 at $x = 0$.
fn expm1_minus_x_ratio(x: f64) -> f64 {
    if x.abs() < 1e-4 { 0.5 + x / 6.0 } else { (x.exp_m1() - x) / (x * x) }
}

/// The carrier densities a time-domain run starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SoaStart {
    /// The steady state of the mean power of every signal: a stationary signal (data)
    /// whose transient of switching on is not simulated.
    #[default]
    MeanPower,
    /// The steady state of the powers of the first sample: an isolated event (a pulse
    /// preceded by its quiet level, a pump-probe measurement).
    FirstSample,
}

impl SoaStart {
    /// The name in the specifications and in Python: `"mean_power"` or `"first_sample"`.
    pub fn name(self) -> &'static str {
        match self {
            SoaStart::MeanPower => "mean_power",
            SoaStart::FirstSample => "first_sample",
        }
    }

    /// The start named `name` (see [`SoaStart::name`]).
    ///
    /// # Errors
    /// [`comnum_core::Error::Config`] for another name.
    pub fn parse(name: &str) -> Result<SoaStart> {
        match name {
            "mean_power" => Ok(SoaStart::MeanPower),
            "first_sample" => Ok(SoaStart::FirstSample),
            _ => Err(Error::Config(format!("unknown SOA start `{name}` (mean_power or first_sample)"))),
        }
    }
}

/// A wideband SOA driven by a current (see the module).
#[derive(Clone, Debug, PartialEq)]
pub struct WidebandSoa {
    /// The material and geometry.
    pub material: SoaMaterial,
    /// Bias current $I$ (A), injected uniformly.
    pub current_a: f64,
    /// Number of sections $M$.
    pub sections: usize,
    /// Number of ASE pseudo-modes (0 for no ASE).
    pub ase_modes: usize,
    /// Shortest wavelength of the ASE pseudo-modes (m).
    pub ase_min_wavelength_m: f64,
    /// Longest wavelength of the ASE pseudo-modes (m).
    pub ase_max_wavelength_m: f64,
    /// Linewidth enhancement factor $\alpha_{H}$ of the carrier-induced phase (not given in
    /// \[1\]; 0 for no carrier-induced phase).
    pub linewidth_enhancement: f64,
    /// Whether the envelope sees the gain slope and curvature ($a$, $b$ of the module).
    pub gain_dispersion: bool,
    /// The carrier densities a time-domain run starts from.
    pub start: SoaStart,
}

impl Default for WidebandSoa {
    /// The SOA of [`SoaMaterial::morel_2009`] at 150 mA in 8 sections, 25 ASE pseudo-modes
    /// from 1400 to 1700 nm, $\alpha_{H} = 5$, with the gain dispersion, from the mean power.
    fn default() -> Self {
        WidebandSoa {
            material: SoaMaterial::morel_2009(),
            current_a: 0.15,
            sections: 8,
            ase_modes: 25,
            ase_min_wavelength_m: 1400e-9,
            ase_max_wavelength_m: 1700e-9,
            linewidth_enhancement: 5.0,
            gain_dispersion: true,
            start: SoaStart::MeanPower,
        }
    }
}

/// The steady state of a [`WidebandSoa`] under continuous signals.
#[derive(Clone, Debug, PartialEq)]
pub struct SoaSteadyState {
    /// Carrier density of every section (1/m³), input side first.
    pub carrier_density_m3: Vec<f64>,
    /// Power gain of every signal (linear).
    pub gains: Vec<f64>,
    /// Centre wavelengths of the ASE pseudo-modes (m).
    pub ase_wavelengths_m: Vec<f64>,
    /// ASE power of every pseudo-mode at the output (W).
    pub ase_forward_w: Vec<f64>,
    /// ASE power of every pseudo-mode at the input, travelling backwards (W).
    pub ase_backward_w: Vec<f64>,
    /// Width $\Delta\nu$ of a pseudo-mode (Hz).
    pub ase_mode_width_hz: f64,
}

/// What one section needs, fixed for a call.
struct Setup<'a> {
    soa: &'a WidebandSoa,
    ls: f64,
    area: f64,
    pump: f64,
    signals_m: &'a [f64],
    ase_m: Vec<f64>,
    ase_dnu: f64,
}

impl Setup<'_> {
    fn new<'a>(soa: &'a WidebandSoa, signals_m: &'a [f64]) -> Setup<'a> {
        let m = &soa.material;
        let ls = m.length_m / soa.sections as f64;
        let (nu_lo, nu_hi) = (SPEED_OF_LIGHT / soa.ase_max_wavelength_m, SPEED_OF_LIGHT / soa.ase_min_wavelength_m);
        let j = soa.ase_modes;
        let ase_dnu = if j == 0 { 0.0 } else { (nu_hi - nu_lo) / j as f64 };
        let ase_m = (0..j).map(|i| SPEED_OF_LIGHT / (nu_lo + (i as f64 + 0.5) * ase_dnu)).collect();
        Setup {
            soa,
            ls,
            area: m.width_m * m.thickness_m,
            pump: soa.current_a / (ELEMENTARY_CHARGE * m.length_m * m.width_m * m.thickness_m),
            signals_m,
            ase_m,
            ase_dnu,
        }
    }

    fn mat(&self) -> &SoaMaterial {
        &self.soa.material
    }

    /// The photon densities $S_{i}$ (1/m³) of the signals of powers `p` (W), \[1\] eq. (49).
    fn photons(&self, n: f64, p: &[f64], s: &mut [f64]) {
        let m = self.mat();
        let vg = SPEED_OF_LIGHT / m.group_index;
        for ((si, &pi), &li) in s.iter_mut().zip(p).zip(self.signals_m) {
            let hnu = PLANCK * SPEED_OF_LIGHT / li;
            *si = m.confinement_factor(n, li) * pi / self.area * expm1_ratio(m.net_gain_per_m(n, li) * self.ls)
                / (hnu * vg);
        }
    }

    /// $(\Gamma, g^{(c)}_{m}, g^{(c)}_{n})$ at `l` under the photon densities `s`.
    fn gains(&self, n: f64, l: f64, s: &[f64]) -> (f64, f64, f64) {
        let m = self.mat();
        let gamma = m.confinement_factor(n, l);
        let gm = m.material_gain_per_m(n, l) / m.compression(l, self.signals_m, s);
        (gamma, gm, gamma * gm - m.loss_per_m(n, l))
    }

    /// The spontaneous intensity $\mathscr{I}_{sp}$ of pseudo-mode `l` and its rate $r_{sp}$.
    fn spontaneous(&self, n: f64, l: f64, s: &[f64], gamma: f64, gn: f64) -> (f64, f64) {
        let m = self.mat();
        let gsp = m.spontaneous_gain_per_m(n, l) / m.compression(l, self.signals_m, s);
        let rsp = 2.0 * gamma * self.ase_dnu * gsp;
        (gamma / self.area * PLANCK * SPEED_OF_LIGHT / l * self.ls * expm1_ratio(gn * self.ls) * rsp, rsp)
    }

    /// $dN/dt$ (1/(m³ s)) for the signal powers `p` (W) and the ASE intensities `ase_in`
    /// entering the section (both directions summed), `s` a scratch buffer.
    fn rate(&self, n: f64, p: &[f64], ase_in: &[f64], s: &mut [f64]) -> f64 {
        self.photons(n, p, s);
        let mut r = self.pump - self.mat().recombination_m3_s(n);
        for (&pi, &li) in p.iter().zip(self.signals_m) {
            let (gamma, gm, gn) = self.gains(n, li, s);
            r -= gm / (PLANCK * SPEED_OF_LIGHT / li) * gamma * pi / self.area * expm1_ratio(gn * self.ls);
        }
        for (&ij, &lj) in ase_in.iter().zip(&self.ase_m) {
            let (gamma, gm, gn) = self.gains(n, lj, s);
            let (_, rsp) = self.spontaneous(n, lj, s, gamma, gn);
            r -= gm / (PLANCK * SPEED_OF_LIGHT / lj) * ij * expm1_ratio(gn * self.ls);
            r -= 2.0 * gm * gamma / self.area * self.ls * expm1_minus_x_ratio(gn * self.ls) * rsp;
        }
        r
    }

    /// The carrier density that zeroes the rate equation.
    fn equilibrium(&self, p: &[f64], ase_in: &[f64], s: &mut [f64]) -> Result<f64> {
        let mut f = |n: f64| self.rate(n, p, ase_in, s);
        ensure_numerical(
            f(0.0) > 0.0,
            "the input power exceeds what the current can supply: no positive carrier density balances the rate equation",
        )?;
        let mut hi = 1e24;
        while f(hi) > 0.0 {
            hi *= 2.0;
            ensure_numerical(hi < 1e30, "no carrier density balances the rate equation")?;
        }
        Ok(regula_falsi(f, 0.0, hi, hi * 1e-15, 0.0, 400))
    }
}

fn ensure_numerical(ok: bool, msg: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(Error::Numerical(msg.into())) }
}

/// The static solution: densities, signal powers at the boundaries and the ASE intensities
/// at the boundaries (`fwd[k]` entering section `k`, `bwd[k]` leaving section `k` backwards).
struct Static {
    n: Vec<f64>,
    p: Vec<Vec<f64>>,
    fwd: Vec<Vec<f64>>,
    bwd: Vec<Vec<f64>>,
}

impl WidebandSoa {
    /// Validate the parameters.
    ///
    /// # Errors
    /// [`comnum_core::Error::Config`] for invalid material parameters, a current that is
    /// negative or not finite, no section, more than 1000 pseudo-modes or an ASE band that
    /// is not an increasing pair of positive wavelengths.
    pub fn check(&self) -> Result<()> {
        self.material.check()?;
        ensure(self.current_a >= 0.0 && self.current_a.is_finite(), || {
            format!("the bias current must be non-negative, got {} A", self.current_a)
        })?;
        ensure(self.sections > 0, || "the SOA needs at least one section".into())?;
        ensure(self.ase_modes <= 1000, || format!("at most 1000 ASE pseudo-modes, got {}", self.ase_modes))?;
        ensure(
            self.ase_min_wavelength_m > 0.0
                && self.ase_max_wavelength_m > self.ase_min_wavelength_m
                && self.ase_max_wavelength_m.is_finite(),
            || "the ASE band must be an increasing pair of positive wavelengths".into(),
        )?;
        ensure(self.linewidth_enhancement.is_finite(), || "the linewidth enhancement factor must be finite".into())
    }

    fn check_signals(&self, n_signals: usize, wavelengths_m: &[f64]) -> Result<()> {
        self.check()?;
        ensure_shape(n_signals == wavelengths_m.len(), || {
            format!("{n_signals} signals for {} wavelengths", wavelengths_m.len())
        })?;
        ensure(wavelengths_m.iter().all(|l| *l > 0.0 && l.is_finite()), || {
            "the signal wavelengths must be positive".into()
        })
    }

    fn solve_static(&self, setup: &Setup, p_in: &[f64]) -> Result<Static> {
        let (m, j, ns) = (self.sections, setup.ase_m.len(), p_in.len());
        let mut s = vec![0.0; ns];
        let dark = setup.equilibrium(&vec![0.0; ns], &vec![0.0; j], &mut s)?;
        let mut st = Static {
            n: vec![dark; m],
            p: vec![p_in.to_vec(); m + 1],
            fwd: vec![vec![0.0; j]; m + 1],
            bwd: vec![vec![0.0; j]; m + 1],
        };
        let mut ase_in = vec![0.0; j];
        for _ in 0..2000 {
            let mut change = 0.0f64;
            for k in 0..m {
                for (a, (f, b)) in ase_in.iter_mut().zip(st.fwd[k].iter().zip(&st.bwd[k + 1])) {
                    *a = f + b;
                }
                let n = setup.equilibrium(&st.p[k], &ase_in, &mut s)?;
                change = change.max(((n - st.n[k]) / n).abs());
                st.n[k] = n;
                setup.photons(n, &st.p[k], &mut s);
                for (i, &li) in setup.signals_m.iter().enumerate() {
                    st.p[k + 1][i] = st.p[k][i] * (setup.gains(n, li, &s).2 * setup.ls).exp();
                }
                for (jj, &lj) in setup.ase_m.iter().enumerate() {
                    let (gamma, _, gn) = setup.gains(n, lj, &s);
                    st.fwd[k + 1][jj] =
                        (gn * setup.ls).exp() * st.fwd[k][jj] + setup.spontaneous(n, lj, &s, gamma, gn).0;
                }
            }
            for k in (0..m).rev() {
                let n = st.n[k];
                setup.photons(n, &st.p[k], &mut s);
                for (jj, &lj) in setup.ase_m.iter().enumerate() {
                    let (gamma, _, gn) = setup.gains(n, lj, &s);
                    st.bwd[k][jj] =
                        (gn * setup.ls).exp() * st.bwd[k + 1][jj] + setup.spontaneous(n, lj, &s, gamma, gn).0;
                }
            }
            if change < 1e-11 {
                return Ok(st);
            }
        }
        Err(Error::Numerical("the steady state of the SOA did not converge in 2000 sweeps".into()))
    }

    /// The gain of a signal of no power at `l` in the state `st`.
    fn small_signal_gain(setup: &Setup, st: &Static, l: f64) -> f64 {
        let mut s = vec![0.0; setup.signals_m.len()];
        let sum: f64 =
            st.n.iter()
                .zip(&st.p)
                .map(|(&n, p)| {
                    setup.photons(n, p, &mut s);
                    setup.gains(n, l, &s).2
                })
                .sum();
        (sum * setup.ls).exp()
    }

    /// The steady state under continuous signals of input powers `p_in_w` (W) at the
    /// wavelengths `wavelengths_m` (see the module, "Numerics").
    ///
    /// # Errors
    /// [`comnum_core::Error::Config`] for invalid parameters, wavelengths or powers;
    /// [`comnum_core::Error::Shape`] for as many powers as wavelengths;
    /// [`comnum_core::Error::Numerical`] when the iteration does not converge or the input
    /// power is beyond what the current can supply.
    pub fn steady_state(&self, p_in_w: &[f64], wavelengths_m: &[f64]) -> Result<SoaSteadyState> {
        self.check_signals(p_in_w.len(), wavelengths_m)?;
        ensure(p_in_w.iter().all(|p| *p >= 0.0 && p.is_finite()), || "the input powers must be non-negative".into())?;
        let setup = Setup::new(self, wavelengths_m);
        let st = self.solve_static(&setup, p_in_w)?;
        let m = &self.material;
        let (first, last) = (st.n[0], st.n[self.sections - 1]);
        let gains = (0..p_in_w.len()).map(|i| st.p[self.sections][i] / p_in_w[i]).collect::<Vec<f64>>();
        let gains = gains
            .iter()
            .enumerate()
            .map(|(i, g)| if g.is_finite() { *g } else { Self::small_signal_gain(&setup, &st, wavelengths_m[i]) })
            .collect();
        let to_power = |i: f64, n: f64, l: f64| i * setup.area / m.confinement_factor(n, l);
        Ok(SoaSteadyState {
            carrier_density_m3: st.n.clone(),
            gains,
            ase_forward_w: st.fwd[self.sections]
                .iter()
                .zip(&setup.ase_m)
                .map(|(&i, &l)| to_power(i, last, l))
                .collect(),
            ase_backward_w: st.bwd[0].iter().zip(&setup.ase_m).map(|(&i, &l)| to_power(i, first, l)).collect(),
            ase_wavelengths_m: setup.ase_m.clone(),
            ase_mode_width_hz: setup.ase_dnu,
        })
    }

    /// Amplify the envelopes `signals` (√W, one vector per signal, of one length) sampled at
    /// `fs`, signal `i` carried at `wavelengths_m[i]`: the carrier densities driven by all of
    /// them, starting from the steady state of [`WidebandSoa::start`] (see the module). Two
    /// polarisations of one field are two signals at one wavelength.
    ///
    /// # Errors
    /// As [`WidebandSoa::steady_state`], [`comnum_core::Error::Shape`] for signals of
    /// different lengths, [`comnum_core::Error::Config`] for a sampling rate that is not
    /// positive or a sample that is not finite.
    pub fn apply_signals(&self, signals: &mut [Vec<C64>], wavelengths_m: &[f64], fs: f64) -> Result<()> {
        self.check_signals(signals.len(), wavelengths_m)?;
        ensure(fs > 0.0 && fs.is_finite(), || format!("the sampling rate {fs} Hz must be positive"))?;
        let len = signals.first().map_or(0, Vec::len);
        ensure_shape(signals.iter().all(|x| x.len() == len), || "the signals of an SOA must have one length".into())?;
        ensure(signals.iter().flatten().all(|v| v.re.is_finite() && v.im.is_finite()), || {
            "the samples must be finite".into()
        })?;
        if len == 0 {
            return Ok(());
        }
        let setup = Setup::new(self, wavelengths_m);
        let initial: Vec<f64> = match self.start {
            SoaStart::MeanPower => {
                signals.iter().map(|x| x.iter().map(C64::norm_sqr).sum::<f64>() / len as f64).collect()
            }
            SoaStart::FirstSample => signals.iter().map(|x| x[0].norm_sqr()).collect(),
        };
        let st = self.solve_static(&setup, &initial)?;
        let (ns, dt) = (signals.len(), 1.0 / fs);
        let mut ase_in = vec![0.0; setup.ase_m.len()];
        let (mut s, mut pa, mut pb, mut pm) = (vec![0.0; ns], vec![0.0; ns], vec![0.0; ns], vec![0.0; ns]);
        let mut density = vec![0.0; len];
        for k in 0..self.sections {
            for (a, (f, b)) in ase_in.iter_mut().zip(st.fwd[k].iter().zip(&st.bwd[k + 1])) {
                *a = f + b;
            }
            let power = |i: usize, t: usize| signals[i][t].norm_sqr();
            // the carrier density of the section at every sample
            let mut n = st.n[k];
            density[0] = n;
            for t in 1..len {
                for i in 0..ns {
                    pa[i] = power(i, t - 1);
                    pb[i] = power(i, t);
                    pm[i] = pa[i].max(pb[i]);
                }
                let h = 1e-6 * n.abs().max(1e20);
                let stiffness =
                    ((setup.rate(n + h, &pm, &ase_in, &mut s) - setup.rate(n, &pm, &ase_in, &mut s)) / h).abs();
                let sub = (dt * stiffness / 0.5).ceil().clamp(1.0, 1e6) as usize;
                let tau = dt / sub as f64;
                for q in 0..sub {
                    let (x0, x1) = (q as f64 / sub as f64, (q as f64 + 0.5) / sub as f64);
                    let x2 = (q as f64 + 1.0) / sub as f64;
                    let mut at = |x: f64, nn: f64, buf: &mut Vec<f64>| {
                        for i in 0..ns {
                            buf[i] = pa[i] + (pb[i] - pa[i]) * x;
                        }
                        setup.rate(nn, buf, &ase_in, &mut s)
                    };
                    let k1 = at(x0, n, &mut pm);
                    let k2 = at(x1, n + tau / 2.0 * k1, &mut pm);
                    let k3 = at(x1, n + tau / 2.0 * k2, &mut pm);
                    let k4 = at(x2, n + tau * k3, &mut pm);
                    n += tau / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                }
                density[t] = n;
            }
            self.propagate_section(&setup, signals, &density, dt);
        }
        Ok(())
    }

    /// Cross one section with the densities `density`, in place: every factor is computed
    /// from the powers at the section input before any signal is replaced.
    fn propagate_section(&self, setup: &Setup, signals: &mut [Vec<C64>], density: &[f64], dt: f64) {
        let (ns, len) = (signals.len(), density.len());
        let m = &self.material;
        let (mut s, mut p) = (vec![0.0; ns], vec![0.0; ns]);
        let h_omega = 2.0 * PI * 100e9;
        let mut factors = vec![vec![(C64::new(0.0, 0.0), 0.0, 0.0); len]; ns];
        for (t, &n) in density.iter().enumerate() {
            for (pq, x) in p.iter_mut().zip(signals.iter()) {
                *pq = x[t].norm_sqr();
            }
            setup.photons(n, &p, &mut s);
            let stot: f64 = s.iter().sum();
            for (i, &li) in setup.signals_m.iter().enumerate() {
                let (gamma, gmc, gnc) = setup.gains(n, li, &s);
                let phase = -self.linewidth_enhancement / 2.0 * gamma * m.material_gain_per_m(n, li) * setup.ls
                    + m.alpha_ch / 2.0 * gamma * m.compression_ch_m3 * stot * gmc * setup.ls;
                let amp = (gnc * setup.ls / 2.0).exp() * cis(phase);
                let (a, b) = if self.gain_dispersion {
                    let omega = 2.0 * PI * SPEED_OF_LIGHT / li;
                    let g = |w: f64| setup.gains(n, 2.0 * PI * SPEED_OF_LIGHT / w, &s).2;
                    let (gp, gm) = (g(omega + h_omega), g(omega - h_omega));
                    (
                        (gp - gm) / (2.0 * h_omega) * setup.ls / 2.0,
                        (gp - 2.0 * gnc + gm) / (h_omega * h_omega) * setup.ls / 4.0,
                    )
                } else {
                    (0.0, 0.0)
                };
                factors[i][t] = (amp, a, b);
            }
        }
        for (x, f) in signals.iter_mut().zip(&factors) {
            let at = |t: isize| x[t.clamp(0, len as isize - 1) as usize];
            let y: Vec<C64> = (0..len as isize)
                .map(|t| {
                    let (amp, a, b) = f[t as usize];
                    let d1 = (at(t + 1) - at(t - 1)) / (2.0 * dt);
                    let d2 = (at(t + 1) - at(t) * 2.0 + at(t - 1)) / (dt * dt);
                    amp * (at(t) + C64::new(0.0, a) * d1 - d2 * (a * a / 2.0 + b))
                })
                .collect();
            *x = y;
        }
    }

    /// [`WidebandSoa::apply_signals`] of one signal, returning the amplified envelope.
    ///
    /// # Errors
    /// As [`WidebandSoa::apply_signals`].
    pub fn amplify(&self, x: &[C64], fs: f64, wavelength_m: f64) -> Result<Vec<C64>> {
        let mut signals = [x.to_vec()];
        self.apply_signals(&mut signals, &[wavelength_m], fs)?;
        let [y] = signals;
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use comnum_math::lin2db;

    fn quiet() -> WidebandSoa {
        // no ASE, no carrier-induced phase: the gain alone
        WidebandSoa { ase_modes: 0, linewidth_enhancement: 0.0, ..WidebandSoa::default() }
    }

    fn tone(n: usize, p: f64, omega: f64, fs: f64) -> Vec<C64> {
        (0..n).map(|t| cis(omega * t as f64 / fs) * p.sqrt()).collect()
    }

    #[test]
    fn the_gain_polynomial_of_leuthold_peaks_at_lambda_p_and_vanishes_at_lambda_z() {
        let m = SoaMaterial::morel_2009();
        for n in [1.5e24, 2.9e24, 4e24] {
            let (lp, lz) = m.gain_wavelengths_m(n);
            let gp = m.peak_gain_per_m(n);
            assert!((m.material_gain_per_m(n, lp) / gp - 1.0).abs() < 1e-12);
            assert_eq!(m.material_gain_per_m(n, lz), 0.0);
            assert_eq!(m.material_gain_per_m(n, lz + 1e-9), 0.0);
            // the slope vanishes at the peak: a maximum
            let d = 1e-12;
            assert!(m.material_gain_per_m(n, lp + d) < gp && m.material_gain_per_m(n, lp - d) < gp);
            // eq. (42): the spontaneous coefficient peaks at λp + Δλse with Kg gp, symmetric below
            let lse = lp + m.spontaneous_shift_m;
            assert!((m.spontaneous_gain_per_m(n, lse) / (m.spontaneous_kg * gp) - 1.0).abs() < 1e-12);
            assert!(
                (m.spontaneous_gain_per_m(n, lse - 20e-9) / m.spontaneous_gain_per_m(n, lse + 20e-9) - 1.0).abs()
                    < 1e-12
            );
        }
        // Table I at N0, λ0: Γ = Γ0 and α = Γ0 α0 + (1 - Γ0) αc + αs, eqs. (39)-(41)
        let (n0, l0) = (m.transparency_density_m3, m.peak_wavelength_m);
        assert_eq!(m.confinement_factor(n0, l0), 0.3);
        assert!((m.loss_per_m(n0, l0) - (0.3 * 21692.0 + 0.7 * 497.0 + 395.0)).abs() < 1e-9);
        assert!((m.recombination_m3_s(1e24) - (2.302e32 + 3.124e30 + 9.754e31)).abs() < 1e18);
    }

    #[test]
    fn without_light_the_carriers_balance_the_current_and_the_gain_is_uniform() {
        let soa = quiet();
        let s = soa.steady_state(&[0.0], &[1550e-9]).unwrap();
        let m = &soa.material;
        let n = s.carrier_density_m3[0];
        let pump = soa.current_a / (ELEMENTARY_CHARGE * m.length_m * m.width_m * m.thickness_m);
        assert!((m.recombination_m3_s(n) / pump - 1.0).abs() < 1e-12);
        assert!(s.carrier_density_m3.iter().all(|x| (x / n - 1.0).abs() < 1e-12));
        assert!((s.gains[0].ln() / (m.net_gain_per_m(n, 1550e-9) * m.length_m) - 1.0).abs() < 1e-12);
        // with the Auger coefficient of Table I as printed there is no gain at 150 mA
        let mut printed = quiet();
        printed.material.recombination_c_m6_s = 9.754e-39;
        assert!(lin2db(printed.steady_state(&[0.0], &[1570e-9]).unwrap().gains[0]) < -30.0);
    }

    #[test]
    fn a_continuous_wave_crosses_the_time_model_with_the_gain_of_the_steady_state() {
        for soa in [WidebandSoa::default(), WidebandSoa { sections: 3, ..quiet() }] {
            for (p, l) in [(1e-5, 1570e-9), (3e-3, 1530e-9)] {
                let g = soa.steady_state(&[p], &[l]).unwrap().gains[0];
                let y = soa.amplify(&vec![C64::new(p.sqrt(), 0.0); 300], 2e12, l).unwrap();
                for v in &y {
                    assert!((v.norm_sqr() / p / g - 1.0).abs() < 1e-9, "{} against {g}", v.norm_sqr() / p);
                }
            }
        }
    }

    #[test]
    fn the_gain_saturates_and_the_ase_saturates_the_gain() {
        let soa = WidebandSoa::default();
        let g = |p: f64| lin2db(soa.steady_state(&[p], &[1550e-9]).unwrap().gains[0]);
        let (small, sat) = (g(1e-6), g(1e-3));
        assert!(small > sat + 5.0, "{small} {sat}");
        let quiet_gain = lin2db(quiet().steady_state(&[1e-6], &[1550e-9]).unwrap().gains[0]);
        assert!(quiet_gain > small, "the ASE depletes the carriers: {quiet_gain} against {small}");
        // the ASE comes out of both facets with equal power (symmetric amplifier, no signal)
        let s = soa.steady_state(&[0.0], &[1550e-9]).unwrap();
        let (f, b): (f64, f64) = (s.ase_forward_w.iter().sum(), s.ase_backward_w.iter().sum());
        assert!((f / b - 1.0).abs() < 1e-9 && f > 0.0);
    }

    #[test]
    fn the_gain_slope_operator_gives_a_detuned_tone_the_gain_of_its_wavelength() {
        // eq. (36): a weak tone at the baseband frequency Ω is the optical frequency ω_i - Ω
        // (comnum convention); it must see the static gain of that wavelength to second order
        let soa = quiet();
        let (fs, li) = (8e12, 1500e-9);
        let static_db = |l: f64| lin2db(soa.steady_state(&[0.0], &[l]).unwrap().gains[0]);
        for df in [-150e9, 150e9] {
            let omega = 2.0 * PI * df;
            let x = tone(400, 1e-9, omega, fs);
            let y = soa.amplify(&x, fs, li).unwrap();
            let measured = lin2db(y[200].norm_sqr() / x[200].norm_sqr());
            let l = SPEED_OF_LIGHT / (SPEED_OF_LIGHT / li - df);
            let flat = lin2db(
                WidebandSoa { gain_dispersion: false, ..soa.clone() }.amplify(&x, fs, li).unwrap()[200].norm_sqr()
                    / 1e-9,
            );
            assert!((measured - static_db(l)).abs() < 0.02, "{df}: {measured} against {} (flat {flat})", static_db(l));
            // (the 1-nW tone saturates the gain by about 1e-5 dB against the steady state of no power)
            assert!(
                (flat - static_db(li)).abs() < 1e-3 && (static_db(l) - static_db(li)).abs() > 0.1,
                "flat {flat}, carrier {}, detuned {}",
                static_db(li),
                static_db(l)
            );
        }
    }

    #[test]
    fn two_signals_at_one_wavelength_share_one_gain_like_two_polarisations() {
        let soa = WidebandSoa { gain_dispersion: false, ..WidebandSoa::default() };
        let x = tone(200, 1e-3, 2.0 * PI * 3e9, 1e12);
        let y: Vec<C64> =
            (0..200).map(|t| C64::new((1e-3 * (1.0 + 0.5 * (t as f64 / 20.0).sin())).sqrt(), 0.0)).collect();
        let mut both = vec![x.clone(), y.clone()];
        soa.apply_signals(&mut both, &[1550e-9, 1550e-9], 1e12).unwrap();
        for t in 0..200 {
            assert!((both[0][t] / x[t] - both[1][t] / y[t]).norm() < 1e-12);
        }
        // and the gain of one is that of the total power
        let total: Vec<C64> = (0..200).map(|t| C64::new((x[t].norm_sqr() + y[t].norm_sqr()).sqrt(), 0.0)).collect();
        let one = soa.amplify(&total, 1e12, 1550e-9).unwrap();
        for t in 0..200 {
            assert!(
                (one[t].norm_sqr() / total[t].norm_sqr() / (both[1][t].norm_sqr() / y[t].norm_sqr()) - 1.0).abs()
                    < 1e-9
            );
        }
    }

    #[test]
    fn a_pulse_depletes_the_gain_which_then_recovers() {
        // Morel and Sharaiha, Sec. VII: a 1-ps 200-fJ Gaussian pulse at 1550 nm, a CW probe at
        // 1570 nm (-15 dBm); the probe drops under the pulse and recovers over hundreds of ps
        let soa = WidebandSoa { start: SoaStart::FirstSample, ..WidebandSoa::default() };
        let fs = 4e12;
        let n = 8000;
        let sigma = 1e-12 / (2.0 * (2.0 * LN_2).sqrt());
        let peak = 200e-15 / (sigma * (2.0 * PI).sqrt());
        let pump: Vec<C64> = (0..n)
            .map(|t| C64::new((peak * (-((t as f64 - 400.0) / fs).powi(2) / (2.0 * sigma * sigma)).exp()).sqrt(), 0.0))
            .collect();
        let probe = vec![C64::new((10f64.powf(-1.5) * 1e-3).sqrt(), 0.0); n];
        let mut sig = vec![pump, probe];
        soa.apply_signals(&mut sig, &[1550e-9, 1570e-9], fs).unwrap();
        let p: Vec<f64> = sig[1].iter().map(C64::norm_sqr).collect();
        let (before, min) = (p[300], p[350..500].iter().copied().fold(f64::INFINITY, f64::min));
        assert!(min < 0.5 * before, "{min} against {before}");
        assert!(p[n - 1] > p[600] && p[n - 1] > 0.9 * before);
        assert!(sig.iter().flatten().all(|v| v.re.is_finite() && v.im.is_finite()));
    }

    #[test]
    fn parameters_are_set_by_name_and_invalid_inputs_are_errors() {
        let mut m = SoaMaterial::morel_2009();
        for name in SoaMaterial::NAMES {
            let v = m.get(name).unwrap();
            m.set(name, v).unwrap();
        }
        m.set("recombination_c_m6_s", 1e-41).unwrap();
        assert_eq!(m.recombination_c_m6_s, 1e-41);
        assert!(matches!(m.set("nope", 1.0), Err(Error::Config(_))));
        let soa = WidebandSoa::default();
        let e = vec![C64::new(1e-3, 0.0); 4];
        assert!(matches!(soa.apply_signals(&mut [e.clone()], &[1.55e-6, 1.56e-6], 1e12), Err(Error::Shape(_))));
        assert!(matches!(
            soa.apply_signals(&mut [e.clone(), vec![C64::new(0.0, 0.0); 3]], &[1.55e-6, 1.56e-6], 1e12),
            Err(Error::Shape(_))
        ));
        assert!(matches!(soa.amplify(&e, 0.0, 1.55e-6), Err(Error::Config(_))));
        assert!(matches!(WidebandSoa { sections: 0, ..soa.clone() }.amplify(&e, 1e12, 1.55e-6), Err(Error::Config(_))));
        assert!(matches!(soa.steady_state(&[-1.0], &[1.55e-6]), Err(Error::Config(_))));
        assert_eq!(soa.amplify(&[], 1e12, 1.55e-6).unwrap(), Vec::<C64>::new());
        assert_eq!(soa.amplify(&e, 1e12, 1.55e-6).unwrap(), soa.amplify(&e, 1e12, 1.55e-6).unwrap());
    }
}
