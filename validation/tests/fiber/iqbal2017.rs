//! The lumped Raman module (`comnum::channel::optical::raman::LumpedRaman`) against M. A.
//! Iqbal et al., "Performance characterization of high gain, high output power and low
//! noise cascaded broadband discrete Raman amplifiers," *Proc. ICTON*, 2017, pp. 1–4: a
//! numerical study of discrete Raman amplifiers over 1530–1600 nm whose single-stage
//! designs come with every fibre parameter (Table 1) and the pump powers (Table 2).
//!
//! - **Figs. 2(a) and 3, IDF 6 km** (`iqbal2017_fig3`): the inverse-dispersion fibre
//!   (0.23 dB/km at 1550 nm and 0.30 at 1455 nm, 31 µm², $g_{R}/A_{\mathrm{eff}} = 1.3$
//!   W⁻¹km⁻¹, $\kappa = 1.2 \cdot 10^{-4}$ km⁻¹, $\gamma = 3.53$ W⁻¹km⁻¹) pumped backward
//!   by 300, 185, 100 and 200 mW at 1427, 1445, 1462 and 1490 nm, 15 channels of −10 dBm
//!   every 5 nm: the net gain of Fig. 2(a), the noise figure, the output OSNR in 1 nm and
//!   the self-phase-modulation phase $\gamma \int_{0}^{L} P\\, dz$ of Fig. 3. The paper
//!   gives one gain number per fibre and no spectrum shape: the shape is the measured
//!   silica spectrum of [`RamanGain::ssmf`] scaled so that its peak is the Table 1 value
//!   at the Table 1 area (a flat spectrum at that value gives 17 to 18 dB of net gain,
//!   not the figure's 10.8). The loss at the other wavelengths is linear between the two
//!   given points and constant beyond them; the temperature is 300 K (not given).
#![allow(clippy::unwrap_used, clippy::expect_used, reason = "test code: a failure is a test failure")]

use comnum::channel::optical::fiber::FiberParams;
use comnum::channel::optical::raman::{Direction, LumpedRaman, Raman, RamanGain, RamanPump};
use comnum::math::{PLANCK, SPEED_OF_LIGHT, lin2db, nm2hz};
use comnum_validation::card::Card;
use serde_json::json;

/// Table 1, IDF: effective area (µm²), peak Raman gain over area (1/(W·km)) and
/// nonlinear coefficient (1/(W·km)).
const AEFF_UM2: f64 = 31.0;
const GAIN_W_KM: f64 = 1.3;
const GAMMA_W_KM: f64 = 3.53;
/// The input power per channel (W): −10 dBm (Sec. 2).
const P_IN_W: f64 = 1e-4;

/// The IDF module of 6 km with the four backward pumps of Table 2.
fn idf_6km() -> LumpedRaman {
    let fiber = FiberParams { span_km: 6.0, alpha_db_km: 0.23, gamma_w_km: GAMMA_W_KM, ..FiberParams::default() };
    let pumps = [(1427.0, 0.300), (1445.0, 0.185), (1462.0, 0.100), (1490.0, 0.200)]
        .iter()
        .map(|&(nm, w)| RamanPump::at_wavelength(nm, w, Direction::Counter))
        .collect();
    // the silica shape scaled to the Table 1 peak at the Table 1 area
    let ssmf = RamanGain::ssmf();
    let gain = ssmf.clone().scaled(GAIN_W_KM / (ssmf.peak().1 / (AEFF_UM2 * 1e-12) * 1e3)).unwrap();
    let raman = Raman {
        pumps,
        gain,
        aeff_um2: AEFF_UM2,
        alpha_spectrum_db_km: vec![(nm2hz(1550.0), 0.23), (nm2hz(1455.0), 0.30)],
        rayleigh_db_km: Some(lin2db(1.2e-4)),
        ..Raman::default()
    };
    LumpedRaman::new(fiber, raman)
}

/// The 15 channels of the figures: 1530 to 1600 nm every 5 nm.
fn wavelengths_nm() -> Vec<f64> {
    (0..15).map(|i| 1530.0 + 5.0 * f64::from(i)).collect()
}

#[test]
fn iqbal_2017_figs_2a_and_3_idf_6km_single_stage() {
    let lambdas = wavelengths_nm();
    let signals: Vec<(f64, f64)> = lambdas.iter().map(|&nm| (nm2hz(nm), P_IN_W)).collect();
    let p = idf_6km().profile(&signals).unwrap();
    let mut card = Card::load("iqbal2017_fig3").unwrap();
    let mut gains = Vec::new();
    for (k, &lam) in lambdas.iter().enumerate() {
        let g_db = p.net_gain_db(k);
        gains.push(g_db);
        // the OSNR in 1 nm of the figure, both polarisations of the spontaneous noise
        let b_1nm_hz = SPEED_OF_LIGHT / (lam * 1e-9).powi(2) * 1e-9;
        let g = 10f64.powf(g_db / 10.0);
        let osnr_db = lin2db(P_IN_W * g / (p.ase_psd[k] * b_1nm_hz));
        // the noise figure with the multiple-path interference counted as noise: within
        // 0.03 dB of the ASE one on this short fibre (R² about −55 dB)
        let f_hz = nm2hz(lam);
        let nf_mpi = lin2db((p.ase_psd[k] + p.mpi_psd(b_1nm_hz)[k]) / (PLANCK * f_hz * g) + 1.0 / g);
        assert!((nf_mpi - p.noise_figure_db(k)).abs() < 0.03);
        card.check(&json!({"quantity": "net_gain_db", "wavelength_nm": lam}), g_db);
        card.check(&json!({"quantity": "nf_db", "wavelength_nm": lam}), p.noise_figure_db(k));
        card.check(&json!({"quantity": "osnr_db_1nm", "wavelength_nm": lam}), osnr_db);
        card.check(&json!({"quantity": "nps_rad", "wavelength_nm": lam}), GAMMA_W_KM * p.integral_w_km(k));
    }
    // the design target of Sec. 3: an average net gain of about 10.8 dB
    let mean = gains.iter().sum::<f64>() / gains.len() as f64;
    card.check(&json!({"claim": "average_net_gain_db"}), mean);
    let ripple = gains.iter().copied().fold(f64::MIN, f64::max) - gains.iter().copied().fold(f64::MAX, f64::min);
    card.check(&json!({"claim": "ripple_db"}), ripple);
    card.finish().unwrap();
}
