//! What the builders need besides the parameters of a block: [`BuildContext`], with
//! the fibre and Raman parameters of the specification.

use super::Params;
use super::schema::Mapping;
use comnum_channel::optical::fiber::Amplification;
use comnum_channel::optical::fiber::FiberParams;
use comnum_channel::optical::raman::{Direction, LumpedRaman, Raman, RamanGain, RamanPump, RamanResponse};
use comnum_core::{Error, Result, ensure};
use serde_json::{Map, Value as Json};
use std::path::PathBuf;

/// The meaning of the `fiber` parameter of the optical blocks.
pub(super) const FIBER_DOC: &str = "fibre parameters, merged over the `fiber` of the specification (see FiberParams); its `raman` mapping adds Raman pumps and ISRS";

/// What the builders of the blocks need besides their parameters.
#[derive(Clone, Debug, Default)]
pub struct BuildContext {
    /// The `fiber` mapping of the specification (defaults of every fibre block).
    pub fiber: Option<Json>,
    /// The directory of the specification (relative paths of files).
    pub base_dir: Option<PathBuf>,
    /// The name of the campaign (the files a block writes).
    pub name: Option<String>,
    /// The label of the condition the link is built for (the files a block writes).
    pub condition: Option<String>,
}

impl BuildContext {
    /// The fibre parameters of a block: the defaults of [`FiberParams`], then the
    /// specification's `fiber`, then the block's `fiber`.
    ///
    /// # Errors
    /// [`Error::Config`] for parameters that are not a valid fibre mapping.
    pub fn fiber(&self, block: Option<&Json>) -> Result<FiberParams> {
        Ok(FiberSpec::parse("fiber", Json::Object(self.fiber_map(block)?))?.fiber_params())
    }

    /// The Raman amplification of a block: the `raman` mapping of its merged `fiber`
    /// (see the optical blocks), `None` without one.
    ///
    /// # Errors
    /// [`Error::Config`] for a `raman` mapping that is not valid.
    pub fn raman(&self, block: Option<&Json>) -> Result<Option<Raman>> {
        let f = FiberSpec::parse("fiber", Json::Object(self.fiber_map(block)?))?;
        f.raman.map(|r| r.parse("raman")?.raman()).transpose()
    }

    fn fiber_map(&self, block: Option<&Json>) -> Result<Map<String, Json>> {
        merge_fiber(self.fiber.as_ref(), block)
    }

    /// The amplification after every span of a block, from its `amplification` value: a
    /// name (`edfa`, `ideal`, `none`) or the mapping `{raman: {…}}` of a lumped Raman
    /// amplifier (`LumpedRamanSpec`: the fibre of the module with its own `raman`
    /// pumps, `edfa_nf_db`, `step_km`).
    ///
    /// # Errors
    /// [`Error::Config`] for another value.
    pub fn amplification(v: &Json) -> Result<Amplification> {
        match v {
            Json::String(s) => s.parse(),
            Json::Object(_) => AmplificationSpec::parse("amplification", v.clone())?.amplification(),
            other => Err(Error::Config(format!("amplification: a name or a mapping {{raman: …}}, got {other}"))),
        }
    }

    /// A path relative to the specification.
    pub fn path(&self, p: &str) -> PathBuf {
        let p = PathBuf::from(p);
        match &self.base_dir {
            Some(d) if p.is_relative() => d.join(p),
            _ => p,
        }
    }
}

/// The fibre mapping of a block (or of a theory) merged over that of the
/// specification: the keys of `block` replace those of `spec`.
///
/// # Errors
/// [`Error::Config`] for a value that is not a mapping.
pub(crate) fn merge_fiber(spec: Option<&Json>, block: Option<&Json>) -> Result<Map<String, Json>> {
    let mut m = Map::new();
    for src in [spec, block].into_iter().flatten() {
        match src {
            Json::Object(o) => m.extend(o.clone()),
            Json::Null => {}
            other => return Err(Error::Config(format!("fiber must be a mapping, got {other}"))),
        }
    }
    Ok(m)
}

block_params! {
    /// The `fiber` mapping of a specification or of a block: the fields of
    /// [`FiberParams`], their defaults its own, and the Raman pumps of every span.
    pub(crate) struct FiberSpec {
        alpha_db_km: f64 [FiberParams::default().alpha_db_km => "0.2"] "dB/km", "attenuation α";
        d_ps_nm_km: f64 [FiberParams::default().d_ps_nm_km => "17.0"] "ps/(nm km)",
            "dispersion parameter D (positive for standard fibre at 1550 nm)";
        gamma_w_km: f64 [FiberParams::default().gamma_w_km => "1.3"] "1/(W km)", "nonlinear coefficient γ";
        span_km: f64 [FiberParams::default().span_km => "80.0"] "km", "length of one span";
        n_spans: usize [FiberParams::default().n_spans => "1"], "number of spans";
        fc_hz: f64 [FiberParams::default().fc_hz => "193.1e12"] "Hz", "carrier frequency";
        nf_db: f64 [FiberParams::default().nf_db => "4.5"] "dB", "noise figure of the amplifiers";
        slope_ps_nm2_km: f64 [FiberParams::default().slope_ps_nm2_km => "0.0"] "ps/(nm² km)",
            "dispersion slope S (the third-order dispersion), 0 for none";
        raman: Option<Mapping<RamanSpec>> [absent "no Raman pump"],
            "Raman amplification of every span (see comnum_channel::optical::raman)";
    }
}

impl FiberSpec {
    /// The fibre parameters.
    fn fiber_params(&self) -> FiberParams {
        FiberParams {
            alpha_db_km: self.alpha_db_km,
            d_ps_nm_km: self.d_ps_nm_km,
            gamma_w_km: self.gamma_w_km,
            span_km: self.span_km,
            n_spans: self.n_spans,
            fc_hz: self.fc_hz,
            nf_db: self.nf_db,
            slope_ps_nm2_km: self.slope_ps_nm2_km,
        }
    }
}

block_params! {
    /// The `amplification` mapping of a propagation block: the one kind that takes
    /// parameters, the lumped Raman amplifier.
    pub(crate) struct AmplificationSpec {
        raman: Mapping<LumpedRamanSpec> [required], "a lumped Raman amplifier after every span (see comnum_channel::optical::raman::lumped)";
    }
}

impl AmplificationSpec {
    /// The lumped Raman amplifier.
    fn amplification(&self) -> Result<Amplification> {
        Ok(Amplification::Raman(self.raman.parse("amplification raman")?.lumped()?))
    }
}

block_params! {
    /// The module of a lumped Raman amplifier: its fibre (the fields of [`FiberParams`],
    /// its length `span_km`), whose `raman` mapping holds its pumps, the EDFA after it
    /// and the step of its split step.
    pub(crate) struct LumpedRamanSpec {
        fiber: FiberSpec [flatten], "the fibre of the module (span_km its length) and, in its raman mapping, its pumps and gain";
        edfa_nf_db: Option<f64> [absent "the module alone"] "dB" >= 3, "an EDFA after the module restores every frequency to its launch power, with this noise figure";
        step_km: f64 [0.1] "km" > 0, "the step of the split step inside the module";
    }
}

impl LumpedRamanSpec {
    /// The lumped Raman amplifier.
    fn lumped(&self) -> Result<LumpedRaman> {
        let raman = match &self.fiber.raman {
            Some(r) => r.parse("amplification raman")?.raman()?,
            None => Raman { isrs: false, ..Raman::default() },
        };
        Ok(LumpedRaman { fiber: self.fiber.fiber_params(), raman, edfa_nf_db: self.edfa_nf_db, step_km: self.step_km })
    }
}

block_params! {
    /// The `raman` mapping of a fibre: the pumps and the settings of [`Raman`], their
    /// defaults its own.
    pub(crate) struct RamanSpec {
        pumps: Vec<Mapping<PumpSpec>> [serde_json::json!([]) => "[]"], "the pumps of every span, any number, co- or counter-propagating";
        aeff_um2: f64 [Raman::default().aeff_um2 => "80.0"] "µm²" > 0, "effective area";
        aeff_spectrum: Option<Mapping<AeffSpectrumSpec>> [absent "aeff_um2 at every frequency"],
            "the effective area against frequency (linear between the points, constant beyond); two waves couple through the mean of their areas";
        alpha_spectrum: Option<Mapping<AlphaSpectrumSpec>> [absent "alpha_db_km of the fibre at every frequency"],
            "the attenuation against frequency (linear between the points, constant beyond), of the signals and of the pumps without their own alpha_db_km";
        temperature_k: f64 [Raman::default().temperature_k => "300.0"] "K" > 0,
            "temperature, for the spontaneous Raman noise";
        isrs: bool [Raman::default().isrs => "true"], "the channels also exchange power (inter-channel stimulated Raman scattering)";
        step_km: f64 [Raman::default().step_km => "0.1"] "km" > 0, "grid of the power equations";
        slice_hz: f64 [Raman::default().slice_hz => "25e9"] "Hz" > 0, "slices of the spectrum of the field";
        gain: Option<Mapping<GainSpec>> [absent "standard single-mode fibre"], "the Raman gain curve";
        rayleigh_db_km: Option<f64> [absent "no double Rayleigh backscattering"] "dB/km",
            "Rayleigh backscatter coupling of the signals, 10 log10 of its value in 1/km (about -40 for transmission fibre): the double Rayleigh backscattering is counted as a noise";
    }
}

block_params! {
    /// A pump of the `raman` mapping.
    pub(crate) struct PumpSpec {
        wavelength_nm: Option<f64> [absent "frequency_thz"] "nm" > 0, "vacuum wavelength (or frequency_thz)";
        frequency_thz: Option<f64> [absent "wavelength_nm"] "THz" > 0, "frequency (or wavelength_nm)";
        power_mw: f64 [required] "mW" >= 0, "power launched at its end of the span";
        direction: String ["counter"] one_of ["co", "forward", "counter", "backward"],
            "co (forward, launched at z = 0) or counter (backward, launched at z = L)";
        alpha_db_km: Option<f64> [absent "that of the fibre"] "dB/km", "attenuation at the pump wavelength";
    }
}

block_params! {
    /// The effective area against frequency of the `raman` mapping.
    pub(crate) struct AeffSpectrumSpec {
        frequency_thz: Vec<f64> [required] "THz", "increasing frequencies of the points";
        aeff_um2: Vec<f64> [required] "µm²", "effective areas at the frequencies";
    }
}

block_params! {
    /// The attenuation against frequency of the `raman` mapping.
    pub(crate) struct AlphaSpectrumSpec {
        frequency_thz: Vec<f64> [required] "THz", "increasing frequencies of the points";
        alpha_db_km: Vec<f64> [required] "dB/km", "attenuations at the frequencies";
    }
}

/// The `(Hz, value)` points of a spectrum of the `raman` mapping.
///
/// # Errors
/// [`Error::Config`] when the two lists differ in length.
fn spectrum_points(name: &str, frequency_thz: &[f64], values: &[f64]) -> Result<Vec<(f64, f64)>> {
    if frequency_thz.len() != values.len() {
        return Err(Error::Config(format!(
            "raman {name}: {} frequencies for {} values",
            frequency_thz.len(),
            values.len()
        )));
    }
    Ok(frequency_thz.iter().zip(values).map(|(f, v)| (f * 1e12, *v)).collect())
}

block_params! {
    /// The Raman gain curve of the `raman` mapping: a measured table, a response-function
    /// model of silica scaled to a peak, or the linear gain of the ISRS closed forms.
    pub(crate) struct GainSpec {
        model: Option<String> [absent "the table or the slope"] one_of (RamanResponse::NAMES),
            "a Raman response model of silica: blow_wood (one damped oscillator, the peak only), lin_agrawal (plus the boson peak below 5 THz), hollenbeck_cantrell (13 modes, the whole spectrum to 40 THz)";
        peak_m_w: Option<f64> [absent "the peak of standard single-mode fibre, 3.33e-14"] "m/W" > 0,
            "the peak of a model, the gain coefficient times the effective area, g_R A_eff";
        slope_w_km_thz: Option<f64> [absent "the model or the table"] "1/(W·km·THz)" >= 0,
            "the linear gain of the ISRS closed forms (Semrau, Killey & Bayvel 2018) up to 14 THz, for the aeff_um2 of the mapping: 0.028 for standard fibre";
        offsets_thz: Option<Vec<f64>> [absent "the model or the slope"] "THz", "frequency offsets of a measured curve";
        gain_m_w: Option<Vec<f64>> [absent "the model or the slope"] "m/W", "the gain coefficient times the effective area, g_R A_eff, at the offsets";
        reference_thz: f64 [required] "THz", "pump frequency of the measurement or of the peak";
        pump_scaling: bool [true], "scale the efficiency of a pump with its frequency, f_p/f_ref (false: the offset alone, the coupling of GNPy up to version 2.4)";
    }
}

impl GainSpec {
    /// The gain curve of the mapping, for a fibre of `aeff_um2`.
    ///
    /// # Errors
    /// [`Error::Config`] unless exactly one of the model, the slope and the table is
    /// given, or for a peak without a model.
    fn gain(self, aeff_um2: f64) -> Result<RamanGain> {
        let reference_hz = self.reference_thz * 1e12;
        let table = self.offsets_thz.zip(self.gain_m_w);
        let given = [self.model.is_some(), self.slope_w_km_thz.is_some(), table.is_some()];
        ensure(given.iter().filter(|g| **g).count() == 1, || {
            "raman gain: one of model, slope_w_km_thz or the table (offsets_thz, gain_m_w)".into()
        })?;
        ensure(self.peak_m_w.is_none() || self.model.is_some(), || "raman gain: peak_m_w scales a model".into())?;
        let gain = if let Some(model) = &self.model {
            let peak = self.peak_m_w.unwrap_or_else(|| RamanGain::ssmf().peak().1);
            RamanGain::model(model.parse()?, peak, reference_hz)?
        } else if let Some(slope) = self.slope_w_km_thz {
            RamanGain::linear(slope, aeff_um2, reference_hz)?
        } else if let Some((offsets, gain)) = table {
            RamanGain::new(offsets.iter().map(|f| f * 1e12).collect(), gain, reference_hz)?
        } else {
            return Err(Error::Config("raman gain: offsets_thz and gain_m_w go together".into()));
        };
        Ok(gain.with_pump_scaling(self.pump_scaling))
    }
}

impl RamanSpec {
    /// The Raman amplification.
    fn raman(&self) -> Result<Raman> {
        let d = Raman::default();
        let pumps = self.pumps.iter().map(|p| p.parse("raman pump")?.pump()).collect::<Result<_>>()?;
        let gain = match &self.gain {
            None => d.gain.clone(),
            Some(g) => g.parse("raman gain")?.gain(self.aeff_um2)?,
        };
        let aeff_spectrum_um2 = match &self.aeff_spectrum {
            None => Vec::new(),
            Some(a) => {
                let a = a.parse("raman aeff_spectrum")?;
                spectrum_points("aeff_spectrum", &a.frequency_thz, &a.aeff_um2)?
            }
        };
        let alpha_spectrum_db_km = match &self.alpha_spectrum {
            None => Vec::new(),
            Some(a) => {
                let a = a.parse("raman alpha_spectrum")?;
                spectrum_points("alpha_spectrum", &a.frequency_thz, &a.alpha_db_km)?
            }
        };
        Ok(Raman {
            pumps,
            gain,
            aeff_um2: self.aeff_um2,
            aeff_spectrum_um2,
            alpha_spectrum_db_km,
            temperature_k: self.temperature_k,
            isrs: self.isrs,
            step_km: self.step_km,
            slice_hz: self.slice_hz,
            rayleigh_db_km: self.rayleigh_db_km,
            ..d
        })
    }
}

impl PumpSpec {
    /// The pump.
    fn pump(&self) -> Result<RamanPump> {
        let direction = match self.direction.as_str() {
            "co" | "forward" => Direction::Co,
            _ => Direction::Counter,
        };
        let frequency_hz = match (self.wavelength_nm, self.frequency_thz) {
            (Some(w), None) => comnum_math::nm2hz(w),
            (None, Some(f)) => f * 1e12,
            _ => return Err(Error::Config("raman: a pump needs wavelength_nm or frequency_thz".into())),
        };
        Ok(RamanPump { frequency_hz, power_w: self.power_mw * 1e-3, direction, alpha_db_km: self.alpha_db_km })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::ParamDefault;

    #[test]
    fn the_defaults_of_the_fibre_and_of_raman_are_those_of_com_channel() {
        let f = BuildContext::default().fiber(None).unwrap();
        assert_eq!(f, FiberParams::default());
        let r = RamanSpec::parse("raman", serde_json::json!({})).unwrap().raman().unwrap();
        assert_eq!(r, Raman::default());
        // the documented text is the value
        for p in FiberSpec::params().into_iter().chain(RamanSpec::params()) {
            if let ParamDefault::Value(v, text) = p.default {
                let shown: f64 = text.parse().unwrap_or(f64::NAN);
                let ok = v
                    .as_f64()
                    .map_or(serde_json::from_str::<serde_json::Value>(&text).ok().as_ref() == Some(&v), |x| x == shown);
                assert!(ok, "{}: {text} for {v}", p.name);
            }
        }
        // the choices of a pump are read without case
        let p = PumpSpec::parse("pump", serde_json::json!({"wavelength_nm": 1450, "power_mw": 100, "direction": "CO"}));
        assert_eq!(p.unwrap().pump().unwrap().direction, Direction::Co);
    }

    #[test]
    fn the_amplification_is_a_name_or_a_lumped_raman_module() {
        assert_eq!(BuildContext::amplification(&serde_json::json!("ideal")).unwrap(), Amplification::Ideal);
        let module = BuildContext::amplification(&serde_json::json!({"raman": {
            "span_km": 5.0, "alpha_db_km": 0.4, "d_ps_nm_km": -100.0, "gamma_w_km": 5.0,
            "raman": {"pumps": [{"wavelength_nm": 1450, "power_mw": 250, "direction": "counter", "alpha_db_km": 0.7}],
                      "gain": {"offsets_thz": [0.0, 40.0], "gain_m_w": [2.56e-13, 2.56e-13], "reference_thz": 206.75},
                      "isrs": false},
            "edfa_nf_db": 5.0,
        }}))
        .unwrap();
        let Amplification::Raman(m) = module else { panic!("{module:?}") };
        assert_eq!((m.fiber.span_km, m.fiber.alpha_db_km, m.edfa_nf_db, m.step_km), (5.0, 0.4, Some(5.0), 0.1));
        assert_eq!(m.raman.pumps.len(), 1);
        // without pumps, the module is a loss (no ISRS by default)
        let plain = BuildContext::amplification(&serde_json::json!({"raman": {"span_km": 5.0}})).unwrap();
        assert_eq!(plain.lumped().map(|m| m.raman.pumps.len()), Some(0));
        for bad in [
            serde_json::json!("raman"),
            serde_json::json!(3),
            serde_json::json!({"edfa": {}}),
            serde_json::json!({"raman": {"span_km": 5.0, "edfa_nf_db": 1.0}}),
        ] {
            assert!(BuildContext::amplification(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_spectra_of_the_raman_mapping_are_read_in_hertz() {
        let r = RamanSpec::parse(
            "raman",
            serde_json::json!({
                "aeff_spectrum": {"frequency_thz": [185.0, 220.0], "aeff_um2": [86.0, 72.0]},
                "alpha_spectrum": {"frequency_thz": [185.0, 193.0, 205.0], "alpha_db_km": [0.2, 0.19, 0.24]}
            }),
        )
        .unwrap()
        .raman()
        .unwrap();
        assert_eq!(r.aeff_spectrum_um2, vec![(185e12, 86.0), (220e12, 72.0)]);
        assert_eq!(r.alpha_spectrum_db_km, vec![(185e12, 0.2), (193e12, 0.19), (205e12, 0.24)]);
        // two lists of different lengths
        let bad = RamanSpec::parse(
            "raman",
            serde_json::json!({"alpha_spectrum": {"frequency_thz": [185.0], "alpha_db_km": []}}),
        );
        assert!(bad.unwrap().raman().is_err());
    }

    #[test]
    fn the_gain_of_the_raman_mapping_is_a_table_a_model_or_a_slope() {
        let raman =
            |gain: serde_json::Value| RamanSpec::parse("raman", serde_json::json!({"gain": gain})).unwrap().raman();
        // a model, scaled to the peak of standard single-mode fibre unless peak_m_w
        let ssmf = RamanGain::ssmf();
        let r = raman(serde_json::json!({"model": "hollenbeck_cantrell", "reference_thz": 206.0})).unwrap();
        assert_eq!(r.gain, RamanGain::model(RamanResponse::HollenbeckCantrell, ssmf.peak().1, 206e12).unwrap());
        let r = raman(
            serde_json::json!({"model": "blow_wood", "peak_m_w": 2e-14, "reference_thz": 206.0, "pump_scaling": false}),
        )
        .unwrap();
        assert_eq!(r.gain, RamanGain::model(RamanResponse::BlowWood, 2e-14, 206e12).unwrap().with_pump_scaling(false));
        // the slope, for the area of the mapping
        let r = RamanSpec::parse(
            "raman",
            serde_json::json!({"aeff_um2": 72.0, "gain": {"slope_w_km_thz": 0.028, "reference_thz": 193.0}}),
        )
        .unwrap()
        .raman()
        .unwrap();
        assert_eq!(r.gain, RamanGain::linear(0.028, 72.0, 193e12).unwrap());
        // a table
        let r = raman(serde_json::json!({"offsets_thz": [0.0, 13.0, 40.0], "gain_m_w": [0.0, 3e-14, 0.0], "reference_thz": 206.0}))
            .unwrap();
        assert_eq!(r.gain, RamanGain::new(vec![0.0, 13e12, 40e12], vec![0.0, 3e-14, 0.0], 206e12).unwrap());
        // none, two, half a table, a peak without a model, an unknown model
        for bad in [
            serde_json::json!({"reference_thz": 206.0}),
            serde_json::json!({"model": "lin_agrawal", "slope_w_km_thz": 0.028, "reference_thz": 206.0}),
            serde_json::json!({"model": "lin_agrawal", "offsets_thz": [0.0, 1.0], "gain_m_w": [0.0, 1e-14], "reference_thz": 206.0}),
            serde_json::json!({"offsets_thz": [0.0, 1.0], "reference_thz": 206.0}),
            serde_json::json!({"slope_w_km_thz": 0.028, "peak_m_w": 1e-14, "reference_thz": 206.0}),
            serde_json::json!({"model": "stolen", "reference_thz": 206.0}),
        ] {
            assert!(raman(bad.clone()).is_err(), "{bad}");
        }
    }
}
