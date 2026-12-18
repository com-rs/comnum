//! Unit newtypes for the quantities that are routinely confused.
//!
//! A decibel value is a [`Db`], never a bare `f64`; an `E_{b}/N_{0}` is an [`EbN0`] and
//! an `E_{s}/N_{0}` an [`EsN0`], so that passing one where the other is expected is a
//! compile error. Conversions are explicit methods, never `From` impls that hide a
//! formula.
//!
//! [`Db`], [`Hertz`], [`Seconds`] and the decibel conversions of plain numbers
//! ([`db2lin`], [`lin2db`], [`db2amp`], [`amp2db`], [`dbm2w`], [`w2dbm`], [`db2np`],
//! [`np2db`]) are those of `dspnum_core::units`, re-exported here at their former path;
//! [`EbN0`] and [`EsN0`], quantities of a link, are defined here.
//!
//! # Model
//!
//! With `k` coded bits per symbol and a code rate `R`,
//!
//! $$
//! \left.\frac{E_{s}}{N_{0}}\right|_{\mathrm{dB}} = \left.\frac{E_{b}}{N_{0}}\right|_{\mathrm{dB}} + 10 \log_{10}(k R)
//! $$
//!
//! # Examples
//! ```
//! use comnum_core::units::{Db, EbN0};
//! let es = EbN0(Db(4.0)).to_es_n0(2.0, 1.0);       // QPSK, uncoded
//! assert!((es.0.0 - 7.0103).abs() < 1e-4);
//! assert!((Db(3.0).to_linear() - 1.9953).abs() < 1e-4);
//! assert!((Db::from_linear(10.0).0 - 10.0).abs() < 1e-12);
//! // the newtype and the function are one conversion
//! assert_eq!(Db(3.0).to_linear(), comnum_core::units::db2lin(3.0));
//! // 2.6 information bits per symbol (a shaped or coded constellation)
//! let es = EbN0(Db(4.0)).to_es_n0(2.6, 1.0);
//! assert!((es.0.0 - (4.0 + comnum_core::units::lin2db(2.6))).abs() < 1e-12);
//! ```

pub use dspnum_core::units::{Db, Hertz, Seconds, amp2db, db2amp, db2lin, db2np, dbm2w, lin2db, np2db, w2dbm};

/// Energy per information bit over the noise spectral density, `E_{b}/N_{0}`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
pub struct EbN0(pub Db);

/// Energy per symbol over the noise spectral density, `E_{s}/N_{0}`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
pub struct EsN0(pub Db);

impl EbN0 {
    /// Converts to `E_{s}/N_{0}` for `bits_per_symbol` coded bits per symbol at code
    /// rate `rate`: $E_{s}/N_{0} = E_{b}/N_{0} + 10 \log_{10}(k R)$ dB. The number of bits
    /// is real: the entropy of a shaped constellation, for instance.
    pub fn to_es_n0(self, bits_per_symbol: f64, rate: f64) -> EsN0 {
        EsN0(Db(self.0.0 + lin2db(bits_per_symbol * rate)))
    }
}

impl EsN0 {
    /// Converts to `E_{b}/N_{0}` for `bits_per_symbol` coded bits per symbol at code
    /// rate `rate` (the inverse of [`EbN0::to_es_n0`]).
    pub fn to_eb_n0(self, bits_per_symbol: f64, rate: f64) -> EbN0 {
        EbN0(Db(self.0.0 - lin2db(bits_per_symbol * rate)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_round_trip() {
        let eb = EbN0(Db(6.0));
        let back = eb.to_es_n0(4.0, 0.75).to_eb_n0(4.0, 0.75);
        assert!((back.0.0 - 6.0).abs() < 1e-12);
    }
}
