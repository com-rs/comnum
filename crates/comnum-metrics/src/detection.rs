//! The performance of a detector: the ROC curve of its scores and the closed form of a
//! mean shift in Gaussian noise.
//!
//! # Model
//!
//! A detector compares a statistic $T$ to a threshold $\eta$. Over the scores $T_{0}$
//! without the event (hypothesis $\mathcal{H}_{0}$) and $T_{1}$ with it
//! ($\mathcal{H}_{1}$), its probabilities of false alarm and of detection are
//!
//! $$
//! P_{\mathrm{FA}}(\eta) = \Pr(T_{0} \ge \eta), \qquad P_{\mathrm{D}}(\eta) = \Pr(T_{1}
//! \ge \eta),
//! $$
//!
//! read by [`Roc::from_scores`] as the fractions of the scores at or above $\eta$; the
//! ROC curve is $P_{\mathrm{D}}$ against $P_{\mathrm{FA}}$ as $\eta$ falls, and its area
//! ([`Roc::auc`]) is the probability that a score with the event exceeds one without,
//! ties counting one half (the Mann–Whitney statistic). The detection of a preamble, of
//! a target, of an intrusion on a fibre are read the same way.
//!
//! For a statistic Gaussian under both hypotheses, of one variance and of means $d$
//! standard deviations apart (the *deflection* $d$; $d^{2} = N\, \mathrm{SNR}$ for a
//! known signal of $N$ samples in white noise), the curve has the closed form
//! ([`theory_pd`])
//!
//! $$
//! P_{\mathrm{D}} = Q\left(Q^{-1}(P_{\mathrm{FA}}) - d\right), \qquad \mathrm{AUC} =
//! Q\left(-d / \sqrt{2}\right).
//! $$
//!
//! # Examples
//! ```
//! use comnum_metrics::detection::{theory_pd, Roc};
//! use comnum_core::rng::Rng;
//! let mut rng = Rng::new(1);
//! let h0: Vec<f64> = (0..20_000).map(|_| rng.gaussian()).collect();
//! let h1: Vec<f64> = (0..20_000).map(|_| 2.0 + rng.gaussian()).collect();
//! let roc = Roc::from_scores(&h0, &h1)?;
//! assert!((roc.pd_at(0.01) - theory_pd(0.01, 2.0)).abs() < 0.02); // 0.37
//! # Ok::<(), comnum_core::Error>(())
//! ```
//!
//! # References
//!
//! 1. S. M. Kay, *Fundamentals of Statistical Signal Processing, Vol. II: Detection
//!    Theory*, Prentice Hall, 1998, Ch. 3 (Neyman–Pearson, the ROC curve, Eq. (3.10)).
//! 2. J. A. Hanley and B. J. McNeil, "The meaning and use of the area under a receiver
//!    operating characteristic (ROC) curve," *Radiology*, 143(1), 29–36, 1982.

use comnum_core::{Result, ensure, ensure_shape};
use comnum_math::{qfunc, qfuncinv};

/// A ROC curve: the probability of detection against the probability of false alarm,
/// one point per threshold, from $(0, 0)$ to $(1, 1)$.
///
/// # Examples
/// ```
/// use comnum_metrics::detection::Roc;
/// let roc = Roc::from_scores(&[0.1, 0.2, 0.3, 0.4], &[0.35, 0.5, 0.6, 0.7])?;
/// assert_eq!(roc.pd_at(0.0), 0.75);              // above every score without event
/// assert_eq!(roc.pd_at(0.25), 1.0);
/// assert!((roc.auc() - 15.0 / 16.0).abs() < 1e-12);
/// # Ok::<(), comnum_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Roc {
    /// The thresholds $\eta$, decreasing ($+\infty$ first).
    pub thresholds: Vec<f64>,
    /// $P_{\mathrm{FA}}(\eta)$, increasing.
    pub pfa: Vec<f64>,
    /// $P_{\mathrm{D}}(\eta)$, increasing.
    pub pd: Vec<f64>,
}

impl Roc {
    /// The ROC curve of the scores `h0` without the event and `h1` with it.
    ///
    /// # Errors
    /// [`comnum_core::Error::Shape`] for an empty set of scores,
    /// [`comnum_core::Error::Config`] for a score that is not finite.
    pub fn from_scores(h0: &[f64], h1: &[f64]) -> Result<Roc> {
        ensure_shape(!h0.is_empty() && !h1.is_empty(), || {
            "a ROC curve needs scores with and without the event".into()
        })?;
        ensure(h0.iter().chain(h1).all(|x| x.is_finite()), || "the scores must be finite".into())?;
        let descending = |v: &[f64]| {
            let mut v = v.to_vec();
            v.sort_by(|a, b| b.total_cmp(a));
            v
        };
        let (s0, s1) = (descending(h0), descending(h1));
        let (n0, n1) = (s0.len() as f64, s1.len() as f64);
        let mut roc = Roc { thresholds: vec![f64::INFINITY], pfa: vec![0.0], pd: vec![0.0] };
        let (mut i, mut j) = (0, 0);
        while i < s0.len() || j < s1.len() {
            let t = match (s0.get(i), s1.get(j)) {
                (Some(&a), Some(&b)) => a.max(b),
                (Some(&a), None) => a,
                (None, Some(&b)) => b,
                (None, None) => break,
            };
            while i < s0.len() && s0[i] >= t {
                i += 1;
            }
            while j < s1.len() && s1[j] >= t {
                j += 1;
            }
            roc.thresholds.push(t);
            roc.pfa.push(i as f64 / n0);
            roc.pd.push(j as f64 / n1);
        }
        Ok(roc)
    }

    /// The largest $P_{\mathrm{D}}$ of the thresholds whose $P_{\mathrm{FA}}$ does not
    /// exceed `pfa`.
    pub fn pd_at(&self, pfa: f64) -> f64 {
        self.pfa.iter().zip(&self.pd).filter(|&(&f, _)| f <= pfa).map(|(_, &d)| d).fold(0.0, f64::max)
    }

    /// The lowest threshold whose $P_{\mathrm{FA}}$ does not exceed `pfa`.
    pub fn threshold_at(&self, pfa: f64) -> f64 {
        self.pfa.iter().zip(&self.thresholds).filter(|&(&f, _)| f <= pfa).map(|(_, &t)| t).fold(f64::INFINITY, f64::min)
    }

    /// The area under the curve: the probability that a score with the event exceeds a
    /// score without, ties counting one half.
    pub fn auc(&self) -> f64 {
        self.pfa.windows(2).zip(self.pd.windows(2)).map(|(f, d)| (f[1] - f[0]) * (d[1] + d[0]) / 2.0).sum()
    }
}

/// The probability of detection $Q(Q^{-1}(P_{\mathrm{FA}}) - d)$ of a mean shift of
/// `deflection` $d$ standard deviations in Gaussian noise, at the false alarm `pfa`
/// (see the module).
///
/// # Examples
/// ```
/// use comnum_metrics::detection::theory_pd;
/// assert!((theory_pd(0.1, 0.0) - 0.1).abs() < 1e-7);    // no signal: chance
/// assert!(theory_pd(1e-6, 8.0) > 0.99);
/// ```
pub fn theory_pd(pfa: f64, deflection: f64) -> f64 {
    qfunc(qfuncinv(pfa) - deflection)
}

#[cfg(test)]
mod tests {
    use super::*;
    use comnum_core::Error;
    use comnum_core::rng::Rng;

    #[test]
    fn the_auc_is_the_mann_whitney_statistic_and_follows_the_gaussian_closed_form() {
        let mut rng = Rng::new(2);
        let h0: Vec<f64> = (0..400).map(|_| rng.gaussian()).collect();
        let h1: Vec<f64> = (0..300).map(|_| 1.5 + rng.gaussian()).collect();
        let roc = Roc::from_scores(&h0, &h1).unwrap();
        let wins: f64 = h1.iter().map(|a| h0.iter().filter(|b| a > *b).count() as f64).sum();
        assert!((roc.auc() - wins / (400.0 * 300.0)).abs() < 1e-12);
        assert!((roc.auc() - qfunc(-1.5 / 2f64.sqrt())).abs() < 0.04);
    }

    #[test]
    fn separated_scores_give_a_step_and_equal_scores_the_diagonal() {
        let step = Roc::from_scores(&[0.0, 1.0], &[2.0, 3.0]).unwrap();
        assert_eq!((step.auc(), step.pd_at(0.0)), (1.0, 1.0));
        assert_eq!(step.threshold_at(0.0), 2.0);
        let flat = Roc::from_scores(&[1.0; 5], &[1.0; 3]).unwrap();
        assert_eq!((flat.pfa.clone(), flat.pd.clone(), flat.auc()), (vec![0.0, 1.0], vec![0.0, 1.0], 0.5));
        assert!(matches!(Roc::from_scores(&[], &[1.0]), Err(Error::Shape(_))));
        assert!(matches!(Roc::from_scores(&[f64::NAN], &[1.0]), Err(Error::Config(_))));
    }
}
