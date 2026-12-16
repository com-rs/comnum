//! The performance of a detector: the ROC curve of its scores and the closed form of a
//! mean shift in Gaussian noise.

use crate::{FArr, IntoPy, farr, fvec};
use comnum::metrics::detection::{self, Roc};
use pyo3::prelude::*;

/// The receiver operating characteristic of a detector from its scores: the probability
/// of detection against the probability of false alarm as the threshold falls.
///
/// Over the scores :math:`T_0` without the event and :math:`T_1` with it ([1]_, Ch. 3),
///
/// .. math::
///
///     P_{\mathrm{FA}}(\eta) = \Pr(T_0 \ge \eta), \qquad P_{\mathrm{D}}(\eta) = \Pr(T_1 \ge \eta),
///
/// read as the fractions of the scores at or above :math:`\eta`; the area under the
/// curve is the probability that a score with the event exceeds one without, ties
/// counting one half (the Mann–Whitney statistic, [2]_).
///
/// References:
///     .. [1] S. M. Kay, *Fundamentals of Statistical Signal Processing, Vol. II: Detection
///        Theory*, Prentice Hall, 1998.
///     .. [2] J. A. Hanley and B. J. McNeil, "The meaning and use of the area under a
///        receiver operating characteristic (ROC) curve," *Radiology*, 143(1), 29–36,
///        1982.
///
/// Examples:
///     >>> import comnum
///     >>> roc = comnum.Roc.from_scores([0.0, 1.0], [2.0, 3.0])
///     >>> roc.auc(), roc.pd_at(0.0), roc.threshold_at(0.0)
///     (1.0, 1.0, 2.0)
#[pyclass(name = "Roc", module = "comnum")]
#[derive(Clone)]
pub struct PyRoc {
    inner: Roc,
}

#[pymethods]
impl PyRoc {
    /// The curve of the scores `h0` without the event and `h1` with it.
    ///
    /// Args:
    ///     h0 (array_like): the scores under :math:`\mathcal{H}_0`.
    ///     h1 (array_like): the scores under :math:`\mathcal{H}_1`.
    ///
    /// Returns:
    ///     Roc: the curve.
    ///
    /// Raises:
    ///     ValueError: for an empty set of scores or a score that is not finite.
    #[staticmethod]
    fn from_scores(h0: &Bound<'_, PyAny>, h1: &Bound<'_, PyAny>) -> PyResult<PyRoc> {
        Ok(PyRoc { inner: Roc::from_scores(&fvec(h0)?, &fvec(h1)?).py()? })
    }

    /// numpy.ndarray: The thresholds :math:`\eta`, decreasing (:math:`+\infty` first).
    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> FArr<'py> {
        farr(py, self.inner.thresholds.clone())
    }

    /// numpy.ndarray: :math:`P_{\mathrm{FA}}(\eta)`, increasing.
    #[getter]
    fn pfa<'py>(&self, py: Python<'py>) -> FArr<'py> {
        farr(py, self.inner.pfa.clone())
    }

    /// numpy.ndarray: :math:`P_{\mathrm{D}}(\eta)`, increasing.
    #[getter]
    fn pd<'py>(&self, py: Python<'py>) -> FArr<'py> {
        farr(py, self.inner.pd.clone())
    }

    /// The largest probability of detection of the thresholds whose false alarm does
    /// not exceed `pfa`.
    ///
    /// Args:
    ///     pfa (float): the probability of false alarm allowed.
    ///
    /// Returns:
    ///     float: :math:`P_{\mathrm{D}}`.
    fn pd_at(&self, pfa: f64) -> f64 {
        self.inner.pd_at(pfa)
    }

    /// The lowest threshold whose false alarm does not exceed `pfa`.
    ///
    /// Args:
    ///     pfa (float): the probability of false alarm allowed.
    ///
    /// Returns:
    ///     float: the threshold.
    fn threshold_at(&self, pfa: f64) -> f64 {
        self.inner.threshold_at(pfa)
    }

    /// The area under the curve.
    ///
    /// Returns:
    ///     float: the area, in :math:`[0, 1]`.
    fn auc(&self) -> f64 {
        self.inner.auc()
    }

    fn __repr__(&self) -> String {
        format!("Roc({} thresholds, auc={})", self.inner.thresholds.len(), self.inner.auc())
    }
}

/// The probability of detection of a mean shift in Gaussian noise at a false alarm rate,
/// :math:`P_{\mathrm{D}} = Q(Q^{-1}(P_{\mathrm{FA}}) - d)`.
///
/// The deflection :math:`d` is the shift in standard deviations ([1]_, eq. (3.10));
/// :math:`d^2 = N\,\mathrm{SNR}` for a known signal of :math:`N` samples in white
/// noise.
///
/// Args:
///     pfa (float): the probability of false alarm.
///     deflection (float): the deflection :math:`d`.
///
/// Returns:
///     float: :math:`P_{\mathrm{D}}`.
///
/// References:
///     .. [1] S. M. Kay, *Fundamentals of Statistical Signal Processing, Vol. II: Detection
///        Theory*, Prentice Hall, 1998, Ch. 3.
///
/// Examples:
///     >>> import comnum
///     >>> round(comnum.theory_pd(0.1, 0.0), 6)
///     0.1
#[pyfunction]
fn theory_pd(pfa: f64, deflection: f64) -> f64 {
    detection::theory_pd(pfa, deflection)
}

/// Register the bindings of this module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRoc>()?;
    m.add_function(wrap_pyfunction!(theory_pd, m)?)?;
    Ok(())
}
