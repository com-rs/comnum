//! Numerical methods without communication meaning: quantiles, the least-squares line,
//! the eigenvalues of a matrix and the roots of a polynomial.

use crate::{CArr, FArr, IntoPy, carr, carray, cvec, farr, fvec};
use comnum::math::C64;
use comnum::math::linalg;
use comnum::math::polynomial;
use comnum::math::stats::{self, Line};
use numpy::Complex64;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The quantile of order `p` of a sample: the linear interpolation between the order
/// statistics, the default of `numpy.quantile`.
///
/// It is definition 7 of Hyndman and Fan ([1]_),
///
/// .. math::
///
///     Q(p) = x_{(i)} + (h - i)\,(x_{(i+1)} - x_{(i)}), \qquad h = (n - 1) p, \quad i = \lfloor h \rfloor.
///
/// Args:
///     values (array_like): the sample.
///     p (float): the order, in :math:`[0, 1]`.
///
/// Returns:
///     float: the quantile.
///
/// Raises:
///     ValueError: for an empty sample or an order outside :math:`[0, 1]`.
///     ArithmeticError: for a NaN value.
///
/// References:
///     .. [1] R. J. Hyndman and Y. Fan, "Sample quantiles in statistical packages," *Amer.
///        Statist.*, 50(4), 361–365, 1996.
///
/// Examples:
///     >>> import comnum
///     >>> comnum.quantile([4.0, 1.0, 3.0, 2.0], 0.5)
///     2.5
#[pyfunction]
fn quantile(values: &Bound<'_, PyAny>, p: f64) -> PyResult<f64> {
    stats::quantile(&fvec(values)?, p).py()
}

/// The quantiles of several orders of a sample, sorted once (see `quantile`).
///
/// Args:
///     values (array_like): the sample.
///     ps (array_like): the orders, in :math:`[0, 1]`.
///
/// Returns:
///     numpy.ndarray: the quantiles (float64).
///
/// Raises:
///     ValueError: for an empty sample or an order outside :math:`[0, 1]`.
///     ArithmeticError: for a NaN value.
#[pyfunction]
fn quantiles<'py>(py: Python<'py>, values: &Bound<'py, PyAny>, ps: &Bound<'py, PyAny>) -> PyResult<FArr<'py>> {
    Ok(farr(py, stats::quantiles(&fvec(values)?, &fvec(ps)?).py()?))
}

/// The least-squares line through points :math:`(x_k, y_k)`,
/// :math:`y = \bar y + a (x - \bar x)` with the slope
/// :math:`a = \sum_k (x_k - \bar x)(y_k - \bar y) / \sum_k (x_k - \bar x)^2`
/// (0 when every point has the same abscissa): the trend of a segment, the drift of a
/// measurement.
///
/// Examples:
///     >>> import comnum
///     >>> line = comnum.Line.fit([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])
///     >>> line.slope, line.at(4.0)
///     (2.0, 9.0)
#[pyclass(name = "Line", module = "comnum")]
#[derive(Clone)]
pub struct PyLine {
    inner: Line,
}

#[pymethods]
impl PyLine {
    /// The line of the points `(x[k], y[k])` (the pairs of the shorter of the two).
    ///
    /// Args:
    ///     x (array_like): the abscissae.
    ///     y (array_like): the ordinates.
    ///
    /// Returns:
    ///     Line: the fitted line.
    ///
    /// Raises:
    ///     ValueError: for values that are not real numbers.
    #[staticmethod]
    fn fit(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<PyLine> {
        Ok(PyLine { inner: Line::fit(&fvec(x)?, &fvec(y)?) })
    }

    /// float: The mean abscissa :math:`\bar x`.
    #[getter]
    fn x_mean(&self) -> f64 {
        self.inner.x_mean
    }

    /// float: The mean ordinate :math:`\bar y`.
    #[getter]
    fn y_mean(&self) -> f64 {
        self.inner.y_mean
    }

    /// float: The slope :math:`a`.
    #[getter]
    fn slope(&self) -> f64 {
        self.inner.slope
    }

    /// float: The ordinate at :math:`x = 0`.
    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.at(0.0)
    }

    /// The ordinates of the line at `x`.
    ///
    /// Args:
    ///     x (float | array_like): the abscissae.
    ///
    /// Returns:
    ///     float | numpy.ndarray: :math:`\bar y + a (x - \bar x)`.
    ///
    /// Raises:
    ///     ValueError: for values that are not real numbers.
    fn at(&self, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        crate::map_real(x, |v| Ok(self.inner.at(v)))
    }

    fn __repr__(&self) -> String {
        format!("Line(slope={}, x_mean={}, y_mean={})", self.inner.slope, self.inner.x_mean, self.inner.y_mean)
    }
}

/// The eigenvalues of a square complex matrix, in no particular order, as
/// `numpy.linalg.eigvals`.
///
/// The Householder reduction to the Hessenberg form, then the shifted QR iteration
/// (Wilkinson shift), [1]_, Secs. 7.4–7.5.
///
/// Args:
///     a (array_like): the matrix, `(n, n)`.
///
/// Returns:
///     numpy.ndarray: the `n` eigenvalues (complex128).
///
/// Raises:
///     ValueError: for a matrix that is not square.
///     ArithmeticError: for a non-finite entry or an iteration that does not converge.
///
/// References:
///     .. [1] G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns
///        Hopkins University Press, 2013.
///
/// Examples:
///     >>> import comnum, numpy as np
///     >>> sorted(float(v) for v in comnum.eigenvalues([[2.0, 0.0], [0.0, 3.0]]).real.round(12))
///     [2.0, 3.0]
#[pyfunction]
fn eigenvalues<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<CArr<'py>> {
    let m: ndarray::Array2<C64> =
        carray(a)?.into_dimensionality().map_err(|_| PyValueError::new_err("a must be a 2-D array"))?;
    let v = py.detach(|| linalg::eigenvalues(&m.view())).py()?;
    Ok(carr(py, v))
}

/// The roots of a polynomial of complex coefficients, **lowest power first** (the order
/// of `numpy.polynomial`, the reverse of `numpy.roots`).
///
/// They are the eigenvalues of its companion matrix ([1]_), as many as the degree once
/// the vanishing leading coefficients are dropped.
///
/// Args:
///     c (array_like): the coefficients :math:`c_0, c_1, \dots, c_n` of
///         :math:`p(z) = \sum_k c_k z^k`.
///
/// Returns:
///     numpy.ndarray: the roots (complex128), in no particular order.
///
/// Raises:
///     ValueError: for the zero polynomial.
///     ArithmeticError: for a non-finite coefficient.
///
/// References:
///     .. [1] A. Edelman and H. Murakami, "Polynomial roots from companion matrix
///        eigenvalues," *Math. Comp.*, 64(210), 763–776, 1995.
///
/// Examples:
///     >>> import comnum, numpy as np
///     >>> sorted(float(v) for v in comnum.roots([2.0, -3.0, 1.0]).real.round(12))   # (z - 1)(z - 2)
///     [1.0, 2.0]
#[pyfunction]
fn roots<'py>(py: Python<'py>, c: &Bound<'py, PyAny>) -> PyResult<CArr<'py>> {
    let v = cvec(c)?;
    Ok(carr(py, py.detach(|| polynomial::complex_roots(&v)).py()?))
}

/// The value of a polynomial of coefficients lowest power first at `z`, by Horner's rule
/// (as `numpy.polynomial.polynomial.polyval`).
///
/// Args:
///     c (array_like): the coefficients :math:`c_0, c_1, \dots`.
///     z (complex): the point.
///
/// Returns:
///     complex: :math:`\sum_k c_k z^k`.
///
/// Raises:
///     ValueError: for coefficients that are not numbers.
#[pyfunction]
fn polyval(c: &Bound<'_, PyAny>, z: Complex64) -> PyResult<Complex64> {
    Ok(polynomial::evaluate(&cvec(c)?, z))
}

/// Register the bindings of this module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLine>()?;
    m.add_function(wrap_pyfunction!(quantile, m)?)?;
    m.add_function(wrap_pyfunction!(quantiles, m)?)?;
    m.add_function(wrap_pyfunction!(eigenvalues, m)?)?;
    m.add_function(wrap_pyfunction!(roots, m)?)?;
    m.add_function(wrap_pyfunction!(polyval, m)?)?;
    Ok(())
}
