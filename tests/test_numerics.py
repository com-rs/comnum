"""The numerical methods of comnum 0.4 against NumPy and their closed forms: the
quantiles, the least-squares line, the eigenvalues, the roots of a polynomial, the
cosine-sum windows, the ROC curve and the data-sheet photodiode."""

import numpy as np
import pytest

import comnum

RNG = np.random.default_rng(2026)


def test_the_quantiles_are_those_of_numpy():
    x = RNG.standard_normal(1001)
    ps = [0.0, 0.01, 0.25, 0.5, 0.9, 0.999, 1.0]
    np.testing.assert_allclose(comnum.quantiles(x, ps), np.quantile(x, ps), rtol=0, atol=1e-15)
    assert comnum.quantile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.5
    with pytest.raises(ValueError):
        comnum.quantile([], 0.5)
    with pytest.raises(ValueError):
        comnum.quantile([1.0, 2.0], 1.5)
    with pytest.raises(ArithmeticError):
        comnum.quantile([1.0, np.nan], 0.5)


def test_the_line_is_the_first_degree_fit_of_numpy():
    x = np.arange(20.0)
    y = 3 * x + 1 + 0.1 * RNG.standard_normal(20)
    line = comnum.Line.fit(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    assert line.slope == pytest.approx(slope, abs=1e-12)
    assert line.intercept == pytest.approx(intercept, abs=1e-12)
    assert line.x_mean == 9.5
    np.testing.assert_allclose(line.at(x), slope * x + intercept, atol=1e-12)
    assert comnum.Line.fit([1.0, 1.0, 1.0], [0.0, 1.0, 2.0]).slope == 0.0


def test_the_eigenvalues_are_those_of_numpy():
    a = RNG.standard_normal((8, 8)) + 1j * RNG.standard_normal((8, 8))
    got = np.sort_complex(comnum.eigenvalues(a))
    ref = np.sort_complex(np.linalg.eigvals(a))
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
    h = a + a.conj().T  # Hermitian: real eigenvalues
    assert np.max(np.abs(comnum.eigenvalues(h).imag)) < 1e-12
    with pytest.raises(ValueError):
        comnum.eigenvalues(np.ones((2, 3)))


def test_the_roots_are_those_of_numpy_lowest_power_first():
    c = RNG.standard_normal(9) + 1j * RNG.standard_normal(9)
    got = np.sort_complex(comnum.roots(c))
    ref = np.sort_complex(np.roots(c[::-1]))
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
    for r in comnum.roots(c):
        assert abs(comnum.polyval(c, r)) < 1e-9 * np.max(np.abs(c))
    assert comnum.polyval([1, 2, 3], 2 + 1j) == np.polynomial.polynomial.polyval(2 + 1j, [1, 2, 3])
    np.testing.assert_allclose(np.sort(comnum.roots([2.0, -3.0, 1.0]).real), [1.0, 2.0], atol=1e-12)
    with pytest.raises(ValueError):
        comnum.roots([0.0, 0.0])


@pytest.mark.parametrize(
    "name, numpy_window", [("hann", np.hanning), ("hamming", np.hamming), ("blackman", np.blackman)]
)
def test_the_symmetric_windows_are_those_of_numpy(name, numpy_window):
    for n in (1, 2, 8, 33):
        np.testing.assert_allclose(
            comnum.cosine_window(name, n, symmetric=True), numpy_window(n), atol=1e-15
        )


def test_the_windows_have_the_noise_bandwidths_of_harris():
    assert comnum.enbw_bins(comnum.cosine_window("rectangular", 1024)) == pytest.approx(1.0)
    assert comnum.enbw_bins(comnum.cosine_window("hann", 1024)) == pytest.approx(1.5, abs=1e-12)
    assert comnum.enbw_bins(comnum.cosine_window("blackmanharris", 1024)) == pytest.approx(
        2.0, abs=0.01
    )
    assert comnum.enbw_bins(comnum.cosine_window("flattop", 1024)) == pytest.approx(3.77, abs=0.01)
    assert comnum.coherent_gain(comnum.cosine_window("hann", 1024)) == pytest.approx(0.5, abs=1e-12)
    hann = comnum.cosine_sum([0.5, -0.5], 64, 64.0)
    np.testing.assert_allclose(hann, comnum.cosine_window("hann", 64), atol=1e-15)
    with pytest.raises(ValueError):
        comnum.cosine_window("kaiser", 8)


def test_the_roc_follows_the_gaussian_closed_form():
    n = 20000
    h0 = RNG.standard_normal(n)
    h1 = 2.0 + RNG.standard_normal(n)
    roc = comnum.Roc.from_scores(h0, h1)
    assert roc.thresholds[0] == np.inf
    assert roc.pfa[0] == roc.pd[0] == 0.0
    assert roc.pfa[-1] == roc.pd[-1] == 1.0
    assert np.all(np.diff(roc.pfa) >= 0) and np.all(np.diff(roc.pd) >= 0)
    assert roc.pd_at(0.1) == pytest.approx(comnum.theory_pd(0.1, 2.0), abs=0.02)
    assert roc.threshold_at(0.1) == pytest.approx(comnum.qfuncinv(0.1), abs=0.05)
    wins = np.mean(h1[:2000, None] > h0[None, :2000])
    assert roc.auc() == pytest.approx(wins, abs=0.01)
    assert comnum.theory_pd(0.1, 0.0) == pytest.approx(0.1, abs=1e-9)
    with pytest.raises(ValueError):
        comnum.Roc.from_scores([], [1.0])


def test_the_data_sheet_photodiode_has_the_load_of_its_nep():
    r, nep, b = 0.9, 2.5e-12, 100e6
    pd = comnum.Photodiode.of_nep(r, nep, b)
    k_b, t = 1.380649e-23, 298.15
    assert pd.load_ohm == pytest.approx(4 * k_b * t / (r * nep) ** 2, rel=1e-9)
    assert pd.responsivity == r and pd.bandwidth_hz == b
    assert pd.dark_current_a == 0.0 and pd.apd_gain == 1.0
    with pytest.raises(ValueError):
        comnum.Photodiode.of_nep(r, 0.0, b)
