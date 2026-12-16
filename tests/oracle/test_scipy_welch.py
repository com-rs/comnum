"""The options of Welch's method, the cross-spectral density and the coherence against
SciPy (BSD-3-Clause).

``scipy.signal.welch``, ``csd`` and ``coherence`` implement the same estimators with
the same conventions (periodic windows, the density of :math:`\\mathbb{E}[x^* y]`, the
one-sided folding), independently of comnum. Their outputs are recorded fixtures
(``tests/oracle/scipy_welch.json`` and ``.npz``, see ``tests/oracle/__init__.py``)::

    COMNUM_RECORD_ORACLE=1 python -m pytest tests/oracle/test_scipy_welch.py

Compared, on a real signal and a complex one of 8192 samples and on a filtered copy
with noise:

- :func:`comnum.welch` for every named window (``rectangular``, ``hann``, ``hamming``,
  ``blackman``, ``blackmanharris``, ``flattop``), each detrend (``none``, ``mean``,
  ``linear``: SciPy's ``False``, ``"constant"``, ``"linear"``), both sides, a hop of a
  quarter of a segment and the taps of a window given directly;
- :func:`comnum.csd` and :func:`comnum.coherence` with the default options.

SciPy returns the two-sided spectra in FFT order; they are shifted to increasing
frequencies.
"""

import numpy as np
import pytest

import comnum
from oracle import oracle

TOOL = "SciPy"
WINDOWS = ["rectangular", "hann", "hamming", "blackman", "blackmanharris", "flattop"]
SCIPY_WINDOWS = {"rectangular": "boxcar"}
DETRENDS = {"none": False, "mean": "constant", "linear": "linear"}
N = 256
FS = 2.0


def _signals():
    rng = np.random.default_rng(20261216)
    x = rng.standard_normal(8192)
    y = 0.5 * np.roll(x, 3) + rng.standard_normal(8192)
    z = x + 1j * rng.standard_normal(8192)
    return {"x": x, "y": y, "z": z}


def _shifted(f, s):
    order = np.argsort(f, kind="stable")
    return {"freqs": f[order], "values": s[order]}


def _compute():
    from scipy.signal import coherence, csd, welch

    sig = _signals()
    out = {"signals": sig, "welch": {}}
    for name in WINDOWS:
        f, s = welch(sig["x"], fs=FS, window=SCIPY_WINDOWS.get(name, name), nperseg=N,
                     noverlap=N // 2, detrend=False, return_onesided=True)  # fmt: skip
        out["welch"][f"one_{name}"] = {"freqs": f, "values": s}
    for name, detrend in DETRENDS.items():
        f, s = welch(sig["z"], fs=FS, window="hann", nperseg=N, noverlap=N // 2,
                     detrend=detrend, return_onesided=False)  # fmt: skip
        out["welch"][f"two_{name}"] = _shifted(f, s)
    f, s = welch(sig["z"], fs=FS, window="flattop", nperseg=N, noverlap=3 * N // 4,
                 detrend="linear", return_onesided=False)  # fmt: skip
    out["welch"]["two_hop_64_flattop_linear"] = _shifted(f, s)
    f, s = welch(sig["x"], fs=FS, window=np.hamming(200), noverlap=100, detrend=False,
                 return_onesided=False)  # fmt: skip
    out["welch"]["two_taps_hamming_200"] = _shifted(f, s)
    f, s = csd(sig["x"], sig["y"], fs=FS, nperseg=N, noverlap=N // 2, detrend=False)
    out["csd"] = {"freqs": f, "values": s}
    f, c = coherence(sig["x"], sig["y"], fs=FS, nperseg=N, noverlap=N // 2, detrend=False)
    out["coherence"] = {"freqs": f, "values": c}
    return out


@pytest.fixture(scope="module")
def scipy_welch():
    return oracle("scipy_welch", _compute, tool=TOOL)


def _check(got, ref):
    f, s = got
    np.testing.assert_allclose(f, ref["freqs"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        s, ref["values"], rtol=1e-12, atol=1e-13 * np.max(np.abs(ref["values"]))
    )


@pytest.mark.parametrize("name", WINDOWS)
def test_every_named_window_gives_the_one_sided_density_of_scipy(scipy_welch, name):
    x = scipy_welch["signals"]["x"]
    _check(
        comnum.welch(x, fs=FS, window=name, n=N, sides="one"), scipy_welch["welch"][f"one_{name}"]
    )


@pytest.mark.parametrize("detrend", list(DETRENDS))
def test_every_detrend_gives_the_two_sided_density_of_scipy(scipy_welch, detrend):
    z = scipy_welch["signals"]["z"]
    _check(comnum.welch(z, fs=FS, n=N, detrend=detrend), scipy_welch["welch"][f"two_{detrend}"])


def test_the_hop_and_the_taps_are_those_of_scipy(scipy_welch):
    sig = scipy_welch["signals"]
    got = comnum.welch(sig["z"], fs=FS, window="flattop", n=N, hop=N // 4, detrend="linear")
    _check(got, scipy_welch["welch"]["two_hop_64_flattop_linear"])
    got = comnum.welch(sig["x"], fs=FS, window=np.hamming(200), hop=100)
    _check(got, scipy_welch["welch"]["two_taps_hamming_200"])


def test_the_cross_spectrum_and_the_coherence_are_those_of_scipy(scipy_welch):
    sig = scipy_welch["signals"]
    _check(comnum.csd(sig["x"], sig["y"], fs=FS, n=N, sides="one"), scipy_welch["csd"])
    _check(comnum.coherence(sig["x"], sig["y"], fs=FS, n=N, sides="one"), scipy_welch["coherence"])


def test_the_one_sided_density_integrates_to_the_power_of_a_real_signal(scipy_welch):
    x = scipy_welch["signals"]["x"]
    f, s = comnum.welch(x, fs=FS, n=N, sides="one")
    assert np.sum(s) * (f[1] - f[0]) == pytest.approx(np.mean(x**2), rel=0.05)
    with pytest.raises(ValueError):
        comnum.welch(scipy_welch["signals"]["z"], fs=FS, n=N, sides="one")
