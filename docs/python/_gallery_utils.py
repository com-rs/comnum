"""What the examples of the gallery and the tests that reproduce them share: the folders
of the repository, for the examples that read its specifications and recordings, and
the trials and chains that an example draws and a test checks at a few points (the
colours are those of :mod:`comnum.plot`).

sphinx-gallery runs every example with ``docs/python`` on the import path (``conf.py``
puts it there), so that an example imports this module as ``from _gallery_utils import
SPECS``; the tests put it there too (``tests/conftest.py``). To run an example directly,
put the folder on the path::

    PYTHONPATH=docs/python python docs/python/examples/simulation/plot_01_chains.py

The gallery draws every example in the style of :func:`comnum.plot.style` (``conf.py``
sets it before each one); an example run directly gets it with ``comnum.plot.style()``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

import comnum
from comnum import blocks as B

# --- the repository -----------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "specs"


def _oracle_module() -> Any:
    """The module ``tests/oracle`` (``__init__.py``), loaded from its file: the gallery
    runs each example in its own namespace and does not keep ``tests/`` on the path."""
    name = "oracle"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "tests" / "oracle" / "__init__.py",
        submodule_search_locations=[str(ROOT / "tests" / "oracle")],
    )  # fmt: skip
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def recorded(name: str) -> Any:
    """The recorded output of a reference tool, ``tests/oracle/<name>.json`` (and its
    ``.npz``), as the oracle tests read it (``tests/oracle/__init__.py``): the examples
    draw the points of OptiCommPy or GNPy from these files, so that the gallery never
    needs the tools. The fixtures carry the version of the tool, the date and, for those
    the examples quote, the time of the tool and of comnum on the recording machine."""
    return _oracle_module().recorded(name)


def recorded_provenance(name: str) -> dict[str, str]:
    """The tool, its version and the date of the fixture ``name``."""
    import json

    doc = json.loads((ROOT / "tests" / "oracle" / f"{name}.json").read_text(encoding="utf-8"))
    return {k: doc[k] for k in ("tool", "version", "recorded")}


# --- the Raman amplifier of Kidorf et al. 1999 (optical/plot_13;
# tests/oracle/test_gnpy_oracle.py) --------------------------------------------------

# H. Kidorf, K. Rottwitt, M. Nissov, M. Ma, E. Rabarijaona, "Pump interactions in a
# 100-nm bandwidth Raman amplifier," IEEE Photon. Technol. Lett. 11(5), 1999: the eight
# counter-propagating pumps (nm) and their launch powers (dBm) of the optimised design,
# read on Fig. 3.
KIDORF_PUMPS_NM = [1416, 1421, 1425, 1430, 1439, 1456, 1473, 1502]
KIDORF_LAUNCH_DBM = [21.33, 21.29, 21.29, 21.29, 20.95, 19.71, 20.13, 19.44]
# Fig. 1 of the paper: ½ g_R/A_eff × 1000 (1/(W·km)) for a pump at 1452 nm, read every
# 2 nm from 1462 to 1600 nm.
KIDORF_FIG1_HALF_GR_AEFF = [
    0.064, 0.085, 0.097, 0.105, 0.111, 0.117, 0.122, 0.126, 0.128, 0.129, 0.129, 0.131, 0.132, 0.134,
    0.136, 0.138, 0.141, 0.144, 0.149, 0.154, 0.161, 0.169, 0.175, 0.184, 0.194, 0.203, 0.213, 0.224,
    0.235, 0.245, 0.254, 0.264, 0.273, 0.284, 0.292, 0.314, 0.326, 0.336, 0.353, 0.365, 0.375, 0.386,
    0.398, 0.407, 0.417, 0.423, 0.425, 0.418, 0.410, 0.394, 0.400, 0.431, 0.429, 0.371, 0.290, 0.219,
    0.173, 0.147, 0.129, 0.115, 0.106, 0.100, 0.099, 0.106, 0.118, 0.140, 0.140, 0.120, 0.095, 0.077,
]  # fmt: skip
KIDORF_AEFF_UM2 = 80.0
KIDORF_SIGNALS_NM = np.arange(1520, 1620)


def nm2hz(wavelength_nm: Any) -> Any:
    """The frequency (Hz) of a wavelength in vacuum (nm)."""
    return 299_792_458.0 / (np.asarray(wavelength_nm) * 1e-9)


def kidorf_fiber() -> comnum.FiberParams:
    """The 45 km of pure-silica-core fibre of the paper, 0.170 dB/km (its minimum, at
    1563 nm), the channels referred to 1570 nm."""
    return comnum.FiberParams(span_km=45, alpha_db_km=0.170, fc_hz=float(nm2hz(1570)))


def kidorf_pump_loss_db_km(wavelength_nm: float) -> float:
    """The loss of a pump (dB/km): the minimum of the paper scaled as Rayleigh scattering,
    :math:`\\lambda^{-4}`. The paper gives no loss spectrum."""
    return 0.170 * (1563.0 / wavelength_nm) ** 4


def kidorf_pumps(
    powers_dbm: list[float], wavelengths_nm: list[int] = KIDORF_PUMPS_NM
) -> list[dict]:
    """The counter-pumps at ``wavelengths_nm`` launched with ``powers_dbm``, as the
    ``pumps`` of :func:`comnum.raman_profile`."""
    return [
        {
            "wavelength_nm": float(nm),
            "power_mw": float(1e3 * comnum.dbm2w(dbm)),
            "direction": "counter",
            "alpha_db_km": float(kidorf_pump_loss_db_km(nm)),
        }
        for nm, dbm in zip(wavelengths_nm, powers_dbm, strict=True)
    ]


def kidorf_gain() -> dict[str, Any]:
    """The Raman gain of the paper's fibre as the ``gain`` of :func:`comnum.raman_profile`:
    Fig. 1 up to 19.1 THz, extended to 40 THz with the shape of standard fibre
    (:func:`comnum.raman_gain`) scaled to meet it."""
    f_ref = float(nm2hz(1452))
    offsets = f_ref - nm2hz(1462 + 2 * np.arange(len(KIDORF_FIG1_HALF_GR_AEFF)))
    gain_m_w = np.array(KIDORF_FIG1_HALF_GR_AEFF) * 1e-3 * KIDORF_AEFF_UM2 * 1e-12
    beyond = np.arange(np.ceil(offsets[-1] / 0.5e12) * 0.5e12, 40.5e12, 0.5e12)
    ssmf = comnum.raman_gain(np.concatenate([[offsets[-1]], beyond]))["gain_m_w"]
    return {
        "offsets_thz": (np.concatenate([[0.0], offsets, beyond]) / 1e12).tolist(),
        "gain_m_w": np.concatenate([[0.0], gain_m_w, gain_m_w[-1] / ssmf[0] * ssmf[1:]]).tolist(),
        "reference_thz": f_ref / 1e12,
    }


def kidorf_raman(pumps: list[dict]) -> dict[str, Any]:
    """The ``raman`` mapping of the design: the gain of Fig. 1, 80 µm², 250 m steps,
    300 K, and ``pumps``."""
    return {
        "gain": kidorf_gain(),
        "aeff_um2": KIDORF_AEFF_UM2,
        "step_km": 0.25,
        "temperature_k": 300,
        "pumps": pumps,
    }


# --- the split step on a lossy link (optical/plot_09; tests/oracle/test_oracle.py) --


def tutorial_16qam_signal() -> tuple[np.ndarray, float]:
    """The signal of the lossy-link check of the split-step tutorial: 2048 16-QAM symbols
    (``Rng(9)``) shaped by a root-raised cosine of roll-off 0.1 (1025 taps) at 4 samples
    per symbol, 32 GBd, 5 dBm; returns the field (W\\ :sup:`1/2`) and its sampling rate
    (Hz)."""
    sps, symbols = 4, 2048
    rng = comnum.Rng(9)
    c16 = comnum.Constellation("qam", 16).normalized()
    _, s = comnum.symbols(c16, symbols, rng)
    pulse = comnum.pulse_shape("rrc", sps, n_taps=1025, rolloff=0.1)
    x = comnum.pnorm(comnum.fir_filter(pulse, comnum.upsample(s, sps))) * np.sqrt(comnum.dbm2w(5.0))
    return x, 32e9 * sps


# --- coded BPSK over AWGN (coding/plot_01, plot_02, plot_03; tests/test_performance.py,
# tests/test_fec_codes.py) ------------------------------------------------------------

BPSK = comnum.Constellation("psk", 2)


def bpsk_awgn_decisions(code: Any, bits: np.ndarray, ebn0_db: float, rng: comnum.Rng) -> np.ndarray:
    """The decoded bits of ``code`` for ``bits`` sent in BPSK over a real AWGN channel at
    :math:`E_b/N_0` = ``ebn0_db`` (dB), from the soft LLRs of the BPSK constellation;
    the noise is drawn from ``rng``.

    The noise variance per real dimension is :math:`\\sigma^2 = 1 / (2 R\\, E_b/N_0)` for a
    code of rate :math:`R = k/n`, and the LLRs are those of :meth:`comnum.Constellation.llr` for
    the complex noise variance :math:`N_0 = 2\\sigma^2`."""
    c = code.encode(bits)
    s2 = 1 / (2 * (code.k / code.n) * comnum.db2lin(ebn0_db))
    y = BPSK.map_bits(c).real + np.sqrt(s2) * rng.gaussian(c.size)
    return code.decode(BPSK.llr(y, 2 * s2))


def coded_error_rates(code: Any, ebn0_db: float, blocks: int, seed: int) -> tuple[float, float]:
    """The bit and block error rates of ``blocks`` codewords of ``code`` over BPSK and
    AWGN (:func:`bpsk_awgn_decisions`): the bits drawn from ``Rng(seed)``, the noise from
    ``Rng(seed + 1)``."""
    b = comnum.bits(code.k * blocks, comnum.Rng(seed))
    e = (bpsk_awgn_decisions(code, b, ebn0_db, comnum.Rng(seed + 1)) != b).reshape(blocks, -1)
    return float(e.mean()), float(e.any(axis=1).mean())


# --- 2 × 2 MIMO-OFDM (receiver/plot_03; tests/test_performance.py) ------------------


def mimo_ofdm_ser(
    ofdm: comnum.Ofdm,
    channel: comnum.TdlChannel,
    constellation: comnum.Constellation,
    snr_db: float,
    method: str,
    frames: int,
    *,
    seed: int,
    condition: int,
) -> float:
    """The symbol error rate of spatial multiplexing over a multipath channel with OFDM
    and perfect channel knowledge, detected subcarrier by subcarrier
    (:func:`comnum.mimo_detect`, ``method``), at an :math:`E_s/N_0` of ``snr_db`` per
    receive antenna; frame ``f`` draws from ``Rng.stream(seed, "mimo-ofdm", condition,
    f)``. One realisation of the channel per frame, static over its four OFDM symbols."""
    n_tx, n, k = channel.n_tx, ofdm.n_fft, ofdm.n_subcarriers
    err = tot = 0
    for f in range(frames):
        rng = comnum.Rng.stream(seed, "mimo-ofdm", condition, f)
        idx = rng.integers(constellation.order, n_tx * k * 4).reshape(n_tx, -1)
        x = np.stack([ofdm.modulate(constellation.points[i]) for i in idx])
        y, taps = channel.fade(x, rng)
        s2 = n_tx * n / (k * comnum.db2lin(snr_db))
        y = y + rng.complex_noise(y.size, s2).reshape(y.shape)
        rx = np.stack([ofdm.demodulate(r) for r in y])  # (n_rx, 4 · k)
        h = taps.frequency_response(0, ofdm.bins, n)  # (k, n_rx, n_tx), static
        d = comnum.mimo_detect(np.tile(h, (4, 1, 1)), rx, constellation, s2 * k / n, method)
        err += int((d != idx).sum())
        tot += idx.size
    return err / tot


# --- BICM with an LDPC code (simulation/plot_02; tests/test_performance.py) ---------

LDPC_1024 = {"type": "ldpc", "n": 1024, "k": 512, "seed": 1}


def bicm_chain(fading: bool, code: dict[str, Any] = LDPC_1024) -> comnum.Chain:
    """Bit-interleaved coded modulation: ``code`` (four codewords per trial, interleaved)
    on 16-QAM over AWGN at the grid variable ``ebn0_db``, with fast Rayleigh fading (a
    new coefficient per symbol, equalised by ``mimo_rx``) when ``fading``."""
    blocks = [B.FecEncode(code=code, blocks=4, interleave=True), B.Map(constellation="16-QAM")]
    if fading:
        blocks.append(B.Rayleigh(coherence_samples=1))
    blocks.append(B.AwgnEbn0(ebn0_db=comnum.var("ebn0_db")))
    if fading:
        blocks.append(B.MimoRx())
    blocks += [B.Demap(), B.FecDecode(code=code, interleave=True)]
    return comnum.Chain(*blocks)
