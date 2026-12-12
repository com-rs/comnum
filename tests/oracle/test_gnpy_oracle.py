"""comnum against GNPy, the oracle of the Raman amplification.

GNPy (Telecom Infra Project, BSD-3-Clause) solves the same coupled power equations of
stimulated Raman scattering (explicit Euler steps, forward-backward sweeps for the
counter-propagating pumps), the same spontaneous noise of the pumps and the generalised
GN model with power profiles (spectrally separated: SPM and XPM). Its Raman coefficient
matrix is replaced by that of comnum, written again here from its definition: GNPy scales
the effective area with the frequency, and its pumps lose the power that the signals
gain where comnum conserves the photons (the pump loses ``f_p/f_s`` times that power).
The documented differences are tested as such:

- GNPy integrates by Euler's method: its profiles converge to those of comnum (RK4) at
  first order in its step (the S+C+L span extrapolates two fine steps to a zero step);
- the NLI of GNPy converges to that of comnum as its frequency grid is refined (its
  ``dispersion_tolerance`` and ``phase_shift_tolerance``); at its default tolerances it
  underestimates the NLI of counter-pumped spans by about 1 dB;
- comnum, as GNPy, takes the pumps alone as the sources of spontaneous scattering.

The outputs of GNPy are recorded fixtures (``tests/oracle/<name>.json``, see
``tests/oracle/__init__.py``): every ``oracle(...)`` call below names the fixture and the
function that computes it, and GNPy is imported only inside that function, when
recording. The inputs (channel grids, pumps, fibre) are fixed here. The tests run from
the files alone and skip when a file is missing. To re-record, with GNPy installed
(``pip install --group oracle``)::

    COMNUM_RECORD_ORACLE=1 python -m pytest tests/oracle/test_gnpy_oracle.py

Re-recording is a deliberate act: the commit that changes the fixtures says why and
names the version of GNPy (the ``version`` field of the files).
"""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from _gallery_utils import (
    KIDORF_LAUNCH_DBM,
    KIDORF_PUMPS_NM,
    KIDORF_SIGNALS_NM,
    kidorf_fiber,
    kidorf_pumps,
    kidorf_raman,
    nm2hz,
)

import comnum
from oracle import cpu_name, oracle, timed

TOOL = "GNPy"
C0 = 299_792_458.0
FC = 193.1e12


def coupling(freqs, aeff=80e-12, pump_scaling=True, photons=True):
    """The Raman coefficients of comnum (1/(W m)) with the gain spectrum of GNPy: the gain
    efficiency of the lower wave (scaled with the frequency of the higher one, unless
    ``pump_scaling`` is False), the loss of the higher one scaled by the ratio of the
    frequencies (the photon conservation; without ``photons``, the higher wave loses the
    power the lower one gains)."""
    from gnpy.core.parameters import DEFAULT_RAMAN_COEFFICIENT as d

    def eff(fs, fp):
        g = np.interp(fp - fs, d["frequency_offset"], d["gamma_raman"], right=0.0)
        return g * (fp / d["reference_frequency"] if pump_scaling else 1.0) / aeff

    n = len(freqs)
    cr = np.zeros((n, n))
    for k in range(n):
        for j in range(n):
            if freqs[j] > freqs[k]:
                cr[k, j] = eff(freqs[k], freqs[j])
            elif freqs[j] < freqs[k]:
                ratio = freqs[k] / freqs[j] if photons else 1.0
                cr[k, j] = -ratio * eff(freqs[j], freqs[k])
    return cr


def gnpy_gain(pump_scaling=True):
    """The gain spectrum of GNPy (its positive offsets) as the ``gain`` of comnum, to be
    recorded with the outputs of GNPy (the tests run without it)."""
    from gnpy.core.parameters import DEFAULT_RAMAN_COEFFICIENT as d

    off = np.asarray(d["frequency_offset"])
    keep = off > 0
    return {
        "offsets_thz": [0.0, *(off[keep] / 1e12)],
        "gain_m_w": [0.0, *np.asarray(d["gamma_raman"])[keep]],
        "reference_thz": d["reference_frequency"] / 1e12,
        "pump_scaling": pump_scaling,
    }


def pump_frequency(p):
    return p["frequency_thz"] * 1e12 if "frequency_thz" in p else C0 / (p["wavelength_nm"] * 1e-9)


def gnpy_pumps(pumps):
    return [
        {
            "power": p["power_mw"] * 1e-3,
            "frequency": pump_frequency(p),
            "propagation_direction": "coprop" if p["direction"] == "co" else "counterprop",
        }
        for p in pumps
    ]


class Span:
    """The fibre GNPy's Raman solver reads: a coupling matrix for the waves of ``freqs``
    (by default :func:`coupling`, GNPy's gain spectrum with the depletion of comnum), the
    attenuation of every wave (``alpha_db_km``, one value or one per wave), the pumps."""

    def __init__(self, length_km, freqs, pumps, cr=None, alpha_db_km=0.2):
        self.params = NS(length=length_km * 1e3)
        self.lumped_losses = np.array([])
        self.z_lumped_losses = np.array([])
        self.temperature = 300.0
        self.raman_pumps = [
            NS(
                power=q["power"],
                frequency=q["frequency"],
                propagation_direction=q["propagation_direction"],
            )
            for q in gnpy_pumps(pumps)
        ]
        self._cr = coupling(freqs) if cr is None else np.asarray(cr)
        self._alpha = np.broadcast_to(np.asarray(alpha_db_km, dtype=float), (len(freqs),))
        self._index = {f: i for i, f in enumerate(freqs)}

    def cr(self, f):
        i = [self._index[x] for x in f]
        return self._cr[np.ix_(i, i)]

    def alpha(self, f):
        i = [self._index[x] for x in f]
        return self._alpha[i] / (10 * np.log10(np.e)) / 1e3


def comnum_coupling(freqs, gain, aeff_um2, isrs=True, n_channels=None):
    """The coupling matrix of comnum (1/(W m)) for the waves of ``freqs`` with the
    ``gain`` mapping of :func:`comnum.raman_profile`: :math:`C_{kj} = g_R(f_j - f_k) /
    A_{\\mathrm{eff}} \\cdot f_j / f_{\\mathrm{ref}}` for :math:`f_j > f_k`, and
    :math:`C_{jk} = -(f_j / f_k) C_{kj}` (the photon conservation); without ``isrs``, the
    first ``n_channels`` waves do not couple to each other."""
    freqs = np.asarray(freqs, dtype=float)
    n = len(freqs)
    cr = np.zeros((n, n))
    for k in range(n):
        for j in range(n):
            if freqs[j] <= freqs[k]:
                continue
            if not isrs and n_channels is not None and k < n_channels and j < n_channels:
                continue
            g = comnum.raman_gain([freqs[j] - freqs[k]], gain, aeff_um2=aeff_um2)
            c = g["efficiency_w_km"][0] * freqs[j] / g["reference_hz"] / 1e3
            cr[k, j] = c
            cr[j, k] = -freqs[j] / freqs[k] * c
    return cr


def gnpy_profiles(span, freqs, n_channels, pch_w, step_m, result_m):
    """GNPy's numerical solution of the power equations of ``span`` (Euler steps of
    ``step_m``, the profiles on a grid of ``result_m``): the object of its solver, with
    ``z``, ``power_profile`` (W, one row per wave) and ``loss_profile``."""
    from gnpy.core.parameters import SimParams
    from gnpy.core.science_utils import RamanSolver

    SimParams.set_params(
        {
            "raman_params": {
                "flag": True,
                "method": "numerical",
                "result_spatial_resolution": result_m,
                "solver_spatial_resolution": step_m,
            }
        }
    )
    si = NS(
        pch=np.broadcast_to(np.asarray(pch_w, dtype=float), (n_channels,)),
        frequency=np.asarray(freqs[:n_channels]),
        baud_rate=np.ones(n_channels),
        number_of_channels=n_channels,
    )
    return RamanSolver.calculate_stimulated_raman_scattering(si, span), si


def test_power_profiles_and_spontaneous_noise_of_multi_pump_spans():
    """A co-pump and two counter-pumps on 40 channels over 80 km."""
    length, nch = 80.0, 40
    rel = (np.arange(nch) - nch / 2) * 100e9
    pumps = [
        {"frequency_thz": 205.0, "power_mw": 150, "direction": "co"},
        {"wavelength_nm": 1425, "power_mw": 300, "direction": "counter"},
        {"wavelength_nm": 1455, "power_mw": 250, "direction": "counter"},
    ]
    fiber = comnum.FiberParams(span_km=length, fc_hz=FC)
    for p_dbm, step_m in [(0.0, 20.0), (0.0, 5.0), (-30.0, 5.0)]:
        ours = comnum.raman_profile(fiber, list(rel), p_dbm, {"pumps": pumps, "step_km": 0.05})
        freqs = ours["freqs_hz"]

        def compute(p_dbm=p_dbm, step_m=step_m, freqs=freqs):
            from gnpy.core.parameters import SimParams
            from gnpy.core.science_utils import RamanSolver

            span = Span(length, freqs, pumps)
            SimParams.set_params(
                {
                    "raman_params": {
                        "flag": True,
                        "method": "numerical",
                        "result_spatial_resolution": 1e3,
                        "solver_spatial_resolution": step_m,
                    }
                }
            )
            si = NS(
                pch=np.full(nch, 1e-3 * 10 ** (p_dbm / 10)),
                frequency=freqs[:nch],
                baud_rate=np.ones(nch),
                number_of_channels=nch,
            )
            srs = RamanSolver.calculate_stimulated_raman_scattering(si, span)
            out = {
                "net_gain_db": 10 * np.log10(srs.loss_profile[:nch, -1]),
                "pumps_dbm": 10 * np.log10(srs.power_profile[nch:][:, [0, -1]]) + 30,
            }
            if p_dbm < -20:
                out["ase_psd"] = (
                    RamanSolver.calculate_spontaneous_raman_scattering(si, srs, span)
                    * srs.loss_profile[:nch, -1]
                )
            return out

        ref = oracle(f"raman_profile_{p_dbm}dbm_{step_m}m", compute, tool=TOOL)
        err = np.abs(ours["net_gain_db"] - ref["net_gain_db"]).max()
        # Euler converges at first order: 0.016 dB at 20 m, 0.004 dB at 5 m
        assert err < 1e-3 * step_m, (step_m, err)
        pumps_ours = ours["power_dbm"][nch:][:, [0, -1]]
        assert np.abs(pumps_ours - ref["pumps_dbm"]).max() < 1e-3 * step_m
        if p_dbm < -20:
            np.testing.assert_allclose(ours["ase_psd"], ref["ase_psd"], rtol=2e-3)


# The attenuation of a low-water-peak standard fibre against wavelength (nm, dB/km), a
# representative table and not a measured fibre: from the pumps of the E band to the
# end of the L band.
ATTENUATION_NM_DB_KM = [
    (1340, 0.33),
    (1383, 0.31),
    (1420, 0.27),
    (1460, 0.24),
    (1500, 0.21),
    (1550, 0.19),
    (1580, 0.19),
    (1625, 0.20),
]


def attenuation_spectrum():
    """The table above in increasing frequency (THz, dB/km)."""
    points = sorted((C0 / (w * 1e-9) / 1e12, a) for w, a in ATTENUATION_NM_DB_KM)
    return [f for f, _ in points], [a for _, a in points]


SCL_STEPS_M = {"coarse": 0.5, "fine": 0.25}
"""The two Euler steps of GNPy whose results are extrapolated to a zero step."""


def test_power_profiles_of_an_s_c_l_span_with_frequency_dependent_loss_and_area():
    """161 channels from 1490 to 1620 nm, a co-pump and four counter-pumps over 80 km,
    with the attenuation of the table above and the effective area of GNPy's
    step-index scaling (80 µm² at 1550 nm), against GNPy's own fibre: its attenuation
    interpolated in frequency, its effective areas and their overlap, its gain spectrum
    and solver. Only the depletion of the higher frequency is that of comnum (GNPy's
    negative coefficients multiplied by ``f_k/f_j``, the photon-number conservation)."""
    length, spacing = 80.0, 100e9
    abs_ch = np.arange(185.2e12, 201.2e12 + 1.0, spacing)
    nch = len(abs_ch)
    pumps = [
        {"wavelength_nm": 1350, "power_mw": 120, "direction": "co"},
        {"wavelength_nm": 1380, "power_mw": 250, "direction": "counter"},
        {"wavelength_nm": 1410, "power_mw": 200, "direction": "counter"},
        {"wavelength_nm": 1440, "power_mw": 150, "direction": "counter"},
        {"wavelength_nm": 1470, "power_mw": 120, "direction": "counter"},
    ]
    freqs = np.concatenate([abs_ch, [pump_frequency(p) for p in pumps]])
    f_thz, alpha_db_km = attenuation_spectrum()
    fiber = comnum.FiberParams(span_km=length, fc_hz=FC)
    for p_dbm in [0.0, -20.0]:

        def compute(p_dbm=p_dbm):
            from gnpy.core.elements import Fiber, RamanFiber
            from gnpy.core.parameters import SimParams
            from gnpy.core.science_utils import RamanSolver

            params = {
                "length": length,
                "length_units": "km",
                "loss_coef": {"value": alpha_db_km, "frequency": [f * 1e12 for f in f_thz]},
                "dispersion": 16.7e-6,
                "effective_area": 80e-12,
                "pmd_coef": 0.0,
                "con_in": 0,
                "con_out": 0,
                "att_in": 0,
                "ref_frequency": C0 / 1550e-9,
            }
            span = RamanFiber(
                uid="span",
                params=params,
                operational={"temperature": 300, "raman_pumps": gnpy_pumps(pumps)},
            )

            def photon_conserving(f):
                cr = Fiber.cr(span, f)
                return np.where(cr < 0, cr * np.outer(f, 1 / f), cr)

            span.cr = photon_conserving
            out = {
                "aeff_um2": span.params.effective_area_scaling(freqs) * 1e12,
                "alpha_db_km": span.alpha(freqs) * 1e3 * 10 * np.log10(np.e),
            }
            for name, step_m in SCL_STEPS_M.items():
                SimParams.set_params(
                    {
                        "raman_params": {
                            "flag": True,
                            "method": "numerical",
                            "result_spatial_resolution": 100.0,
                            "solver_spatial_resolution": step_m,
                        }
                    }
                )
                si = NS(
                    pch=np.full(nch, 1e-3 * 10 ** (p_dbm / 10)),
                    frequency=abs_ch,
                    baud_rate=np.ones(nch),
                    number_of_channels=nch,
                )
                srs = RamanSolver.calculate_stimulated_raman_scattering(si, span)
                ase = RamanSolver.calculate_spontaneous_raman_scattering(si, srs, span)
                gain = srs.loss_profile[:nch, -1]
                out[f"net_gain_db_{name}"] = 10 * np.log10(gain)
                out[f"pumps_dbm_{name}"] = 10 * np.log10(srs.power_profile[nch:][:, [0, -1]]) + 30
                out[f"ase_db_{name}"] = 10 * np.log10(ase * gain)
            return out

        ref = oracle(f"raman_profile_scl_{p_dbm}dbm", compute, tool=TOOL)
        raman = {
            "pumps": pumps,
            "step_km": 0.0125,
            "alpha_spectrum": {"frequency_thz": f_thz, "alpha_db_km": alpha_db_km},
            "aeff_spectrum": {
                "frequency_thz": list(np.sort(freqs) / 1e12),
                "aeff_um2": list(np.asarray(ref["aeff_um2"])[np.argsort(freqs)]),
            },
        }
        ours = comnum.raman_profile(fiber, list(abs_ch - FC), p_dbm, raman)
        np.testing.assert_allclose(ours["freqs_hz"], freqs, rtol=1e-12)
        # the attenuation that GNPy interpolates is that of comnum
        loss = -(ours["net_gain_db"] - ours["on_off_gain_db"]) / length
        np.testing.assert_allclose(loss, ref["alpha_db_km"][:nch], rtol=1e-9)

        # GNPy's Euler steps converge at first order: the Richardson extrapolation
        # 2 x(h/2) - x(h) of its runs at 0.5 and 0.25 m removes the term in h
        def extrapolated(key, ref=ref):
            return 2 * np.asarray(ref[f"{key}_fine"]) - np.asarray(ref[f"{key}_coarse"])

        err = np.abs(ours["net_gain_db"] - extrapolated("net_gain_db")).max()
        pumps_err = np.abs(ours["power_dbm"][nch:][:, [0, -1]] - extrapolated("pumps_dbm")).max()
        ase_err = np.abs(10 * np.log10(ours["ase_psd"]) - extrapolated("ase_db")).max()
        raw_err = np.abs(ours["net_gain_db"] - ref["net_gain_db_fine"]).max()
        print(
            f"{p_dbm} dBm: gains {err:.1e} dB (GNPy at 0.25 m: {raw_err:.1e}), "
            f"pumps {pumps_err:.1e} dB, ASE {ase_err:.1e} dB"
        )
        # measured (0 and -20 dBm): 4.9e-7 and 1.0e-6 dB on the gains, 5.0e-7 and 8.1e-7 dB
        # on the pumps, 1.0e-5 and 9.5e-6 dB on the spontaneous noise (GNPy integrates it on its 100 m output grid); GNPy alone at
        # 0.25 m is 2.8e-4 dB away on the gains and 8.1e-4 dB on the pumps
        assert err < 2e-6, (p_dbm, err)
        assert pumps_err < 2e-6, (p_dbm, pumps_err)
        assert ase_err < 3e-5, (p_dbm, ase_err)


YANKOV_STEPS_M = {"coarse": 1.0, "fine": 0.5}
"""The two Euler steps of GNPy whose results are extrapolated to a zero step."""


def test_on_off_gain_of_four_counter_pumps_against_the_load():
    """The backward amplifier of Fig. 5 of Yankov et al. (J. Lightw. Technol. 41(2),
    2023): 100 km of standard fibre at 0.2 dB/km, four counter-pumps of 21 dBm at 206.1,
    207.5, 209.0 and 210.6 THz, 40 channels at 191.69 + 0.1 k THz with a flat load of 0
    and 20 dBm in all; the on-off gain of their eq. (3), the net gain plus alpha L.
    GNPy's own fibre: its gain spectrum, its effective areas against frequency and its
    solver; only the depletion of the higher frequency is that of comnum (the photon
    conservation). The figure of the paper is not reproduced by either tool: with these
    pumps both give 10 to 18 dB where it shows 5.2 to 10.5 dB, its source (simulation or
    measurement) and the power of the pumps in the fibre being unstated
    (`validation/literature.yaml`, `yankov2023`)."""
    length, alpha = 100.0, 0.2
    freqs = 191.69e12 + 0.1e12 * np.arange(40)
    pumps_thz = [206.1, 207.5, 209.0, 210.6]
    pump_mw = 10**2.1
    allf = np.concatenate([freqs, np.array(pumps_thz) * 1e12])
    fiber = comnum.FiberParams(span_km=length, alpha_db_km=alpha, fc_hz=FC)
    for total_dbm in [0.0, 20.0]:

        def compute(total_dbm=total_dbm):
            from gnpy.core.elements import Fiber, RamanFiber
            from gnpy.core.parameters import SimParams
            from gnpy.core.science_utils import RamanSolver

            params = {
                "length": length,
                "length_units": "km",
                "loss_coef": alpha,
                "dispersion": 16.7e-6,
                "effective_area": 80e-12,
                "pmd_coef": 0.0,
                "con_in": 0,
                "con_out": 0,
                "att_in": 0,
                "ref_frequency": C0 / 1550e-9,
            }
            span = RamanFiber(
                uid="span",
                params=params,
                operational={
                    "temperature": 300,
                    "raman_pumps": [
                        {
                            "power": pump_mw * 1e-3,
                            "frequency": f * 1e12,
                            "propagation_direction": "counterprop",
                        }
                        for f in pumps_thz
                    ],
                },
            )

            def photon_conserving(f):
                cr = Fiber.cr(span, f)
                return np.where(cr < 0, cr * np.outer(f, 1 / f), cr)

            out = {"aeff_um2": span.params.effective_area_scaling(allf) * 1e12}
            for conserving in [False, True]:
                span.cr = (
                    photon_conserving if conserving else (lambda f, span=span: Fiber.cr(span, f))
                )
                for name, step_m in YANKOV_STEPS_M.items():
                    SimParams.set_params(
                        {
                            "raman_params": {
                                "flag": True,
                                "method": "numerical",
                                "result_spatial_resolution": 100.0,
                                "solver_spatial_resolution": step_m,
                            }
                        }
                    )
                    n = len(freqs)
                    si = NS(
                        pch=np.full(n, 1e-3 * 10 ** (total_dbm / 10) / n),
                        frequency=freqs,
                        baud_rate=np.ones(n),
                        number_of_channels=n,
                    )
                    srs = RamanSolver.calculate_stimulated_raman_scattering(si, span)
                    key = "photon" if conserving else "native"
                    out[f"on_off_db_{key}_{name}"] = (
                        10 * np.log10(srs.loss_profile[:n, -1]) + alpha * length
                    )
            return out

        ref = oracle(f"raman_yankov2023_fig5_{total_dbm:.0f}dbm", compute, tool=TOOL)
        order = np.argsort(allf)
        raman = {
            "pumps": [
                {"frequency_thz": f, "power_mw": pump_mw, "direction": "counter"} for f in pumps_thz
            ],
            "step_km": 0.05,
            "aeff_spectrum": {
                "frequency_thz": list(allf[order] / 1e12),
                "aeff_um2": list(np.asarray(ref["aeff_um2"])[order]),
            },
        }
        ours = comnum.raman_profile(
            fiber, list(freqs - FC), total_dbm - 10 * np.log10(len(freqs)), raman
        )
        on_off = np.asarray(ours["net_gain_db"]) + alpha * length

        def extrapolated(key, ref=ref):
            return 2 * np.asarray(ref[f"{key}_fine"]) - np.asarray(ref[f"{key}_coarse"])

        err = np.abs(on_off - extrapolated("on_off_db_photon")).max()
        native = np.abs(extrapolated("on_off_db_native") - extrapolated("on_off_db_photon")).max()
        print(
            f"{total_dbm} dBm: comnum against GNPy {err:.1e} dB; GNPy's own depletion moves the gain by {native:.3f} dB"
        )
        # measured: 1.9e-6 dB at 0 dBm and 1.7e-6 dB at 20 dBm; the depletion of GNPy
        # (the pump loses the power the signal gains) moves the on-off gain by 0.047 and
        # 0.120 dB, the load depleting the pumps more
        assert err < 3e-6, (total_dbm, err)
        assert 0.03 < native < 0.15, (total_dbm, native)


SOLTANI_DESIGNS = {
    "a": [330, 33, 145, 12, 1030, 12, 19, 43],
    "b": [430, 45, 98, 12, 1150, 8, 12, 24],
    "c": [440, 49, 90, 13, 1060, 6, 18, 63],
    "d": [450, 47, 76, 14, 990, 6, 21, 63],
}
"""The pump powers (mW) of Table III of Soltani et al. 2022: co-pumps at 1366, 1425, 1455
and 1475 nm, then counter-pumps at the same wavelengths."""

SOLTANI_STEPS_M = {"coarse": 1.0, "fine": 0.5}
"""The two Euler steps of GNPy whose results are extrapolated to a zero step."""


@pytest.mark.parametrize("design", sorted(SOLTANI_DESIGNS))
def test_power_maps_of_the_bidirectional_designs_of_soltani_2022(design):
    """The power of every wave along the span, every kilometre, for the four designs of
    Table III of Soltani, Da Ros, Carena and Zibar (J. Lightw. Technol. 40(12), 2022),
    whose Fig. 5 was computed with GNPy: 80 km, 40 channels at 192.05 + 0.1 k THz
    launched at 0 dBm, four co-pumps and four counter-pumps, 0.2 dB/km for the signals,
    0.25 and 0.32 dB/km for the first- and second-order pumps, a constant effective area
    of 80 um^2 and the gain spectrum of GNPy without the scaling with the pump frequency
    (the coupling of the card ``soltani2022_fig5``). GNPy's attenuation and solver; its
    coupling replaced by that of comnum. GNPy as shipped (its effective areas against
    frequency, the gain scaled with the pump frequency, the pump losing the power the
    signal gains), and the coupling of comnum without the photon conservation, are also
    recorded and compared with the readings of Fig. 5 of the card: the map of the paper
    is not that of GNPy 3.0.1."""
    yaml = pytest.importorskip("yaml")
    length, nch = 80.0, 40
    wavelengths = [1366, 1425, 1455, 1475]
    sig = 192.05e12 + 0.1e12 * np.arange(nch)
    pumps = [
        {
            "wavelength_nm": wavelengths[i % 4],
            "power_mw": p,
            "direction": "co" if i < 4 else "counter",
            "alpha_db_km": 0.32 if wavelengths[i % 4] < 1400 else 0.25,
        }
        for i, p in enumerate(SOLTANI_DESIGNS[design])
    ]
    freqs = np.concatenate([sig, [pump_frequency(p) for p in pumps]])
    # the attenuation that GNPy interpolates: flat over the signals and over each group
    # of pumps (no wave between the points)
    loss_f = [191e12, 197e12, C0 / 1475e-9, C0 / 1425e-9, C0 / 1366e-9 - 1e12, C0 / 1366e-9, 225e12]
    loss_db_km = [0.2, 0.2, 0.25, 0.25, 0.25, 0.32, 0.32]

    def compute():
        from gnpy.core.elements import RamanFiber
        from gnpy.core.parameters import SimParams
        from gnpy.core.science_utils import RamanSolver

        params = {
            "length": length,
            "length_units": "km",
            "loss_coef": {"value": loss_db_km, "frequency": loss_f},
            "dispersion": 16.7e-6,
            "effective_area": 80e-12,
            "pmd_coef": 0.0,
            "con_in": 0,
            "con_out": 0,
            "att_in": 0,
            "ref_frequency": C0 / 1550e-9,
        }
        span = RamanFiber(
            uid="span",
            params=params,
            operational={"temperature": 300, "raman_pumps": gnpy_pumps(pumps)},
        )
        native = span.cr
        out = {"gain": gnpy_gain(pump_scaling=False)}
        runs = {
            **{f"comnum_{name}": (False, True, step) for name, step in SOLTANI_STEPS_M.items()},
            "power_conserving": (False, False, SOLTANI_STEPS_M["fine"]),
            "native": (None, None, SOLTANI_STEPS_M["fine"]),
        }
        for key, (scaling, photons, step_m) in runs.items():
            span.cr = (
                native
                if scaling is None
                else (lambda f, s=scaling, ph=photons: coupling(f, pump_scaling=s, photons=ph))
            )
            SimParams.set_params(
                {
                    "raman_params": {
                        "flag": True,
                        "method": "numerical",
                        "result_spatial_resolution": 1e3,
                        "solver_spatial_resolution": step_m,
                    }
                }
            )
            si = NS(
                pch=np.full(nch, 1e-3),
                frequency=sig,
                baud_rate=np.ones(nch),
                number_of_channels=nch,
            )
            srs = RamanSolver.calculate_stimulated_raman_scattering(si, span)
            out[f"power_dbm_{key}"] = 10 * np.log10(srs.power_profile) + 30
        return out

    ref = oracle(f"raman_soltani2022_design_{design}", compute, tool=TOOL)
    gain = dict(ref["gain"], pump_scaling=False)
    fiber = comnum.FiberParams(span_km=length, alpha_db_km=0.2, fc_hz=FC)
    ours = comnum.raman_profile(
        fiber,
        list(sig - FC),
        0.0,
        {"pumps": pumps, "gain": gain, "aeff_um2": 80.0, "step_km": 0.01},
    )
    np.testing.assert_allclose(ours["freqs_hz"], freqs, rtol=1e-12)
    z = np.asarray(ours["z_km"])
    every_km = [int(np.argmin(np.abs(z - k))) for k in range(int(length) + 1)]
    power = np.asarray(ours["power_dbm"])[:, every_km]
    # GNPy's Euler steps converge at first order: 2 x(h/2) - x(h) removes the term in h
    gnpy = 2 * np.asarray(ref["power_dbm_comnum_fine"]) - np.asarray(ref["power_dbm_comnum_coarse"])
    err = np.abs(power - gnpy).max()
    raw = np.abs(power - np.asarray(ref["power_dbm_comnum_fine"])).max()

    # the readings of Fig. 5 (card soltani2022_fig5) against the three couplings
    with open(
        Path(__file__).parents[2] / "validation/cards/soltani2022_fig5.yaml", encoding="utf-8"
    ) as f:
        cases = [c for c in yaml.safe_load(f)["cases"] if c["inputs"]["design"] == design]

    def gap(m):
        m = np.asarray(m)
        return np.array(
            [
                m[round((c["inputs"]["f_thz"] - 192.05) * 10), c["inputs"]["z_km"]] - c["expected"]
                for c in cases
            ]
        ).mean()

    gaps = {k: gap(ref[f"power_dbm_{k}"]) for k in ("native", "power_conserving")}
    gaps["comnum"] = gap(power)
    print(
        f"design {design}: comnum against GNPy {err:.1e} dB on the map (GNPy at 0.5 m: {raw:.1e}); "
        + ", ".join(f"{k} {v:+.2f} dB" for k, v in gaps.items())
        + " from Fig. 5 on average"
    )
    # measured: 7.0e-7, 4.9e-7, 8.7e-7 and 7.4e-7 dB on the maps of a, b, c, d (GNPy alone
    # at 0.5 m: 1.3e-3 dB, on the pumps); from Fig. 5, +0.22 to +0.36 dB with the coupling of comnum,
    # +0.55 to +0.70 without the photon conservation, +1.87 to +2.18 for GNPy as shipped
    assert err < 2e-6, (design, err)
    assert 0.1 < gaps["comnum"] < 0.45, gaps
    assert gaps["comnum"] + 0.2 < gaps["power_conserving"] < 0.8, gaps
    assert 1.6 < gaps["native"] < 2.4, gaps


@pytest.mark.parametrize("with_pumps", [False, True])
def test_generalized_gn_model_with_counter_pumps(with_pumps):
    """The NLI of the centre of three channels, GNPy with a fine frequency grid."""
    nch, rs, spacing, roll, length = 3, 32e9, 50e9, 0.02, 80.0
    rel = (np.arange(nch) - nch // 2) * spacing
    pumps = [
        {"wavelength_nm": 1425, "power_mw": 300, "direction": "counter"},
        {"wavelength_nm": 1455, "power_mw": 250, "direction": "counter"},
    ]
    raman = {"pumps": pumps if with_pumps else []}
    fiber = comnum.FiberParams(span_km=length, d_ps_nm_km=16.7, gamma_w_km=1.3, n_spans=1, fc_hz=FC)
    ours = (
        comnum.gn_model(fiber, list(rel), 0.0, rs, rolloff=roll, coherent=False, raman=raman)[
            "nli_psd"
        ]
        * rs
    )

    def compute():
        from gnpy.core.elements import Fiber, RamanFiber
        from gnpy.core.info import create_arbitrary_spectral_information
        from gnpy.core.parameters import SimParams
        from gnpy.core.science_utils import NliSolver, RamanSolver

        SimParams.set_params(
            {
                "raman_params": {
                    "flag": True,
                    "method": "numerical",
                    "result_spatial_resolution": 50,
                    "solver_spatial_resolution": 5,
                },
                "nli_params": {
                    "method": "ggn_spectrally_separated",
                    "computed_channels": [nch // 2 + 1],
                    "dispersion_tolerance": 0.5,
                    "phase_shift_tolerance": 0.02,
                },
            }
        )
        params = {
            "length": length,
            "length_units": "km",
            "loss_coef": 0.2,
            "dispersion": 16.7e-6,
            "gamma": 1.3e-3,
            "pmd_coef": 0.0,
            "con_in": 0,
            "con_out": 0,
            "att_in": 0,
            "ref_frequency": FC,
        }
        si = create_arbitrary_spectral_information(
            FC + rel,
            slot_width=spacing,
            pch=1e-3,
            baud_rate=rs,
            roll_off=roll,
            tx_osnr=40,
            tx_power=1e-3,
        )
        if with_pumps:
            f = RamanFiber(
                uid="span",
                params=params,
                operational={"temperature": 300, "raman_pumps": gnpy_pumps(pumps)},
            )
        else:
            f = Fiber(uid="span", params=params)
        f.cr = coupling
        srs = RamanSolver.calculate_stimulated_raman_scattering(si, f)
        return float(NliSolver.compute_nli(si, srs, f)[nch // 2])

    theirs = oracle(f"ggn_nli_{'counter_pumps' if with_pumps else 'no_pumps'}", compute, tool=TOOL)
    assert abs(10 * np.log10(ours / theirs)) < 0.03


# ------------------------------------------------------------------------------------
# The links of the tutorial "Distributed Raman amplification, from the equations to the
# metrics" (docs/python/examples/optical/plot_13_raman_model_and_solver.py), recorded
# with the time of GNPy and of comnum on the same machine: the tutorial draws GNPy's
# points on its figures and quotes the times. The fixtures hold the inputs the tutorial
# checks against its own, and change at every re-recording (the timings).

TUTORIAL_STEP_M = {"bromage": 10.0, "islam": 10.0, "kidorf": 25.0}
"""GNPy's Euler step on each link: converged to the tolerances below (first order)."""


def bromage_link():
    """100 km of standard fibre (0.2 dB/km at 1550 nm) with one counter-pump of 500 mW
    at 1450 nm (0.22 dB/km), the link of Bromage 2004 Figs. 7-8 as the tutorial
    builds it."""
    span = comnum.FiberParams(span_km=100, alpha_db_km=0.2, fc_hz=float(nm2hz(1550)), nf_db=5)
    pump = {"wavelength_nm": 1450, "power_mw": 500, "direction": "counter", "alpha_db_km": 0.22}
    return span, pump


def test_tutorial_single_counter_pump_profiles_with_the_time_of_both_tools():
    """The signal and pump profiles along the Bromage link for a weak (-10 dBm) and a
    strong (+13 dBm, the pump depleted by about 1 dB) signal: GNPy with the measured gain
    of standard fibre of comnum at 1450 - 1550 nm, Euler steps of 10 m, against
    :func:`comnum.raman_profile`; the fixture records the time of each (median of three
    runs)."""
    span, pump = bromage_link()
    freqs = [span.fc_hz, float(nm2hz(pump["wavelength_nm"]))]
    cr = comnum_coupling(freqs, None, 80.0)
    step_m = TUTORIAL_STEP_M["bromage"]

    def compute():
        cases = []
        for launch_dbm in [-10.0, 13.0]:
            fibre = Span(span.span_km, freqs, [pump], cr, [span.alpha_db_km, pump["alpha_db_km"]])
            srs, _ = timed(
                lambda f=fibre, p=launch_dbm: gnpy_profiles(
                    f, freqs, 1, comnum.dbm2w(p), step_m, 1e3
                )[0]
            )
            _, seconds_gnpy = timed(
                lambda f=fibre, p=launch_dbm: gnpy_profiles(
                    f, freqs, 1, comnum.dbm2w(p), step_m, 1e3
                )[0]
            )
            _, seconds_comnum = timed(
                lambda p=launch_dbm: comnum.raman_profile(
                    span, [0.0], p, {"pumps": [pump], "isrs": False}
                )
            )
            cases.append(
                {
                    "launch_dbm": launch_dbm,
                    "z_km": srs.z / 1e3,
                    "power_dbm": 10 * np.log10(srs.power_profile) + 30,
                    "seconds_gnpy": seconds_gnpy,
                    "seconds_comnum": seconds_comnum,
                }
            )
        return {
            "inputs": {"pump": pump, "span_km": span.span_km, "alpha_db_km": span.alpha_db_km},
            "step_m": step_m,
            "cpu": cpu_name(),
            "cases": cases,
        }

    ref = oracle("raman_tutorial_bromage", compute, tool=TOOL)
    assert ref["inputs"]["pump"] == pump
    for case in ref["cases"]:
        ours = comnum.raman_profile(
            span, [0.0], case["launch_dbm"], {"pumps": [pump], "isrs": False}
        )
        at = np.searchsorted(ours["z_km"], case["z_km"])
        err = np.abs(np.asarray(case["power_dbm"]) - np.asarray(ours["power_dbm"])[:, at]).max()
        # Euler at first order: 0.14 dB at 100 m, 0.014 dB at 10 m (both signals)
        assert err < 2.5e-3 * ref["step_m"], (case["launch_dbm"], err)


ISLAM_PUMPS_W = np.linspace(0.05, 1.15, 23)
"""The pump powers of the tutorial's sweep over Islam 2002 Fig. 3(a)."""


def islam_module():
    """The 5.64 km dispersion-compensating fibre of Islam 2002 Fig. 3 (0.472 dB/km at the
    1529.5 nm signal, 0.63 at the 1433 nm pump, a flat C_R of 3.109 1/(W km)) as the
    tutorial builds it: the fibre and the ``gain`` mapping."""
    dcf = comnum.FiberParams(span_km=5.64, alpha_db_km=0.472, fc_hz=float(nm2hz(1529.5)))
    g = 3.109 * 80.0 * 1e-12 * 1e-3
    gain = {
        "offsets_thz": [0.0, 40.0],
        "gain_m_w": [g, g],
        "reference_thz": float(nm2hz(1433)) / 1e12,
    }
    return dcf, gain


def test_tutorial_depleted_dcf_module_where_gnpy_stops_converging():
    """The discrete module of Islam 2002 Fig. 3(a): a 20 mW signal, the counter-pump
    swept from 50 mW to 1.15 W. GNPy's fixed-point iteration (undamped, at most 1000
    sweeps) agrees with comnum up to 350 mW of pump (within 1 %), then stops converging:
    the output it returns falls where the figure and comnum's damped relaxation rise,
    and is not a number from 800 mW on.
    The fixture records its output and its time at every pump power (one run each,
    the diverging cases taking seconds)."""
    dcf, gain = islam_module()
    freqs = [dcf.fc_hz, float(nm2hz(1433))]
    cr = comnum_coupling(freqs, gain, 80.0)
    step_m = TUTORIAL_STEP_M["islam"]

    def pumps_of(watts):
        return [
            {
                "wavelength_nm": 1433,
                "power_mw": 1e3 * watts,
                "direction": "counter",
                "alpha_db_km": 0.63,
            }
        ]

    def compute():
        out_mw, seconds_gnpy, seconds_comnum = [], [], []
        for watts in ISLAM_PUMPS_W:
            fibre = Span(dcf.span_km, freqs, pumps_of(watts), cr, [dcf.alpha_db_km, 0.63])
            srs, t_gnpy = timed(
                lambda f=fibre: gnpy_profiles(f, freqs, 1, 20e-3, step_m, dcf.span_km * 1e3)[0],
                repeats=1,
            )
            _, t_comnum = timed(
                lambda w=watts: comnum.raman_profile(
                    dcf,
                    [0.0],
                    comnum.w2dbm(20e-3),
                    {"pumps": pumps_of(w), "gain": gain, "isrs": False},
                )
            )
            out_mw.append(float(20 * srs.loss_profile[0, -1]))
            seconds_gnpy.append(t_gnpy)
            seconds_comnum.append(t_comnum)
        return {
            "inputs": {"gain": gain, "span_km": dcf.span_km, "alpha_db_km": dcf.alpha_db_km},
            "step_m": step_m,
            "cpu": cpu_name(),
            "pump_w": ISLAM_PUMPS_W,
            "output_mw": np.array(out_mw),
            "seconds_gnpy": np.array(seconds_gnpy),
            "seconds_comnum": np.array(seconds_comnum),
        }

    ref = oracle("raman_tutorial_islam_dcf", compute, tool=TOOL)
    assert ref["inputs"]["gain"] == gain
    ours = np.array(
        [
            20
            * comnum.db2lin(
                comnum.raman_profile(
                    dcf,
                    [0.0],
                    comnum.w2dbm(20e-3),
                    {"pumps": pumps_of(w), "gain": gain, "isrs": False},
                )["net_gain_db"][0]
            )
            for w in ISLAM_PUMPS_W
        ]
    )
    theirs = np.asarray(ref["output_mw"])
    converged = ISLAM_PUMPS_W <= 0.35
    # measured: within 1 % up to 350 mW (first-order Euler at 10 m on 5.64 km)
    np.testing.assert_allclose(theirs[converged], ours[converged], rtol=1.5e-2)
    # beyond, GNPy's iteration has not converged: 32 to 11 mW (less than the 20 mW
    # input) up to 750 mW, then not a number, where comnum gives 177 to 771 mW
    assert np.all(~np.isfinite(theirs[~converged]) | (theirs[~converged] < ours[~converged] / 4))


def test_tutorial_kidorf_eight_pumps_with_the_time_of_both_tools():
    """The optimised design of Kidorf et al. 1999: 100 channels at -3 dBm from 1520 to
    1619 nm, eight counter-pumps (Fig. 3 powers) over 45 km, the gain of Fig. 1, every
    wave coupled to every other. GNPy with comnum's coupling matrix, Euler steps of 25 m,
    against :func:`comnum.raman_profile` (RK4, 250 m): the pump profiles, the net gains
    and the spontaneous noise; the time of each (median of three runs)."""
    fiber = kidorf_fiber()
    pumps = kidorf_pumps(KIDORF_LAUNCH_DBM)
    raman = kidorf_raman(pumps)
    rel = list(nm2hz(KIDORF_SIGNALS_NM) - fiber.fc_hz)
    n = len(rel)
    ours, _ = timed(lambda: comnum.raman_profile(fiber, rel, -3.0, raman))
    freqs = list(ours["freqs_hz"])
    step_m = TUTORIAL_STEP_M["kidorf"]

    def compute():
        from gnpy.core.science_utils import RamanSolver

        cr = comnum_coupling(freqs, raman["gain"], raman["aeff_um2"])
        alphas = [fiber.alpha_db_km] * n + [p["alpha_db_km"] for p in pumps]
        span = Span(fiber.span_km, freqs, pumps, cr, alphas)
        (srs, si), seconds_gnpy = timed(
            lambda: gnpy_profiles(span, freqs, n, comnum.dbm2w(-3.0), step_m, 1e3)
        )
        ase = RamanSolver.calculate_spontaneous_raman_scattering(si, srs, span)
        _, seconds_comnum = timed(lambda: comnum.raman_profile(fiber, rel, -3.0, raman))
        return {
            "inputs": {"pumps_nm": KIDORF_PUMPS_NM, "launch_dbm": KIDORF_LAUNCH_DBM},
            "step_m": step_m,
            "cpu": cpu_name(),
            "z_km": srs.z / 1e3,
            "pumps_dbm": 10 * np.log10(srs.power_profile[n:]) + 30,
            "net_gain_db": 10 * np.log10(srs.loss_profile[:n, -1]),
            "ase_psd": ase * srs.loss_profile[:n, -1],
            "seconds_gnpy": seconds_gnpy,
            "seconds_comnum": seconds_comnum,
        }

    ref = oracle("raman_tutorial_kidorf", compute, tool=TOOL)
    assert ref["inputs"]["launch_dbm"] == KIDORF_LAUNCH_DBM
    at = np.searchsorted(ours["z_km"], ref["z_km"])
    gain_err = np.abs(np.asarray(ref["net_gain_db"]) - np.asarray(ours["net_gain_db"])).max()
    pump_err = np.abs(np.asarray(ref["pumps_dbm"]) - np.asarray(ours["power_dbm"])[n:, at]).max()
    ase_err = np.abs(10 * np.log10(np.asarray(ref["ase_psd"]) / np.asarray(ours["ase_psd"]))).max()
    print(f"Kidorf: gains {gain_err:.1e} dB, pumps {pump_err:.1e} dB, ASE {ase_err:.1e} dB")
    # measured at 25 m: 0.041, 0.052 and 0.032 dB (0.17, 0.21 and 0.12 dB at 100 m:
    # first order); comnum at 250 and 50 m differ by 3e-4 dB
    assert gain_err < 2.5e-3 * step_m, gain_err
    assert pump_err < 2.5e-3 * step_m, pump_err
    assert ase_err < 2.0e-3 * step_m, ase_err
