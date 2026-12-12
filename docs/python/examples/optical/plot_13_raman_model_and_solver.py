r"""
Distributed Raman amplification, from the equations to the metrics
==================================================================

A Raman pump turns the transmission fibre into an amplifier: pump photons, about 13 THz
above the signals, give their energy to the signals along the whole span. This page
builds the simulation of such an amplifier in two parts.

**Part 1, one pump and one signal.** The coupled power equations and their assumptions,
the closed form of the undepleted pump, two algorithms for the counter-propagating case,
and the metrics (net gain, on-off gain, noise figures). Checked against Bromage (2004)
[1]_ and Islam (2002) [2]_.

**Part 2, eight pumps and one hundred channels.** The design of Kidorf et al. (1999)
[3]_ over 100 nm: pumps that feed each other, channels that feed each other, and the
design of the pump powers from the gain identity of Hu et al. (2004) [4]_ and Perlin and
Winful (2002) [5]_.

Every number comes from :func:`comnum.raman_profile` and :func:`comnum.raman_design`.
The only hand-written solver is a twenty-line relaxation, there to show the algorithm,
and compared with the library.

**Against GNPy.** The same links were solved with GNPy 3.0.1 [7]_, the open-source
planning tool of the Telecom Infra Project, which integrates the same power equations
by Euler steps. Its outputs are recorded once, with its computation time and that of
comnum on the same machine (``tests/oracle/test_gnpy_oracle.py``; the gallery reads the
files and never runs GNPy), and drawn on the figures as grey squares.

**Checks against the literature.**

- Bromage's two examples of the closed form: 9.97 and 9.93 dB of net gain for 10 dB.
- Islam's depleted amplifier (Fig. 3): output within 6 % of the figure up to 1.15 W of
  pump, where the closed form is off by three orders of magnitude.
- Bromage's noise figures (Fig. 8): 20.2 and 17.5 dB at 10 and 20 dB of on-off gain,
  20.1 and 17.5 dB read.
- Kidorf's eight pumps: far-end pump powers within 1.1 dB of Fig. 5, net gain ripple
  1.5 dB (1.1 dB in the paper) for the optimised design and 12.6 dB (10.5 dB) for the
  even one, OSNR from 34.9 to 39.9 dB (34.6 to 39.1 dB).
- GNPy on the same links: profiles within 0.014 dB (one pump, 100 km), gains within
  0.05 dB and spontaneous noise within 0.04 dB (eight pumps, 100 channels), the
  difference being its first-order integration; on the depleted module of Islam its
  iteration stops converging above 350 mW of pump. comnum solves each link 16 to 200
  times faster (the table at the end).

.. [1] J. Bromage, "Raman amplification for fiber communications systems," *J. Lightw.
   Technol.* 22(1), 79–93, 2004.
.. [2] M. N. Islam, "Raman amplifiers for telecommunications," *IEEE J. Sel. Topics
   Quantum Electron.* 8(3), 548–559, 2002.
.. [3] H. Kidorf, K. Rottwitt, M. Nissov, M. Ma, E. Rabarijaona, "Pump interactions in a
   100-nm bandwidth Raman amplifier," *IEEE Photon. Technol. Lett.* 11(5), 530–532, 1999.
.. [4] J. Hu, B. S. Marks, C. R. Menyuk, "Flat-gain fiber Raman amplifiers using equally
   spaced pumps," *J. Lightw. Technol.* 22(6), 1519–1522, 2004.
.. [5] V. E. Perlin, H. G. Winful, "Optimal design of flat-gain wide-band fiber Raman
   amplifiers," *J. Lightw. Technol.* 20(2), 250–254, 2002.
.. [6] ITU-T, *Recommendation G.665 (11/2025): Generic characteristics of Raman
   amplifiers and Raman amplified subsystems*, Geneva, 2026.
.. [7] Telecom Infra Project, *GNPy: optical route planning and DWDM network
   optimization*, version 3.0.1, https://github.com/Telecominfraproject/oopt-gnpy
   (``gnpy.core.science_utils.RamanSolver``, method ``numerical``).
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import (
    KIDORF_LAUNCH_DBM,
    KIDORF_PUMPS_NM,
    KIDORF_SIGNALS_NM,
    kidorf_fiber,
    kidorf_pumps,
    kidorf_raman,
    nm2hz,
    recorded,
    recorded_provenance,
)

import comnum
from comnum.plot import BACKGROUND, BLUE, GREY, INK, MUTED, RUST, SERIES

NP2DB = 10 * np.log10(np.e)  # 4.343 dB per neper
GNPY = recorded_provenance("raman_tutorial_bromage")
GNPY_LABEL = f"GNPy {GNPY['version']}, recorded"
GNPY_STYLE = dict(ls="none", marker="s", ms=4, color=GREY, markeredgecolor=BACKGROUND)

# %%
# Part 1: one pump, one signal
# ----------------------------
#
# The system
# ~~~~~~~~~~
#
# The span of Bromage's Figs. 7–8: 100 km of standard fibre, one channel at 1550 nm, one
# counter-propagating pump at 1450 nm (13.3 THz above the signal, the peak of the Raman
# gain of silica), then a discrete amplifier that brings the channel back to its launch
# power.
span = comnum.FiberParams(span_km=100, alpha_db_km=0.2, fc_hz=nm2hz(1550), nf_db=5)
pump = {"wavelength_nm": 1450, "power_mw": 500, "direction": "counter", "alpha_db_km": 0.22}
ax = comnum.plot.link(span, {"pumps": [pump]}, channels=[0.0], power_dbm=0.0)

# %%
# The model
# ~~~~~~~~~
#
# :math:`P_s(z)` and :math:`P_p(z)` are the powers (W) of the signal and of the pump at
# the distance :math:`z` (km). The signal gains what the pump loses, and both are
# attenuated by the fibre ([1]_, eqs. (1)–(2)):
#
# .. math::
#
#    \frac{dP_s}{dz} = -\alpha_s P_s + C_R\, P_p P_s, \qquad
#    \mp \frac{dP_p}{dz} = -\alpha_p P_p - \frac{f_p}{f_s}\, C_R\, P_s P_p,
#
# upper sign for a co-propagating pump (launched at :math:`z = 0`), lower sign for a
# counter-propagating one (launched at :math:`z = L`).
#
# - :math:`\alpha_s, \alpha_p` (1/km): the attenuation at the signal and pump
#   wavelengths, :math:`\alpha_{\mathrm{dB/km}} / 4.343`. The pump is attenuated more:
#   0.22 to 0.25 dB/km at 1450 nm against 0.2 at 1550 nm.
# - :math:`C_R = g_R / A_{\mathrm{eff}}` (1/(W·km)): the Raman gain efficiency, the gain
#   coefficient of the glass :math:`g_R` (m/W) at the offset :math:`f_p - f_s` over the
#   effective area :math:`A_{\mathrm{eff}}`. About 0.42 1/(W·km) at the peak for standard
#   fibre (80 µm²), 3 for a dispersion-compensating fibre.
# - :math:`f_p / f_s`: a pump photon carries :math:`f_p / f_s` times the energy of a
#   signal photon, so the pump loses more power than the signal gains.
#
# Assumptions: continuous waves (the equations average over the symbols); a depolarised
# pump; no spontaneous emission in the power equations (the noise is computed from the
# solved powers afterwards); no Rayleigh backscattering of the pump.
#
# **The undepleted pump.** When the signal is weak, :math:`P_s \ll \alpha_p / C_R`, the
# pump decays with the fibre loss alone and the signal equation integrates in closed form
# ([1]_, eqs. (3)–(5)):
#
# .. math::
#
#    G_{\mathrm{net}} = e^{-\alpha_s L}\, \exp\!\big(C_R\, L_{\mathrm{eff}}\,
#    P_p^{\mathrm{launch}}\big), \qquad
#    L_{\mathrm{eff}} = \frac{1 - e^{-\alpha_p L}}{\alpha_p}.
#
# :math:`L_{\mathrm{eff}}` (km) is the length over which the pump acts: 17 km of a
# 100 km span at 0.25 dB/km. The on-off gain in dB is linear in the pump power,
# :math:`4.343\, C_R L_{\mathrm{eff}} P_p`, and does not depend on the pump direction.
#
# Bromage gives two examples of eq. (3): 10 km of super-large-area fibre needs 1.24 W for
# 10 dB of net gain, 5 km of dispersion-compensating fibre needs 250 mW. A flat gain table
# at the efficiency of the paper replaces the measured spectrum, so that the two numbers
# are directly comparable.


def flat_gain(c_r_w_km, pump_nm, aeff_um2=80.0):
    """A flat Raman gain of ``c_r_w_km`` 1/(W·km) at every offset, as the ``gain``
    mapping of :func:`comnum.raman_profile`."""
    g = c_r_w_km * aeff_um2 * 1e-12 * 1e-3  # 1/(W·km) × m² → m/W
    return {"offsets_thz": [0.0, 40.0], "gain_m_w": [g, g], "reference_thz": nm2hz(pump_nm) / 1e12}


def bromage_eq_3(c_r, length_km, alpha_s_db, alpha_p_db, pump_w):
    """Bromage's eq. (3): the small-signal net gain (dB) of ``length_km`` km pumped with
    ``pump_w`` W."""
    a_s, a_p = alpha_s_db / NP2DB, alpha_p_db / NP2DB
    l_eff = (1 - np.exp(-a_p * length_km)) / a_p
    return NP2DB * (-a_s * length_km + c_r * l_eff * pump_w)


# name, C_R (1/(W·km)), length (km), loss at the signal and at the pump (dB/km), pump (W)
examples = [("SLA, 10 km", 0.29, 10.0, 0.19, 0.25, 1.24), ("DCF, 5 km", 3.2, 5.0, 0.4, 0.7, 0.25)]
for name, c_r, length, a_s, a_p, power in examples:
    fiber = comnum.FiberParams(span_km=length, alpha_db_km=a_s, fc_hz=nm2hz(1550))
    pumps = [
        {"wavelength_nm": 1450, "power_mw": 1e3 * power, "direction": "counter", "alpha_db_km": a_p}
    ]
    raman = {"pumps": pumps, "gain": flat_gain(c_r, 1450), "isrs": False}
    p = comnum.raman_profile(fiber, [0.0], -40.0, raman)
    closed = bromage_eq_3(c_r, length, a_s, a_p, power)
    print(f"{name}: net gain {p['net_gain_db'][0]:.2f} dB, eq. (3) {closed:.2f} dB")

# %%
# Two algorithms
# ~~~~~~~~~~~~~~
#
# **Co-propagating pump.** Pump and signal are both known at :math:`z = 0`: an
# initial-value problem, solved by one pass of any integrator (the library uses the
# fourth-order Runge–Kutta on :math:`\ln P`, which keeps the powers positive).
#
# **Counter-propagating pump.** The pump is known at :math:`z = L`, the signal at
# :math:`z = 0`: a two-point boundary-value problem. *Shooting* guesses the pump power at
# :math:`z = 0`, integrates forward and corrects the guess until the pump at :math:`z = L`
# matches its launch power. *Relaxation*, the method of [5]_ and of
# :func:`comnum.raman_profile`, integrates the signal forward with the pump profile of
# the previous sweep, then the pump backward with the new signal profile, and repeats
# until nothing changes. Without depletion two sweeps suffice; with strong depletion the
# library damps the corrections and raises the pump power in steps from a solved profile.
#
# On the logarithms :math:`y = \ln P` the rates are :math:`dy_s/dz = -\alpha_s + C_R P_p`
# and :math:`dy_p/dz = \alpha_p + (f_p/f_s)\, C_R P_s` (the counter-pump grows along
# :math:`+z`, towards its launch point). Neither depends on its own wave, so each sweep is
# an integral of a known function, evaluated by Simpson's rule.


def relaxation(fiber, pump, c_r, p_s_w, p_p_w, n=1000, tolerance=1e-10, max_sweeps=50):
    """One signal (``p_s_w`` W at z = 0) and one counter-pump (``p_p_w`` W at z = L) by
    relaxation on ``n`` + 1 points. Returns z (km), the two powers (W) and the change of
    ln P_p at every sweep."""
    z = np.linspace(0, fiber.span_km, n + 1)
    h = z[1] - z[0]
    a_s, a_p = fiber.alpha_db_km / NP2DB, pump["alpha_db_km"] / NP2DB
    ratio = nm2hz(pump["wavelength_nm"]) / fiber.fc_hz
    y_p = np.log(p_p_w) - a_p * (fiber.span_km - z)  # first guess: the undepleted pump

    def sweep(y0, rate, other, forward):
        """ln P from one end to the other, y' = rate(other) by Simpson's rule."""
        y = np.empty_like(z)
        y[0 if forward else n] = np.log(y0)
        step = h if forward else -h
        for i in range(n) if forward else range(n, 0, -1):
            j = i + 1 if forward else i - 1
            mid = 0.5 * (other[i] + other[j])
            y[j] = y[i] + step * (rate(other[i]) + 4 * rate(mid) + rate(other[j])) / 6
        return y

    changes = []
    for _ in range(max_sweeps):
        y_s = sweep(p_s_w, lambda p_p: -a_s + c_r * p_p, np.exp(y_p), forward=True)
        new = sweep(p_p_w, lambda p_s: a_p + ratio * c_r * p_s, np.exp(y_s), forward=False)
        changes.append(np.abs(new - y_p).max())
        y_p = new
        if changes[-1] < tolerance:
            break
    return z, np.exp(y_s), np.exp(y_p), changes


# %%
# The relaxation against the library, with a weak signal (−10 dBm) and a strong one
# (+13 dBm, where the pump is depleted by about 1 dB). :math:`C_R` is the measured
# spectrum of standard fibre at 13.3 THz, scaled by :math:`f_p / f_{\mathrm{ref}}` from
# the 1454 nm pump of the measurement to 1450 nm, as the library does. The squares are
# GNPy's profiles on the same link, with the same :math:`C_R` and Euler steps of 10 m
# (every fifth kilometre drawn): within 0.014 dB of the library, the error of a
# first-order integration (0.14 dB with 100 m steps).
gain = comnum.raman_gain([nm2hz(1450) - nm2hz(1550)])
c_r = gain["efficiency_w_km"][0] * nm2hz(1450) / gain["reference_hz"]
gnpy_bromage = recorded("raman_tutorial_bromage")
assert gnpy_bromage["inputs"]["pump"] == pump
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
for ax, launch_dbm, rec in zip(axes, [-10.0, 13.0], gnpy_bromage["cases"], strict=True):
    z, p_s, p_p, changes = relaxation(span, pump, c_r, comnum.dbm2w(launch_dbm), 0.5)
    lib = comnum.raman_profile(span, [0.0], launch_dbm, {"pumps": [pump], "isrs": False})
    gap = abs(comnum.w2dbm(p_s[-1]) - lib["power_dbm"][0][-1])
    assert rec["launch_dbm"] == launch_dbm
    at = np.searchsorted(lib["z_km"], rec["z_km"])
    gnpy_gap = np.abs(np.asarray(rec["power_dbm"]) - np.asarray(lib["power_dbm"])[:, at]).max()
    print(
        f"signal {launch_dbm:+.0f} dBm: {len(changes)} sweeps, {gap:.1e} dB from the library; "
        f"GNPy within {gnpy_gap:.3f} dB"
    )
    ax.plot(z, comnum.w2dbm(p_s), color=BLUE, label="signal, relaxation")
    ax.plot(z, comnum.w2dbm(p_p), color=RUST, label="pump, relaxation")
    ax.plot(lib["z_km"], lib["power_dbm"][0], "--", color=INK, lw=1, label="comnum.raman_profile")
    ax.plot(lib["z_km"], lib["power_dbm"][1], "--", color=INK, lw=1)
    for k, wave in enumerate(np.asarray(rec["power_dbm"])):
        ax.plot(rec["z_km"][::5], wave[::5], **GNPY_STYLE, label=GNPY_LABEL if k == 0 else None)
    ax.set(
        xlabel="distance z (km)",
        ylabel="power (dBm)",
        xlim=(0, 100),
        title=f"signal {launch_dbm:+.0f} dBm",
    )
axes[0].legend(loc="upper left", fontsize="small")
fig.suptitle("One counter-pump of 500 mW at 1450 nm, 100 km")
fig.tight_layout()

# %%
# When the closed form fails: depletion
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Islam's Fig. 3 [2]_: a 20 mW signal at 1529.5 nm in 5.64 km of dispersion-compensating
# fibre (:math:`C_R = 3.1` 1/(W·km), 0.472 dB/km at the signal, 0.63 at the pump), pumped
# at 1433 nm. The output grows exponentially with the pump at first, then linearly: the
# remaining pump photons are all converted. The closed form, which counts the pump
# photons as if none were taken, is off by orders of magnitude from 300 mW on.
#
# This module is also where GNPy's solver stops: its fixed-point iteration (the signal
# and pump sweeps repeated without damping, at most 1000 times) agrees with the library
# within 1 % up to 350 mW of pump, then fails to converge and returns an output below
# the input, and no number at all from 800 mW on. The library damps its corrections and
# raises the pump power in steps from a solved profile, which is what the depleted case
# needs.
dcf = comnum.FiberParams(span_km=5.64, alpha_db_km=0.472, fc_hz=nm2hz(1529.5))
gnpy_islam = recorded("raman_tutorial_islam_dcf")
pumps_w = np.asarray(gnpy_islam["pump_w"])
assert gnpy_islam["inputs"]["gain"] == flat_gain(3.109, 1433)
out_mw, closed_mw = [], []
for w in pumps_w:
    pumps = [
        {"wavelength_nm": 1433, "power_mw": 1e3 * w, "direction": "counter", "alpha_db_km": 0.63}
    ]
    raman = {"pumps": pumps, "gain": flat_gain(3.109, 1433), "isrs": False}
    p = comnum.raman_profile(dcf, [0.0], comnum.w2dbm(20e-3), raman)
    out_mw.append(20 * comnum.db2lin(p["net_gain_db"][0]))
    closed_mw.append(20 * comnum.db2lin(bromage_eq_3(3.109, 5.64, 0.472, 0.63, w)))
FIG3 = [(0.1, 30), (0.2, 65), (0.45, 200), (0.6, 310), (0.8, 470), (1.0, 630), (1.15, 730)]
fig, ax = plt.subplots()
ax.semilogy(pumps_w, closed_mw, ":", color=GREY, label="undepleted pump, eq. (3)")
ax.semilogy(pumps_w, out_mw, color=BLUE, label="coupled equations, comnum.raman_profile")
ax.semilogy(
    *zip(*FIG3, strict=True),
    "o",
    color=INK,
    markeredgecolor=BACKGROUND,
    label="Islam 2002, Fig. 3(a), read",
)
ax.semilogy(pumps_w, gnpy_islam["output_mw"], **GNPY_STYLE, label=GNPY_LABEL)
ax.axvline(0.35, color=GREY, lw=0.8, ls=":")
ax.text(0.80, 11.5, "GNPy's iteration\nno longer converges", color=MUTED, fontsize="small")
ax.axhline(20, color=GREY, lw=0.8)
ax.text(0.06, 21, "input, 20 mW", color=MUTED, fontsize="small")
ax.set(
    xlabel="launched pump power (W)",
    ylabel="signal output power (mW)",
    xlim=(0, 1.2),
    ylim=(10, 1e5),
)
ax.set_title("Depleted single-pump amplifier, 5.64 km of DCF")
ax.legend(loc="upper left")
fig.tight_layout()

# %%
# The metrics
# ~~~~~~~~~~~
#
# Three gains describe the same span.
#
# - **Span loss** :math:`\alpha_s L` (20 dB here): what the signal loses without pump.
# - **Net gain** :math:`G_{\mathrm{net}} = P_s(L) / P_s(0)`: what the receiver sees,
#   negative in dB when the pump does not compensate the whole span.
# - **On-off gain** :math:`G_{\mathrm{on/off}} = G_{\mathrm{net}}\, e^{\alpha_s L}`: the
#   ratio of the output powers with the pump on and off, the number a pump is rated by.
#   In dB, the net gain plus the span loss. ITU-T G.665 [6]_ measures it that way at its
#   gain measurement point (clause 6.3); with one channel, as here, its
#   ``on_off_gain_g665_db`` is this one (over a WDM comb the pumps-off output keeps the
#   tilt of inter-channel Raman scattering, and the two differ by it).
#
# The noise is the spontaneous Raman scattering of the pump, amplified by the rest of the
# span, with power spectral density per polarisation :math:`P_A^+(L)` ([1]_, eq. (6)).
# Three noise figures follow.
#
# - **Noise figure of the span** ([1]_, eq. (9)), signal–spontaneous beating and shot
#   noise: :math:`\mathrm{NF}_{\mathrm{span}} = 2 P_A^+(L) / (h f_s G_{\mathrm{net}}) +
#   1 / G_{\mathrm{net}}`. Equal to the span loss without pump, smaller with it.
# - **Effective noise figure** ([1]_, eq. (12)): :math:`\mathrm{NF}_{\mathrm{span}} -
#   \alpha_s L` in dB, the noise figure of the discrete amplifier that would give the same
#   noise after the unpumped span. Negative for a pumped span, because the gain acts
#   where the signal is still strong. This is the *effective noise figure* of ITU-T
#   G.665 [6]_ (clause 3.2.5.3): the noise figure of the equivalent discrete amplifier
#   of its Appendix II, placed at the end of the fibre, with the on-off gain and the
#   same ASE output. The noise figure of the span itself is not a parameter of the
#   standard.
# - **Span plus discrete amplifier** ([1]_, eq. (10), Friis): :math:`\mathrm{NF}_{\mathrm{span}}
#   + (\mathrm{NF}_2 - 1) / G_{\mathrm{net}}`.
#
# The pump power is swept from 0 to the power that gives 20 dB of on-off gain; the
# markers are read on Bromage's Fig. 8.
pump_mw = np.linspace(0, 640, 33)
metrics = {k: [] for k in ("on_off", "net", "nf_span", "nf_eff", "nf_total")}
for mw in pump_mw:
    raman = {"pumps": [{**pump, "power_mw": mw}], "temperature_k": 298, "isrs": False}
    p = comnum.raman_profile(span, [0.0], -6.0, raman)
    metrics["on_off"].append(p["on_off_gain_db"][0])
    metrics["net"].append(p["net_gain_db"][0])
    metrics["nf_span"].append(p["noise_figure_db"][0])
    metrics["nf_eff"].append(p["effective_noise_figure_db"][0])
    nf_span, g = comnum.db2lin(p["noise_figure_db"][0]), comnum.db2lin(p["net_gain_db"][0])
    metrics["nf_total"].append(comnum.lin2db(nf_span + (comnum.db2lin(span.nf_db) - 1) / g))
m = {k: np.array(v) for k, v in metrics.items()}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(pump_mw, m["on_off"], color=BLUE, label="on-off gain")
axes[0].plot(pump_mw, m["net"], color=RUST, label="net gain")
axes[0].axhline(-20, color=GREY, ls=":", label="−span loss")
axes[0].set(xlabel="pump power (mW)", ylabel="gain (dB)", xlim=(0, 640), title="Gains")
axes[0].legend(loc="center right")
axes[1].plot(m["on_off"], m["nf_total"], color=INK, label="span + amplifier, eq. (10)")
axes[1].plot(m["on_off"], m["nf_span"], color=BLUE, label="span, eq. (9)")
axes[1].plot(m["on_off"], m["nf_eff"], color=RUST, label="effective, eq. (12)")
axes[1].plot(
    [0, 10, 20],
    [25.0, 20.1, 17.5],
    "o",
    color=INK,
    markeredgecolor=BACKGROUND,
    label="Bromage 2004, Fig. 8, read",
)
axes[1].plot([0, 10, 20], [20.0, 19.0, 17.4], "o", color=BLUE, markeredgecolor=BACKGROUND)
axes[1].axhline(0, color=GREY, lw=0.8)
axes[1].set(
    xlabel="on-off gain (dB)", ylabel="noise figure (dB)", xlim=(0, 20), title="Noise figures"
)
axes[1].legend(loc="center left", fontsize="small")
fig.tight_layout()

# %%
# Part 2: eight pumps, one hundred channels
# -----------------------------------------
#
# The system
# ~~~~~~~~~~
#
# Kidorf et al. [3]_ amplify 100 channels from 1520 to 1619 nm (the C and L bands) over
# 45 km of pure-silica-core fibre with eight counter-propagating pumps from 1416 to
# 1502 nm. The channels are launched at −3 dBm; the fibre loses 0.170 dB/km at 1563 nm.
# The pump powers of the optimised design are read on the paper's Fig. 3
# (``KIDORF_LAUNCH_DBM``); the paper gives no loss spectrum, so each pump loses the
# minimum of the fibre scaled as Rayleigh scattering, :math:`\lambda^{-4}`
# (``kidorf_pumps``). These data are shared with the oracle test that records GNPy on
# the same design, in the gallery utilities.
SIGNALS_NM = KIDORF_SIGNALS_NM
kidorf = kidorf_fiber()
rel = nm2hz(SIGNALS_NM) - kidorf.fc_hz
optimised_pumps = kidorf_pumps(KIDORF_LAUNCH_DBM)

ax = comnum.plot.link(kidorf, {"pumps": optimised_pumps}, channels=rel, power_dbm=-3.0)

# %%
# The model with many waves
# ~~~~~~~~~~~~~~~~~~~~~~~~~
#
# With :math:`N` waves (channels and pumps) the two equations become :math:`N` equations
# of the same form ([1]_, Appendix):
#
# .. math::
#
#    \pm \frac{dP_k}{dz} = P_k \Big( -\alpha_k + \sum_{j} C_{kj} P_j \Big), \qquad
#    C_{kj} = \frac{g_R(f_j - f_k)}{A_{\mathrm{eff}}} \frac{f_j}{f_{\mathrm{ref}}}
#    \ \ (f_j > f_k), \qquad C_{jk} = -\frac{f_j}{f_k} C_{kj}.
#
# Every wave pumps every wave of lower frequency. Three consequences:
#
# - the short pumps feed the long pumps before they reach the signals: launched powers
#   and acting powers differ;
# - the channels feed each other (inter-channel stimulated Raman scattering), which
#   tilts a 12 THz comb by itself;
# - the gain spectrum must be known over all the offsets of the design, 1.1 to 26.5 THz
#   here. The gain of the paper's fibre is read on its Fig. 1 (½ g_R/A_eff for a pump at
#   1452 nm, every 2 nm from 1462 to 1600 nm) up to 19.1 THz and extended with the shape
#   of standard fibre, scaled to meet it (``kidorf_gain``); the effective area is 80 µm².
raman_kidorf = kidorf_raman(optimised_pumps)
gain_kidorf, AEFF_UM2 = raman_kidorf["gain"], raman_kidorf["aeff_um2"]

f_thz = np.linspace(0, 30, 601)
g = comnum.raman_gain(f_thz * 1e12, gain_kidorf, aeff_um2=AEFF_UM2)
g0 = comnum.raman_gain(f_thz * 1e12, aeff_um2=AEFF_UM2)
fig, ax = plt.subplots()
ax.plot(f_thz, g["efficiency_w_km"], color=BLUE, label="Kidorf 1999, Fig. 1 (read), extended")
ax.plot(f_thz, g0["efficiency_w_km"], ":", color=GREY, label="standard fibre (default)")
ax.axvspan(1.1, 26.5, color=GREY, alpha=0.08)
ax.text(13.8, 0.03, "offsets of the design", color=MUTED, fontsize="small")
ax.set(xlabel="pump − signal offset (THz)", ylabel="efficiency $C_R$ (1/(W·km))", xlim=(0, 30))
ax.set_title("Raman gain spectrum, pump at 1452 nm, 80 µm²")
ax.legend()
fig.tight_layout()

# %%
# The pumps feed each other
# ~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The power of each pump from its coupler at :math:`z = L` to the far end. Alone, a pump
# would decay by 0.2 to 0.25 dB/km. Here the 1502 nm pump grows over the first ten
# kilometres, fed by the seven others, and reaches the far end 21 dB above the 1416 nm
# pump although both were launched at about 135 mW. Markers: Fig. 5 at :math:`z = 0`;
# squares: GNPy with the same coupling matrix and Euler steps of 25 m (every fifth
# kilometre drawn), within 0.06 dB of the library along the span.
optimised = comnum.raman_profile(kidorf, rel, -3.0, raman_kidorf)
n = len(rel)
gnpy_kidorf = recorded("raman_tutorial_kidorf")
assert gnpy_kidorf["inputs"]["launch_dbm"] == KIDORF_LAUNCH_DBM
FIG5_Z0_DBM = [-4.01, -2.21, -0.29, 1.46, 3.58, 6.11, 9.44, 16.98]  # Fig. 5 at z = 0, read
fig, ax = plt.subplots()
for j, (nm, color) in enumerate(zip(KIDORF_PUMPS_NM, SERIES, strict=True)):
    ax.plot(optimised["z_km"], optimised["power_dbm"][n + j], color=color, label=f"{nm} nm")
    ax.plot(0, FIG5_Z0_DBM[j], "o", color=color, markeredgecolor=BACKGROUND)
    ax.plot(
        gnpy_kidorf["z_km"][::5],
        np.asarray(gnpy_kidorf["pumps_dbm"])[j, ::5],
        **GNPY_STYLE,
        label=GNPY_LABEL if j == 0 else None,
    )
ax.set(xlabel="distance z (km)", ylabel="pump power (dBm)", xlim=(-1, 45))
ax.set_title("Eight counter-pumps along 45 km; markers: Kidorf 1999, Fig. 5")
ax.legend(loc="lower right", ncol=2, fontsize="small")
fig.tight_layout()

# %%
# The gain over 100 nm
# ~~~~~~~~~~~~~~~~~~~~
#
# Two designs. *Even*: eight pumps of 120 mW from 1432 to 1516 nm; the net gain climbs by
# 11 dB across the band (10.5 dB in the paper), because the short pumps have given their
# power to the long ones. *Optimised* (Fig. 3 powers): most of the power on the short
# pumps, and a net gain within 1.5 dB over the band (1.1 dB in the paper, whose loss
# spectrum is not given). Markers: Fig. 4.
#
# The OSNR of each channel in the paper's 100 GHz bandwidth, from the spontaneous Raman
# noise, rises with wavelength: the long channels are amplified late in the span.
# Squares: GNPy's net gains and spontaneous noise for the optimised design (every tenth
# channel), within 0.05 dB of the library.
even_pumps = kidorf_pumps([comnum.w2dbm(0.120)] * 8, list(1432 + 12 * np.arange(8)))
even = comnum.raman_profile(kidorf, rel, -3.0, kidorf_raman(even_pumps))
gnpy_osnr = (
    -3.0
    + np.asarray(gnpy_kidorf["net_gain_db"])
    - comnum.lin2db(np.asarray(gnpy_kidorf["ase_psd"]) * 100e9 * 1e3)
)
FIG4 = [(1530, 4.33), (1540, 4.01), (1550, 3.72), (1560, 3.56), (1570, 4.27),
        (1580, 3.49), (1590, 4.30), (1600, 3.52), (1610, 3.74), (1619, 3.86)]  # fmt: skip
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
for p, color, label in [
    (even, GREY, "even, 8 × 120 mW"),
    (optimised, BLUE, "optimised, Fig. 3 powers"),
]:
    ripple = np.ptp(p["net_gain_db"])
    axes[0].plot(
        SIGNALS_NM, p["net_gain_db"], color=color, label=f"{label}: {ripple:.1f} dB ripple"
    )
    osnr = -3.0 + p["net_gain_db"] - comnum.lin2db(p["ase_psd"] * 100e9 * 1e3)
    axes[1].plot(SIGNALS_NM, osnr, color=color, label=label)
axes[0].plot(
    *zip(*FIG4, strict=True),
    "o",
    color=INK,
    markeredgecolor=BACKGROUND,
    label="Kidorf 1999, Fig. 4, read",
)
axes[0].plot(
    SIGNALS_NM[::10], np.asarray(gnpy_kidorf["net_gain_db"])[::10], **GNPY_STYLE, label=GNPY_LABEL
)
axes[0].set(xlabel="wavelength (nm)", ylabel="net gain (dB)", xlim=(1520, 1620), title="Net gain")
axes[0].legend(fontsize="small")
axes[1].plot(SIGNALS_NM[::10], gnpy_osnr[::10], **GNPY_STYLE, label=GNPY_LABEL)
axes[1].plot(
    [1520, 1619],
    [34.6, 39.1],
    "o",
    color=INK,
    markeredgecolor=BACKGROUND,
    label="Kidorf 1999, Sec. IV",
)
axes[1].set(
    xlabel="wavelength (nm)", ylabel="OSNR in 100 GHz (dB)", title="Optical SNR, −3 dBm per channel"
)
axes[1].legend(fontsize="small")
fig.tight_layout()

# %%
# Designing the pump powers
# ~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Dividing the equation of wave :math:`k` by :math:`P_k` and integrating over the span
# gives ([4]_, eq. (2))
#
# .. math::
#
#    \ln G_k = -\alpha_k L + \sum_j C_{kj}\, I_j, \qquad I_j = \int_0^L P_j(z)\, dz :
#
# whatever the depletion, the gain of every channel is linear in the integrated powers
# :math:`I_j` (W·km) of the other waves. The design splits in two ([5]_): a linear fit
# gives the integrated pump powers that flatten the gain, then a root search finds the
# launch powers whose solved profiles have those integrals. :func:`comnum.raman_design`
# does both. Below, the paper's eight wavelengths and a target that makes the span
# transparent (on-off gain equal to the loss, 7.65 dB), compared with the paper's powers.
target = kidorf.alpha_db_km * kidorf.span_km
design = comnum.raman_design(kidorf, rel, -3.0, raman_kidorf, target)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
width = 1.6
x = np.array(KIDORF_PUMPS_NM)
axes[0].bar(
    x - width / 2,
    1e3 * comnum.dbm2w(KIDORF_LAUNCH_DBM),
    width,
    color=GREY,
    label="Kidorf 1999, Fig. 3",
)
axes[0].bar(x + width / 2, design["pump_power_mw"], width, color=BLUE, label="comnum.raman_design")
axes[0].set(xlabel="pump wavelength (nm)", ylabel="launch power (mW)", title="Pump powers")
axes[0].legend(fontsize="small")
axes[1].plot(
    SIGNALS_NM,
    optimised["net_gain_db"],
    color=GREY,
    label=f"Fig. 3 powers: {np.ptp(optimised['net_gain_db']):.2f} dB ripple",
)
axes[1].plot(
    SIGNALS_NM,
    design["net_gain_db"],
    color=BLUE,
    label=f"designed for transparency: {design['ripple_db']:.2f} dB ripple",
)
axes[1].axhline(0, color=GREY, lw=0.8)
axes[1].set(xlabel="wavelength (nm)", ylabel="net gain (dB)", xlim=(1520, 1620), title="Net gain")
axes[1].legend(fontsize="small")
fig.tight_layout()
print(
    f"designed pump powers (mW): {np.round(design['pump_power_mw'], 1)}, total {design['pump_power_mw'].sum():.0f} mW"
)

# %%
# The same equations in GNPy, and the cost
# ----------------------------------------
#
# GNPy solves the power equations of this page with the same coupling matrix (its own
# gain table replaced by the one of each example) and the same boundary conditions, by
# explicit Euler steps repeated until the profiles stop changing. Three things differ.
#
# - **The integration.** Euler is first order: the difference with the library shrinks in
#   proportion to GNPy's step (0.14 dB at 100 m, 0.014 dB at 10 m on the Bromage link),
#   where the fourth-order Runge–Kutta steps of the library at 250 m are converged to
#   :math:`3 \cdot 10^{-4}` dB on the Kidorf design.
# - **The iteration.** Undamped, it fails on a strongly depleted pump (the Islam module
#   above 350 mW); the library damps and ramps the pump power.
# - **The time.** On the recording machine, for one solution of each link, GNPy at the
#   step that gives the agreements above and the library at its default or the step
#   of this page. The recordings hold the medians of three runs (one for the module).
rows = [
    ("Bromage, 1 pump, 100 km, −10 dBm", gnpy_bromage["cases"][0], gnpy_bromage["step_m"]),
    ("Bromage, 1 pump, 100 km, +13 dBm", gnpy_bromage["cases"][1], gnpy_bromage["step_m"]),
    ("Kidorf, 8 pumps, 100 channels, 45 km", gnpy_kidorf, gnpy_kidorf["step_m"]),
]
islam_at = {w: i for i, w in enumerate(np.round(pumps_w, 2))}
for w in (0.2, 0.35):
    rows.append(
        (
            f"Islam, DCF module, {1e3 * w:.0f} mW pump",
            {
                "seconds_gnpy": gnpy_islam["seconds_gnpy"][islam_at[w]],
                "seconds_comnum": gnpy_islam["seconds_comnum"][islam_at[w]],
            },
            gnpy_islam["step_m"],
        )
    )
print(
    f"{GNPY['tool']} {GNPY['version']} against comnum, {gnpy_kidorf['cpu']}, recorded {GNPY['recorded']}"
)
print(f"{'link':40s} {'GNPy step':>10s} {'GNPy':>10s} {'comnum':>10s} {'ratio':>7s}")
for name, rec, step_m in rows:
    ratio = rec["seconds_gnpy"] / rec["seconds_comnum"]
    print(
        f"{name:40s} {step_m:7.0f} m  {1e3 * rec['seconds_gnpy']:8.1f} ms "
        f"{1e3 * rec['seconds_comnum']:8.2f} ms {ratio:6.0f}×"
    )
