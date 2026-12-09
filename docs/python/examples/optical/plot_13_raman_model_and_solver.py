r"""
Distributed Raman amplification, from the equations to the metrics
==================================================================

A Raman pump turns the transmission fibre itself into an amplifier: the pump photons,
about 13 THz above the signals, give their energy to the signals all along the span. This
page builds the simulation of such an amplifier step by step. The first part takes **one
pump and one signal**: the coupled power equations and their assumptions, the closed form
that holds when the pump is not depleted, two ways to solve the equations when it is, and
the metrics that describe the amplifier, checked against the tutorial of Bromage (2004)
[1]_ and the review of Islam (2002) [2]_. The second part takes **eight pumps and one
hundred channels over 100 nm**, the design of Kidorf et al. (1999) [3]_: the pumps feed
each other, the channels feed each other, the gain tilts, and the pump powers must be
designed, not guessed.

Every number of this page comes from :func:`comnum.raman_profile` (the solver) and
:func:`comnum.raman_design` (the pump-power optimiser); the only hand-written code is a
twenty-line relaxation solver, written to show the algorithm and compared with the
library's.

**What is found.** The solver reproduces Bromage's two examples of the closed form
(9.97 and 9.93 dB of net gain against the 10 dB of the text, the closed form itself to
0.001 dB), and the twenty-line relaxation agrees with it to 4·10⁻⁵ dB. With 20 mW of
signal in the dispersion-compensating fibre of Islam's Fig. 3 the output follows the
figure within 6 % up to 1.15 W of pump, where the closed form predicts a thousand
times more. The noise figures of Bromage's Fig. 8 come out at 20.2 and 17.5 dB for the
span and its amplifier at 10 and 20 dB of on-off gain (20.1 and 17.5 read), with an
effective noise figure that reaches −3 dB. The eight pumps of Kidorf et al. end the span
within 1.1 dB of the paper's Fig. 5 (the 1502 nm pump 21 dB above the 1416 nm one,
although both were launched at about 135 mW), the optimised design holds the net gain
within 1.5 dB (1.1 dB in the paper, whose loss spectrum is not given) against 12.6 dB
for the evenly spaced pumps (10.5 dB in the paper), and the optical SNR runs from 34.9
to 39.9 dB (34.6 to 39.1 dB in the paper). The pump-power optimiser flattens a
transparent span to 0.66 dB with 550 mW in all.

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
"""

import matplotlib.pyplot as plt
import numpy as np

import comnum
from comnum.plot import BACKGROUND, BLUE, GREY, INK, MUTED, RUST, SERIES

C = 299_792_458.0  # m/s
NP2DB = 10 * np.log10(np.e)  # 4.343 dB per neper: dB/km = NP2DB × 1/km


def nm2hz(wavelength_nm):
    """The frequency (Hz) of a vacuum wavelength (nm)."""
    return C / (np.asarray(wavelength_nm) * 1e-9)


# %%
# Part 1: one pump, one signal
# ----------------------------
#
# The system
# ~~~~~~~~~~
#
# The span of Bromage's Figs. 7–8: 100 km of standard fibre (0.2 dB/km at the signal),
# one channel at 1550 nm, one counter-propagating pump at 1450 nm launched through a
# coupler at the end of the span, then a discrete amplifier that brings the channel back
# to its launch power. The pump is 13.3 THz above the signal, at the peak of the Raman
# gain of silica.
span = comnum.FiberParams(span_km=100, alpha_db_km=0.2, fc_hz=nm2hz(1550), nf_db=5)
pump = {"wavelength_nm": 1450, "power_mw": 500, "direction": "counter", "alpha_db_km": 0.22}
ax = comnum.plot.link(span, {"pumps": [pump]}, channels=[0.0], power_dbm=0.0)

# %%
# The model
# ~~~~~~~~~
#
# **The coupled power equations.** Call :math:`P_s(z)` the power of the signal (W) and
# :math:`P_p(z)` the power of the pump at the distance :math:`z` (km) along the span. The
# signal gains what the pump loses, and both are attenuated by the fibre
# ([1]_, eqs. (1)–(2); Agrawal, *Nonlinear Fiber Optics*, Sec. 8.1):
#
# .. math::
#
#    \frac{dP_s}{dz} = -\alpha_s P_s + C_R\, P_p P_s, \qquad
#    \mp \frac{dP_p}{dz} = -\alpha_p P_p - \frac{f_p}{f_s}\, C_R\, P_s P_p,
#
# with the upper sign for a co-propagating pump (launched with the signal at
# :math:`z = 0`) and the lower one for a counter-propagating pump (launched at
# :math:`z = L`). The symbols and their units:
#
# - :math:`\alpha_s, \alpha_p` (1/km): the attenuation at the signal and at the pump
#   wavelengths, :math:`\alpha = \alpha_{\mathrm{dB/km}} / (10 \log_{10} e) =
#   \alpha_{\mathrm{dB/km}} / 4.343`. The pump, at a shorter wavelength, is attenuated
#   more: 0.22 to 0.25 dB/km at 1450 nm against 0.2 at 1550 nm in standard fibre;
# - :math:`C_R = g_R / A_{\mathrm{eff}}` (1/(W·km)): the Raman gain efficiency, the gain
#   coefficient of the glass :math:`g_R` (m/W) at the pump–signal offset
#   :math:`f_p - f_s`, divided by the effective area of the mode :math:`A_{\mathrm{eff}}`
#   (µm²). For a depolarised pump in standard fibre it peaks at 0.42 1/(W·km) near 13 THz
#   (80 µm²); a dispersion-compensating fibre with a small core reaches 3 1/(W·km);
# - :math:`f_p / f_s`: a pump photon is worth :math:`f_p / f_s` times the energy of a
#   signal photon, so the pump loses :math:`f_p / f_s` times the power the signal gains
#   (the difference heats the glass: an optical phonon per converted photon).
#
# **The assumptions.** Continuous waves (the power equations average over the symbols:
# the Raman response of silica, about 100 fs, is far faster than a symbol, and the
# walk-off between pump and signal averages the pump over many symbols); a depolarised
# pump (co-polarised pump and signal would double :math:`C_R`, [1]_, Sec. V-D); no
# spontaneous emission in the power equations (the noise is computed from the solved
# powers afterwards); no Rayleigh backscattering of the pump; one pump wavelength, so the
# gain is a single number :math:`C_R`.
#
# **The undepleted pump.** As long as the signal stays weak, :math:`P_s \ll
# \alpha_p / C_R` (a few milliwatts for standard fibre), the second term of the pump
# equation is negligible and the pump decays with the fibre loss alone, :math:`P_p(z) =
# P_p(L)\, e^{-\alpha_p (L - z)}` for a counter-pump. The signal equation then integrates
# in closed form ([1]_, eqs. (3)–(5)):
#
# .. math::
#
#    G_{\mathrm{net}} = \frac{P_s(L)}{P_s(0)} = e^{-\alpha_s L}\,
#    \underbrace{\exp\!\big(C_R\, L_{\mathrm{eff}}\, P_p^{\mathrm{launch}}\big)}_{G_{\mathrm{on/off}}},
#    \qquad L_{\mathrm{eff}} = \frac{1 - e^{-\alpha_p L}}{\alpha_p},
#
# with :math:`L_{\mathrm{eff}}` (km) the effective length over which the pump acts: 17 km
# of a 100 km span at 0.25 dB/km. The on-off gain in dB is linear in the pump power,
# :math:`4.343\, C_R L_{\mathrm{eff}} P_p`: 0.03 dB per milliwatt here. Co- and
# counter-pumps give the same gain (the exponent adds their launch powers), and only
# their noise and their power profile differ.
#
# Bromage gives two examples of eq. (3) that the solver must reproduce: 10 km of
# super-large-area fibre (:math:`C_R = 0.29`, 0.19 and 0.25 dB/km) need 1.24 W for a net
# gain of 10 dB; 5 km of dispersion-compensating fibre (:math:`C_R = 3.2`, 0.4 and
# 0.7 dB/km) need 250 mW. A flat gain table at the efficiency of the paper replaces the
# measured spectrum, so that the comparison tests the solver and nothing else.


def flat_gain(c_r_w_km, pump_nm, aeff_um2=80.0):
    """A flat Raman gain of ``c_r_w_km`` 1/(W·km) at every offset, as the ``gain`` mapping:
    :math:`g_R A_{\\mathrm{eff}}` (m/W) is :math:`C_R A_{\\mathrm{eff}}` with the area in
    m² and the kilometres turned into metres."""
    g = c_r_w_km * aeff_um2 * 1e-12 * 1e-3
    return {"offsets_thz": [0.0, 40.0], "gain_m_w": [g, g], "reference_thz": nm2hz(pump_nm) / 1e12}


def bromage_eq_3(c_r, length_km, alpha_s_db, alpha_p_db, pump_w):
    """Bromage's eq. (3), the small-signal net gain (dB) of ``length_km`` with the pumps
    of ``pump_w`` (W, co and counter together)."""
    a_s, a_p = alpha_s_db / NP2DB, alpha_p_db / NP2DB
    l_eff = (1 - np.exp(-a_p * length_km)) / a_p
    return NP2DB * (-a_s * length_km + c_r * l_eff * pump_w)


examples = [("SLA, 10 km", 0.29, 10.0, 0.19, 0.25, 1.24), ("DCF, 5 km", 3.2, 5.0, 0.4, 0.7, 0.25)]
for name, c_r, length, a_s, a_p, power in examples:
    fiber = comnum.FiberParams(span_km=length, alpha_db_km=a_s, fc_hz=nm2hz(1550))
    pumps = [
        {"wavelength_nm": 1450, "power_mw": 1e3 * power, "direction": "counter", "alpha_db_km": a_p}
    ]
    p = comnum.raman_profile(
        fiber, [0.0], -40.0, {"pumps": pumps, "gain": flat_gain(c_r, 1450), "isrs": False}
    )
    closed = bromage_eq_3(c_r, length, a_s, a_p, power)
    print(
        f"{name}, {1e3 * power:.0f} mW: net gain {p['net_gain_db'][0]:.3f} dB, eq. (3) {closed:.3f} dB"
    )

# %%
# Two algorithms
# ~~~~~~~~~~~~~~
#
# **A co-propagating pump** is known where the signal is known, at :math:`z = 0`: the
# equations are an initial-value problem, and any integrator (here the classical
# fourth-order Runge–Kutta on the logarithms of the powers, which keeps them positive)
# marches from 0 to :math:`L` once.
#
# **A counter-propagating pump** is known at :math:`z = L` while the signal is known at
# :math:`z = 0`: a two-point boundary-value problem. Two classical methods solve it.
# *Shooting* guesses the pump power at :math:`z = 0`, integrates forward, compares the
# pump at :math:`z = L` with its launch power and corrects the guess (a root search on one
# scalar, one pump; one scalar per counter-pump otherwise). *Relaxation* (the method of
# the multi-pump design literature, [5]_, and of :func:`comnum.raman_profile`) integrates
# the signals forward with the pump profile of the previous sweep, then the pump backward
# with the new signal profile, and repeats until nothing changes: without depletion the
# second sweep is exact, and with depletion a few sweeps converge because the pump sees
# the signal only through a small term. When that term is not small (a strongly depleted
# amplifier) the sweeps overshoot and oscillate; the library then applies a fraction of
# each correction (under-relaxation) and, if that is not enough, raises the pump power
# in steps from a solved profile (continuation).
#
# Writing the equations on the logarithms :math:`y = \ln P` keeps the powers positive and
# makes the right-hand side simple: :math:`dy_s/dz = -\alpha_s + C_R P_p` for the signal
# and :math:`dy_p/dz = +\alpha_p + (f_p/f_s)\, C_R P_s` for the counter-pump, which, read
# along :math:`+z`, *grows* towards its launch point. Neither rate depends on its own
# wave, so each sweep is an integral of a known function, which Simpson's rule (the RK4
# of such an equation) evaluates with the other wave linear between the nodes.
#
# The twenty lines below write the relaxation for one signal and one counter-pump: the
# library does the same with any number of waves, the gain spectrum at every pair of
# frequencies, the spontaneous noise, a tolerance on the sweeps and the two safeguards
# above. They are here to show the algorithm, and are checked against the library below.


def relaxation(fiber, pump, c_r, p_s_w, p_p_w, n=1000, tolerance=1e-10, max_sweeps=50):
    """The powers (W) of a signal launched with ``p_s_w`` at z = 0 and of a counter-pump
    launched with ``p_p_w`` at z = L on ``n`` + 1 points, by relaxation: forward RK4 on
    the signal with the current pump, backward RK4 on the pump with the new signal, until
    the logarithm of the pump changes by less than ``tolerance``. ``fiber`` and ``pump``
    give the lengths and losses, ``c_r`` the efficiency 1/(W·km). Also returns the change
    of every sweep."""
    z = np.linspace(0, fiber.span_km, n + 1)
    h = z[1] - z[0]
    a_s, a_p = fiber.alpha_db_km / NP2DB, pump["alpha_db_km"] / NP2DB
    ratio = nm2hz(pump["wavelength_nm"]) / fiber.fc_hz
    y_p = np.log(p_p_w) - a_p * (fiber.span_km - z)  # first guess: the undepleted pump

    def sweep(y0, rate, other, forward):
        """ln P from one end to the other: y' = rate(other) integrated by Simpson's rule
        over each step, ``other`` the power of the other wave on the grid."""
        y = np.empty_like(z)
        y[0 if forward else n] = np.log(y0)
        step = h if forward else -h
        for i in range(n) if forward else range(n, 0, -1):
            j = i + 1 if forward else i - 1
            mid = 0.5 * (other[i] + other[j])  # the other wave, linear between the nodes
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
# The algorithm on the span of the figure, with the signal weak (the undepleted regime)
# and strong (20 mW, where the pump feels it), against the library. The efficiency
# :math:`C_R` is the measured spectrum of standard fibre at the 13.3 THz offset, scaled by
# :math:`f_p / f_{\mathrm{ref}}` from the 1454 nm pump of the measurement to 1450 nm, as
# the library scales it. The two agree to the rounding of the grid; the strong signal
# costs the relaxation a few more sweeps, the pump being depleted by about 1 dB.
gain = comnum.raman_gain([nm2hz(1450) - nm2hz(1550)])
c_r = gain["efficiency_w_km"][0] * nm2hz(1450) / gain["reference_hz"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
for ax, launch_dbm in zip(axes, [-10.0, 13.0], strict=True):
    z, p_s, p_p, changes = relaxation(span, pump, c_r, comnum.dbm2w(launch_dbm), 0.5)
    depletion = comnum.w2dbm(
        0.5 * np.exp(-pump["alpha_db_km"] / NP2DB * span.span_km)
    ) - comnum.w2dbm(p_p[0])
    print(
        f"signal {launch_dbm:+.0f} dBm: {len(changes)} sweeps, pump depleted by {depletion:.2f} dB at z = 0"
    )
    lib = comnum.raman_profile(span, [0.0], launch_dbm, {"pumps": [pump], "isrs": False})
    ax.plot(z, comnum.w2dbm(p_s), color=BLUE, label="signal, relaxation")
    ax.plot(z, comnum.w2dbm(p_p), color=RUST, label="pump, relaxation")
    ax.plot(lib["z_km"], lib["power_dbm"][0], "--", color=INK, lw=1, label="comnum.raman_profile")
    ax.plot(lib["z_km"], lib["power_dbm"][1], "--", color=INK, lw=1)
    gap = np.abs(comnum.w2dbm(p_s[-1]) - lib["power_dbm"][0][-1])
    ax.set(xlabel="distance z (km)", ylabel="power (dBm)", xlim=(0, 100),
           title=f"signal {launch_dbm:+.0f} dBm: {gap:.1e} dB apart at z = L")  # fmt: skip
axes[0].legend(loc="upper left", fontsize="small")
fig.suptitle("One counter-pump of 500 mW at 1450 nm, 100 km, 0.2 dB/km")
fig.tight_layout()

# %%
# When the closed form fails: depletion
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The closed form counts the pump photons as if none were taken. Islam's Fig. 3 [2]_ is
# the textbook counter-example: a signal of 20 mW at 1529.5 nm in 5.64 km of
# dispersion-compensating fibre (:math:`C_R = 3.1` 1/(W·km), 0.472 dB/km at the signal,
# 0.63 dB/km at the pump), pumped at 1433 nm. The output power grows exponentially with
# the pump at first, then linearly: every pump photon that remains is converted, and the
# amplifier becomes a power converter whose efficiency approaches :math:`f_s / f_p`. The
# closed form overestimates the output by orders of magnitude from 300 mW of pump on.
dcf = comnum.FiberParams(span_km=5.64, alpha_db_km=0.472, fc_hz=nm2hz(1529.5))
pumps_w = np.linspace(0.05, 1.15, 23)
out_mw, closed_mw = [], []
for w in pumps_w:
    pumps = [
        {"wavelength_nm": 1433, "power_mw": 1e3 * w, "direction": "counter", "alpha_db_km": 0.63}
    ]
    p = comnum.raman_profile(
        dcf,
        [0.0],
        comnum.w2dbm(20e-3),
        {"pumps": pumps, "gain": flat_gain(3.109, 1433), "isrs": False},
    )
    out_mw.append(20 * comnum.db2lin(p["net_gain_db"][0]))
    closed_mw.append(20 * comnum.db2lin(bromage_eq_3(3.109, 5.64, 0.472, 0.63, w)))
read = [(0.1, 30), (0.2, 65), (0.45, 200), (0.6, 310), (0.8, 470), (1.0, 630), (1.15, 730)]
fig, ax = plt.subplots()
ax.semilogy(pumps_w, closed_mw, ":", color=GREY, label="undepleted pump, eq. (3)")
ax.semilogy(pumps_w, out_mw, color=BLUE, label="coupled equations, comnum.raman_profile")
ax.semilogy(
    *zip(*read, strict=True),
    "o",
    color=INK,
    markeredgecolor=BACKGROUND,
    label="Islam 2002, Fig. 3(a), read",
)
ax.axhline(20, color=GREY, lw=0.8)
ax.text(0.06, 21, "input, 20 mW", color=MUTED, fontsize="small")
ax.set(xlabel="launched pump power (W)", ylabel="signal output power (mW)", xlim=(0, 1.2),
       ylim=(10, 1e5), title="Depleted single-pump amplifier, 5.64 km of DCF")  # fmt: skip
ax.legend(loc="upper left")
fig.tight_layout()

# %%
# The metrics
# ~~~~~~~~~~~
#
# Three gains describe the same span. The **span loss** :math:`\alpha_s L`, 20 dB here,
# is what the signal loses without pump. The **net gain** :math:`G_{\mathrm{net}} =
# P_s(L) / P_s(0)` is what the receiver sees, negative in dB for a span that the pump does
# not fully compensate. The **on-off gain** :math:`G_{\mathrm{on/off}} = G_{\mathrm{net}}\,
# e^{\alpha_s L}` is the ratio of the output powers with the pump on and off, the number
# a pump is rated by: the net gain plus the span loss, in dB.
#
# The noise is the spontaneous Raman scattering of the pump, amplified by the rest of the
# span. Its power spectral density per polarisation :math:`P_A^+(L)` ([1]_, eq. (6), with
# the phonon occupancy :math:`\eta(T) = 1/(e^{h \Delta f / k_B T} - 1)`, 0.14 at 13 THz
# and 25 °C) gives the **noise figure of the span** ([1]_, eq. (9)), signal–spontaneous
# beating and shot noise,
#
# .. math::
#
#    \mathrm{NF}_{\mathrm{span}} = \frac{2 P_A^+(L)}{h f_s\, G_{\mathrm{net}}} +
#    \frac{1}{G_{\mathrm{net}}},
#
# equal to the span loss without pump (20 dB: a passive loss of :math:`L` has a noise
# figure of :math:`L`) and smaller with it. The **effective noise figure**
# :math:`\mathrm{NF}_{\mathrm{eff}} = \mathrm{NF}_{\mathrm{span}} - \alpha_s L` (dB,
# [1]_, eq. (12)) is the noise figure of the discrete amplifier of gain
# :math:`G_{\mathrm{on/off}}` that, placed after the unpumped span, would give the same
# noise: negative in dB for a pumped span, which no discrete amplifier can be, because
# the Raman gain acts where the signal is still strong. The noise figure of the span
# followed by the discrete amplifier of noise figure :math:`\mathrm{NF}_2` is Friis's
# formula ([1]_, eq. (10)), :math:`\mathrm{NF}_{\mathrm{span}} + (\mathrm{NF}_2 - 1) /
# G_{\mathrm{net}}`.
#
# The figure sweeps the pump power from 0 to the power that gives 20 dB of on-off gain
# and draws the four noise figures, with the points read on Bromage's Fig. 8 (the pump
# loss of the figure is not given; 0.22 dB/km fits its points).
pump_mw = np.linspace(0, 640, 33)
metrics = {k: [] for k in ("on_off", "net", "nf_span", "nf_eff", "nf_total")}
for mw in pump_mw:
    p = comnum.raman_profile(
        span,
        [0.0],
        -6.0,
        {"pumps": [{**pump, "power_mw": mw}], "temperature_k": 298, "isrs": False},
    )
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
axes[1].plot(m["on_off"], m["nf_total"], color=INK, label="span + amplifier, NF 5 dB (eq. (10))")
axes[1].plot(m["on_off"], m["nf_span"], color=BLUE, label="span (eq. (9))")
axes[1].plot(m["on_off"], m["nf_eff"], color=RUST, label="effective (eq. (12))")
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
# Kidorf et al. [3]_ amplify 100 channels from 1520 to 1619 nm (100 nm, 12 THz: the C
# and L bands together) over 45 km of pure-silica-core fibre with eight counter-propagating
# pumps from 1416 to 1502 nm. The channels are launched at −3 dBm each; the fibre loses
# 0.170 dB/km at its minimum (1563 nm). The paper gives the pump powers of its optimised
# design as the bars of its Fig. 3, and the gain spectrum of the fibre as its Fig. 1.
KIDORF_PUMPS_NM = [1416, 1421, 1425, 1430, 1439, 1456, 1473, 1502]
KIDORF_LAUNCH_DBM = [21.33, 21.29, 21.29, 21.29, 20.95, 19.71, 20.13, 19.44]  # Fig. 3, read
SIGNALS_NM = np.arange(1520, 1620)
kidorf = comnum.FiberParams(span_km=45, alpha_db_km=0.170, fc_hz=nm2hz(1570))
rel = nm2hz(SIGNALS_NM) - kidorf.fc_hz


def pump_loss_db_km(wavelength_nm):
    """The loss of a pump (dB/km): the minimum of the paper scaled as Rayleigh scattering,
    :math:`\\lambda^{-4}` (an assumption: the paper gives no loss spectrum)."""
    return 0.170 * (1563.0 / wavelength_nm) ** 4


def pumps_of(powers_dbm, wavelengths_nm=KIDORF_PUMPS_NM):
    """The counter-pumps at ``wavelengths_nm`` launched with ``powers_dbm``, as the ``pumps``
    list of the ``raman`` mapping."""
    return [
        {
            "wavelength_nm": float(nm),
            "power_mw": float(1e3 * comnum.dbm2w(dbm)),
            "direction": "counter",
            "alpha_db_km": float(pump_loss_db_km(nm)),
        }
        for nm, dbm in zip(wavelengths_nm, powers_dbm, strict=True)
    ]


ax = comnum.plot.link(kidorf, {"pumps": pumps_of(KIDORF_LAUNCH_DBM)}, channels=rel, power_dbm=-3.0)

# %%
# The model, with many waves
# ~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# With :math:`N` waves (channels and pumps) the two equations become :math:`N` equations
# of the same form ([1]_, Appendix; the module ``comnum_channel::optical::raman``):
#
# .. math::
#
#    \pm \frac{dP_k}{dz} = P_k \Big( -\alpha_k + \sum_{j} C_{kj} P_j \Big), \qquad
#    C_{kj} = \frac{g_R(f_j - f_k)}{A_{\mathrm{eff}}} \frac{f_j}{f_{\mathrm{ref}}}
#    \ \ (f_j > f_k), \qquad C_{jk} = -\frac{f_j}{f_k} C_{kj}.
#
# Every wave of higher frequency pumps every wave of lower frequency, with the gain
# spectrum :math:`g_R` evaluated at their offset. Three consequences, all visible below:
# the shortest pumps feed the longest pumps before they reach the signals, so the
# launched pump powers and the pump powers that act are different things; the channels
# feed each other (inter-channel stimulated Raman scattering), which tilts a 12 THz comb
# by itself; and the gain spectrum must be known over the whole range of offsets, here
# from 1.1 THz (1502 to 1520 nm) to 26.5 THz (1416 to 1619 nm). The gain of the paper's
# fibre is read on its Fig. 1 up to 19.1 THz and extended beyond with the shape of
# standard fibre scaled to the last reading.
FIG1_HALF_GR_AEFF = [  # Fig. 1, ½ g_R/A_eff ×1000 for a pump at 1452 nm, every 2 nm from 1462 to 1600 nm
    0.064, 0.085, 0.097, 0.105, 0.111, 0.117, 0.122, 0.126, 0.128, 0.129, 0.129, 0.131, 0.132, 0.134,
    0.136, 0.138, 0.141, 0.144, 0.149, 0.154, 0.161, 0.169, 0.175, 0.184, 0.194, 0.203, 0.213, 0.224,
    0.235, 0.245, 0.254, 0.264, 0.273, 0.284, 0.292, 0.314, 0.326, 0.336, 0.353, 0.365, 0.375, 0.386,
    0.398, 0.407, 0.417, 0.423, 0.425, 0.418, 0.410, 0.394, 0.400, 0.431, 0.429, 0.371, 0.290, 0.219,
    0.173, 0.147, 0.129, 0.115, 0.106, 0.100, 0.099, 0.106, 0.118, 0.140, 0.140, 0.120, 0.095, 0.077,
]  # fmt: skip
AEFF_UM2 = 80.0
f_ref = nm2hz(1452)
offsets = f_ref - nm2hz(1462 + 2 * np.arange(len(FIG1_HALF_GR_AEFF)))
gain_m_w = np.array(FIG1_HALF_GR_AEFF) * 1e-3 * AEFF_UM2 * 1e-12  # 1/(W·km) × m² → m/W
beyond = np.arange(np.ceil(offsets[-1] / 0.5e12) * 0.5e12, 40.5e12, 0.5e12)
ssmf = comnum.raman_gain(np.concatenate([[offsets[-1]], beyond]))["gain_m_w"]
kidorf_gain = {
    "offsets_thz": (np.concatenate([[0.0], offsets, beyond]) / 1e12).tolist(),
    "gain_m_w": np.concatenate([[0.0], gain_m_w, gain_m_w[-1] / ssmf[0] * ssmf[1:]]).tolist(),
    "reference_thz": f_ref / 1e12,
}
raman_kidorf = {"gain": kidorf_gain, "aeff_um2": AEFF_UM2, "step_km": 0.25, "temperature_k": 300}

fig, ax = plt.subplots()
g = comnum.raman_gain(np.linspace(0, 30e12, 601), kidorf_gain, aeff_um2=AEFF_UM2)
ax.plot(
    np.linspace(0, 30, 601),
    g["efficiency_w_km"],
    color=BLUE,
    label="Kidorf 1999, Fig. 1 (read), extended",
)
g0 = comnum.raman_gain(np.linspace(0, 30e12, 601), aeff_um2=AEFF_UM2)
ax.plot(
    np.linspace(0, 30, 601),
    g0["efficiency_w_km"],
    ":",
    color=GREY,
    label="standard fibre (default)",
)
ax.axvspan(1.1, 26.5, color=GREY, alpha=0.08)
ax.text(13.8, 0.03, "offsets of the design", color=MUTED, fontsize="small")
ax.set(xlabel="pump − signal offset (THz)", ylabel="efficiency $C_R$ (1/(W·km))", xlim=(0, 30),
       title="The gain spectrum, pump at 1452 nm, 80 µm²")  # fmt: skip
ax.legend()
fig.tight_layout()

# %%
# The pumps feed each other
# ~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The power of each pump along the span, from its coupler at :math:`z = L` to the far
# end. A pump alone would decay by 0.2 to 0.25 dB/km. Here the 1502 nm pump *grows* over
# the first ten kilometres, fed by the seven shorter pumps, and reaches the far end
# 21 dB above the 1416 nm pump although both were launched at about the same power. The
# markers are the far-end powers read on the paper's Fig. 5.
optimised = comnum.raman_profile(
    kidorf, rel, -3.0, {**raman_kidorf, "pumps": pumps_of(KIDORF_LAUNCH_DBM)}
)
n = len(rel)
FIG5_Z0_DBM = [-4.01, -2.21, -0.29, 1.46, 3.58, 6.11, 9.44, 16.98]  # Fig. 5 at z = 0, read
fig, ax = plt.subplots()
for j, (nm, color) in enumerate(zip(KIDORF_PUMPS_NM, SERIES, strict=True)):
    ax.plot(optimised["z_km"], optimised["power_dbm"][n + j], color=color, label=f"{nm} nm")
    ax.plot(0, FIG5_Z0_DBM[j], "o", color=color, markeredgecolor=BACKGROUND)
ax.set(xlabel="distance z (km)", ylabel="pump power (dBm)", xlim=(-1, 45),
       title="Eight counter-pumps along 45 km; markers: Kidorf 1999, Fig. 5 at z = 0")  # fmt: skip
ax.legend(loc="lower right", ncol=2, fontsize="small")
fig.tight_layout()

# %%
# The gain over 100 nm: an even design against the optimised one
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The paper's first attempt, eight pumps of 120 mW evenly spaced from 1432 to 1516 nm,
# gives a net gain that climbs by 11 dB from 1520 to 1600 nm (10.5 dB in the paper): the
# short pumps have given their power to the long ones, and the long pumps amplify the
# long channels. The optimised design puts the power on the short pumps (135 mW at
# 1416–1430 nm, 88 mW at 1502 nm) and holds the net gain within 1.5 dB over the band
# (1.1 dB in the paper, whose loss spectrum is not given: the model takes the Rayleigh
# scaling of its minimum). The paper's Fig. 4 readings are the markers. Below, the optical SNR of each channel in 100 GHz from the
# spontaneous Raman noise of the solver: it rises with wavelength, because the long
# channels are amplified late in the span where the short ones have already been.
even = comnum.raman_profile(
    kidorf,
    rel,
    -3.0,
    {**raman_kidorf, "pumps": pumps_of([comnum.w2dbm(0.120)] * 8, 1432 + 12 * np.arange(8))},
)
FIG4 = [
    (1530, 4.33),
    (1540, 4.01),
    (1550, 3.72),
    (1560, 3.56),
    (1570, 4.27),
    (1580, 3.49),
    (1590, 4.30),
    (1600, 3.52),
    (1610, 3.74),
    (1619, 3.86),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
for p, color, label in [
    (even, GREY, "even, 8 × 120 mW, 1432–1516 nm"),
    (optimised, BLUE, "optimised, Fig. 3 powers"),
]:
    axes[0].plot(
        SIGNALS_NM,
        p["net_gain_db"],
        color=color,
        label=f"{label}: {np.ptp(p['net_gain_db']):.1f} dB ripple",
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
axes[0].set(
    xlabel="wavelength (nm)",
    ylabel="net gain (dB)",
    xlim=(1520, 1620),
    title="Net gain of the span",
)
axes[0].legend(fontsize="small")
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
# The design rests on an identity ([4]_, eq. (2)): dividing the equation of wave
# :math:`k` by :math:`P_k` and integrating over the span gives
#
# .. math::
#
#    \ln G_k = -\alpha_k L + \sum_j C_{kj}\, I_j, \qquad I_j = \int_0^L P_j(z)\, dz,
#
# whatever the depletion and the pump–pump transfer: the gain of every channel is
# **linear in the integrated powers** :math:`I_j` (W·km) of the other waves. So the design
# splits in two ([5]_): a linear fit gives the integrated pump powers that flatten the
# gain, then a root search finds the launch powers whose solved profiles have those
# integrals. :func:`comnum.raman_design` does both, from the pump wavelengths and a
# target on-off gain. Below, the paper's eight wavelengths and a target that makes the
# span transparent (the on-off gain equal to the loss of every channel, 7.65 dB at
# 0.170 dB/km), compared with the paper's hand-optimised powers.
target = kidorf.alpha_db_km * kidorf.span_km
design = comnum.raman_design(
    kidorf, rel, -3.0, {**raman_kidorf, "pumps": pumps_of(KIDORF_LAUNCH_DBM)}, target
)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
width = 1.6
axes[0].bar(
    np.array(KIDORF_PUMPS_NM) - width / 2,
    1e3 * comnum.dbm2w(KIDORF_LAUNCH_DBM),
    width,
    color=GREY,
    label="Kidorf 1999, Fig. 3",
)
axes[0].bar(
    np.array(KIDORF_PUMPS_NM) + width / 2,
    design["pump_power_mw"],
    width,
    color=BLUE,
    label="comnum.raman_design",
)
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
axes[1].set(
    xlabel="wavelength (nm)",
    ylabel="net gain (dB)",
    xlim=(1520, 1620),
    title="Net gain of the span",
)
axes[1].legend(fontsize="small")
fig.tight_layout()
print(
    f"designed pump powers (mW): {np.round(design['pump_power_mw'], 1)}, total {design['pump_power_mw'].sum():.0f} mW"
)
print(
    f"ripple {design['ripple_db']:.2f} dB against {np.ptp(optimised['net_gain_db']):.2f} dB for the paper's powers"
)
