"""
The split-step Fourier method, against exact solutions and OptiCommPy
=====================================================================

Every link simulation of the optical examples propagates its signal with
:class:`comnum.Ssfm`, the split-step Fourier solver of the nonlinear Schrödinger
equation. This page builds that solver in the same order as the Raman page: the
scenario, the model and its exact solutions, how the library implements the method,
the results against those solutions, and the same propagation by OptiCommPy [1]_ with
the computation time of both tools.

OptiCommPy's ``ssfm`` is the same symmetric scheme: its fields on the link of this page
were recorded once, with its time and that of comnum on the same machine
(``tests/oracle/test_oracle.py``; the gallery reads the file and never runs it), and
are drawn as grey squares.

**Checks.**

- Dispersion alone and the Kerr effect alone: the simulated fields match the closed
  forms to the arithmetic (NMSE below :math:`10^{-30}`).
- Solitons: the fundamental soliton keeps its shape and the second-order soliton
  recovers it after one period (power NMSE below :math:`10^{-7}` with 10 m steps).
- The error of the method is of order :math:`h^2` on the field (measured
  :math:`h^{1.9}`).
- OptiCommPy on the lossy 80 km link: the same fields to :math:`10^{-13}` of the peak
  at every step, in about 2.5 times the computation time.

.. [1] E. P. da Silva et al., *OptiCommPy: open-source simulation of fiber optic
   communications with Python*, version 0.11.0,
   https://github.com/edsonportosilva/OptiCommPy (``optic.models.channels.ssfm``).
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import recorded, recorded_provenance, tutorial_16qam_signal

import comnum
from comnum.plot import BACKGROUND, GREY, MUTED

C = 299_792_458.0
FC = 193.1e12
T0 = 10e-12  # the width of the test pulses (s)
BETA2 = -20e-24  # s²/km, anomalous dispersion
GAMMA = 1.3  # 1/(W km)


def fiber(
    beta2_s2_km: float, gamma_w_km: float, span_km: float, alpha_db_km: float = 0.0
) -> comnum.FiberParams:
    """The fibre of a span, its dispersion given as beta2 (the library takes D)."""
    lam = C / FC
    d_ps_nm_km = -2 * np.pi * C / lam**2 * beta2_s2_km * 1e3
    f = comnum.FiberParams(
        alpha_db_km=alpha_db_km,
        d_ps_nm_km=d_ps_nm_km,
        gamma_w_km=gamma_w_km,
        span_km=span_km,
        n_spans=1,
        fc_hz=FC,
    )
    assert abs(f.beta2_s2_km - beta2_s2_km) <= 1e-12 * abs(beta2_s2_km)
    return f


# %%
# The scenario
# ------------
#
# A 32 GBd 16-QAM channel at 5 dBm over 80 km of standard single-mode fibre at
# 193.1 THz: 0.2 dB/km, :math:`\beta_2 = -20` ps²/km (:math:`D` = 15.6 ps/(nm·km)),
# :math:`\gamma = 1.3` /W/km, without amplifier, 2048 symbols at 4 samples per symbol.
# This is the link the method is timed on at the end. Before that, the method is checked
# on three pulses for which the equation has an exact solution: a Gaussian pulse of
# 10 ps in the same fibre without the Kerr effect, the same pulse without dispersion,
# and the solitons that balance both.
x, fs_link = tutorial_16qam_signal()
link_fiber = fiber(BETA2, GAMMA, 80.0, alpha_db_km=0.2)
ax = comnum.plot.link(link_fiber, channels=[0.0], power_dbm=5.0, amplification="none")

# %%
# The model
# ---------
#
# The envelope :math:`A(z, t)` of the field (W\ :sup:`1/2`) obeys the nonlinear
# Schrödinger equation (NLSE; G. P. Agrawal, *Nonlinear Fiber Optics*, Ch. 2),
#
# .. math::
#
#    \frac{\partial A}{\partial z} = -\frac{\alpha}{2} A
#    - j\frac{\beta_2}{2}\frac{\partial^2 A}{\partial t^2} + j\gamma|A|^2 A,
#
# with the attenuation :math:`\alpha` (1/km), the group-velocity dispersion
# :math:`\beta_2` (s²/km) and the Kerr coefficient :math:`\gamma` (1/(W·km)); :math:`t`
# is the time in the frame moving at the group velocity. The model neglects the
# dispersion slope, polarisation and the Raman response of the glass, which the Manakov
# solver and the Raman examples add.
#
# Three cases solve exactly, and are the checks below.
#
# - **Dispersion alone** (:math:`\gamma = 0`): the equation is linear and diagonal in
#   frequency; a Gaussian pulse of width :math:`T_0` broadens by
#   :math:`\sqrt{1 + (z/L_D)^2}`, :math:`L_D = T_0^2/|\beta_2|` the dispersion length
#   (eq. (3.2.10)), 5 km here.
# - **The Kerr effect alone** (:math:`\beta_2 = 0`): the equation is diagonal in time;
#   the envelope is unchanged and gains the phase :math:`\gamma|A|^2 L_{\mathrm{eff}}`
#   (eq. (4.1.7)), which sweeps the instantaneous frequency across the pulse.
# - **Both together**, anomalous dispersion: the fundamental soliton
#   :math:`\sqrt{P_0}\,\mathrm{sech}(t/T_0)` with :math:`P_0 = |\beta_2|/(\gamma
#   T_0^2)` keeps its shape (Sec. 5.2); with four times that power the second-order
#   soliton breathes and recovers its shape after the period :math:`z_0 = \frac{\pi}{2}
#   L_D`.
#
# In the library
# --------------
#
# The two parts of the equation have no closed solution together, but each has one
# alone: the split-step Fourier method advances the field by steps :math:`h`, each a
# half linear step :math:`e^{(-\alpha/2 + j\beta_2\omega^2/2)\,h/2}` in the frequency
# domain, the nonlinear phase rotation :math:`e^{j\gamma|A|^2 h}` in the time domain,
# and another half linear step (the *symmetric* split step, Agrawal Sec. 2.4). The
# local error is of order :math:`h^3`, the error over a fixed length of order
# :math:`h^2`, and each step costs two FFTs.
#
# :class:`comnum.Ssfm` is that solver: a :class:`comnum.FiberParams` (the fibre and the
# number of spans), the ``step_km``, the ``amplification`` after each span (``"edfa"``
# with noise, ``"ideal"``, ``"none"``) and the ``nonlinear_step``: the phase of the power
# at the middle of the step (``"midpoint"``, the default, which is also what OptiCommPy
# does) or the phase of the power at the start over the effective length
# :math:`(1 - e^{-\alpha h})/\alpha` of the step (``"effective_length"``, as Optilux).
# ``propagate(x, fs)`` returns the field after the link; on a modulated signal it checks
# that the sampling rate holds the broadened spectrum (``check_sampling``), a check that
# the isolated test pulses below switch off.


def propagate(a, fs, beta2, gamma, length_km, step_km, alpha_db_km=0.0, nonlinear_step="midpoint"):
    """The field after `length_km` of fibre, without amplifier."""
    link = comnum.Ssfm(
        fiber(beta2, gamma, length_km, alpha_db_km),
        step_km=step_km,
        amplification="none",
        nonlinear_step=nonlinear_step,
        check_sampling=False,
    )
    return link.propagate(a, fs)


# the time grid of the pulses: 2048 samples at 2 THz, a window of 1 ns around t = 0
N, FS = 2048, 2e12
t = (np.arange(N) - N // 2) / FS
L_D = T0**2 / abs(BETA2)  # the dispersion length, 5 km

# %%
# Results: dispersion alone
# -------------------------
#
# Without the Kerr effect the linear step is exact, whatever its length: the simulated
# pulse and the closed form agree to the arithmetic.
p0 = 1e-3
gaussian = np.sqrt(p0) * np.exp(-(t**2) / (2 * T0**2)) + 0j
fig, ax = plt.subplots()
ax.plot(t * 1e12, np.abs(gaussian) ** 2 * 1e3, color=GREY, linewidth=1.2, label="$z$ = 0")
errors = []
for z in [1, 2, 4]:
    a = propagate(gaussian, FS, BETA2, 0.0, z * L_D, step_km=z * L_D)
    broadening = np.sqrt(1 + z**2)
    exact = p0 / broadening * np.exp(-(t**2) / (T0**2 * broadening**2))
    errors.append(np.sum((np.abs(a) ** 2 - exact) ** 2) / np.sum(exact**2))
    (line,) = ax.plot(t * 1e12, np.abs(a) ** 2 * 1e3, linewidth=1.4, label=f"$z$ = {z} $L_D$")
    ax.plot(
        t[::40] * 1e12,
        exact[::40] * 1e3,
        "o",
        color=line.get_color(),
        markeredgecolor=BACKGROUND,
        markersize=4,
    )
ax.plot([], [], "o", color=MUTED, markeredgecolor=BACKGROUND, markersize=4, label="closed form")
ax.set(
    xlim=(-100, 100),
    xlabel="time (ps)",
    ylabel="power (mW)",
    title="A Gaussian pulse in a dispersive fibre, no Kerr effect",
)
ax.legend()
fig.tight_layout()
print(
    "dispersion alone, NMSE of the power against the closed form:",
    ", ".join(f"{e:.1e}" for e in errors),
)

# %%
# Results: the Kerr effect alone
# ------------------------------
#
# Without dispersion the nonlinear step is exact too. The phase follows the pulse, so
# the spectrum broadens into lobes: about :math:`\phi_{\max}/\pi + 1/2` peaks for a
# maximum phase :math:`\phi_{\max} = \gamma P_0 L` (Agrawal, Sec. 4.1.2, Fig. 4.2).
length = 10.0
f = np.fft.fftshift(np.fft.fftfreq(N, 1 / FS))
fig, ax = plt.subplots()
errors = []
for k, phi in enumerate([0.5, 1.5, 2.5, 3.5]):
    p0 = phi * np.pi / (GAMMA * length)
    a0 = np.sqrt(p0) * np.exp(-(t**2) / (2 * T0**2)) + 0j
    a = propagate(a0, FS, 0.0, GAMMA, length, step_km=length)
    exact = a0 * np.exp(1j * GAMMA * np.abs(a0) ** 2 * length)
    errors.append(np.sum(np.abs(a - exact) ** 2) / np.sum(np.abs(exact) ** 2))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(a))) ** 2
    ax.plot(
        f / 1e9,
        spectrum / spectrum.max() + 1.1 * k,
        linewidth=1.4,
        label=rf"$\phi_{{\max}}$ = {phi}$\pi$",
    )
ax.set(
    xlim=(-150, 150),
    yticks=[],
    xlabel="frequency (GHz)",
    ylabel="power spectrum, offset per curve",
    title="Self-phase modulation of a Gaussian pulse, no dispersion",
)
ax.legend(loc="upper right")
fig.tight_layout()
print(
    "Kerr effect alone, NMSE of the field against the closed form:",
    ", ".join(f"{e:.1e}" for e in errors),
)

# %%
# Results: solitons
# -----------------
#
# Neither term is a small perturbation of the other: the simulation has to balance
# both, and it does with steps of 10 m. The titles give the error on the power after
# one period (the field also gains a constant phase, :math:`z/(2L_D)` for the
# fundamental soliton).
p1 = abs(BETA2) / (GAMMA * T0**2)
z0 = np.pi / 2 * L_D
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, order in zip(axes, [1, 2], strict=True):
    a0 = np.sqrt(order**2 * p1) / np.cosh(t / T0) + 0j
    ax.plot(t * 1e12, np.abs(a0) ** 2 / p1, color=GREY, linewidth=1.2, label="$z$ = 0")
    a = a0
    for frac in [0.25, 0.5, 0.75, 1.0]:
        a = propagate(a, FS, BETA2, GAMMA, 0.25 * z0, step_km=0.01)
        ax.plot(t * 1e12, np.abs(a) ** 2 / p1, linewidth=1.4, label=f"$z$ = {frac:g} $z_0$")
    # the power, not the field: a soliton gains a constant phase along the fibre
    nmse = np.sum((np.abs(a) ** 2 - np.abs(a0) ** 2) ** 2) / np.sum(np.abs(a0) ** 4)
    ax.set(
        xlim=(-40, 40),
        xlabel="time (ps)",
        title=f"$N$ = {order}: power NMSE {nmse:.1e} after one period",
    )
    ax.legend(fontsize="small")
axes[0].set(ylabel="power / $P_0$")
fig.tight_layout()

# %%
# Results: the order of the method
# --------------------------------
#
# Measured on the second-order soliton over one period against a reference at 1 m
# steps, the error of the field falls as :math:`h^2`, the NMSE as :math:`h^4`: a factor
# 100 on the field per decade of step.
reference = propagate(np.sqrt(4 * p1) / np.cosh(t / T0) + 0j, FS, BETA2, GAMMA, z0, step_km=0.001)
steps = np.array([0.5, 0.2, 0.1, 0.05, 0.02, 0.01])
nmse = []
for h in steps:
    a = propagate(np.sqrt(4 * p1) / np.cosh(t / T0) + 0j, FS, BETA2, GAMMA, z0, step_km=h)
    nmse.append(np.sum(np.abs(a - reference) ** 2) / np.sum(np.abs(reference) ** 2))
nmse = np.array(nmse)

fig, ax = plt.subplots()
ax.loglog(steps * 1e3, nmse, "o-", markeredgecolor=BACKGROUND, label="symmetric split step")
ax.loglog(
    steps * 1e3,
    nmse[-1] * (steps / steps[-1]) ** 4,
    ":",
    color=GREY,
    label=r"$\propto h^4$ (a field error $\propto h^2$)",
)
ax.set(
    xlabel="step (m)",
    ylabel="NMSE against the 1 m reference",
    title="Second-order soliton over one period",
)
ax.legend()
fig.tight_layout()
slope = np.polyfit(np.log(steps), np.log(nmse), 1)[0]
print(f"the NMSE grows as h^{slope:.2f}: the field error is of order h^{slope / 2:.2f}")

# %%
# OptiCommPy, and the computation time
# ------------------------------------
#
# Back to the scenario: the 16-QAM channel over 80 km of lossy fibre, at steps from
# 10 km to 200 m, against a reference at 10 m. In a lossy fibre the power falls within
# the step, and where the nonlinear phase is taken matters at coarse steps only: the
# default and the effective-length step both leave an NMSE below :math:`10^{-9}` at
# 1 km.
#
# The squares are OptiCommPy's ``ssfm`` on the same signal and steps, from its recorded
# fields: the same scheme gives the same fields to :math:`10^{-13}` of the peak, hence
# the same NMSE. The table below the figure gives the time of one propagation with each
# tool on the recording machine, both in double precision on one thread, each with an
# FFT per half step: the library takes about 40 % of OptiCommPy's time at every step.
# The gap is that of a compiled kernel over NumPy for an algorithm dominated by the FFT,
# which costs the same in both.
link = dict(beta2=BETA2, gamma=GAMMA, length_km=80.0, alpha_db_km=0.2)
reference = propagate(x, fs_link, step_km=0.01, **link)
steps = np.array([10.0, 5.0, 2.0, 1.0, 0.5, 0.2])
opticommpy = recorded("ssfm_tutorial_lossy_80km")
tool = recorded_provenance("ssfm_tutorial_lossy_80km")
assert np.allclose(opticommpy["input"], x, rtol=0, atol=1e-15)
assert list(opticommpy["steps_km"]) == list(steps)
fig, ax = plt.subplots()
for technique, label in [
    ("midpoint", "power at the middle of the step (default)"),
    ("effective_length", "effective length of the step (Optilux)"),
]:
    err = [
        np.sum(
            np.abs(propagate(x, fs_link, step_km=h, nonlinear_step=technique, **link) - reference)
            ** 2
        )
        / np.sum(np.abs(reference) ** 2)
        for h in steps
    ]
    ax.loglog(steps, err, "o-", markeredgecolor=BACKGROUND, label=label)
    print(f"{label}: NMSE {err[3]:.1e} at 1 km, {err[0]:.1e} at 10 km")
err_opticommpy = [
    np.sum(np.abs(y - reference) ** 2) / np.sum(np.abs(reference) ** 2)
    for y in np.asarray(opticommpy["fields"])
]
ax.loglog(
    steps,
    err_opticommpy,
    ls="none",
    marker="s",
    ms=5,
    color=GREY,
    markeredgecolor=BACKGROUND,
    label=f"OptiCommPy {tool['version']} ssfm, recorded",
)
ax.set(
    xlabel="step (km)",
    ylabel="NMSE against the 10 m reference",
    title="16-QAM at 5 dBm over 80 km of lossy fibre",
)
ax.legend()
fig.tight_layout()

print(f"one propagation over 80 km, {opticommpy['cpu']}, recorded {tool['recorded']}")
print(f"{'step':>8s} {'OptiCommPy':>12s} {'comnum':>10s} {'ratio':>7s}")
for h, t_their, t_our in zip(
    steps, opticommpy["seconds_opticommpy"], opticommpy["seconds_comnum"], strict=True
):
    print(f"{h:6.1f} km {1e3 * t_their:9.1f} ms {1e3 * t_our:7.1f} ms {t_their / t_our:6.1f}×")

# %%
# What to remember
# ----------------
#
# - The linear and the nonlinear steps are each exact alone: the error of the method is
#   the error of splitting them, of order :math:`h^2` on the field.
# - The step must resolve the shortest of the dispersion and nonlinear lengths: the
#   second-order soliton, which has both at 5 km, needs steps of 50 m for an NMSE of
#   :math:`10^{-6}`; a 32 GBd signal at 5 dBm in standard fibre needs 1 km.
# - The time window must hold the broadened pulse and the sampling rate the broadened
#   spectrum: :class:`comnum.Ssfm` checks both on a modulated signal
#   (``check_sampling``), and the link examples rely on it.
# - The same scheme in OptiCommPy gives the same fields; the difference is the time.
#   The next examples use the solver on links: the launch-power sweep and the
#   back-propagation, the GN model of WDM interference, and the cost of each
#   split-step technique.
