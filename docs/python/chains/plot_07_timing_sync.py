"""
Timing synchronisation with the Gardner loop
============================================

QPSK received by a clock 100 ppm slower than the transmitter's: the sampling instant
slides away from the centre of the eye, and the Gardner loop brings it back.

.. mermaid::

   flowchart LR
     S[QPSK symbols] --> P[root-raised-cosine<br/>pulse, 2 samples/symbol]
     P --> C[clock offset<br/>100 ppm] --> N[AWGN, 25 dB] --> M[matched filter]
     M --> G[Gardner loop] --> D[decimation] --> F[frame sync] --> R[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class C,G focus

The receiver samples the signal at the period :math:`(1 + \\zeta) T/2` instead of
:math:`T/2`, :math:`\\zeta = 10^{-4}`: the instant of sample :math:`m` drifts by
:math:`\\zeta` of a sample per sample, one symbol every 10 000 symbols. The Gardner
detector [1]_ measures the timing error at two samples per symbol from the samples at
two symbol instants and the one between them; for Nyquist pulses comnum uses its form on
the powers,

.. math::

   e_k = |y_{k-1/2}|^{2} \\left(|y_{k-1}|^{2} - |y_{k}|^{2}\\right), \\qquad
   \\mu_{k+1} = \\mu_{k} - k_{p}\\, e_{k} - k_{i} \\sum_{j \\le k} e_{j},

and a cubic interpolator takes the samples at the fractional instant :math:`\\mu`. With a loop gain :math:`k_p` of 0
the loop does not move: the samples keep the drift, and the points after the decimation
turn from QPSK into clouds between the symbols, until the instant has slipped by a
whole symbol. With :math:`k_p = 3 \\times 10^{-3}`, the
points are back on QPSK once the loop has locked. Over the last 6144 symbols, the symbol
error rate is 0.75 without the loop and 0 with it.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/07_timing_sync.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_timing_sync>`_ runs in the
browser (the selector "traced" above a scope tab chooses the loop gain). Each loop gain
draws its random numbers from the stream of its condition of that specification
(:meth:`comnum.Rng.stream`), so that the numbers are those of ``comnum run``, error for
error; the last section checks it.

.. [1] F. M. Gardner, "A BPSK/QPSK timing-error detector for sampled receivers," *IEEE
   Trans. Commun.*, vol. 34, no. 5, pp. 423-429, 1986.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link, without and with the loop
# -----------------------------------
# The transmitted signal is scaled to unit power by its expected power, as the block
# ``pulse_shape`` does; after the clock offset, ``awgn`` measures the power of the
# samples (as the block ``awgn`` does once the samples have changed), and the SNR is
# per symbol (``fs=sps``). The loop and its detector take a signal of unit power
# (``pnorm``). ``frame_sync`` finds the delay and the phase on the first 512 known
# symbols; the metrics are taken after the first 2048 symbols, the time the loop takes
# to lock.
sps, rolloff, skip = 2, 0.25, 2048
c = comnum.Constellation("qam", 4).normalized()
g = comnum.pulse_shape("rrc", sps, rolloff=rolloff)
runs, results = {}, []
for i, kp in enumerate([0.0, 3e-3]):
    rng = comnum.Rng.stream(4, "tutorial_timing_sync", i, 0)  # condition i of the spec
    idx, x = comnum.symbols(c, 8192, rng)
    s = comnum.fir_filter(g, comnum.upsample(x, sps)) / np.sqrt(c.energy * sum(g * g) / sps)
    r = comnum.awgn(comnum.clock_offset(s, 100.0), 25.0, rng, fs=sps)
    m = comnum.fir_filter(g, r)  # the matched filter
    y, tau = comnum.gardner_clock_recovery(comnum.pnorm(m), kp=kp, ki=0.0)
    y = y[: len(y) // 2 * 2]  # whole symbols, as the block gardner keeps
    z = comnum.decimate(y, sps, 1)
    delay, rotation, quality = comnum.frame_sync(z, x, max_delay=16, symmetry=4, stop=512)
    # z[n + delay] carries x[n]: the alignment of the block frame_sync (no binding)
    n = np.arange(skip, len(x))
    n = n[(n + delay >= 0) & (n + delay < len(z))]  # the symbols received in the block
    zw, xw = z[n + delay] * rotation, x[n]
    zw = zw * np.sqrt(comnum.power(xw) / comnum.power(zw))  # the scaling of the metrics
    ser = np.mean(c.decide(zw) != idx[n])
    evm = comnum.power(zw - xw) / comnum.power(xw)
    runs[kp] = dict(m=m, y=y, tau=tau, z=zw)
    results.append((ser, evm))
    print(f"kp = {kp}: delay {delay}, symbol error rate {ser:.4f}, EVM {evm:.2e}")

# %%
# The eye, before and with the loop
# ---------------------------------
# After the matched filter the drift smears the eye: over the block, the sampling
# instant slides by most of a symbol. The loop interpolates the samples back to the
# centre: the eye opens again.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
comnum.plot.eye(runs[0.0]["m"], ax=axes[0], sps=sps, skip=64 * sps, traces=2000)
axes[0].set_title("eye after the matched filter")
comnum.plot.eye(runs[3e-3]["y"], ax=axes[1], sps=sps, skip=skip * sps, traces=2000)
axes[1].set_title("eye after the Gardner loop, kp = 3e-3")
fig.tight_layout()

# %%
# The timing the loop tracks
# --------------------------
# The fractional instant of the interpolator falls by one sample every 10 000 samples,
# the 100 ppm of the clock: the loop follows the drift. At -1 it wraps, and the loop
# gives one sample more than it received.
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(runs[3e-3]["tau"])
ax.set(
    xlabel="output sample", ylabel="instant (samples)", title="the timing of the loop, kp = 3e-3"
)
fig.tight_layout()

# %%
# The decided points
# ------------------
# Without the loop, the instant slides from one symbol to the next: the points pass
# through clouds between the points of QPSK, then land on them again, but each one on
# the symbol next to its own (a slip of one symbol), and three decisions in four are
# wrong. With the loop they sit on QPSK, each on its own symbol.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, kp in zip(axes, [0.0, 3e-3], strict=True):
    comnum.plot.constellation(runs[kp]["z"], ax=ax, reference=c)
    ax.set_title(f"points after symbol {skip}, kp = {kp}")
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/07_timing_sync.yaml`` on the Rust runner,
# one row per loop gain. Its symbol error rates are the counts of this script, and its
# EVM the same to the last digits.
rows = comnum.run_spec(SPECS / "tutorial" / "07_timing_sync.yaml")
for row, (ser, evm) in zip(rows, results, strict=True):
    mt = row["metrics"]
    print(f"specification, kp = {row['condition']['kp']}: ", end="")
    print(f"symbol error rate {mt['ser']['value']:.4f}, EVM {mt['evm']['value']:.2e}")
    assert mt["ser"]["value"] == ser
    assert abs(mt["evm"]["value"] / evm - 1) < 1e-9
