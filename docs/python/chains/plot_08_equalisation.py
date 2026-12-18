"""
Adaptive equalisation of a multipath channel
============================================

QPSK through a channel of three echoes: the eye closes, and an adaptive FIR trained
blindly, then on its own decisions, opens it again.

.. mermaid::

   flowchart LR
     S[QPSK symbols] --> P[root-raised-cosine<br/>pulse, 2 samples/symbol]
     P --> H[multipath channel<br/>3 echoes] --> N[AWGN, 25 dB] --> M[matched filter]
     M --> E[adaptive equaliser<br/>CMA, then DD-LMS] --> F[frame sync] --> R[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class H,E focus

The channel adds to the signal three echoes, one, two and three symbols after the main
path (two samples per symbol):

.. math::

   y[n] = \\sum_{k=0}^{3} h_{k}\\, s[n - 2k] + w[n], \\qquad
   h = \\left(1,\\ 0.5\\, e^{j 0.6},\\ 0.3\\, e^{-j 1.2},\\ 0.2\\right).

Every symbol then carries the tails of its neighbours: the eye is closed and the points
sampled at the symbol instants form :math:`4^{4} = 256` clusters, intersymbol
interference. An FIR of 15 taps at two samples per symbol inverts the channel; it learns
its taps blindly by the constant-modulus algorithm [1]_, which needs no known symbol,
then by the decision-directed LMS, which refines them on its own decisions [2]_:

.. math::

   z_{k} = \\sum_{t} w[t]\\, y[2k + t], \\qquad
   w[t] \\leftarrow w[t] + \\mu\\, e_{k}\\, y^{*}[2k + t], \\qquad
   e_{k} = \\begin{cases} \\left(R - |z_{k}|^{2}\\right) z_{k} & \\text{(CMA)}, \\\\
   \\hat{x}_{k} - z_{k} & \\text{(DD-LMS)}, \\end{cases}

with :math:`R` the constant modulus of the constellation and :math:`\\hat{x}_{k}` the
decision on :math:`z_{k}`; the taps start at a single centre tap. The equaliser runs twice over the
block and the metrics are taken on its second half. With a step :math:`\\mu` of
:math:`10^{-9}` it stays at its initial centre tap: a plain decimation, the channel left
in (a symbol error rate of 0.11); with :math:`3 \\times 10^{-3}` it has converged, and the
second half has no error. A blind equaliser cannot know the phase of the symbols: the
frame synchronisation removes it on known symbols.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/08_equalisation.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_equalisation>`_ runs in the
browser (the selector "traced" above a scope tab chooses the step). Each step draws its
random numbers from the stream of its condition of that specification
(:meth:`comnum.Rng.stream`), so that the numbers are those of ``comnum run``, error for
error; the last section checks it.

.. [1] D. N. Godard, "Self-recovering equalization and carrier tracking in
   two-dimensional data communication systems," *IEEE Trans. Commun.*, vol. 28, no. 11,
   pp. 1867-1875, 1980.
.. [2] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill,
   2008, Ch. 10.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link, without and with adaptation
# -------------------------------------
# The transmitted signal is scaled to unit power by its expected power, as the block
# ``pulse_shape`` does; the channel is the causal convolution with the taps, cut to the
# length of the signal (the block ``fir``); after it, ``awgn`` measures the power of the
# samples, and the SNR is per symbol (``fs=sps``). The equaliser takes a signal of unit
# power (``pnorm``): 2000 symbols of CMA, then DD-LMS, two passes. ``frame_sync`` finds
# the delay and the phase on 512 known symbols from symbol 4096, which the metrics
# leave out with the first half.
sps, rolloff, half, n_known = 2, 0.25, 4096, 512
c = comnum.Constellation("qam", 4).normalized()
g = comnum.pulse_shape("rrc", sps, rolloff=rolloff)
h = np.array([1.0, 0, 0.413 + 0.282j, 0, 0.109 - 0.280j, 0, 0.2])  # the echoes, at 2 sps
runs, results = {}, []
for i, mu in enumerate([1e-9, 3e-3]):
    rng = comnum.Rng.stream(5, "tutorial_equalisation", i, 0)  # condition i of the spec
    idx, x = comnum.symbols(c, 8192, rng)
    s = comnum.fir_filter(g, comnum.upsample(x, sps)) / np.sqrt(c.energy * sum(g * g) / sps)
    r = comnum.awgn(comnum.convolve(h, s)[: len(s)], 25.0, rng, fs=sps)
    m = comnum.fir_filter(g, r)  # the matched filter
    schedule = [("cma", 2000), ("dd-lms", 6192)]
    out, taps, _ = comnum.adaptive_equalizer(
        comnum.pnorm(m), c, algorithm=schedule, n_taps=15, sps=sps, mu=mu, passes=2
    )
    z = out[0]
    stop = half + n_known
    delay, rotation, quality = comnum.frame_sync(
        z, x, max_delay=32, symmetry=4, start=half, stop=stop
    )
    # z[n + delay] carries x[n]: the alignment of the block frame_sync (no binding)
    n = np.arange(stop, len(x))
    n = n[(n + delay >= 0) & (n + delay < len(z))]  # the symbols received in the block
    zw, xw = z[n + delay] * rotation, x[n]
    zw = zw * np.sqrt(comnum.power(xw) / comnum.power(zw))  # the scaling of the metrics
    ser = np.mean(c.decide(zw) != idx[n])
    evm = comnum.power(zw - xw) / comnum.power(xw)
    runs[mu] = dict(m=m, z=zw, taps=taps[0])
    results.append((ser, evm))
    print(f"mu = {mu:g}: delay {delay}, symbol error rate {ser:.4f}, EVM {evm:.2e}")

# %%
# The received eye
# ----------------
# After the matched filter, the echoes have closed the eye: at the symbol instants the
# traces spread over the whole height.
fig, ax = plt.subplots(figsize=(6, 3.6))
comnum.plot.eye(runs[3e-3]["m"], ax=ax, sps=sps, skip=64 * sps, traces=1000)
ax.set_title("eye after the matched filter")
fig.tight_layout()

# %%
# The equalised points
# --------------------
# With the step of :math:`10^{-9}` the equaliser is the decimation it starts from: the
# points are the clusters of the intersymbol interference. With :math:`3 \times
# 10^{-3}` the channel is inverted, and the points sit on QPSK.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, mu in zip(axes, [1e-9, 3e-3], strict=True):
    comnum.plot.constellation(runs[mu]["z"], ax=ax, reference=c)
    ax.set_title(f"second half of the block, mu = {mu:g}")
fig.tight_layout()

# %%
# The taps
# --------
# The converged equaliser is no longer a single tap: the taps on the side of the centre
# that multiplies the earlier samples (:math:`t` < 7 in :math:`y[2k + t]`) cancel the
# echoes, which come after the main path.
fig, ax = plt.subplots(figsize=(7, 3.2))
k = np.arange(15)
ax.stem(k, np.abs(runs[3e-3]["taps"]), basefmt=" ", label="mu = 3e-3")
ax.plot(k, np.abs(runs[1e-9]["taps"]), "s", mfc="none", label="mu = 1e-9")
ax.set(xlabel="tap", ylabel="modulus", title="the taps of the equaliser at the end")
ax.legend()
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/08_equalisation.yaml`` on the Rust
# runner, one row per step. Its symbol error rates are the counts of this script, and
# its EVM the same to the last digits.
rows = comnum.run_spec(SPECS / "tutorial" / "08_equalisation.yaml")
for row, (ser, evm) in zip(rows, results, strict=True):
    mt = row["metrics"]
    print(f"specification, mu = {row['condition']['mu']:g}: ", end="")
    print(f"symbol error rate {mt['ser']['value']:.4f}, EVM {mt['evm']['value']:.2e}")
    assert mt["ser"]["value"] == ser
    assert abs(mt["evm"]["value"] / evm - 1) < 1e-9
