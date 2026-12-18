"""
The Nyquist criterion and the roll-off
======================================

QPSK shaped by a raised-cosine pulse at eight samples per symbol, for roll-offs from
0.05 to 1: what the roll-off costs in band, and what it buys in timing margin.

.. mermaid::

   flowchart LR
     S[QPSK symbols] --> P[raised-cosine pulse<br/>8 samples/symbol, roll-off α]
     P --> D[decimation] --> R[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class P focus

The transmitter sends the symbols :math:`x_n` on the raised cosine of roll-off
:math:`\\alpha` [1]_:

.. math::

   s(t) = \\sum_n x_n\\, p(t - nT), \\qquad
   p(t) = \\operatorname{sinc}\\!\\left(\\frac{t}{T}\\right)
   \\frac{\\cos(\\pi \\alpha t / T)}{1 - (2 \\alpha t / T)^{2}}, \\qquad
   P(f) = 0 \\ \\text{for}\\ |f| > \\frac{1 + \\alpha}{2T}.

The raised cosine is a Nyquist pulse, :math:`p(kT) = \\delta_k`: at the sampling instants
every symbol is zero at the others, so that :math:`s(nT) = x_n` whatever
:math:`\\alpha`, with no intersymbol interference. The roll-off sets the rest. The
spectrum occupies :math:`(1 + \\alpha)/2` of the symbol rate on each side of the carrier:
the larger the roll-off, the wider the band. A small :math:`\\alpha` leaves long tails,
and the eye closes quickly away from its centre (a timing error costs more), while
:math:`\\alpha = 1` gives the widest horizontal opening.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/04_nyquist.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_nyquist>`_ runs in the
browser (the selector "traced" above a scope tab chooses the roll-off). Each roll-off
draws its symbols from the stream of its condition of that specification
(:meth:`comnum.Rng.stream`), so that the numbers are those of ``comnum run``; the last
section checks it.

.. [1] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill,
   2008, Sec. 9.2.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link, for every roll-off
# ----------------------------
# ``pulse_shape`` gives the taps of the raised cosine; the transmitted signal is scaled
# to unit power by the energy of the symbols and of the taps, the expected power of the
# signal, as the block ``pulse_shape`` does (``sum`` adds the taps in order, as the
# block does, so that the scale is the same to the last bit). Without noise, the
# decimation at the phase of largest variance gives back the symbols: the symbol error
# rate is zero and the EVM is the rounding error of the arithmetic.
sps, rolloffs = 8, [0.05, 0.25, 0.5, 1.0]
c = comnum.Constellation("qam", 4).normalized()
signals, results = {}, []
for i, rolloff in enumerate(rolloffs):
    rng = comnum.Rng.stream(1, "tutorial_nyquist", i, 0)  # condition i of the specification
    idx, x = comnum.symbols(c, 4096, rng)
    g = comnum.pulse_shape("rc", sps, rolloff=rolloff)
    s = comnum.fir_filter(g, comnum.upsample(x, sps)) / np.sqrt(c.energy * sum(g * g) / sps)
    z = comnum.decimate(s, sps, 1)
    # the metrics after the scaling of the spec (scale: power, the gain sqrt(P_x/P_z))
    z = z * np.sqrt(comnum.power(x) / comnum.power(z))
    ser = np.mean(c.decide(z) != idx)
    evm = comnum.power(z - x) / comnum.power(x)
    signals[rolloff] = s
    results.append((ser, evm))
    print(f"roll-off {rolloff:4}: symbol error rate {ser:.1f}, EVM {evm:.2e}")

# %%
# The band
# --------
# The spectrum is flat up to :math:`(1 - \alpha)/2` and falls as a half cosine to
# :math:`(1 + \alpha)/2` of the symbol rate: the roll-off is the excess band.
fig, ax = plt.subplots(figsize=(7, 3.8))
for k, rolloff in enumerate(rolloffs):
    comnum.plot.psd(signals[rolloff], ax=ax, fs=sps, nfft=1024)
    ax.lines[-1].set(color=f"C{k}", label=f"α = {rolloff}")  # one colour per roll-off
ax.legend()
ax.set(title="transmitted spectrum", xlabel="frequency (symbol rate)", xlim=(-1.5, 1.5))
fig.tight_layout()

# %%
# The eye
# -------
# Both eyes are open at their centre, where every trace passes through a point of the
# constellation: the Nyquist criterion. Away from the centre, the long tails of
# :math:`\alpha` = 0.05 spread the traces, while :math:`\alpha` = 1 keeps the eye open
# over most of the symbol.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, rolloff in zip(axes, [0.05, 1.0], strict=True):
    comnum.plot.eye(signals[rolloff], ax=ax, sps=sps, skip=64 * sps)
    ax.set_title(f"eye, α = {rolloff}")
fig.tight_layout()

# %%
# The signal in time
# ------------------
# The first 40 symbols of the in-phase component (each roll-off draws its own symbols):
# at every symbol instant the signal takes one of two levels, the in-phase part of the
# symbol (times the gain that brings the signal to unit power), whatever the roll-off;
# between them, :math:`\alpha` = 0.05 swings far beyond.
fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, sharey=True)
for k, (ax, rolloff) in enumerate(zip(axes, [0.05, 1.0], strict=True)):
    s = signals[rolloff]
    ax.plot(np.arange(40 * sps) / sps, s[: 40 * sps].real, color=f"C{3 * k}")
    ax.plot(np.arange(40), s[: 40 * sps : sps].real, "k.", label="symbol instants")
    ax.set(ylabel="in-phase", title=f"the transmitted signal, α = {rolloff}")
axes[0].legend(loc="upper right")
axes[1].set_xlabel("time (symbols)")
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/04_nyquist.yaml`` on the Rust runner, one
# row per roll-off. Its symbol error rates are those of this script, and its EVM, the
# rounding error of the same operations in the same order, the same to the last digits.
rows = comnum.run_spec(SPECS / "tutorial" / "04_nyquist.yaml")
for row, (ser, evm) in zip(rows, results, strict=True):
    m = row["metrics"]
    print(f"specification, roll-off {row['condition']['rolloff']:4}: ", end="")
    print(f"symbol error rate {m['ser']['value']:.1f}, EVM {m['evm']['value']:.2e}")
    assert m["ser"]["value"] == ser
    assert abs(m["evm"]["value"] / evm - 1) < 1e-9
