"""
Carrier synchronisation of 16-QAM
=================================

The oscillators of the transmitter and of the receiver are neither at the same
frequency nor stable. This page receives 16-QAM with a carrier frequency offset and
Wiener phase noise, then recovers the carrier in two steps: the offset first, by the
fourth power of the samples, then the phase, by blind phase search, and the ambiguity
that remains on the known symbols of the frame.

.. mermaid::

   flowchart LR
     S[16-QAM symbols] --> F[frequency offset<br/>1e-3 of the symbol rate]
     F --> P[phase noise<br/>0.01 rad/symbol] --> N[AWGN, 22 dB]
     N --> E[fourth-power<br/>frequency estimate] --> B[blind phase search]
     B --> Y[frame sync<br/>512 known symbols] --> R[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class E,B,Y focus

The symbols :math:`x_n`, one sample per symbol, are received as

.. math::

   r_n = x_n\\, e^{j(\\omega n + \\phi_n)} + w_n, \\qquad
   \\phi_n = \\phi_{n-1} + \\Delta_n, \\quad \\Delta_n \\sim \\mathcal{N}(0, \\sigma^2),

with :math:`\\omega = 6.283 \\times 10^{-3}` rad per symbol (an offset of 1e-3 of the
symbol rate: the constellation turns by 0.36° per symbol, a full turn every 1000
symbols, a ring) and :math:`\\sigma` = 0.01 rad (a random walk that smears every point
along an arc), at an SNR of 22 dB. The fourth power removes the modulation of a
constellation with a fourfold symmetry, so that the spectrum of :math:`r_n^4` has a
line at :math:`4\\omega`:

.. math::

   \\hat{f} = \\frac{1}{4} \\arg\\max_{f} \\left| \\sum_n r_n^4\\, e^{-j 2\\pi f n} \\right|.

The correction :math:`r_n e^{-j 2\\pi \\hat{f} n}` leaves the phase noise, which the
blind phase search of Pfau, Hoffmann and Noé [1]_ follows: of :math:`B` test phases
:math:`\\varphi_b = (b/B)(\\pi/2)`, it keeps the one whose derotated samples are nearest
to the constellation over a window of :math:`2N + 1` symbols. The estimate is known to
a multiple of :math:`\\pi/2` only (the symmetry of 16-QAM), an ambiguity that the known
symbols of the frame remove [2]_.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/06_carrier_sync.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_carrier_sync>`_ runs in the
browser. It draws its random numbers from the stream of the trial of that specification
(:meth:`comnum.Rng.stream`), so that its numbers are those of ``comnum run``, error for
error; the last section checks it.

.. [1] T. Pfau, S. Hoffmann and R. Noé, "Hardware-efficient coherent digital receiver
   concept with feedforward carrier recovery for M-QAM constellations," *J. Lightw.
   Technol.*, 27(8), 2009.
.. [2] H. Meyr, M. Moeneclaey and S. A. Fechtel, *Digital Communication Receivers:
   Synchronization, Channel Estimation, and Signal Processing*, Wiley, 1998.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The impaired link
# -----------------
# ``freq_shift`` applies the offset (in cycles per symbol, ``fs = 1``) and
# ``phase_noise`` draws the random walk; it takes a linewidth, :math:`\Delta\nu =
# \sigma^2 f_s / 2\pi` for an increment of :math:`\sigma`, and ``derotate`` turns the
# samples by those phases (the product with :math:`e^{j\phi_n}` computed by the library,
# as the block does: a NumPy ``exp`` may round the last bit otherwise on another system,
# and the search below amplifies it). The ``awgn`` block refers to
# the expected power of the symbols as long as the samples are those of the source;
# rotated, they are no longer, and the block measures their power, as ``awgn`` does by
# default.
w, sigma = 6.283e-3, 0.01
c = comnum.Constellation("qam", 16).normalized()
rng = comnum.Rng.stream(3, "tutorial_carrier_sync", 0, 0)  # the trial of the specification

idx, x = comnum.symbols(c, 8192, rng)
y = comnum.freq_shift(x, w / (2 * np.pi), 1.0)
phi = comnum.phase_noise(sigma**2 / (2 * np.pi), len(y), 1.0, rng)
y = comnum.derotate(y, phi)  # the oscillator, y[n] e^{j phi[n]}, as the block computes it
r = comnum.awgn(y, 22.0, rng)

# %%
# The carrier recovery
# --------------------
# ``fourth_power_foe`` returns the corrected signal and the offset; ``bps`` returns one
# phase per symbol in :math:`[0, \pi/2)`, unwrapped with that period before
# ``derotate``. ``frame_sync`` correlates the first 512 symbols with the transmitted
# ones and returns the delay and the rotation, a multiple of :math:`\pi/2`; the samples
# are then aligned on the symbols (as the block ``frame_sync`` does) and the 512 known
# symbols left out of the metrics.
u, f_hat = comnum.fourth_power_foe(r, 1.0, m=4)
v = comnum.pnorm(u)
theta = comnum.unwrap(comnum.bps(v, c, n=32, b=32), period=np.pi / 2)
v = comnum.derotate(v, theta)
d, rot, quality = comnum.frame_sync(v, x, max_delay=8, symmetry=4, start=0, stop=512)
k = np.arange(len(x)) + d  # z[n] = v[n + d] rot, zero outside the block (frame_sync's align)
inside = (k >= 0) & (k < len(v))
z = np.where(inside, v[np.clip(k, 0, len(v) - 1)], 0) * rot
print(
    f"offset {f_hat:.4e} of the symbol rate, delay {d}, rotation {rot:.0f}, quality {quality:.4f}"
)

win = np.flatnonzero(inside & (np.arange(len(x)) >= 512))  # the symbols that are not known
zw, xw = z[win], x[win]
ser = np.mean(c.decide(zw * np.sqrt(comnum.power(xw) / comnum.power(zw))) != idx[win])
evm = comnum.db2lin(-comnum.snr_db(comnum.pnorm(zw), comnum.pnorm(xw)))
print(f"symbol error rate {ser:.2e} on {win.size} symbols, EVM {evm:.2e} (power ratio)")

# %%
# Step by step
# ------------
# The offset turns the constellation into a ring. After the fourth-power estimate the
# steady rotation has stopped, but the points still spread on arcs of some 80°: the
# random walk of the phase noise wanders that far over the 8192 symbols (next figure).
# Blind phase search, which follows it symbol by symbol, brings them back to
# sixteen clouds, here in the right quadrant: the rotation of ``frame_sync`` is 1 (on
# another trial it could be :math:`j`, :math:`-1` or :math:`-j`).
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
for ax, s, title in zip(
    axes, (r, u, z), ("received", "after the offset", "after the phase"), strict=True
):
    comnum.plot.constellation(comnum.pnorm(s), ax=ax, reference=c)
    ax.set_title(title)
fig.tight_layout()

# %%
# The phase followed
# ------------------
# The phase that the search removes, :math:`-\hat{\theta}_n`, against the phase left
# after the offset correction, the walk :math:`\phi_n` plus the residual offset
# :math:`(\omega - 2\pi\hat{f})\, n` (known here because the script drew it). The
# estimate follows the walk within a few test steps of :math:`\pi/64`.
n = np.arange(len(x))
left = phi + (w - 2 * np.pi * f_hat) * n  # the phase the oscillators leave after foe
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(n, np.degrees(left), label="phase noise + residual offset")
ax.plot(n, np.degrees(-theta), lw=0.8, label="blind phase search")
ax.set(xlabel="symbol", ylabel="phase (degrees)")
ax.legend()
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/06_carrier_sync.yaml`` on the Rust
# runner: the same offset, delay and symbol errors, and the same EVM to the last digits.
m = comnum.run_spec(SPECS / "tutorial" / "06_carrier_sync.yaml")[0]["metrics"]
print(
    f"specification: offset {m['foe.foe_hz']['value']:.4e}, "
    f"SER {m['ser']['value']:.2e} on {m['ser']['total']} symbols, EVM {m['evm']['value']:.2e}"
)
assert abs(m["foe.foe_hz"]["value"] / f_hat - 1) < 1e-9
assert m["frame_sync.delay"]["value"] == d
assert m["ser"]["value"] == ser and m["ser"]["total"] == win.size
assert abs(m["evm"]["value"] / evm - 1) < 1e-9
