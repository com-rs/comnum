"""
Receive diversity over Rayleigh fading
======================================

QPSK over flat Rayleigh fading that changes every symbol, at an :math:`E_b/N_0` of
10 dB, received on one, two or four antennas and combined with the known channel.

.. mermaid::

   flowchart LR
     S[QPSK symbols] --> F[Rayleigh fading<br/>1, 2 or 4 antennas,<br/>new gains every symbol]
     F --> N[AWGN, Eb/N0 10 dB] --> C[maximal-ratio<br/>combining] --> R[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class F,C focus

Every receive antenna :math:`i` sees the symbol :math:`x_n` through its own gain
:math:`h_{i,n} \\sim \\mathcal{CN}(0, 1)`, independent from antenna to antenna and from
symbol to symbol, and its own noise; the receiver knows the gains and combines the
antennas with the maximal-ratio weights [1]_ (zero forcing with one transmit antenna):

.. math::

   \\mathbf{y}_n = \\mathbf{h}_n x_n + \\mathbf{w}_n, \\qquad
   z_n = \\frac{\\mathbf{h}_n^{\\mathsf{H}} \\mathbf{y}_n}{\\lVert \\mathbf{h}_n \\rVert^{2}}
   = x_n + \\frac{\\mathbf{h}_n^{\\mathsf{H}} \\mathbf{w}_n}{\\lVert \\mathbf{h}_n \\rVert^{2}}.

On one antenna the points scatter along rays (the fading scales and rotates every
symbol) and fall into the deep fades, where the noise dominates: a bit error rate of
:math:`2.3 \\times 10^{-2}` by [1]_, eq. (13.3-7), against :math:`3.9 \\times 10^{-6}`
without fading. Every antenna added is an independent branch: the combined SNR
:math:`\\lVert \\mathbf{h}_n \\rVert^{2} E_b/N_0` fades less, the clouds tighten, and the
error rate falls with the slope of the diversity order :math:`n_r`, eq. (13.4-15).

**The same chain, declared.** This script is the Python form of
``specs/tutorial/09_diversity.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_diversity>`_ runs in the
browser. Every number of antennas draws its random numbers from the stream of its
condition of that specification (:meth:`comnum.Rng.stream`), so that the error counts are
those of ``comnum run``, error for error; the last section checks it.

.. [1] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill,
   2008, Secs. 13.3 and 13.4.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link
# --------
# One trial per number of antennas, the condition ``ci`` of the specification. The
# channel draws a gain matrix :math:`n_r \times 1` per symbol (``mimo_channels``); the
# noise refers to the transmitted power, 1 (``power=1``), the :math:`E_b/N_0` of one
# antenna, and every antenna adds its own, one after the other. ``mimo_estimate`` with
# ``"zf"`` is the maximal-ratio combiner of a single transmit antenna.
ebn0_db, n = 10.0, 4096
c = comnum.Constellation.from_name("QPSK").normalized()
noise_var = 1.0 / (c.bits_per_symbol * comnum.db2lin(ebn0_db))  # N0 at unit power


def trial(ci, n_rx):
    rng = comnum.Rng.stream(6, "tutorial_diversity", ci, 0)
    idx, x = comnum.symbols(c, n, rng)
    h = comnum.mimo_channels(n, n_rx, 1, rng)  # (n, n_rx, 1): a new channel every symbol
    y = h[:, :, 0].T * x  # y_i[n] = h_i[n] x[n], the n_rx streams
    y = np.array([comnum.awgn_ebn0(yi, ebn0_db, c.bits_per_symbol, rng, power=1.0) for yi in y])
    z, _ = comnum.mimo_estimate(h, y, c, noise_var, "zf")
    return idx, x, y, z[0]


results = {}
for ci, n_rx in enumerate([1, 2, 4]):
    idx, x, y, z = trial(ci, n_rx)
    ser = np.mean(c.decide(z) != idx)
    ber = comnum.ber(c.demap_bits(z), c.demap_bits(x))  # the labels of the points sent
    theory = comnum.theory_ber_rayleigh_mrc(ebn0_db, branches=n_rx)
    results[n_rx] = (y, z, ser, ber)
    print(f"{n_rx} antenna(s): SER {ser:.2e}, BER {ber:.2e} (theory {theory:.1e})")
print(f"without fading: BER {comnum.theory_ber(4, ebn0_db):.1e}")

# %%
# One antenna: the fading
# -----------------------
# The received samples of one antenna are the points scaled and rotated by a new gain
# every symbol: no constellation is left. Divided by the gain, the points come back,
# but those of the deep fades carry a noise divided by a small :math:`|h_n|`.
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
y1, z1 = results[1][0], results[1][1]
comnum.plot.constellation(y1[0], ax=axes[0], reference=c)
axes[0].set_title("received, one antenna")
comnum.plot.constellation(z1, ax=axes[1], reference=c)
axes[1].set(title="equalised, one antenna", xlim=(-3, 3), ylim=(-3, 3))
fig.tight_layout()

# %%
# The combined points
# -------------------
# With two and four antennas the combined SNR is the sum of the SNRs of the branches:
# a deep fade on every antenna at once is rarer, and the clouds tighten around the four
# points. One trial of 8192 bits counts few errors there: 3 with two antennas, where
# eq. (13.4-15) expects 13 on average (a rate of :math:`1.6 \times 10^{-3}`), and none
# with four (:math:`9.7 \times 10^{-6}`); the rates of the theory need many trials.
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
for ax, n_rx in zip(axes, [1, 2, 4], strict=True):
    comnum.plot.constellation(results[n_rx][1], ax=ax, reference=c)
    ax.set(title=f"{n_rx} antenna(s), BER {results[n_rx][3]:.1e}", xlim=(-2, 2), ylim=(-2, 2))
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/09_diversity.yaml`` on the Rust runner:
# for every number of antennas, its symbol and bit error rates are the counts of this
# script.
rows = comnum.run_spec(SPECS / "tutorial" / "09_diversity.yaml")
for row in rows:
    n_rx, m = row["condition"]["n_rx"], row["metrics"]
    ser, ber = m["ser"]["value"], m["ber"]["value"]
    print(f"specification, {n_rx} antenna(s): SER {ser:.2e}, BER {ber:.2e}")
    assert (ser, ber) == results[n_rx][2:]
