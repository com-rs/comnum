"""
4 x 4 spatial multiplexing, five detectors
==========================================

One trial of 16-QAM sent on four antennas at once and received on four, through one
Rayleigh channel matrix, looked at before and after the detector, with the five
detectors of the block ``mimo_rx``.

.. mermaid::

   flowchart LR
     S[16-QAM symbols] --> T[spatial multiplexing<br/>4 antennas, power split]
     T --> H[Rayleigh matrix H<br/>4 x 4, one per trial] --> N[AWGN, Eb/N0 18 dB]
     N --> D[MIMO detector<br/>mr, zf, mmse, zf_sic, sphere] --> R[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class T,D focus

The symbols are dealt to the antennas in turn, symbol :math:`4n + t` on antenna
:math:`t`, each at a quarter of the power; every receive antenna sums the four
transmitted streams [1]_:

.. math::

   \\mathbf{y}_n = \\frac{1}{2} \\mathbf{H} \\mathbf{x}_n + \\mathbf{w}_n, \\qquad
   \\mathbf{x}_n = (x_{4n}, x_{4n+1}, x_{4n+2}, x_{4n+3})^{\\mathsf{T}},

:math:`\\mathbf{H}` of i.i.d. :math:`\\mathcal{CN}(0, 1)` entries, drawn once from its
own seed so that every detector sees the same matrix. The detectors, with
:math:`\\mathbf{G} = \\mathbf{H}/2` the channel of the layers:

- ``mr``, maximum ratio, :math:`\\mathbf{G}^{\\mathsf{H}} \\mathbf{y}` (scaled per
  stream): the interference of the other streams is left in;
- ``zf``, zero forcing, :math:`(\\mathbf{G}^{\\mathsf{H}} \\mathbf{G})^{-1}
  \\mathbf{G}^{\\mathsf{H}} \\mathbf{y}`: the interference removed, the noise enhanced;
- ``mmse``, the trade-off of the two, :math:`(\\mathbf{G}^{\\mathsf{H}} \\mathbf{G} +
  \\sigma^{2} \\mathbf{I})^{-1} \\mathbf{G}^{\\mathsf{H}} \\mathbf{y}` (unbiased);
- ``zf_sic``, zero forcing with successive interference cancellation in the V-BLAST
  order [2]_;
- ``sphere``, the maximum likelihood decision [3]_.

On this matrix the symbol error rates are 0.76 (mr), 0.057 (zf), 0.053 (mmse), 0.0045
(zf_sic) and 0 (sphere); another seed of the channel gives another ranking of zf and
mmse, never of mr and sphere.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/03_mimo.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_mimo>`_ runs in the browser.
Every detector draws its symbols and its noise from the stream of its condition of that
specification (:meth:`comnum.Rng.stream`), so that its numbers are those of
``comnum run``, error for error; the last section checks it.

.. [1] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill,
   2008, Sec. 15.3.
.. [2] P. W. Wolniansky, G. J. Foschini, G. D. Golden and R. A. Valenzuela, "V-BLAST:
   an architecture for realizing very high data rates over the rich-scattering
   wireless channel," *Proc. ISSSE*, 1998.
.. [3] E. Agrell, T. Eriksson, A. Vardy and K. Zeger, "Closest point search in
   lattices," *IEEE Trans. Inf. Theory*, 48(8), 2201-2214, 2002.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link
# --------
# One trial per detector, the condition ``ci`` of the specification. The matrix comes
# from its own generator (seed 14), the symbols and the noise from the stream of the
# trial. The noise refers to the transmitted power summed over the antennas, 1
# (``power=1``), and every receive antenna adds its own, one after the other. The
# linear detectors give their estimates (``mimo_estimate``), the others their decisions
# (``mimo_detect``, the labels of the points).
n_tx = n_rx = 4
ebn0_db, n = 18.0, 4000
c = comnum.Constellation.from_name("16-QAM").normalized()
noise_var = 1.0 / (c.bits_per_symbol * comnum.db2lin(ebn0_db))  # N0 at unit power
h = comnum.mimo_channel(n_rx, n_tx, comnum.Rng(14))
g = h / np.sqrt(n_tx)  # the channel of the layers, each at 1/n_tx of the power


def trial(ci, detector):
    rng = comnum.Rng.stream(5, "tutorial_mimo", ci, 0)
    idx, x = comnum.symbols(c, n, rng)
    s = x.reshape(-1, n_tx).T / np.sqrt(n_tx)  # symbol 4n + t on antenna t
    y = np.array([comnum.awgn_ebn0(yi, ebn0_db, c.bits_per_symbol, rng, power=1.0) for yi in h @ s])
    if detector in ("mr", "zf", "mmse"):
        z, _ = comnum.mimo_estimate(g, y, c, noise_var, detector)
    else:
        z = c.points[comnum.mimo_detect(g, y, c, noise_var, detector)]
    return idx, x, y, z.T.reshape(-1)  # back in the order of the symbols


results = {}
for ci, detector in enumerate(["mr", "zf", "mmse", "zf_sic", "sphere"]):
    idx, x, y, z = trial(ci, detector)
    # the scale of the metrics of the specification: z brought to the power of x
    zs = z * np.sqrt(np.sum(np.abs(x) ** 2) / np.sum(np.abs(z) ** 2))
    ser = np.mean(c.decide(zs) != idx)
    evm = comnum.db2lin(-comnum.snr_db(comnum.pnorm(z), comnum.pnorm(x)))
    results[detector] = (y, z, ser, evm)
    print(f"{detector:>6}: symbol error rate {ser:.2e}, EVM {evm:.2e} (power ratio)")

# %%
# The received streams
# --------------------
# Every receive antenna sums the four transmitted streams, each scaled and rotated by
# its entry of :math:`\mathbf{H}`: no constellation is left on any antenna.
fig, ax = plt.subplots(figsize=(5, 4.5))
comnum.plot.constellation(results["zf"][0][0], ax=ax, reference=False)
ax.set_title("received, antenna 1")
fig.tight_layout()

# %%
# After the detectors
# -------------------
# Maximum ratio leaves the interference of the other streams: the 16 points are lost.
# Zero forcing and MMSE remove it at the price of the noise, enhanced on the streams
# that :math:`\mathbf{H}` attenuates most; cancelling the streams one after the other
# (zf_sic) leaves a few errors, and the sphere decoder none.
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, detector in zip(axes, ["mr", "zf", "mmse", "zf_sic"], strict=True):
    comnum.plot.constellation(results[detector][1], ax=ax, reference=c)
    ax.set_title(f"{detector}, SER {results[detector][2]:.2g}")
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/03_mimo.yaml`` on the Rust runner: for
# every detector, its symbol error rate is the count of this script and its EVM the same
# to the last digits.
rows = comnum.run_spec(SPECS / "tutorial" / "03_mimo.yaml")
for row in rows:
    detector, m = row["condition"]["detector"], row["metrics"]
    ser, evm = m["ser"]["value"], m["evm"]["value"]
    print(f"specification, {detector:>6}: symbol error rate {ser:.2e}, EVM {evm:.2e}")
    assert ser == results[detector][2]
    assert abs(evm - results[detector][3]) <= 1e-9 * evm
