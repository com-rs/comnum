"""
16-QAM with a transmitter IQ imbalance
======================================

The in-phase and quadrature branches of a transmitter are never quite equal: a gain
or a phase that differs between them adds to the signal its own image, conjugated.
This page sends 16-QAM through four such modulators, none, a gain imbalance, a phase
imbalance and both, and measures what the image costs.

.. mermaid::

   flowchart LR
     S[16-QAM symbols] --> I[IQ imbalance<br/>y = x + &beta; x*]
     I --> N[AWGN, 30 dB] --> R[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class I focus

The modulator of coefficient :math:`\\beta` sends [1]_

.. math::

   y_n = x_n + \\beta\\, x_n^{*}, \\qquad r_n = y_n + w_n,

the image :math:`\\beta x_n^{*}` at an image rejection ratio of :math:`1/|\\beta|^2`. A
real :math:`\\beta` stretches the constellation along one axis and shrinks it along the
other (a gain imbalance); an imaginary :math:`\\beta` shears it (a phase imbalance, the
two axes no longer at right angles). The outer points move most. The error added is
the image, :math:`|\\beta|^2` of the power: the EVM (a power ratio) goes from 1.0e-3,
the noise of 30 dB, to 1.1e-2 for a gain or a phase imbalance of 0.1 (an image 20 dB
down) and 2.1e-2 for both, still without a symbol error at this SNR.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/10_iq_imbalance.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_iq_imbalance>`_ runs in the
browser (the selector "traced" above a scope tab chooses :math:`\\beta`). Each value of
:math:`\\beta` draws its random numbers from the stream of its condition of that
specification (:meth:`comnum.Rng.stream`), so that the numbers are those of ``comnum
run``; the last section checks it.

.. [1] T. Schenk, *RF Imperfections in High-Rate Wireless Systems: Impact and Digital
   Compensation*, Springer, 2008, Ch. 4.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link
# --------
# The four modulators are the grid of the specification, in its order (``beta_re``
# then ``beta_im``); condition ``k`` of the grid draws from the stream ``k``. The image
# is one line of NumPy: comnum has the block ``tx_iq`` of a declared chain, but no
# function of an array for it. The ``awgn`` block refers to the expected power of the
# symbols, 1, as long as the samples are those of the source; the imbalance changes
# them, and the block then measures their power (``power=None``), as here.
c = comnum.Constellation("qam", 16).normalized()
conditions = comnum.spec_conditions(SPECS / "tutorial" / "10_iq_imbalance.yaml")

results, received = [], []
for k, cond in enumerate(conditions):
    beta = complex(cond["beta_re"], cond["beta_im"])
    rng = comnum.Rng.stream(7, "tutorial_iq_imbalance", k, 0)
    idx, x = comnum.symbols(c, 4096, rng)
    y = x + beta * np.conj(x)  # the image, conjugated (no function of an array for tx_iq)
    r = comnum.awgn(y, 30.0, rng, power=1.0 if beta == 0 else None)

    z = r * np.sqrt(comnum.power(x) / comnum.power(r))  # the scaling "power" of the metrics
    ser = np.mean(c.decide(z) != idx)
    evm = comnum.db2lin(-comnum.snr_db(comnum.pnorm(r), comnum.pnorm(x)))
    results.append((ser, evm))
    received.append(r)
    print(f"beta = {beta:.1f}: symbol error rate {ser:.2e}, EVM {evm:.2e}")

# %%
# Gain and phase
# --------------
# Without imbalance the points sit on the square grid. A real :math:`\beta` = 0.1 makes
# the in-phase axis 1.1 and the quadrature axis 0.9 long; an imaginary one tilts the two
# axes towards each other, a parallelogram. The noise of 30 dB is small enough that
# every cloud still lies in its decision region.
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, cond, r in zip(axes, conditions, received, strict=True):
    comnum.plot.constellation(r, ax=ax, reference=c)
    ax.set_title(f"beta = {cond['beta_re']} + {cond['beta_im']}j")
fig.tight_layout()

# %%
# The cost of the image
# ---------------------
# The EVM is the noise plus the image: :math:`10^{-3} + |\beta|^2`, 1.1e-2 for one
# imbalance of 0.1 and 2.1e-2 for both (:math:`|\beta|^2` = 0.02).
fig, ax = plt.subplots(figsize=(6, 3.4))
labels = [f"{cd['beta_re']} + {cd['beta_im']}j" for cd in conditions]
ax.bar(labels, [e for _, e in results], color="#2a78d6")
ax.set(xlabel="beta", ylabel="EVM (power ratio)", yscale="log", title="EVM against the image")
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/10_iq_imbalance.yaml`` on the Rust
# runner: the same symbol errors for every :math:`\beta`, and the same EVM to the last
# digits.
rows = comnum.run_spec(SPECS / "tutorial" / "10_iq_imbalance.yaml")
for row, (ser, evm) in zip(rows, results, strict=True):
    m = row["metrics"]
    print(
        f"specification {row['condition']}: SER {m['ser']['value']:.2e}, EVM {m['evm']['value']:.2e}"
    )
    assert m["ser"]["value"] == ser
    assert abs(m["evm"]["value"] / evm - 1) < 1e-9
