"""
Constellations in noise, from BPSK to 64-QAM
============================================

Five constellations over the same channel, white Gaussian noise at the same
:math:`E_b/N_0` of 12 dB: how the order of a constellation trades rate against
robustness.

.. mermaid::

   flowchart LR
     S[symbols<br/>BPSK … 64-QAM] --> N[AWGN, Eb/N0 12 dB] --> D[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class S,D focus

A constellation of :math:`M` points carries :math:`k = \\log_2 M` bits per symbol. The
receiver sees the symbol in complex Gaussian noise and decides the nearest point:

.. math::

   r_n = x_n + w_n, \\quad w_n \\sim \\mathcal{CN}(0, N_0), \\qquad
   \\hat{x}_n = \\arg\\min_{c \\in \\mathcal{C}} |r_n - c|, \\qquad
   E_s = k E_b.

Every constellation has unit energy, :math:`E_s = 1`. At the same energy per bit, the
noise is the same relative to the energy of a point of each constellation, but the more
points, the closer they are to one another: the clouds keep about the same size while
the decision regions shrink, and the symbol error rate grows with the order. The closed
forms of :func:`comnum.theory_ser` give it for PSK and square QAM [1]_.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/05_constellations.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_constellations>`_ runs in the
browser (the selector "traced" above a scope tab chooses the constellation). Each
constellation draws its random numbers from the stream of its condition of that
specification (:meth:`comnum.Rng.stream`), so that the numbers are those of
``comnum run``, error for error; the last section checks it.

.. [1] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill,
   2008, Sec. 4.3.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link
# --------
# ``awgn_ebn0`` draws the noise for the energy per bit: ``power`` is the energy of the
# constellation (one), ``bits_per_symbol`` its :math:`k`. The metrics of the
# specification scale the received points to the power of the transmitted ones before
# deciding (``scale: power``, the default); the script does the same.
ebn0_db, n = 12.0, 4096
constellations = {  # name: (kind, order), the grid of the specification in its order
    "BPSK": ("psk", 2),
    "QPSK": ("qam", 4),
    "8-PSK": ("psk", 8),
    "16-QAM": ("qam", 16),
    "64-QAM": ("qam", 64),
}

results, received = {}, {}
for i, (name, (kind, m)) in enumerate(constellations.items()):
    c = comnum.Constellation(kind, m).normalized()
    rng = comnum.Rng.stream(2, "tutorial_constellations", i, 0)  # the trial of condition i
    idx, x = comnum.symbols(c, n, rng)
    r = comnum.awgn_ebn0(x, ebn0_db, c.bits_per_symbol, rng, power=c.energy)
    z = r * np.sqrt(comnum.power(x) / comnum.power(r))  # the scaling of the metrics
    received[name] = (c, r)
    results[name] = {
        "ser": np.mean(c.decide(z) != idx),
        "ber": comnum.ber(c.demap_bits(z), c.demap_bits(x)),
        "evm": comnum.db2lin(-comnum.snr_db(comnum.pnorm(z), comnum.pnorm(x))),
        "theory": comnum.theory_ser(m, ebn0_db, kind),
    }
    print(
        f"{name:7s} SER {results[name]['ser']:.2e}"
        f" (closed form {results[name]['theory']:.1e}), BER {results[name]['ber']:.2e}"
    )

# %%
# The received points
# -------------------
# The same Eb/N0 for every constellation: the clouds keep about the same size, the
# points come closer. BPSK and QPSK are far from any error (:math:`10^{-8}`), 8-PSK and
# 16-QAM are at a few :math:`10^{-4}`, which a trial of 4096 symbols barely sees (0
# and 3 errors), and 64-QAM loses one symbol in sixteen.
fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
for ax, (name, (c, r)) in zip(axes, received.items(), strict=True):
    comnum.plot.constellation(r, ax=ax, reference=c, size=1.0)
    ax.set_title(f"{name}, SER {results[name]['ser']:.1e}")
fig.tight_layout()

# %%
# Measured and closed forms
# -------------------------
# The rates of the trial against the closed forms of Proakis and Salehi: where errors
# are counted they are near the theory (64-QAM: 267 errors where the closed form
# expects 235, two standard deviations of a count over 4096 symbols); below
# :math:`10^{-4}` one trial counts none.
fig, ax = plt.subplots(figsize=(6, 3.6))
names = list(results)
ax.semilogy(names, [results[k]["theory"] for k in names], "o-", label="closed form")
measured = [results[k]["ser"] if results[k]["ser"] > 0 else np.nan for k in names]
ax.semilogy(names, measured, "s", label="trial of 4096 symbols")
ax.set(ylabel="symbol error rate", title=f"Eb/N0 = {ebn0_db:g} dB")
ax.legend()
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/05_constellations.yaml`` on the Rust
# runner, one row per constellation: its error counts are those of this script, and
# its EVM the same to the last digits.
rows = comnum.run_spec(SPECS / "tutorial" / "05_constellations.yaml")
for row in rows:
    name, mt = row["condition"]["constellation"], row["metrics"]
    print(
        f"specification {name:7s} SER {mt['ser']['value']:.2e}, BER {mt['ber']['value']:.2e},"
        f" EVM {mt['evm']['value']:.2e}"
    )
    assert mt["ser"]["value"] == results[name]["ser"]
    assert mt["ber"]["value"] == results[name]["ber"]
    assert abs(mt["evm"]["value"] / results[name]["evm"] - 1) < 1e-9
