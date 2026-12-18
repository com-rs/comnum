"""
16-QAM over AWGN, along the chain
=================================

One trial of a single-carrier link, looked at after every step: the symbols, the
transmitted signal, the received signal after the matched filter, and the decisions.

.. mermaid::

   flowchart LR
     S[16-QAM symbols] --> P[root-raised-cosine<br/>pulse, 8 samples/symbol]
     P --> N[AWGN, 18 dB] --> M[matched filter] --> D[decimation] --> R[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class P,M focus

The transmitter sends the symbols :math:`x_n` on a pulse :math:`g`, the channel adds
white Gaussian noise, and the receiver filters with the same pulse reversed (the
matched filter) before sampling once per symbol [1]_:

.. math::

   s(t) = \\sum_n x_n\\, g(t - nT), \\qquad r(t) = s(t) + w(t), \\qquad
   z_n = (r \\star g^{*}(-t))(nT).

The root-raised cosine is chosen so that :math:`g \\star g^{*}(-t)` is a raised cosine,
a Nyquist pulse: at the sampling instants every symbol is zero at the others, and
:math:`z_n = x_n + w_n` with no intersymbol interference.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/01_awgn.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_awgn>`_ runs in the browser.
It draws its random numbers from the stream of the first trial of that specification
(:meth:`comnum.Rng.stream`), so that its numbers are those of ``comnum run``, error for
error; the last section checks it.

.. [1] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill,
   2008, Sec. 9.2.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link
# --------
# Every function that draws takes the generator. ``pulse_shape`` gives the taps of the
# pulse, summing to one; the transmitted signal is scaled to unit power by the energy
# of the taps, the expected power of the signal (as the block ``pulse_shape`` does),
# rather than by the power measured on the samples. ``power=1`` tells ``awgn`` that
# expected power, and the SNR is per symbol (``fs=sps``).
sps, rolloff = 8, 0.25
c = comnum.Constellation("qam", 16).normalized()
rng = comnum.Rng.stream(1, "tutorial_awgn", 0, 0)  # the first trial of the specification

idx, x = comnum.symbols(c, 4096, rng)
g = comnum.pulse_shape("rrc", sps, rolloff=rolloff)
s = comnum.fir_filter(g, comnum.upsample(x, sps)) * np.sqrt(sps / np.sum(g**2))
r = comnum.awgn(s, 18.0, rng, fs=sps, power=1.0)
m = comnum.fir_filter(g, r)  # the matched filter (the pulse is symmetric)
z = comnum.decimate(m, sps, 1)  # one sample per symbol, at the phase of largest variance

# the metrics of a specification first scale the points to the power of the symbols
z = z * np.sqrt(comnum.power(x) / comnum.power(z))
ser = np.mean(c.decide(z) != idx)
evm = comnum.db2lin(-comnum.snr_db(z, x))
print(f"symbol error rate {ser:.2e}, EVM {evm:.2e} (power ratio)")

# %%
# The transmitted signal
# ----------------------
# The spectrum occupies :math:`(1 + \alpha)/2` of the symbol rate on each side of the
# carrier, :math:`\alpha` = 0.25 the roll-off; the eye of the transmitted signal is not
# open yet: the root-raised cosine alone is not a Nyquist pulse.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
comnum.plot.psd(s, ax=axes[0], fs=sps, nfft=512)
axes[0].set(title="transmitted spectrum", xlabel="frequency (symbol rate)")
comnum.plot.eye(s, ax=axes[1], sps=sps, skip=64 * sps)
axes[1].set_title("transmitted eye")
fig.tight_layout()

# %%
# The received signal
# -------------------
# After the matched filter the eye is open at its centre: the two root-raised cosines
# make a raised cosine. Sampled there, the points are the transmitted ones in a cloud
# of noise.
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
comnum.plot.eye(m, ax=axes[0], sps=sps, skip=64 * sps)
axes[0].set_title("eye after the matched filter")
comnum.plot.constellation(z, ax=axes[1], reference=c)
axes[1].set_title("decided points, SNR 18 dB")
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/01_awgn.yaml`` on the Rust runner. Its
# symbol error rate is the count of this script, and its EVM the same to the last
# digits: the declared chain and the script are one link.
row = comnum.run_spec(SPECS / "tutorial" / "01_awgn.yaml")[0]["metrics"]
print(f"specification: symbol error rate {row['ser']['value']:.2e}, EVM {row['evm']['value']:.2e}")
assert row["ser"]["value"] == ser
assert abs(row["evm"]["value"] / evm - 1) < 1e-9
