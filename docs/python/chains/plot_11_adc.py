"""
16-QAM through an ADC of 1 to 6 bits
====================================

The receiver samples the signal with an analogue-to-digital converter of a few bits
per dimension. This page sends 16-QAM on root-raised-cosine pulses, at an SNR of 35 dB,
through converters of 1, 2, 3, 4 and 6 bits, and measures what the quantisation costs
after the matched filter.

.. mermaid::

   flowchart LR
     S[16-QAM symbols] --> P[root-raised-cosine<br/>pulse, 4 samples/symbol]
     P --> N[AWGN, 35 dB] --> A[ADC, N bits] --> M[matched filter]
     M --> D[decimation] --> R[decisions]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class A focus

On each of the in-phase and quadrature components the converter is the uniform mid-rise
quantiser of :math:`N` bits and full scale :math:`A` [1]_,

.. math::

   q(x) = \\mathrm{clip}\\!\\left(\\Delta \\left(\\left\\lfloor x/\\Delta \\right\\rfloor
   + \\tfrac{1}{2}\\right),\\; -A + \\tfrac{\\Delta}{2},\\; A - \\tfrac{\\Delta}{2}\\right),
   \\qquad \\Delta = \\frac{2A}{2^{N}},

its full scale :math:`A` set for a Gaussian input (the loading that minimises the error,
an automatic gain control). Inside the full scale the error is uniform, of variance
:math:`\\Delta^2/12` per dimension, 6 dB lower for every bit (the :math:`6.02 N + 1.76`
dB of a full-scale sine wave); beyond it the peaks are clipped. At 1 bit only the signs
of I and Q are left and the amplitudes of 16-QAM are lost; at 2 bits the time signal is
a staircase. The EVM after the matched filter falls from 0.15 (1 bit, half the symbols
wrong) to 1.7e-2, 7.8e-3, 2.7e-3 and 5.8e-4 (6 bits), against 3.2e-4 for the noise of
the channel alone (:math:`10^{-3.5}`, the SNR of 35 dB; 3.6e-4 measured on the whole
block of this trial, whose first and last symbols the filters cut short).

**The same chain, declared.** This script is the Python form of
``specs/tutorial/11_adc.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_adc>`_ runs in the browser
(the selector "traced" above a scope tab chooses the resolution). Each resolution draws
its random numbers from the stream of its condition of that specification
(:meth:`comnum.Rng.stream`), so that the numbers are those of ``comnum run``, error for
error; the last section checks it.

.. [1] B. Widrow and I. Kollár, *Quantization Noise: Roundoff Error in Digital
   Computation, Signal Processing, Control, and Communications*, Cambridge University
   Press, 2008.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link
# --------
# The resolutions are the grid of the specification; resolution ``k`` of the grid draws
# from the stream ``k``. The transmitter and the channel are those of the 16-QAM page;
# ``adc`` draws nothing without an effective number of bits or a jitter. The metrics
# scale the samples to the power of the symbols before the decisions (the scaling
# ``power`` of the specification): the 1-bit converter returns points of another power.
sps, rolloff = 4, 0.25
c = comnum.Constellation("qam", 16).normalized()
g = comnum.pulse_shape("rrc", sps, rolloff=rolloff)
conditions = comnum.spec_conditions(SPECS / "tutorial" / "11_adc.yaml")

results, quantised, sampled = [], [], []
for k, cond in enumerate(conditions):
    rng = comnum.Rng.stream(8, "tutorial_adc", k, 0)
    idx, x = comnum.symbols(c, 4096, rng)
    s = comnum.fir_filter(g, comnum.upsample(x, sps)) * np.sqrt(sps / np.sum(g**2))
    r = comnum.awgn(s, 35.0, rng, fs=sps, power=1.0)
    q = comnum.adc(r, cond["bits"], fs=sps)
    z = comnum.decimate(comnum.fir_filter(g, q), sps, 1)  # matched filter, then sampling

    zs = z * np.sqrt(comnum.power(x) / comnum.power(z))  # the scaling "power" of the metrics
    ser = np.mean(c.decide(zs) != idx)
    evm = comnum.db2lin(-comnum.snr_db(comnum.pnorm(z), comnum.pnorm(x)))
    results.append((ser, evm))
    quantised.append(q)
    sampled.append(z)
    print(f"{cond['bits']} bits: symbol error rate {ser:.2e}, EVM {evm:.2e}")

# the same received signal without the converter: the noise of the channel alone
z0 = comnum.decimate(comnum.fir_filter(g, r), sps, 1)
evm0 = comnum.db2lin(-comnum.snr_db(comnum.pnorm(z0), comnum.pnorm(x)))
print(f"without the ADC: EVM {evm0:.2e}")

# %%
# The quantised signal
# --------------------
# After a converter of 2 bits each of I and Q takes four values, a staircase that
# follows the analogue signal; at 6 bits the steps are hardly visible.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, k in zip(axes, (1, 4), strict=True):
    comnum.plot.time(quantised[k], ax=ax, fs=sps, start=400, n=200)
    ax.set(title=f"{conditions[k]['bits']} bits", xlabel="time (symbols)")
fig.tight_layout()

# %%
# After the matched filter
# ------------------------
# The matched filter averages the quantisation error over the pulse, so that even 2 bits
# give sixteen clouds. At 1 bit the amplitudes are gone: the points collapse towards
# the four corners and the inner ones are lost.
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, k in zip(axes, (0, 1, 4), strict=True):
    comnum.plot.constellation(comnum.pnorm(sampled[k]), ax=ax, reference=c)
    ax.set_title(f"{conditions[k]['bits']} bits")
fig.tight_layout()

# %%
# The EVM against the resolution
# ------------------------------
# Each bit lowers the quantisation error by about 6 dB, until it meets the noise of the
# channel, the floor of the dashed line (measured on the whole block, as the metrics:
# the symbols at its ends, whose pulses the filters cut, raise it above 3.2e-4).
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.semilogy([cd["bits"] for cd in conditions], [e for _, e in results], "o-", label="ADC")
ax.axhline(evm0, ls="--", color="0.4", label="channel noise alone")
ax.set(xlabel="bits per dimension", ylabel="EVM (power ratio)")
ax.legend()
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/11_adc.yaml`` on the Rust runner: for
# every resolution the same symbol errors, and the same EVM to the last digits.
rows = comnum.run_spec(SPECS / "tutorial" / "11_adc.yaml")
for row, (ser, evm) in zip(rows, results, strict=True):
    m = row["metrics"]
    print(
        f"specification {row['condition']}: SER {m['ser']['value']:.2e}, EVM {m['evm']['value']:.2e}"
    )
    assert m["ser"]["value"] == ser
    assert abs(m["evm"]["value"] / evm - 1) < 1e-9
