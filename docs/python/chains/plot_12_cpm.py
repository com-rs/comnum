"""
Continuous-phase modulation: MSK and GMSK
=========================================

Binary symbols sent with a constant envelope, the phase carrying the information:
MSK, and GMSK with its Gaussian-filtered frequency, through white Gaussian noise to the
maximum-likelihood detector over the phase trellis.

.. mermaid::

   flowchart LR
     S[BPSK symbols] --> T[CPM modulator<br/>h = 1/2, Gaussian pulse, 8 samples/symbol]
     T --> N[AWGN, Eb/N0 8 dB] --> R[ML detector<br/>over the phase trellis]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class T,R focus

The symbols :math:`a_n = \\pm 1` drive the frequency of the carrier through a frequency
pulse :math:`g` of :math:`L` symbols; the phase is its integral [1]_:

.. math::

   s(t) = e^{j \\phi(t)}, \\qquad
   \\phi(t) = 2\\pi h \\sum_n a_n\\, q(t - nT), \\qquad
   q(t) = \\int_{-\\infty}^{t} g(\\tau)\\, d\\tau, \\quad q(LT) = \\tfrac{1}{2}.

With :math:`h = 1/2` the phase moves by :math:`\\pm\\pi/2` per symbol. GMSK takes for
:math:`g` a rectangle of one symbol filtered by a Gaussian of bandwidth–time product
:math:`BT`, here truncated to :math:`L = 4` symbols: :math:`BT = 100` is MSK in practice,
:math:`BT = 0.5` and :math:`0.3` (the value of GSM) smooth the phase, which narrows the
main lobe of the spectrum and lowers its side lobes. The price is intersymbol
interference in the phase, which the Viterbi detector over the phase trellis handles;
the envelope stays constant, so the amplifier of the transmitter can saturate.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/12_cpm.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_cpm>`_ runs in the browser
(the selector "traced" above a scope tab chooses BT). Each value of BT draws its random
numbers from the stream of its condition of that specification
(:meth:`comnum.Rng.stream`), so that the numbers are those of ``comnum run``, error for
error; the last section checks it.

.. [1] J. B. Anderson, T. Aulin and C.-E. Sundberg, *Digital Phase Modulation*, Plenum,
   1986.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link
# --------
# :class:`comnum.Cpm` modulates the CPM symbols :math:`0, 1` (the levels :math:`-1,
# +1`); the BPSK index 0 is the point :math:`+1`, so the CPM symbol is ``1 - idx``, as
# the block ``cpm_tx`` maps the points by their level. The signal has unit power, which
# ``awgn_ebn0`` measures; :math:`E_b/N_0` is per bit at 8 samples per symbol.
sps, ebn0_db = 8, 8.0
c = comnum.Constellation("psk", 2)
bts = [100.0, 0.5, 0.3]  # the grid of the specification, in its order

errors, signals = {}, {}
for i, bt in enumerate(bts):
    cpm = comnum.Cpm("1/2", pulse="gmsk", length=4, bt=bt, sps=sps)
    rng = comnum.Rng.stream(9, "tutorial_cpm", i, 0)  # the trial of condition i
    idx, _ = comnum.symbols(c, 4096, rng)
    s = cpm.modulate(1 - idx)
    r = comnum.awgn_ebn0(s, ebn0_db, c.bits_per_symbol, rng, sps=sps)
    decided = 1 - cpm.ml_detect(r)  # back to the BPSK indices
    errors[bt] = np.sum(decided != idx)
    signals[bt] = s
    print(
        f"BT = {bt:5g}: {errors[bt]} symbol errors out of {idx.size}, d2min {cpm.min_distance2():.3f}"
    )

# %%
# The spectra
# -----------
# MSK (BT = 100) has a main lobe of 1.5 times the bit rate and side lobes that decay
# slowly; the Gaussian filter narrows the lobe and lowers the side lobes by tens of
# dB, which lets the channels of GSM sit 200 kHz apart at 270.8 kbit/s.
fig, ax = plt.subplots(figsize=(7, 3.8))
names = tuple(f"BT = {bt:g}" for bt in bts)
comnum.plot.psd(np.stack([signals[bt] for bt in bts]), ax=ax, fs=sps, nfft=1024, names=names)
ax.set(xlabel="frequency (symbol rate)", xlim=(-2, 2), ylim=(-80, 15), title="spectra")
fig.tight_layout()

# %%
# The phase trajectories
# ----------------------
# The phase of the same 40 symbols for the three pulses (unwrapped with NumPy: the
# trajectory, not its value modulo :math:`2\pi`). MSK moves by straight ramps of :math:`\pm\pi/2`; GMSK
# rounds the corners, and with BT = 0.3 a symbol between two of opposite sign no
# longer reaches its :math:`\pm\pi/2`: the intersymbol interference the detector has
# to undo. The points stay on the unit circle.
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[2.2, 1])
t = np.arange(40 * sps) / sps
for bt in bts:
    x = comnum.Cpm("1/2", pulse="gmsk", length=4, bt=bt, sps=sps).modulate(1 - idx[:40])
    axes[0].plot(t, np.unwrap(np.angle(x)) / np.pi, label=f"BT = {bt:g}")
axes[0].set(xlabel="time (symbols)", ylabel="phase / π", title="phase trajectories")
axes[0].legend()
comnum.plot.constellation(signals[0.3], ax=axes[1], reference=False)
axes[1].set_title("constant envelope, BT = 0.3")
fig.tight_layout()

# %%
# The cost of the narrower spectrum
# ---------------------------------
# The minimum squared distance between two phase trajectories, normalised to
# :math:`2E_b` (:meth:`comnum.Cpm.min_distance2`), sets the error rate at high SNR:
# 2 for MSK, the distance of BPSK, 1.94 for BT = 0.5 and 1.79 for BT = 0.3, a loss of
# 0.5 dB. At 8 dB the trial counts 0, 6 and 9 errors out of 4096 symbols.
#
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/12_cpm.yaml`` on the Rust runner, one row
# per BT: its error counts are those of this script.
rows = comnum.run_spec(SPECS / "tutorial" / "12_cpm.yaml")
for row in rows:
    bt, ser = row["condition"]["bt"], row["metrics"]["ser"]
    print(f"specification BT = {bt:5g}: {ser['count']} symbol errors out of {ser['total']}")
    assert ser["count"] == errors[bt] and ser["value"] == errors[bt] / 4096
