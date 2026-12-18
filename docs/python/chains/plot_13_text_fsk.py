"""
A text message on four FSK tones
================================

The chain of a message played on a loudspeaker and recorded by another computer: a
text in an HDLC frame, two bits per symbol on four orthogonal tones, white Gaussian
noise, and a noncoherent receiver that gives the text back.

.. mermaid::

   flowchart LR
     T[text, UTF-8] --> F[HDLC frame<br/>flags, CRC-16, bit stuffing]
     F --> M[2 bits per symbol] --> X[4-FSK, 24 samples/symbol]
     X --> N[AWGN, Eb/N0 10 dB] --> R[noncoherent<br/>4-FSK receiver] --> H[HDLC frames] --> O[text]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class F,X,R,H focus

The frame [1]_ is the flag ``01111110``, the bytes of the text with their 16-bit check
sequence, bit-stuffed (a 0 after five 1s, so that the flag appears nowhere else), and a
closing flag; four flags before it let the receiver settle. Every two bits choose one
of :math:`M = 4` tones, :math:`\\Delta = 2` cycles per symbol apart, held for
:math:`N = 24` samples; the receiver correlates each symbol with the four tones and
keeps the largest energy, without knowing the phase of the carrier [2]_:

.. math::

   x[n] = e^{j 2\\pi a \\Delta n / N}, \\quad 0 \\le n < N, \\qquad
   \\hat{a} = \\arg\\max_{m} \\Big| \\sum_{n=0}^{N-1} r[n]\\, e^{-j 2\\pi m \\Delta n / N} \\Big|^{2}.

At an :math:`E_b/N_0` of 10 dB the bit error rate of noncoherent 4-FSK is
:math:`4 \\cdot 10^{-5}` (:func:`comnum.theory_ber_fsk_noncoherent`): the 480 bits of the
frame come back without an error, and the check sequence says so.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/13_text_fsk.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_text_fsk>`_ runs in the
browser; there the WAV button of the scope "message" downloads the signal as a sound,
at 100 baud on a carrier of 6000 Hz (the tones at 6.0, 6.2, 6.4 and 6.6 kHz). The
script draws its random numbers from the stream of the trial of that specification
(:meth:`comnum.Rng.stream`), so that its numbers are those of ``comnum run``; the last
section checks it.

.. [1] ISO/IEC 13239:2002, *High-level data link control (HDLC) procedures*.
.. [2] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill,
   2008, Sec. 4.5.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The link
# --------
# The bits are those of the block ``text_source``: four flags (written out: the flag
# has no function of its own), the frame of :func:`comnum.hdlc_frame`, and a zero to a
# whole number of symbols; :func:`comnum.pack_symbols` reads two bits as the index of a
# tone, the most significant first. The signal has unit power, which ``awgn_ebn0``
# measures; :math:`E_b/N_0` is per bit at 24 samples per symbol.
text = "Bonjour ! Ce message est passé par le haut-parleur."
sps, ebn0_db = 24, 10.0
flag = np.array([0, 1, 1, 1, 1, 1, 1, 0], dtype=np.uint8)
bits = np.concatenate([np.tile(flag, 4), comnum.hdlc_frame(text)])
bits = np.concatenate([bits, np.zeros(bits.size % 2, dtype=np.uint8)])
idx = comnum.pack_symbols(bits, 2)

fsk = comnum.Fsk(4, sps, spacing=2)
rng = comnum.Rng.stream(13, "tutorial_text_fsk", 0, 0)  # the trial of the specification
s = fsk.modulate(idx)
r = comnum.awgn_ebn0(s, ebn0_db, 2, rng, sps=sps)
decided = fsk.demodulate(r)
rx_bits = comnum.unpack_symbols(decided, 2)

ser = np.mean(decided != idx)
ber = comnum.ber(rx_bits, bits)
print(f"{bits.size} bits, {idx.size} symbols: BER {ber:.2e}, SER {ser:.2e}")
print("received frames:", comnum.hdlc_frames(rx_bits))

# %%
# The signal
# ----------
# The phase of the first 16 symbols, the first two flags: a tone is a ramp of the
# phase, of slope :math:`2\pi a \Delta` per symbol (the tones 0, 2, 4 and 6 cycles per
# symbol), continuous from one symbol to the next; the envelope is constant. The
# spectrum shows the four tones, two symbol rates apart: at 100 baud, 200 Hz apart.
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
comnum.plot.time(s, ax=axes[0], part="phase", n=16 * sps, fs=sps)
axes[0].set(title="phase of the transmitted signal", xlabel="time (symbols)")
comnum.plot.psd(s, ax=axes[1], fs=sps, nfft=512)
axes[1].set(title="transmitted spectrum", xlabel="frequency (symbol rate)")
fig.tight_layout()

# %%
# The receiver
# ------------
# The energies of the four tones (:meth:`comnum.Fsk.energies`) over the received
# symbols: at 10 dB the tone sent stands well above the three others, and the frame
# comes out of the bits with its check sequence verified.
energies = fsk.energies(r).reshape(-1, 4)  # four energies per symbol, flat
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.imshow(energies[:60].T, aspect="auto", origin="lower", cmap="viridis")
ax.set(xlabel="symbol", ylabel="tone", title="energy of the four tones, received")
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/13_text_fsk.yaml`` on the Rust runner:
# its bits and symbols are those of this script, and so are its error counts.
row = comnum.run_spec(SPECS / "tutorial" / "13_text_fsk.yaml")[0]["metrics"]
print(
    f"specification: BER {row['ber']['value']:.2e} over {row['ber']['total']} bits,"
    f" SER {row['ser']['value']:.2e} over {row['ser']['total']} symbols"
)
assert (row["ber"]["total"], row["ser"]["total"]) == (bits.size, idx.size)
assert row["ber"]["value"] == ber and row["ser"]["value"] == ser
assert comnum.hdlc_frames(rx_bits) == [(text.encode(), True)]
