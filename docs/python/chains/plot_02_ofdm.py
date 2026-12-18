"""
OFDM over a multipath channel
=============================

One trial of OFDM over a frequency-selective channel, looked at along the chain, with
and without an equaliser: 16-QAM on 200 subcarriers of 15 kHz (a grid of 256, 3.84
MHz), a cyclic prefix of 32 samples (8.3 µs) and the ETU channel of 3GPP TS 36.101 [1]_.

.. mermaid::

   flowchart LR
     S[16-QAM symbols] --> G[resource grid<br/>pilots every 3 subcarriers<br/>and 4 symbols]
     G --> O[IFFT 256<br/>+ prefix 32] --> T[ETU channel] --> N[AWGN, Eb/N0 25 dB]
     N --> F[- prefix<br/>FFT 256] --> E[channel estimate<br/>none, perfect, lmmse] --> Z[zero forcing]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class O,F,E,Z focus

The transmitter places the symbols :math:`X_{k,l}` on subcarrier :math:`k` of OFDM symbol
:math:`l`, takes the inverse FFT of size :math:`N` and repeats its last :math:`N_{cp}`
samples in front, the cyclic prefix. As long as the prefix is longer than the channel
(8.3 µs against the 5 µs of ETU), the receiver that removes it and takes the FFT sees
every subcarrier through one complex gain [2]_:

.. math::

   Y_{k,l} = H_{k,l} X_{k,l} + W_{k,l}, \\qquad
   H_{k,l} = \\sum_{p} h_{p}\\, e^{-j 2 \\pi k d_{p} / N},

:math:`h_p` and :math:`d_p` the gains and the delays of the paths. The receiver then
compares three channel estimates :math:`\\hat H_{k,l}` with the zero-forcing equaliser
:math:`Z_{k,l} = Y_{k,l} / \\hat H_{k,l}`:

- ``none``: no equaliser, :math:`\\hat H = 1`; every subcarrier comes out rotated and
  scaled by a different :math:`H_{k,l}`, the constellation is a ring;
- ``perfect``: the channel known, :math:`Z = X + W/H`, the 16 points back, spread more
  on the subcarriers in the notches;
- ``lmmse``: the channel estimated from the pilots (a lattice, one subcarrier in 3 of
  one OFDM symbol in 4) by LMMSE interpolation across the subcarriers, with a uniform
  delay profile over the prefix, and linear interpolation in time.

The channel is held constant over the trial (no Doppler) and drawn from its own seed,
so that the three receivers see the same channel.

**The same chain, declared.** This script is the Python form of
``specs/tutorial/02_ofdm.yaml``, which the `playground
<https://com-rs.github.io/comnum/playground/?spec=tutorial_ofdm>`_ runs in the browser.
Every receiver draws its symbols and its noise from the stream of its condition of that
specification (:meth:`comnum.Rng.stream`), so that its numbers are those of
``comnum run``, error for error; the last section checks it.

.. [1] 3GPP TS 36.101, *E-UTRA; User Equipment (UE) radio transmission and reception*,
   Annex B.2 (EPA, EVA, ETU).
.. [2] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill,
   2008, Sec. 11.2.
"""

import matplotlib.pyplot as plt
import numpy as np
from _gallery_utils import SPECS

import comnum

# %%
# The transmitter and the channel
# -------------------------------
# One grid of 14 OFDM symbols holds 2532 data resource elements; the 2400 symbols are
# completed by random QPSK drawn from the stream, as the block ``ofdm_tx`` pads its last
# grid. The samples are scaled to the power :math:`K/N` per sample, so that a resource
# element of unit energy spreads over :math:`N/K` samples (``sps``); with the pilots,
# that is the expected power the noise refers to (``power``). The ETU taps come from
# their own generator (seed 7).
K, N, n_cp, n_symbols, ebn0_db = 200, 256, 32, 14, 25.0
c = comnum.Constellation.from_name("16-QAM").normalized()
ofdm = comnum.Ofdm(N, K, n_cp=n_cp, oversampling=1)
grid = comnum.ResourceGrid(K, n_symbols, pattern="lattice", freq=3, time=4)
etu = comnum.TdlChannel("ETU", 15e3 * N)
scale, sps = np.sqrt(K / N), N / K
pilots = grid.map(np.zeros(grid.n_data))  # the grid of the pilots alone
power = K / N * (np.sum(np.abs(pilots) ** 2) + grid.n_data) / (K * n_symbols)
noise_var = power * sps / (c.bits_per_symbol * comnum.db2lin(ebn0_db))  # per sample


def transmit(rng):
    idx, x = comnum.symbols(c, 2400, rng)
    # the padding of the grid, QPSK of unit energy from two bits each (as ofdm_tx)
    b = comnum.bits(2 * (grid.n_data - len(x)), rng)
    pad = ((1 - 2.0 * b[0::2]) + 1j * (1 - 2.0 * b[1::2])) / np.sqrt(2)
    s = ofdm.modulate(grid.map(np.concatenate([x, pad]))) * scale
    r, taps = etu.fade(s, comnum.Rng(7))
    r = comnum.awgn_ebn0(r, ebn0_db, c.bits_per_symbol, rng, sps=sps, power=power)
    return idx, x, s, r, taps


# %%
# The receiver
# ------------
# The FFT of every block without its prefix gives the received grid :math:`Y_{k,l}`.
# The perfect estimate is the frequency response of the taps at the middle of every OFDM
# symbol; ``ofdm_estimate`` interpolates the pilots. The zero-forcing equaliser is that
# of one antenna (``mimo_estimate``) on every data resource element.
def receive(r, taps, estimation):
    y = ofdm.demodulate(r / scale)  # symbol after symbol, K subcarriers each
    if estimation == "none":
        h = np.ones_like(y)
    elif estimation == "perfect":
        middles = np.arange(n_symbols) * ofdm.block_len + n_cp + N // 2
        h = np.concatenate([taps.frequency_response(m, ofdm.bins, N)[:, 0, 0] for m in middles])
    else:
        h = comnum.ofdm_estimate(grid, y, noise_var, "lmmse", max_delay=n_cp, n_fft=N)
    yd, hd = grid.extract(y)[:2400], grid.extract(h)[:2400]  # the data, padding left out
    z, _ = comnum.mimo_estimate(hd[:, None, None], yd[None, :], c, noise_var, "zf")
    return y, z[0]


results = {}
for ci, estimation in enumerate(["none", "perfect", "lmmse"]):
    idx, x, s, r, taps = transmit(comnum.Rng.stream(3, "tutorial_ofdm", ci, 0))
    y, z = receive(r, taps, estimation)
    # the scale of the metrics of the specification: z brought to the power of x
    zs = z * np.sqrt(np.sum(np.abs(x) ** 2) / np.sum(np.abs(z) ** 2))
    ser = np.mean(c.decide(zs) != idx)
    evm = comnum.db2lin(-comnum.snr_db(comnum.pnorm(z), comnum.pnorm(x)))
    results[estimation] = (s, r, z, ser, evm)
    print(f"{estimation:>7}: symbol error rate {ser:.2e}, EVM {evm:.2e} (power ratio)")

# %%
# The transmitted signal
# ----------------------
# The sum of 200 subcarriers looks like Gaussian noise in time, its spectrum is flat over
# the 200 active subcarriers of the 256, 3 MHz of the 3.84 MHz.
s, r = results["perfect"][:2]
fs = 15e3 * N
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
comnum.plot.time(s, ax=axes[0], fs=fs, n=4 * ofdm.block_len)
axes[0].set_title("transmitted, 4 OFDM symbols")
comnum.plot.psd(s, ax=axes[1], fs=fs, nfft=N)
axes[1].set_title("transmitted spectrum")
fig.tight_layout()

# %%
# The received spectrum
# ---------------------
# The paths of the ETU channel add with different delays: the spectrum shows the
# notches of the frequency response, a different gain on every subcarrier.
fig, ax = plt.subplots(figsize=(6, 3.6))
comnum.plot.psd(r, ax=ax, fs=fs, nfft=N)
ax.set_title("received spectrum, ETU")
fig.tight_layout()

# %%
# The subcarriers after the receiver
# ----------------------------------
# Without an equaliser, every subcarrier is rotated by its own :math:`H_{k}`: a ring.
# With the channel known, or estimated from the pilots, the 16 points are back, wider
# on the subcarriers of the notches, where the noise is divided by a small gain.
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, estimation in zip(axes, ["none", "perfect", "lmmse"], strict=True):
    comnum.plot.constellation(results[estimation][2], ax=ax, reference=c)
    ax.set_title(f"estimation {estimation}, SER {results[estimation][3]:.2g}")
fig.tight_layout()

# %%
# The same numbers as the specification
# -------------------------------------
# :func:`comnum.run_spec` runs ``specs/tutorial/02_ofdm.yaml`` on the Rust runner: for
# every estimation, its symbol error rate is the count of this script and its EVM the
# same to the last digits.
rows = comnum.run_spec(SPECS / "tutorial" / "02_ofdm.yaml")
for row in rows:
    estimation, m = row["condition"]["estimation"], row["metrics"]
    ser, evm = m["ser"]["value"], m["evm"]["value"]
    print(f"specification, {estimation:>7}: symbol error rate {ser:.2e}, EVM {evm:.2e}")
    assert ser == results[estimation][3]
    assert abs(evm - results[estimation][4]) <= 1e-9 * evm
