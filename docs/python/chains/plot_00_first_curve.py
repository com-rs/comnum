"""
A first curve
=============

The bit error rate of QPSK, 16-QAM and 64-QAM over additive white Gaussian noise,
simulated and in closed form, in twenty lines: the script of the first page of this
documentation and of the README.

.. mermaid::

   flowchart LR
     B[random bits] --> M[Gray mapping<br/>M-QAM] --> N[AWGN<br/>at E_b/N_0] --> D[nearest point] --> E[bit errors]
     classDef focus fill:#2a78d6,color:#fff,stroke:#2a78d6
     class N focus

Every symbol :math:`x_n` carries :math:`k = \\log_2 M` bits; the channel adds
circular Gaussian noise whose variance is set by the energy per bit :math:`E_b` over
the noise density :math:`N_0`,

.. math::

   y_n = x_n + w_n, \\qquad w_n \\sim \\mathcal{CN}\\!\\left(0, \\frac{E_s}{k\\, E_b/N_0}\\right),

and the receiver decides the nearest point. For Gray-mapped square QAM the bit error
rate is close to [1]_

.. math::

   P_b \\approx \\frac{4}{k}\\left(1 - \\frac{1}{\\sqrt{M}}\\right)
   Q\\!\\left(\\sqrt{\\frac{3k}{M-1}\\frac{E_b}{N_0}}\\right),

which :func:`comnum.theory_ber` evaluates (exactly, not with this approximation).

**The same chain, declared.** ``specs/qam_awgn.yaml`` is this link as a campaign:
run by ``comnum run`` or in the `playground
<https://com-rs.github.io/comnum/playground/?spec=qam_awgn>`_, it stops every point
after 200 bit errors and gives each with its confidence interval. The pages of
:doc:`index` take the links of the playground one by one.

.. [1] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill,
   2008, Sec. 4.3.
"""

# first-curve:start
import matplotlib.pyplot as plt
import numpy as np

import comnum

rng = comnum.Rng(1)  # every result is reproducible from its seed
ebn0_db = np.arange(0, 15)
for m in (4, 16, 64):
    c = comnum.Constellation("qam", m).normalized()
    k = c.bits_per_symbol
    ber = []
    for e in ebn0_db:
        bits = comnum.bits(k * 100_000, rng)
        y = comnum.awgn_ebn0(c.map_bits(bits), e, k, rng)  # the channel at Eb/N0 = e dB
        ber.append(comnum.ber(c.demap_bits(y), bits))  # nearest point, bit errors
    (dots,) = plt.semilogy(ebn0_db, ber, "o", label=f"{m}-QAM")
    plt.semilogy(ebn0_db, comnum.theory_ber(m, ebn0_db, "qam"), color=dots.get_color())
plt.ylim(1e-5, 0.5)
plt.xlabel("$E_b/N_0$ (dB)")
plt.ylabel("bit error rate")
plt.legend()
plt.show()
# first-curve:end

# %%
# The points are the simulation, the lines the closed form. Every two more bits per
# symbol cost about 4 dB at the same error rate: the points of 64-QAM are closer
# together for the same energy per bit. A point with no error in its 100 000 symbols is
# not drawn (the logarithmic axis has no zero).
