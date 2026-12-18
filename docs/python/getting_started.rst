Getting started
===============

Installation
------------

The package is on PyPI, with wheels for Linux (glibc and musl, x86-64 and ARM),
macOS (Intel and Apple silicon) and Windows, for CPython 3.11 and later; NumPy is its
only dependency:

.. code-block:: bash

   pip install comnum            # or: pip install "comnum[plot]", with matplotlib

From a clone, ``comnum`` is built with `maturin <https://www.maturin.rs>`_ and a Rust
toolchain (1.85 or later):

.. code-block:: bash

   git clone https://github.com/com-rs/comnum
   cd comnum
   python -m venv .venv && source .venv/bin/activate
   pip install maturin numpy
   maturin develop --release

The development dependencies are dependency groups of ``pyproject.toml`` (pip 25.1 or
later): ``pip install --group test`` for the tests (they read the recorded outputs of
the oracles), ``pip install --group lint`` for ruff, ``pip install --group docs`` for
this documentation. The package is typed (``py.typed`` and a stub of the extension).

A first curve
-------------

The bit error rate of QPSK, 16-QAM and 64-QAM over AWGN, simulated and in closed form
(:doc:`its page <auto_chains/plot_00_first_curve>`); save it as ``first_curve.py`` and
run ``python first_curve.py``:

.. literalinclude:: chains/plot_00_first_curve.py
   :language: python
   :start-after: # first-curve:start
   :end-before: # first-curve:end

Every step is one call on NumPy arrays: draw the bits, map them on a constellation,
add the noise for an :math:`E_b/N_0`, decide, count. The conventions below say what the
arrays, the generators and the units are.

Conventions
-----------

Arrays
   Signals are 1-D ``complex128`` arrays (array-likes are converted), bits are
   ``uint8`` arrays of 0 and 1, symbol indices ``int64`` arrays. Several modes
   (polarisations) are 2-D arrays ``(modes, samples)``.

Randomness
   There is no global generator: every function that draws takes a :class:`comnum.Rng`
   and advances it, so a simulation is reproducible from its seed. The generator is the
   one of the Rust crates — the same seed gives the same draws in Rust and in Python —
   and :meth:`comnum.Rng.stream` derives the independent generator of every trial of a
   Monte Carlo campaign.

Units and names
   Physical quantities are in SI units unless the name says otherwise: ``ebn0_db``,
   ``esn0_db``, ``snr_db``, ``power_dbm``, ``length_km``, ``alpha_db_km``,
   ``d_ps_nm_km``… :math:`E_b/N_0` and :math:`E_s/N_0` are always distinguished by
   name. ``fs`` is a sampling rate, ``fc_hz`` a carrier frequency, ``noise_var`` a noise
   variance :math:`E|w|^2`; MIMO matrices are ``(n_rx, n_tx)``. The tuning parameters
   are keyword-only (``comnum.pulse_shape("rrc", 4, rolloff=0.25)``).

Closed forms
   The ``theory_*`` functions and the conversions take a scalar (and return a float) or
   an array-like (and return an array of the same shape):
   ``comnum.theory_ber(16, np.arange(0, 12))``.

Namespaces
   Every name is at the top level, ``comnum.<name>``. The same objects are also grouped
   by theme, to explore them by completion: ``comnum.theory`` (the closed forms without
   their prefix: ``comnum.theory.ber`` is ``comnum.theory_ber``), ``comnum.coding``,
   ``comnum.waveforms``, ``comnum.mimo``, ``comnum.channels``, ``comnum.optical``,
   ``comnum.hardware``, ``comnum.dsp``, ``comnum.metrics`` and ``comnum.systems``, the
   themes of the :doc:`API reference <api/functions>`.

Channels
   A flat fading channel is one object for the simulation and for the theory:
   ``ch = comnum.Fading("rice", 10.0)`` draws gains (``ch.gains(n, rng)``) and gives the
   closed-form error rates over the same channel (``ch.ber(ebn0_db)``,
   ``ch.ser(16, esn0_db)``). In a specification the block is ``flat_fading``.

Errors
   Invalid parameters raise :class:`ValueError`, numerical failures
   :class:`ArithmeticError`.

Conventions of the blocks
   Gray labels, pulse grids, metrics and fibre models follow
   `OptiCommPy <https://github.com/edsonportosilva/OptiCommPy>`_, which serves as the
   test oracle: a user of one finds the same blocks under the same names in the other.

.. _getting-started-signals:

Seeing the signals along the chain
----------------------------------

The pages of :doc:`auto_chains/index` build thirteen links in Python, one figure per
step. Each is also declared as a specification of ``specs/tutorial/``, which runs a
single trial and places ``scope`` blocks along the link: in the `playground
<https://com-rs.github.io/comnum/playground/>`_ (the group ``specs/tutorial`` of the
explorer), **Run** opens one tab per scope, the selector **traced** switches between
the conditions of the grid (a receiver, a roll-off, a number of antennas…), which all
see the same channel when the channel block has a ``seed``, and the button **Python**
opens the page of the script. The script and the specification draw the same random
numbers and find the same errors:

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - In Python
     - Declared
     - What it shows
   * - :doc:`auto_chains/plot_01_awgn`
     - ``01_awgn.yaml``
     - 16-QAM over AWGN: the points, the spectrum and the eye of the root-raised-cosine
       signal, before and after the channel and the matched filter
   * - :doc:`auto_chains/plot_02_ofdm`
     - ``02_ofdm.yaml``
     - 16-QAM OFDM over the ETU channel of 3GPP TS 36.101: the notches of the received
       spectrum, and the subcarriers without an equaliser (``estimation: none``, every
       one rotated and scaled by its own :math:`H_{k}`), with zero forcing on the known
       channel, and on the channel estimated by LMMSE from the pilots
   * - :doc:`auto_chains/plot_03_mimo`
     - ``03_mimo.yaml``
     - 4 × 4 spatial multiplexing of 16-QAM over one Rayleigh matrix: the received
       antennas, each a sum of the four streams, and the points after the detectors
       ``mr``, ``zf``, ``mmse``, ``zf_sic`` and ``sphere`` (maximum likelihood)
   * - :doc:`auto_chains/plot_04_nyquist`
     - ``04_nyquist.yaml``
     - the raised cosine for roll-offs from 0.05 to 1: the band it occupies, the eye
       open at its centre without intersymbol interference, narrower for a small roll-off
   * - :doc:`auto_chains/plot_05_constellations`
     - ``05_constellations.yaml``
     - BPSK, QPSK, 8-PSK, 16-QAM and 64-QAM at the same :math:`E_{b}/N_{0}` of 12 dB, and
       their symbol error rates against the closed forms
   * - :doc:`auto_chains/plot_06_carrier_sync`
     - ``06_carrier_sync.yaml``
     - a carrier frequency offset (the constellation turns into a ring) and phase noise
       (arcs), corrected by the fourth-power estimator and the blind phase search
   * - :doc:`auto_chains/plot_07_timing_sync`
     - ``07_timing_sync.yaml``
     - a sampling clock 100 ppm slow: the drifting eye and points, with and without the
       Gardner loop
   * - :doc:`auto_chains/plot_08_equalisation`
     - ``08_equalisation.yaml``
     - a multipath channel of three echoes: the closed eye of intersymbol interference,
       and the points after the adaptive equaliser (CMA, then decision-directed LMS)
   * - :doc:`auto_chains/plot_09_diversity`
     - ``09_diversity.yaml``
     - QPSK over Rayleigh fading on one, two and four antennas with maximal-ratio
       combining
   * - :doc:`auto_chains/plot_10_iq_imbalance`
     - ``10_iq_imbalance.yaml``
     - the gain and phase imbalance of the I and Q branches of the transmitter: the
       stretched and sheared constellation
   * - :doc:`auto_chains/plot_11_adc`
     - ``11_adc.yaml``
     - an ADC of 1 to 6 bits: the staircase of the time signal and the points after the
       matched filter
   * - :doc:`auto_chains/plot_12_cpm`
     - ``12_cpm.yaml``
     - MSK and GMSK (BT = 0.5 and 0.3): the constant envelope, the narrower spectrum of the
       Gaussian pulse, and the maximum-likelihood detector over the phase trellis
   * - :doc:`auto_chains/plot_13_text_fsk`
     - ``13_text_fsk.yaml``
     - a text in an HDLC frame on four FSK tones, the signal to play on a loudspeaker,
       and the text back after the noncoherent receiver

From the command line, ``comnum run specs/tutorial/02_ofdm.yaml`` gives the symbol
error rate and the EVM of the trial for every receiver. The classical error-rate curves
are campaigns of ``specs/`` (:doc:`user_guide/specifications`): ``qam_awgn`` (QAM over
AWGN against the closed forms), ``mimo_diversity`` (the order of diversity of Alamouti
and zero forcing), ``ofdm_eva`` (OFDM with estimated channels) and ``bicm_ldpc`` (coded
against uncoded).

The :doc:`gallery <auto_examples/index>` turns such snippets into the classical curves,
and the :doc:`user guide <user_guide/index>` shows how to run them as Monte Carlo
campaigns with stopping rules and confidence intervals.
