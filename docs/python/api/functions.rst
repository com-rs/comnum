Functions and objects
=====================

.. currentmodule:: comnum

Every name is importable from the package: ``import comnum; comnum.awgn_ebn0(...)``.
The formulas, the conventions of OptiCommPy that a function follows and its
deviations are in its page.

One vocabulary runs through the package: ``fs`` is a sampling rate (Hz), ``fc_hz`` a
carrier, ``noise_var`` a noise variance :math:`\mathbb{E}|w|^2`, ``ebn0_db`` and ``esn0_db`` the SNRs
per bit and per symbol, MIMO matrices are ``(n_rx, n_tx)``; the tuning parameters are
keyword-only; the functions return NumPy arrays; the closed forms (``theory_*``,
:func:`qfunc`, :func:`db2lin`…) take a scalar (and return a float) or an array-like
(and return an array). The package is typed: ``comnum/_comnum.pyi`` describes the
extension.

The names are grouped by theme, in the order of a link: the foundations, coding,
waveforms, MIMO, the channels (wireless and optical), the hardware, the receiver,
the metrics, the standards and the simulation. The same themes order the gallery, the
maturity table and the comparisons with the literature.

Foundations
-----------

Random numbers, decibels, sources, constellations and the closed forms of their error
and information rates.

Random numbers and conversions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every function that draws takes a :class:`Rng`; the conversions use the power ratio
convention (:math:`10 \log_{10}`).

.. autosummary::
   :toctree: generated

   Rng
   db2lin
   lin2db
   db2amp
   amp2db
   power
   dbm2w
   w2dbm
   qfunc
   qfuncinv
   bessel_j0
   entropy

Numerics
~~~~~~~~

Numerical methods without communication meaning: the quantiles of a sample (Hyndman and
Fan 1996, definition 7), the least-squares line, the eigenvalues of a matrix and the
roots of a polynomial (lowest power first).

.. autosummary::
   :toctree: generated

   quantile
   quantiles
   Line
   eigenvalues
   roots
   polyval

Sources
~~~~~~~

.. autosummary::
   :toctree: generated

   bits
   prbs
   o150_sequence
   symbols
   maxwell_boltzmann
   text_to_bits
   bits_to_text

Constellations
~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   Constellation
   gray_code
   Dpsk

Error rates in closed form
~~~~~~~~~~~~~~~~~~~~~~~~~~

On scalars or arrays.

.. autosummary::
   :toctree: generated

   theory_ber
   theory_ser
   theory_ser_esn0
   theory_ber_gray
   theory_ber_rayleigh_mrc
   theory_ser_fading
   theory_ber_binary_fading
   theory_ber_noncoherent_binary_fading
   theory_ber_dpsk
   theory_differential_phase_tail
   theory_phase_pdf
   theory_ber_imperfect_csi
   theory_ber_dpsk_jakes

Information rates and capacity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The mutual information of constellations over AWGN or Rayleigh fading, the capacities
and cutoff rates of coded modulation and BICM.

.. autosummary::
   :toctree: generated

   theory_mi
   theory_gmi
   theory_cm_capacity
   theory_bicm_capacity
   theory_cm_cutoff_rate
   theory_bicm_cutoff_rate

Coding and shaping
------------------

Codes encode bits into bits and decode LLRs (positive for a 0) into bits, whole blocks
at a time (``encode``, ``decode``); the algebraic codes also decode one word of hard
decisions (``decode_bits``).

Codes
~~~~~

.. autosummary::
   :toctree: generated

   Crc
   Scrambler
   Interleaver
   ConvolutionalCode
   TurboCode
   LdpcCode
   PolarCode
   ReedSolomonCode
   BchCode
   NrLdpc
   NrPolar
   free_distance
   pack_symbols
   unpack_symbols

Distribution matching
~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   Ccdm

Limits and bounds
~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   theory_shannon_limit_ebn0_db
   theory_biawgn_capacity
   bpsk_noise_variance
   bpsk_llr
   theory_normal_approximation
   theory_rs_wer
   theory_rs_ser
   theory_rs_ber

Waveforms
---------

OFDM
~~~~

The modulator, the resource grid and its pilots, the channel estimation, the
synchronisation and the gain correction of OFDM.

.. autosummary::
   :toctree: generated

   Ofdm
   ResourceGrid
   ofdm_estimate
   ofdm_preamble
   schmidl_cox
   ofdm_synchronize
   ofdm_budget
   ofdm_timing_noise
   Wiener2d
   RobustDesign
   LowRank
   ls_noise_factor
   random_delay_correlation
   gain_limited_correction
   theory_sdr_gain_limited
   theory_sdr_optimum_correction

PAPR
~~~~

.. autosummary::
   :toctree: generated

   PaprReduction
   papr_db
   papr_db_blocks
   ccdf
   theory_papr_ccdf
   clipping_bussgang

Constant-envelope waveforms
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Continuous-phase modulation (CPFSK, MSK, GMSK) and constant-envelope OFDM.

.. autosummary::
   :toctree: generated

   Cpm
   msk_precode
   msk_bits
   theory_msk_psd
   CeOfdm
   ce_ofdm_imp_powers
   ce_ofdm_optimum_gain
   theory_ce_ofdm_ber_optimum
   pm_occupied_bandwidth

Chirp spread spectrum
~~~~~~~~~~~~~~~~~~~~~

The modulation of LoRa and its theory.

.. autosummary::
   :toctree: generated

   Css
   theory_css_ser
   theory_css_ber
   css_cross_correlation
   css_max_cross_correlation
   css_continuous_spectrum
   css_spectral_lines
   css_occupied_bandwidth
   css_interference_pattern
   theory_css_ser_interference

Direct-sequence spread spectrum and CDMA
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Spreading codes and their correlations, the DS-CDMA link with its multiuser receivers
and its rake receiver, the exact error rates and the large-system limits.

.. autosummary::
   :toctree: generated

   Dsss
   m_sequence
   gold_codes
   kasami_codes
   walsh_codes
   barker_code
   periodic_correlation
   aperiodic_correlation
   theory_ber_cdma
   cdma_near_far_resistance
   cdma_sinr_large_system
   cdma_sinr_mmse_large_system
   cdma_spectral_efficiency

Frequency-shift keying
~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   Fsk
   theory_ber_fsk_noncoherent

Frequency-hopping spread spectrum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Noncoherent M-FSK on a hopping pattern, the partial-band noise jammer and the error
rates under it.

.. autosummary::
   :toctree: generated

   Fhss
   partial_band_noise
   theory_ber_fh_partial_band
   fh_worst_case_partial_band

Filtered multicarrier and OTFS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   Fbmc
   oqam_stagger
   oqam_destagger
   Ufmc
   chebyshev_window
   Otfs

MIMO
----

One channel matrix ``(n_rx, n_tx)`` per channel use, or one for all; the received streams are stream-major ``(n_rx, n)`` arrays and the decisions ``(n_tx, n)``.

Detection
~~~~~~~~~

.. autosummary::
   :toctree: generated

   mimo_detect
   mimo_llr
   mimo_estimate

Message passing for large MIMO
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   message_passing
   amp_state_evolution
   amp_thresholds
   oamp_state_evolution

Channel estimation
~~~~~~~~~~~~~~~~~~

Training-based estimation of a flat MIMO channel (Biguesh and Gershman 2006).

.. autosummary::
   :toctree: generated

   MimoTraining
   blue_weights
   blue_combine
   blue_mse

Space-time codes, precoding and capacity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   Ostbc
   eigenmode
   zf_precoder
   water_filling_powers
   mimo_capacity
   theory_ergodic_capacity
   theory_outage_probability
   theory_outage_capacity

Wireless channels
-----------------

Noise and flat fading
~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   awgn
   awgn_ebn0
   Fading
   mimo_channel
   mimo_channels
   exponential_correlation

Multipath
~~~~~~~~~

Tapped and clustered delay lines, delay–Doppler channels.

.. autosummary::
   :toctree: generated

   TdlChannel
   ChannelTaps
   power_delay_profile
   rms_delay_spread
   CdlChannel
   cdl_profile
   cdl_k_factor_db
   path_loss_db
   shadow_fading_std_db
   los_probability
   uma_environment_height
   building_penetration_db
   delay_doppler_paths

Optical
-------

Fibre and amplification
~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   FiberParams
   linear_fiber_channel
   Ssfm
   ManakovPmd
   ManakovSsfm
   Edfa
   raman_profile
   raman_design
   raman_gain
   raman_rin_transfer
   gn_model
   gn_closed_form
   gn_isrs_closed_form
   format_moments
   wdm_grid

Optical devices
~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   laser
   DirectlyModulatedLaser
   Soa
   WidebandSoa
   phase_noise
   clock_offset
   phase_modulator
   mzm
   iqm
   Photodiode
   balanced_photodiode
   hybrid_2x4
   coherent_receiver

Direct detection
~~~~~~~~~~~~~~~~

The closed forms of on–off keying receivers (Agrawal, *Fiber-Optic Communication
Systems*, 3rd ed., 2002, Secs. 4.4–4.6 and 5.4): the Q factor, the sensitivity of p-i-n
and avalanche photodiode receivers, the quantum limit and the power penalties of the
extinction ratio, of the intensity noise, of the timing jitter, of the dispersive
broadening and of the chirp; and the same model for the levels of unipolar M-PAM: the
Q factor of every eye, the symbol and bit error rates, the sensitivity, the levels of an
average power and an extinction ratio, the optical modulation amplitude and the penalty
of the multilevel eye.

.. autosummary::
   :toctree: generated

   DirectDetectionReceiver
   q_factor
   excess_noise_factor
   quantum_limit_photons_per_bit
   quantum_limit_w
   extinction_ratio_penalty_db
   pam_levels_w
   oma_w
   multilevel_penalty_db
   intensity_noise_penalty_db
   timing_jitter_penalty_db
   gaussian_broadening_factor
   broadening_penalty_db
   dispersion_penalty_db
   chirp_penalty_db
   dispersion_limited_length_km
   dispersion_fading_response
   fading_frequency_hz

Optical wireless
~~~~~~~~~~~~~~~~

Indoor visible-light and infrared links (Lambertian emitters, the reflections of a room,
the PIN-FET receiver) and free-space optics (turbulence, pointing errors, fog).

.. autosummary::
   :toctree: generated

   OwcRoom
   OwcIllumination
   OwcImpulseResponse
   lambertian_mode
   owc_direction
   owc_illuminance
   PinFetReceiver
   Fso
   GammaGamma
   PointingError
   rytov_variance
   fog_attenuation_db_per_km

Hardware impairments
--------------------

Amplifiers and predistortion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   pa_rapp
   pa_saleh
   pa_memory_polynomial
   rapp_predistort
   MemoryPolynomialDpd
   amplifier_bussgang
   envelope_series
   distortion_spectrum

Converters
~~~~~~~~~~

.. autosummary::
   :toctree: generated

   adc
   dac
   theory_quantization_mse
   optimal_loading
   theory_sqnr_sine_db
   enob_from_sinad_db
   theory_jitter_snr_db
   zero_order_hold_gain

Receiver DSP
------------

Filters and sampling
~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   pulse_shape
   rrc_spectrum
   rrc_taps
   rc_taps
   fir_filter
   convolve
   upsample
   downsample
   decimate
   resample_fft
   low_pass_fir
   butterworth_lowpass
   bessel_lowpass
   pnorm
   anorm
   freq_shift
   select_channel
   resample_rational
   moving_average
   delay_fft

Carrier recovery
~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   fourth_power_foe
   viterbi_viterbi
   frame_sync
   bps
   ddpll
   derotate
   unwrap

Clock recovery
~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   gardner_ted
   gardner_ted_nyquist
   lagrange_cubic
   gardner_clock_recovery

Equalisation and compensation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   adaptive_equalizer
   dfe
   mlse
   mlse_soft
   linear_mmse_mse
   dfe_mmse_snr
   matched_filter_bound_snr
   cdc
   cd_taps_needed
   cd_fir_taps
   cd_dispersion_factor
   cd_savory_taps
   cd_ls_taps
   cd_ls_error

Sound cards
~~~~~~~~~~~

A complex baseband signal played on an audio carrier and recorded back, and the WAV
files of the samples.

.. autosummary::
   :toctree: generated

   audio_upconvert
   audio_downconvert
   write_wav
   read_wav

Blind estimation
~~~~~~~~~~~~~~~~

Modulation recognition, SNR and symbol rate without a reference.

.. autosummary::
   :toctree: generated

   cumulants
   theory_cumulants
   classify_modulation
   snr_m2m4_db
   snr_crb_nmse
   cyclic_autocorrelation
   estimate_symbol_rate

Metrics and analysis
--------------------

Error rates, SNR and information rates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Estimates from received and transmitted sequences.

.. autosummary::
   :toctree: generated

   ber
   snr_db
   phase_error_std
   fast_ber_calc
   evm
   ber_to_q_db
   level_q_factors
   eye_openings
   monte_carlo_gmi
   monte_carlo_mi
   information_rates
   posterior_rates

Detection
~~~~~~~~~

The ROC curve of a detector from its scores and the closed form of a mean shift in
Gaussian noise (Kay 1998, Vol. II, Ch. 3).

.. autosummary::
   :toctree: generated

   Roc
   theory_pd

Spectrum
~~~~~~~~

.. autosummary::
   :toctree: generated

   psd
   periodogram
   welch
   csd
   coherence
   cosine_window
   cosine_sum
   coherent_gain
   enbw_bins
   aclr_db

Results and plots
~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   Results
   Trace
   compare
   plot

Systems and standards
---------------------

Reference chains of standards (``comnum-systems``) and the physical layer of 5G NR.

DVB-S
~~~~~

.. autosummary::
   :toctree: generated

   Dvbs
   dvb_packets

DVB-S2
~~~~~~

.. autosummary::
   :toctree: generated

   Dvbs2
   dvbs2_bbframe
   dvbs2_bbframe_data
   dvbs2_decode_plheader

DVB-T
~~~~~

.. autosummary::
   :toctree: generated

   Dvbt
   dvbt_channel_gains

CCSDS
~~~~~

The channel coding and synchronization of CCSDS 131.0-B-5 (telemetry).

.. autosummary::
   :toctree: generated

   CcsdsRs
   CcsdsLdpc
   CcsdsTurbo
   CcsdsConvolutional
   ccsds_randomizer
   ccsds_marker
   ccsds_cadu

5G NR
~~~~~

.. autosummary::
   :toctree: generated

   nr_numerology
   nr_ofdm_modulate
   nr_pss
   nr_sss
   nr_detect_cell_id
   nr_ssb_grid
   nr_ssb_indices
   nr_pbch_dmrs
   nr_pdsch_dmrs
   nr_mcs
   nr_tbs
   nr_constellation
   NrTransportBlock
   NrHarqProcess
   NrPdsch

FM broadcasting
~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   fm_modulate
   fm_discriminator
   fm_preemphasis
   fm_deemphasis
   fm_multiplex
   fm_stereo_decode
   rds_group_bits
   rds_differential_encode
   rds_receive

LTE
~~~

.. autosummary::
   :toctree: generated

   lte_frame
   lte_pss
   lte_cell_search
   lte_decode_mib
   zadoff_chu

HDLC framing
~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   hdlc_frame
   hdlc_frames

AIS
~~~

.. autosummary::
   :toctree: generated

   ais_transmit
   ais_receive
   ais_decode
   ais_position_report
   ais_aivdm
   ais_messages
   ais_front_end_rate

Recordings
----------

SigMF recordings of signals, measured or simulated.

.. autosummary::
   :toctree: generated

   read_sigmf
   write_sigmf
