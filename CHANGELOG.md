# Changelog

All notable changes to comnum are documented here, in the format of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the crates share one version
and follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.6.0] — 2026-12-19

### Changed

- **The EDFA is a component** ([ADR 0018](docs/adr/0018-optical-amplifiers-are-components.md)).
  It moves with `ase_density` from `comnum_channel::optical::edfa` to
  `comnum_hardware::optical::edfa`, next to the SOAs; `comnum-channel` depends on
  `comnum-hardware` for the amplifiers of an amplified link. Migration: import
  `comnum_hardware::optical::edfa::{Edfa, ase_density}` (or `comnum::hardware::…`); a
  struct literal of `Edfa` needs the new field `band` or `..Edfa::default()`;
  `Edfa::apply_noiseless` returns a `Result`. The Python class `comnum.Edfa` and the
  block `edfa` keep their names.

- The GAMP receiver of CE-OFDM is 1.7 times faster: the output step evaluates every
  weight of its midpoint rule once instead of twice and reuses its buffers. The estimates
  do not change, to the bit.

### Added

- **The band of the EDFA.** `ErbiumBand` (C, 1530–1565 nm; L, 1565–1625 nm; ITU-T
  G.Sup39), the field `Edfa::band` (C by default), `Edfa::check` and
  `Edfa::check_band`, `FiberParams::check_edfa_band` and `Amplification::check`; the
  parameter `band` of `comnum.Edfa` and of the block `edfa`. A carrier outside the band
  of the amplifier is refused with `Error::Config` (`ValueError` in Python): by
  `Edfa::apply`, by an amplified link before its first span (the line EDFAs take the
  band of the carrier), by the GN model where an EDFA restores the spans, and by the
  block `edfa` when the specification is built. Before, an EDFA amplified a carrier at
  1310 nm or 850 nm as at 1550 nm. Links in the C and L bands give the same samples as
  before, to the bit.
- dspnum 0.1.2: `comnum_math::sparse`, the LASSO (ISTA, FISTA with adaptive restart,
  coordinate descent, ADMM, the LARS path) and orthogonal matching pursuit, tested against
  scikit-learn, and `comnum_math::ils`, integer least squares on a finite real alphabet
  (SIC, the Schnorr–Euchner sphere decoder with a node cap, K-best), re-exported from
  `dspnum-math`. No result changes.

## [0.5.0] — 2026-12-18

### Changed

- The foundation moves to dspnum, a repository of its own ([com-rs/dspnum](https://github.com/com-rs/dspnum)) with the history
  of every file: `dspnum-core`, `dspnum-math`, `dspnum-signal` (ADR 0017). The paths are
  kept (comnum re-exports every moved module and function), no result changes.
- dspnum 0.1.1 at least: an FFT gives the same bits whatever lengths the thread planned
  before (on x86 the AVX planner of `rustfft` built a length on the transforms it already
  held). Results on aarch64 do not change.

### Added

- `comnum_hardware::optical::Soa`: a semiconductor optical amplifier, the lumped gain
  dynamics of Agrawal & Olsson 1989 with the internal loss of Ó Dúill & Barry 2015
  (Opt. Commun. 334, eqs. (7), (9)) and its chirp $-\alpha_{H} h/2$, integrated by RK4
  between the samples (`amplify`, `apply`, `apply_polarisations` for one gain driven by
  the power of both polarisations, `integrated_gain`); the static gain curves
  (`steady_state_gain`, `gain_at_output_power`, Hafermann 2026, JLT 44(6), eqs. (26)–(30))
  and the Gaussian noise model of its nonlinear distortion (`nonlinear_nsr`, eq. (14)).
  No ASE yet. In Python `comnum.Soa`; in the specifications the `soa` block (optical
  channel, parameters `gain_db`, `p_sat_dbm`, `carrier_lifetime_s`,
  `linewidth_enhancement`, `internal_loss_db`). Checked by unit tests: eq. (26) to
  $10^{-12}$, the small-signal low-pass of eq. (40) within 0.2 %, four sections equal to
  one without internal loss, one section within 1.0 dB of forty at 0 dBm with the loss
  (Table I of Ó Dúill & Barry), the GN lines of Hafermann's Fig. 6 within 0.1 dB.
  Existing results are unchanged.
- `comnum_hardware::optical::WidebandSoa`: the classical segmented SOA of Morel &
  Sharaiha 2009 (IEEE J. Quantum Electron. 45(2), eqs. (19)–(52), Table I): a
  carrier-density rate equation in each section ($A N + B N^{2} + C N^{3}$, stimulated
  recombination of the signals and of the ASE pseudo-modes), the material gain polynomial
  of Leuthold et al. 2000 in $N$ and $\lambda$, confinement and losses linear in $N$ and
  $\lambda$, gain compression by carrier heating and spectral hole burning, and the gain
  slope and curvature acting on each envelope (eq. (36)); several signals at their own
  wavelengths share the carriers (`apply_signals`, `amplify`, `steady_state`). The defaults
  are Table I with the Auger coefficient $9.754\times 10^{-41}$ m⁶/s: the printed
  $10^{-39}$ leaves −36 dB of gain at 150 mA, $10^{-41}$ gives 18.0 dB at 1570 nm (≈ 17.7 dB
  read off Fig. 11) and a peak at 1542 nm. Departures stated in the documentation: uniform
  current, retarded time, ASE transport frozen at the starting state (`SoaStart`), phase
  through $\alpha_{H}$ (the index parameters of eq. (43) are not published). `SoaMaterial`
  holds the parameters by name. In Python `comnum.WidebandSoa`; in the specifications the
  `wideband_soa` block (`current_ma`, `wavelength_nm`, `sections`, `ase_modes`,
  `linewidth_enhancement`, `gain_dispersion`, `start`). Checked by unit tests (Leuthold's
  polynomial, the dark steady state, the time model against the steady state to $10^{-9}$, a
  detuned tone within 0.02 dB of the static gain of its wavelength); first comparison with
  Figs. 11–12 at 128 sections: output pulse peaks 0.046–0.069 W against 0.043–0.071 W read.
  Existing results are unchanged.
- The documentation is Python first: the README, the home page and *Getting started*
  open with a script of twenty lines that draws the bit error rate of QPSK, 16-QAM and
  64-QAM against the closed forms (`docs/python/chains/plot_00_first_curve.py`, copied
  into the README by `tools/highlights.py`, its figure drawn by
  `tools/readme_figures.py`). A new gallery, *Along the chain*
  (`docs/python/chains/`), writes every specification of `specs/tutorial/` as a Python
  script of comnum's functions, the signal drawn after every step; each draws the
  random stream of the first trial of its specification and finds the same errors,
  which its last section asserts (the tests run every script). The YAML and the
  playground become the second path, "the same chain, declared": every tutorial
  specification, and the examples of `specs/` that a gallery page shows, name their
  script in a `# Python:` comment, which the playground turns into a **Python** button.
  The comments of `specs/tutorial/03_mimo.yaml` (zf 0.057, zf_sic 0.0045) and
  `05_constellations.yaml` (267 errors for 64-QAM) now quote the numbers the runner
  gives.
- `comnum.awgn(..., power=)`: the power the SNR refers to, as `awgn_ebn0` already
  took it, so that a script draws the noise of the `awgn` block (which refers to the
  expected power of the signal) sample for sample. Without it, the measured power, as
  before.

### Fixed

- The noise blocks keep the nominal power of the samples only while the samples are
  unchanged to the bit: their fingerprint is now a hash of the bits of every sample, no
  longer their energy compared bit for bit. A rotation (`cfo`, `phase_noise`) keeps the
  energy to within an ulp, so that whether the block measured the power or kept the
  nominal one depended on the `cos` and `sin` of the system: the carrier synchronisation
  tutorial drew a 0.33 % weaker noise on Linux and Windows than on macOS (EVM 6.86e-3
  against 6.89e-3), and its Python script no longer matched its specification there.

## [0.4.0] — 2026-12-16

### Added

- `comnum_math::linalg::eigenvalues`: the eigenvalues of a general complex matrix, by the
  Householder reduction to the Hessenberg form and the shifted QR iteration (Wilkinson
  shift, exceptional shift), Golub & Van Loan 2013, Secs. 7.4–7.5.
- `comnum_math::polynomial`: `evaluate` (Horner, complex coefficients) and
  `complex_roots`, the eigenvalues of the companion matrix (the method of `numpy.roots`,
  Edelman & Murakami 1995), coefficients lowest power first; the real Durand–Kerner
  `roots` of the Bessel filter is unchanged.
- `comnum_math::stats`: `quantile` and `quantiles` (Hyndman & Fan 1996, definition 7,
  NumPy's default) and `Line`, the least-squares line of a set of points.
- `comnum_dsp::window`: `cosine_sum`, the `Window` enum (rectangular, Hann, Hamming,
  Blackman, Blackman–Harris, flat top) with its periodic and symmetric forms and its
  names, `coherent_gain` and `enbw_bins` (Harris 1978, Table 1).
- `comnum_dsp::spectrum`: the options of Welch's method, `Welch` (window taps, hop,
  `Detrend` none/mean/linear, `Sides` two/one), the cross-spectral density `csd` and the
  magnitude-squared coherence `coherence` (Carter 1987).
- `comnum_metrics::detection`: the ROC curve of the scores of a detector (`Roc`: the
  probability of detection at a false alarm rate, the threshold, the area) and
  `theory_pd`, $Q(Q^{-1}(P_{FA}) - d)$ for a Gaussian mean shift (Kay 1998, Ch. 3).
- `comnum_hardware::optical::Photodiode::of_nep`: the photodiode of a data sheet, its
  load set by its noise-equivalent power, $R_{L} = 4kT/(R\,\mathrm{NEP})^{2}$.
- Python: `welch(x, fs=, window=, n=, hop=, detrend=, sides=)` (a window name or its
  taps), `csd`, `coherence`, `cosine_window`, `cosine_sum`, `coherent_gain`, `enbw_bins`,
  `quantile`, `quantiles`, `Line`, `eigenvalues`, `roots` (lowest power first, complex),
  `polyval`, `Roc`, `theory_pd` and `Photodiode.of_nep`; the same values as SciPy and
  NumPy to $10^{-15}$ (`tests/oracle/test_scipy_welch.py`, `tests/test_numerics.py`).
- The blocks of the registry state their model: `BlockInfo::model`, the equation a
  block applies and its symbols (LaTeX), given with `model` in `builtin!` and
  `block_info!`, printed by `comnum blocks`, exported as `model` by `comnum.spec_blocks()`
  and rendered as mathematics in the docstrings of `comnum.blocks` (`tools/gen_blocks.py`).
  Every hardware impairment, wireless and optical channel has one (`awgn`, `awgn_ebn0`,
  `phase_noise`, `cfo`, `clock_offset`, `fir`, `rx_iq`, `tx_iq`, `adc`, `dac`,
  `rayleigh`, `flat_fading`, `tdl`, `cdl`, `fiber`, `ssfm`, `edfa`, `manakov`, `pmd`),
  as do the receiver stages and waveform blocks with a closed form (`pulse_shape`,
  `normalize`, `resample`, `matched_filter`, `decimate`, `gardner`, `adaptive_equalizer`,
  `dfe`, `mlse`, `foe`, `bps`, `viterbi`, `ddpll`, `cdc`, `dbp`, `mimo_tx`).
- `comnum.plot.link` takes `amplification` (`"edfa"`, `"ideal"`, `"none"`, as
  `comnum.Ssfm`): a link without amplifier is drawn without one.
- The reference tools on the figures of two tutorials, from their recorded outputs with
  the computation time of the tool and of comnum on the same machine (the gallery never
  runs the tools; `tests/oracle/__init__.py`: `timed`, `cpu_name`; `_gallery_utils`:
  `recorded`, `recorded_provenance`). *Distributed Raman amplification* draws GNPy 3.0.1
  on its three links, with comnum's coupling matrix (`tests/oracle/test_gnpy_oracle.py`,
  `comnum_coupling`, the fixtures `raman_tutorial_*`): the Bromage profiles within
  0.014 dB at 10 m Euler steps, the Kidorf gains within 0.05 dB and spontaneous noise
  within 0.04 dB at 25 m, and the depleted DCF module of Islam, where GNPy's undamped
  iteration stops converging above 350 mW of pump (its output below the input up to
  750 mW, not a number beyond); comnum solves the links 16 to 200 times faster (Apple
  M6). *The split-step Fourier method* draws OptiCommPy 0.11.0 on its lossy 80 km link
  (`tests/oracle/test_oracle.py`, the fixture `ssfm_tutorial_lossy_80km`): the same
  fields to $10^{-13}$ of the peak at every step, comnum in about 40 % of its time. The
  data of the Kidorf design moved to `_gallery_utils` (`KIDORF_*`, `kidorf_*`), shared
  by the tutorial and the oracle test.
- The pump-to-signal RIN transfer of a Raman amplifier,
  `comnum_channel::optical::raman::RinTransfer` (`rin.rs`) and `comnum.raman_rin_transfer`:
  the frequency response from the pump intensity noise to the signal intensity noise of
  a co- or counter-pumped fibre with one undepleted pump, from the on-off gain, the pump
  loss, the length and the delay per kilometre between the two waves (the walk-off of
  dispersion and its slope for a co-pump, `walk_off_s_km`; twice the group delay for a
  counter-pump, `counter_delay_s_km`), with its limits: $20 \log_{10} \ln G$ at zero
  frequency, the corner frequency $\alpha_p/(2\pi\tau)$ of a long fibre and the dips
  of a short one. After Fludger, Handerek & Mears 2001 (whose text was not reachable:
  the equations are derived from the power equations and the card is `unverified`),
  checked against Bromage 2004, Sec. V-E and Fig. 16: 7.24 dB plateau, 936 Hz
  counter-pumped and 40.7 MHz co-pumped corners for 100 km of NZDF (1 kHz and 40 MHz in
  the text). The optical guide ("Pump-to-signal RIN transfer") states the model.
- The lumped Raman module against a published discrete amplifier: the 6 km IDF stage of
  Iqbal et al. (*Proc. ICTON*, 2017, Figs. 2(a) and 3; four backward pumps of Table 2,
  15 channels of −10 dBm over 1530–1600 nm), `validation/cards/iqbal2017_fig3.yaml`: the
  net gain within 1.05 dB (11.1 dB on average against about 10.8), the noise figure within
  0.1 dB from 1530 to 1560 nm and 0.41 dB at 1600 nm, the output OSNR in 1 nm within
  0.43 dB, the SPM phase within 0.0018 rad, with the silica gain shape scaled to the
  Table 1 peak (the paper gives one number per fibre: a flat spectrum at that value
  gives 17 to 18 dB of gain).
- The Raman metrics in the vocabulary of ITU-T G.665 (11/2025), *Generic characteristics
  of Raman amplifiers and Raman amplified subsystems*, with the clause of each in the
  rustdoc, in `comnum.raman_profile` and in the optical guide ("The metrics in the words
  of ITU-T G.665"): `RamanProfile::on_off_gain_g665_db` and
  `effective_noise_figure_g665_db`, the on-off gain as the standard measures it at its
  gain measurement point (clause 6.3, the output power with the pumps on over the output
  power with the pumps off, from a second solution of the span without pumps,
  `Raman::pumps_off`, which keeps the inter-channel Raman tilt of a WDM comb) and the
  effective noise figure of clause 3.2.5.3 with that gain; `RamanProfile::mpi_db`, the
  multipath interference of clause 3.2.5.1 in dB (the double Rayleigh crosstalk that its
  Appendix I measures). `comnum.raman_profile` returns `on_off_gain_g665_db`,
  `effective_noise_figure_g665_db` and `mpi_db`. Nothing is renamed: `on_off_gain_db`
  stays the on-off gain of Bromage 2004, eq. (5), against the loss of the fibre alone
  (equal to the standard's for one channel or without ISRS), `net_gain_db` the gain
  between the two ends of the fibre (the standard's net gain, clause 3.2.3.2, for a
  lossless pump unit) and `effective_noise_figure_db` Bromage's eq. (12), which is the
  effective noise figure of the standard with that on-off gain; `noise_figure_db`, the
  noise figure of the span itself, has no counterpart in the standard, and a lumped
  module is its discrete Raman amplifier (Figure 6), whose gain is the net gain.
- The lumped (discrete) Raman amplifier, `comnum_channel::optical::raman::LumpedRaman`
  and the variant `Amplification::Raman` of the amplification after every span: a short
  pumped fibre module (its own `FiberParams`, its `Raman` pumps and gain, an optional
  EDFA `edfa_nf_db` for the hybrid Raman/EDFA module). `Ssfm`, `ManakovSsfm` and
  `ManakovPmd` propagate the field through the module with the same engine as the spans
  (its loss replaced by the power profile of its pumps, its dispersion, its Kerr effect),
  add its spontaneous Raman noise and double Rayleigh backscattering, then the EDFA
  restores every frequency to its launch power; `GnModel::lumped` counts the module's
  gain and noise in the ASE of every span (the module linear, with its EDFA). The
  `amplification` key of the `ssfm` and `manakov` blocks and of the `gn_snr_db` theory,
  and the `amplification` argument of `comnum.Ssfm`, `comnum.ManakovSsfm` and
  `comnum.gn_model`, take the mapping `{raman: {span_km, alpha_db_km, …, raman: {pumps,
  gain, …}, edfa_nf_db, step_km}}` besides the names. Checked against Bromage 2004, eq.
  (3) (the 5 km DCF module at 250 mW: 9.9 dB of net gain, the paper's 10 dB, within
  1e-3 dB of the closed form), Islam 2002, Fig. 3(a) (20 mW of signal in 5.64 km of DCF:
  310 and 630 mW of output at 0.6 and 1.0 W of pump, within 6 %), the linear fibre of an
  unpumped module (1e-12), the noise of a hybrid module on a silent field (3 %) and the
  GN model of a module whose gain restores the span loss against the EDFA link of the
  module's noise figure (0.01 dB). The user guide ("Lumped Raman amplifiers") states the
  model and cites the references (Headley & Agrawal 2005, ch. 4; Emori et al. 1998;
  Lewis et al. 2000; Hansen et al. 1998; Iqbal et al. 2019).
- The gallery tutorial `plot_13_raman_model_and_solver`, distributed Raman amplification
  from the equations to the metrics: the coupled power equations and their assumptions,
  the closed form of the undepleted pump (Bromage 2004, eqs. (3)–(5), its SLA and DCF
  examples reproduced within 0.03 dB), the relaxation algorithm written in twenty lines
  of numpy and checked against `comnum.raman_profile`, the depletion of the pump (Islam
  2002, Fig. 3), the span loss, net gain, on-off gain, noise figure and effective noise
  figure of a counter-pumped span (Bromage 2004, Figs. 7–8), then the eight counter-pumps
  over 100 nm of Kidorf et al. 1999 (Figs. 1–5: the pump-to-pump transfer, the gain
  ripple of the even and optimised designs, the optical SNR) and the pump powers that
  `comnum.raman_design` finds for a transparent span. The optical guide links it.
- The schematic of an optical link from its parameters, `comnum.plot.link`: the
  channels, every span with its length and loss, the Raman pumps launched through their
  couplers (co-propagating at the input, counter-propagating at the output), the EDFA
  after each span, the way the Raman gain is set. The documentation shows a system
  before its results: diagrams of the chains and of the data flows (`sphinxcontrib-mermaid`
  in the docs group, `.. mermaid::` in the guide and in the gallery) open the Raman
  amplification and Raman gain tutorials, the DVB-S2 and 5G NR pages and the Raman
  section of the optical guide; the rule is in `docs/ARCHITECTURE.md`, "Diagrams".
- The Raman response-function models of silica as gain spectra
  (`comnum_channel::optical::raman::RamanResponse`, `RamanGain::model`): `BlowWood` (one
  damped oscillator, Blow & Wood, *IEEE J. Quantum Electron.* 25(12), 1989), `LinAgrawal`
  (plus the boson peak, Lin & Agrawal, *Opt. Lett.* 31(21), 2006) and
  `HollenbeckCantrell` (thirteen vibrational modes, Hollenbeck & Cantrell, *J. Opt. Soc.
  Am. B* 19(12), 2002, Table 1), through `RamanGain::from_response`, the imaginary part
  of the Fourier transform of any response $h_R(t)$ on a grid of 0.1 THz, scaled to a
  given peak (the shape of each model computed once per process); and
  `RamanGain::linear`, the slope of the ISRS closed forms (Semrau, Killey & Bayvel 2018)
  up to 14 THz, which the Semrau 2018 tests now call. The `gain` mapping of `raman`
  takes `model` and `peak_m_w`, or `slope_w_km_thz`, in place of the table (the table and
  `reference_thz` unchanged), in the specifications and in Python, and `comnum.raman_gain` returns the
  spectrum of any mapping. The user guide ("Setting the Raman gain") and the gallery
  example `plot_12_raman_gain_models` compare the measurement, the three models and the
  two straight lines of the closed forms on a pumped span (within 0.5 dB over the C band,
  up to 3.4 dB at its edge on the fall at 15 THz) and on an unpumped C+L comb (a tilt of
  2.56 dB measured, 1.91 with one oscillator, 2.39 with the boson peak). Checked against
  the Lorentzian of Blow & Wood in closed form (2e-3 of the peak) and the table of
  standard single-mode fibre: rms errors relative to the peak of 9, 3 and 3 % over 0–10
  THz and 13, 13 and 4 % over 0–42 THz. No change of the results.
- The closed forms of unipolar M-PAM on the direct-detection receiver of Agrawal's
  Gaussian model (`comnum_hardware::optical::direct_detection`): `pam_levels_w` (the
  levels of an average power and an extinction ratio), `oma_w` (the optical modulation
  amplitude, `OMA_outer` of IEEE 802.3), `multilevel_penalty_db` (10 log10(M − 1) of the
  thermal-noise limit), and on `DirectDetectionReceiver` the Q factor of every eye
  (`eye_q_factors`), the symbol and bit error rates of the adjacent-level errors
  (`ser_pam`, `ber_pam`) and the sensitivity of M levels by bisection
  (`sensitivity_pam_w`, `sensitivity_pam_dbm`); the same names in Python. Checked against
  the on–off keying case (M = 2 reproduces eq. (4.5.17) and the BER of the Q factor to
  1e-9), the thermal limit (4.77 dB for 4-PAM at the same symbol rate, 3.27 dB at the
  same bit rate, the extinction-ratio penalty of on–off keying) and a simulated 4-PAM
  `Photodiode` (the SER of its eyes within the sampling error). The sensitivity curves of
  Walklin & Conradi, *J. Lightw. Technol.* 17(11), 1999, are not compared (status next).
  No change of the results.
- The Manakov-PMD channel validated on Bütler, Häger, Pfister, Liga & Alvarado, *J.
  Lightw. Technol.* 39(4), 2021, Fig. 8 (`validation/tests/fiber/butler2021.rs`, the card
  `butler2021_fig8`): 32 GBd over 10 × 100 km with 1000 PMD sections of 0.1 km per span,
  the dual-polarisation DBP of the PMD-free link within 0.12 dB of the figure, the DBP
  followed by the ideal lumped PMD equaliser within 0.16 dB up to 8 dBm (the 2.5 dB the
  PMD costs an unaware DBP), the exact inverse of the sections within 0.08 dB of the
  PMD-free DBP. No change of the results.
- The receivers of an intensity-modulated PAM link, for the short-reach IM-DD chains:
  - `comnum_math::viterbi`, the Viterbi algorithm over any finite-state machine
    (add–compare–select, trace-back) and the soft-output Viterbi algorithm of Hagenauer &
    Hoeher (1989), the kernel that `comnum_fec::conv::viterbi` (unchanged results) and
    the new `comnum_fec::conv::sova` now call; in Python `ConvolutionalCode.soft_decode`;
  - `comnum_dsp::equalizer::dfe::Dfe`, the decision-feedback equaliser (LMS, NLMS or
    sign-error, a training block then decision-directed), and
    `comnum_dsp::equalizer::mlse::Mlse`, maximum-likelihood sequence estimation over a
    known symbol-spaced channel (Forney 1972) with its soft outputs; the bounds
    `comnum_dsp::equalizer::theory` (the linear MMSE floor and the MMSE-DFE SNR of
    Proakis & Salehi Secs. 9.4–9.5 and Salz 1973, the matched-filter bound); the blocks
    `dfe` and `mlse`; in Python `dfe`, `mlse`, `mlse_soft`, `linear_mmse_mse`, `dfe_mmse_snr`,
    `matched_filter_bound_snr`;
  - `comnum_hardware::optical::DirectlyModulatedLaser`, the field of a power waveform
    with its transient and adiabatic chirp (Agrawal 2002, eqs. (3.5.16), (3.5.25); Koch
    & Bowers 1984) in the convention of the fibre models, a Gaussian pulse giving the
    chirped Gaussian of C = −β_c; the avalanche gain and ionisation ratio of `Photodiode`
    (eq. (4.4.17); 1 and 0 by default, no existing result changes); `beta3_s3_km` in
    `comnum_dsp::compensation::cd::Dispersion` (0 in the kept free functions);
  - `comnum_hardware::optical::direct_detection::{dispersion_fading_response, fading_frequency_hz}`,
    the small-signal response of the chirped, dispersive IM-DD link and its fading
    frequencies (Wang & Petermann 1992; Devaux, Sorel & Kerdiles 1993), in Python too;
    the simulated chain follows them within 0.1 % (card `wang1992_small_signal`);
  - `comnum_dsp::equalizer::mlse::Mlse::{from_table, fit, expected, min_distance}`, the
    detector of a channel given or measured as a table of noiseless samples per pattern
    (the photocurrent of a dispersed intensity modulation is not linear in the bits) and
    the minimum distance of its sliding-window decision, the worst-case eye of
    Winters & Gitlin (1990, eq. (17)); `comnum_metrics::eye::eye_openings`, the
    worst-case eye opening between adjacent levels (eq. (7)), in Python too; their
    Fig. 8 (the eye penalty of the linear equaliser, the DFE and the MLSE against the
    chromatic dispersion of an 8 Gb/s link) reproduced within 0.7 dB up to 200 km with
    the distance axis calibrated on the unequalised curve (card `winters1990_fig8`);
  - the third-order dispersion of `linear_fiber_channel` validated against Agrawal 2002,
    eq. (2.4.22) (card `agrawal2002_eq2_4_22`, CI); `FiberParams.beta3_s3_km` and
    `.slope_ps_nm2_km` readable in Python;
  - `comnum_dsp::filter::Iir::bessel`, the Bessel (Thomson) low-pass IIR filter (the
    poles of the reverse Bessel polynomial, `comnum_math::polynomial::roots`, the
    Durand–Kerner iteration), in Python `bessel_lowpass`; `Mlse::detect_with`, the
    detector with any branch metric, and `Mlse::chi_square_metric`, the closed-form
    metric of Foggi et al. (2006, eq. (12)) for the samples of a square-law receiver
    with optical amplifier noise; their Fig. 6 (the amplified OOK receiver at DGD = 0)
    reproduced within 0.3 dB (card `foggi2006_fig6`, CI);
  - `comnum_metrics::eye::{level_statistics, level_q_factors}`, the Q factor of every eye
    of a sampled multilevel signal; in Python `level_q_factors`;
  - the gallery example `optical/plot_11_imdd_pam4_link.py` (PAM4 at 25 GBd from a
    chirped laser over dispersive fibre: FFE, DFE, MLSE; the SOVA reliabilities of on–off
    keying into the (133, 171) decoder).
- `comnum_hardware::optical::direct_detection`, the closed forms of on–off keying
  receivers after Agrawal, *Fiber-Optic Communication Systems*, 3rd ed., 2002,
  Secs. 2.4.2–2.4.3, 4.4–4.6 and 5.4: the Q factor, `DirectDetectionReceiver` (p-i-n or
  avalanche photodiode: shot and thermal noise, the sensitivity as the exact inverse of
  the Q factor, eq. (4.5.17), the optimum avalanche gain, eq. (4.5.19)), the quantum
  limit, the penalties of the extinction ratio, of the intensity noise, of the timing
  jitter, of the dispersive broadening and of the chirp (eqs. (4.6.4), (4.6.11),
  (4.6.20), (5.4.4), (5.4.14)), the r.m.s. broadening factor of a chirped Gaussian pulse
  with its β₃ term (eq. (2.4.22)) and the dispersion-limited length; in Python
  `DirectDetectionReceiver`, `q_factor`, `excess_noise_factor`,
  `quantum_limit_photons_per_bit`, `quantum_limit_w`, `extinction_ratio_penalty_db`,
  `intensity_noise_penalty_db`, `timing_jitter_penalty_db`, `gaussian_broadening_factor`,
  `broadening_penalty_db`, `dispersion_penalty_db`, `chirp_penalty_db`,
  `dispersion_limited_length_km` and `qfuncinv`; the gallery example
  `optical/plot_10_direct_detection.py`. Validated at the numbers of the text (cards
  `agrawal2002_*`: the sensitivities of Secs. 4.5.2–4.5.3, the penalties of Figs.
  4.20–4.22, 5.7 and 5.11, within the digits printed); the thresholds the text gives for
  Fig. 5.11 at C = 0 are not those of its eq. (5.4.14).
- The power maps of the four bidirectional designs of Soltani et al. (*J. Lightw.
  Technol.* 40(12), 2022, Table III) against GNPy 3.0.1, recorded: the 48 waves every
  kilometre of the 80 km within 9e-7 dB of GNPy's Euler steps extrapolated to a zero
  step, with the coupling of comnum in GNPy. GNPy as shipped is 1.9 to 2.2 dB above the
  readings of Fig. 5 on average, comnum 0.2 to 0.4 dB: the remaining gap to the figure is
  the coupling the paper used, not the solver.
- The ISRS power profiles of `Raman::solve` against the closed form of Semrau & Bayvel
  (*J. Lightw. Technol.* 36(14), 2018, eq. (8), after Zirngibl 1998) at every node of a
  100 km span and every channel of a 10 THz band: equal to 1.3e-8 dB when the depletion
  ratio f_j/f_i is 1, the gap falling as 1/f_c; in the C band the ratio, which eq. (8)
  leaves out, accounts for 0.03 dB at 19 dBm and 0.13 dB at 25 dBm.
- Differential comparisons with Sionna 2.2 and OptiCommPy 0.11 on recorded inputs, 4
  new validation cards:
  - the exact and max-log LLRs of `Constellation.llr` against Sionna's `Demapper`
    (4- to 256-QAM, 8-PSK, 4-PAM, three noise variances) to 2.2e-15 relative (card
    `sionna_llr`);
  - the decisions of `mimo_detect` against Sionna's detectors on 400 vectors, 2 × 4 to
    8 × 8: MMSE, ZF, ML, the sphere decoder and K-best with 16 paths identical; with 4
    paths the K-best searches differ on 15 vectors, Sionna ordering the columns of the
    channel by norm before its QR decomposition, and comnum's is the ML decision on 390
    against 386 (card `sionna_mimo_detection`);
  - the belief-propagation decoding of `NrLdpc` against `LDPC5GDecoder` (sum-product
    and min-sum, flooding and layered, 20 iterations) on 480 noisy blocks: the same
    decoded bits, failed blocks included, but for layered min-sum, which in the blocks
    both fail is chaotic (a relative change of 1e-12 of the LLRs changes comnum's own
    word) (card `sionna_ldpc_decoding`);
  - 160 cases drawn at random with the edges (1024-QAM, 64-PSK, the singular samples of
    the RRC, a roll-off of 1, filters longer than the signal) against OptiCommPy's
    theoryBER, pulseShape, firFilter, lowPassFIR, Gray modulation and EVM: the same
    outputs; below 1e-9 OptiCommPy's theoryBER cancels (its Qfunc computes 0.5 - 0.5
    erf) and returns 0 in 17 of 60 cases, where comnum keeps the exact value (card
    `opticommpy_grid`).
- Comparisons with reference tools and with Fig. 4 of Alamouti (1998) for the four
  modules that had none, recorded as fixtures of `tests/oracle/` and as 11 validation
  cards; the maturity table goes from 71 modules at level A, 6 at B and 2 at C to 75 at
  A and 4 at B:
  - the spectral metrics against SciPy 1.18: `psd` and `periodogram` against
    `scipy.signal.welch` (48 densities, segments of 64 to 1000 samples, odd ones
    included) to 2e-15 of the largest bin, `aclr_db` on its densities to 1e-14 dB,
    `ccdf` against `scipy.stats.ecdf` to 6e-17 (cards `scipy_psd`, `scipy_periodogram`,
    `scipy_aclr`, `scipy_ccdf`);
  - the Gold sequence of TS 38.211 Sec. 5.2.1 against py3gpp's `nrPRBS` (eight values of
    c_init, 20 000 bits), the scrambling of the PDSCH and PUSCH codewords against
    Sionna's `TB5GScrambler`, the 188 QPP interleavers of TS 36.212 Table 5.1.3-3 and the
    row-column interleaver against Sionna 2.2, all bit for bit (cards `py3gpp_nr_prbs`,
    `sionna_tb_scrambling`, `sionna_lte_interleaver`, `sionna_row_column_interleaver`);
  - orthogonal FSK against liquid-dsp 1.8.3 (MIT, loaded with `ctypes` to record):
    the waveforms of `fskmod` to 7e-5 (its float32 oscillator), the 1000 decisions of
    `fskdem` in noise the same (cards `liquid_fsk_waveform`, `liquid_fsk_decisions`);
  - the Alamouti scheme against Fig. 4 of the paper, six points read on the curves of
    one and two receive antennas from 10^-2.5 to 10^-5.5, within a factor 1.09 (card
    `alamouti1998_fig4`, `validation/tests/mimo/alamouti1998.rs`).
  `Interleaver.from_name("lte", k)` is bound in Python. A card may run a method on an
  object built by its constructor (`comnum.Scrambler.sequence` with the input `self`)
  or a static method, and take an input from a recording (`{oracle: ..., path: ...}`).
- The docstrings of the Python package state the model of each function and class as
  a displayed equation (267 blocks in the bindings, 48 before), with its
  conventions (normalisation, sign of the exponent, units), so that a reader can check
  that the function computes what they are looking for. The equations are those of the
  rustdoc of the Rust item called; the summary lines are sentences in words. The
  split-step solvers (`Ssfm`, its back-propagation, `ManakovSsfm`) and the Raman
  functions (`raman_profile`, `raman_design`) explain their equations term by term: the
  operators and the symmetric step, the spectrum of the linear step, the three
  nonlinear phases, the logarithmic steps, the gain efficiencies, the boundary
  conditions, the gains and the noise. The stray first line of the docstring of
  `zadoff_chu` is removed.
- The docstrings of the Python package cite their sources as NumPy does: a marker
  `[1]_` where the paper, book or standard is used, with its equation, table or section
  beside it, and a `References:` section of full entries (220 classes and functions,
  309 entries), copied from the `# References` of the rustdoc and of
  `references/README.md`. The prose citations ("Bosco et al. 2000") of the classes and
  functions became markers; methods keep theirs, being rendered on the page of their
  class. Sphinx makes the labels unique per object, so that a module page that shows
  several docstrings (`comnum.sim`) keeps its links, and keeps the initials of an
  entry ("G. P. Agrawal"). `docs/ARCHITECTURE.md` states the convention.
- The top bar of the Python documentation has seven entries and the playground, none
  under "More": Getting started, Learn (a new page leading to the course and the
  tutorials), User guide, Examples, Validation (with the maturity, the comparisons and
  the classical performance under it), Why comnum (with the benchmarks) and the API
  reference. The addresses of the pages are unchanged.
- The API reference of the Python package has two parts: the functions and objects,
  which take and return NumPy arrays, by theme; and the blocks and chains, with a page
  per block of `comnum.blocks`, grouped by role in the link. Every block of the registry
  declares its role (`comnum_spec::blocks::Role`: source, coding, waveform, wireless or
  optical channel, hardware, receiver, analysis, system), given by `comnum.spec_blocks`
  and the JSON description of the blocks and held by the `role` attribute of the classes;
  `block_info!` takes an optional `role`, a block of another crate without one is
  listed among the other blocks.
- Documentation: a section **Learn the basics**, a short course in digital
  communications written as programs (`docs/python/basics/`): a quickstart, bits and
  symbols, the noisy channel, decisions and error rates, pulse shaping and the matched
  filter, synchronisation, multipath and equalisation; each chapter ends on a
  comparison with the theory. `comnum.frame_sync` (the delay and the rotation of a
  received stream against known symbols, `comnum_dsp::sync::frame::frame_sync`) is
  now in the Python package, and `Constellation::min_distance` (`Constellation.min_distance`
  in Python) gives the minimum distance between two points. `comnum.power` (the mean power of a signal), `comnum.amp2db` and `comnum.db2amp` are new in Python. The chapters, the
  tutorials and the gallery use the functions of the package where one exists
  (`awgn`, `awgn_ebn0`, `ber`, `evm`, `power`, `pnorm`, `psd`, `freq_shift`, `convolve`,
  `lin2db`, `amp2db`, `Fading.gains`, `Rng` in place of NumPy's generator).
  The formulas of the docstrings of the Python package are LaTeX (`:math:` roles and
  `.. math::` blocks), rendered by MathJax in the Sphinx documentation.
- A sound card as a channel, to send a signal through a loudspeaker and a microphone:
  - `comnum_dsp::audio`: `upconvert` (a complex baseband signal resampled to the audio
    rate on a carrier, a real signal) and `downconvert` (a recording back to baseband),
    `wav_encode` (mono 16-bit PCM) and `wav_decode` (PCM of 8 to 32 bits, IEEE floats,
    every channel).
  - `comnum_waveform::fsk::Fsk`: orthogonal $M$-FSK with a continuous phase and a
    noncoherent receiver at any number of samples per symbol, with `timing`, the start
    of the symbols in a recording.
  - `comnum_math::bits::text_to_bits` and `bits_to_text` (UTF-8, most significant bit
    first, a byte in error becoming U+FFFD).
  - Python: `comnum.audio_upconvert`, `audio_downconvert`, `write_wav`, `read_wav`,
    `Fsk`, `theory_ber_fsk_noncoherent`, `text_to_bits`, `bits_to_text`, and the HDLC
    framing `hdlc_frame`, `hdlc_frames`; the gallery tutorial
    `receiver/plot_05_acoustic_modem.py` sends a text through a simulated room.
  - Specifications: the blocks `text_source` (a text as the bits of an HDLC frame, or
    bare, mapped to a constellation), `fsk_tx` and `fsk_rx`;
    `specs/tutorial/13_text_fsk.yaml`.
  - Playground: a **WAV** button on a scope tab downloads the signal of the scope on an
    audio carrier (`wav` of `comnum-wasm`); the page exports only.
- Frequency-hopping spread spectrum: `comnum_waveform::fhss::Fhss`, noncoherent
  $M$-FSK on the tones of a band of $Q$ channels along a hopping pattern (slow
  hopping), with a DFT receiver; `comnum_channel::jamming::partial_band_noise`, a
  Gaussian jammer on a part of the band; `fhss::theory::ber_partial_band` and
  `worst_case_partial_band` ($e^{-1} N_{J}/E_{b}$ at $\rho = 2 N_{J}/E_{b}$ for binary
  FSK). Python: `comnum.Fhss`, `partial_band_noise`, `theory_ber_fh_partial_band`,
  `fh_worst_case_partial_band`. Card `proakis2008_fh_partial_band`: the simulated error
  rates within 1.5 % of the closed form.
- Direct-sequence spread spectrum and synchronous DS-CDMA:
  - Rust: `comnum_math::sequences` gains the spreading codes `m_sequence` (orders 2 to
    16), `gold_codes` (Gold 1967), `kasami_codes` (small set), `walsh_codes` and
    `barker_code`, with `periodic_correlation` and `aperiodic_correlation`.
    `comnum_waveform::dsss::Dsss` holds the signature matrix $H = SA$ of $K$ users:
    `modulate`, `demodulate` (the bank of matched filters), `detect` with any detector
    of `comnum_mimo::detection` (conventional, decorrelator, MMSE, SIC, maximum
    likelihood), `sinr` of the linear receivers, and `rake` over a multipath channel.
    `dsss::theory`: the exact error rates of the conventional receiver and of the
    decorrelator, the near–far resistance (Lupas & Verdú 1989), the large-system SINR of
    random signatures (`sinr_large_system`, `sinr_mmse_large_system`; Tse & Hanly 1999,
    eqs. (6), (9)) and the spectral efficiency of Verdú & Shamai 1999, eqs. (9)–(12).
  - Python: `comnum.Dsss`, `m_sequence`, `gold_codes`, `kasami_codes`, `walsh_codes`,
    `barker_code`, `periodic_correlation`, `aperiodic_correlation`, `theory_ber_cdma`,
    `cdma_near_far_resistance`, `cdma_sinr_large_system`,
    `cdma_sinr_mmse_large_system`, `cdma_spectral_efficiency`; the gallery tutorial
    `waveforms/plot_09_spread_spectrum.py`.
  - Validation: cards `tse1999_fig1` (the SIR of 100 draws of random signatures within
    0.15 dB of the limit at $N = 128$), `verdu1999_fig1` (eqs. (9)–(12) and six points
    of Fig. 1), `lupas1989_ber` (simulated error rates of eight users within the
    sampling error of the exact ones) and `proakis2008_rake` (a rake of one to three
    fingers within 4 % of maximal-ratio combining).
- Flat fading as one object, for the simulation and for the theory:
  - Rust: `comnum_core::channel::FlatFading` (Rayleigh, Rice, Nakagami-m, Hoyt) names
    the distribution, once, for the medium and for the theory;
    `comnum_channel::fading::flat_gains` draws its gains of unit mean power, and
    `Flat { fading, coherence }` fades every stream by its own gain (`Rayleigh` is `Flat`
    with Rayleigh gains, bit for bit); `SnrFading` converts from it (`From`, `gain_distribution`).
  - Specifications: the block `flat_fading` (`fading`, `parameter`,
    `coherence_samples`, `seed`), which records the gains for a genie-aided receiver,
    and the theory function `ber_fading` of the expectations.
    `specs/validation/flat_fading.yaml` (CI) checks BPSK over six channels against the
    MGF averages, every point inside the 99.9 % interval.
  - Python: `comnum.Fading(kind, parameter)` with `gains`, `mgf`, `ber`, `ser` and
    `ber_noncoherent`; the `theory_*_fading` functions take it as `fading=`.
- Thematic namespaces in Python, generated from the sections of the API reference
  (`tools/gen_namespaces.py`, checked by `just check`): `comnum.theory` (the closed
  forms without their prefix, `comnum.theory.ber`), `comnum.coding`,
  `comnum.waveforms`, `comnum.mimo`, `comnum.channels`, `comnum.optical`,
  `comnum.hardware`, `comnum.dsp`, `comnum.metrics`, `comnum.systems`. Every name stays
  at the top level: nothing changes for existing code.

- `Rng.gamma(shape, n)` in Python, the gamma draws of `Rng::gamma` (the power of a
  Nakagami-m fading of unit mean is `gamma(m) / m`).
- The gallery example `optical/plot_09_split_step_fourier.py`: the split-step Fourier
  method checked against the exact solutions of the NLSE (the broadening of a Gaussian
  pulse, self-phase modulation, the fundamental and second-order solitons, Agrawal
  Secs. 3.2, 4.1 and 5.2), the order of the symmetric step, and the two nonlinear
  steps on a lossy link.
- The gallery example `foundations/plot_04_fading_channels.py` replaces
  `plot_04_rayleigh.py`: the error rates of BPSK, 16-QAM and DPSK over AWGN, then over
  Rayleigh, Rice, Nakagami-m and Hoyt fading, with maximal-ratio combining, every
  simulated curve against its closed form or its MGF average, and the $E_b/N_0$ of a
  BER of $10^{-3}$ over every channel.
- The error rates over flat fading channels by the moment generating function (MGF)
  of the SNR, in `comnum_mapping::theory`: `SnrFading` (Rayleigh, Rice of factor $K$,
  Nakagami-m, Hoyt of parameter $q$, AWGN) and its `mgf` (Alouini & Goldsmith, *IEEE
  Trans. Commun.* 47(9), 1999, eqs. (23)–(30)); `ser_mgf` extended to M-PAM (eq. (45));
  `ber_binary_mgf` for the coherent binary signals $Q(\sqrt{2g\gamma})$ (BPSK, BFSK;
  Simon & Alouini, *Proc. IEEE* 86(9), 1998, eq. (23)) and `ber_noncoherent_binary_mgf`
  for DPSK and noncoherent BFSK ($\frac{1}{2}M_{\gamma}(-g)$, eq. (53) averaged); and
  `ser_fading`, `ber_binary_fading` (with maximal-ratio combining of identical
  branches), `ber_noncoherent_binary_fading` taking the channel and the mean SNR in dB.
  In Python `theory_ser_fading(m, esn0_db, kind, fading=, parameter=)`,
  `theory_ber_binary_fading(ebn0_db, g=, fading=, parameter=, branches=)` and
  `theory_ber_noncoherent_binary_fading(ebn0_db, g=, fading=, parameter=)`. Validated
  against the closed forms of both papers (BPSK and square QAM over Rayleigh, BPSK
  over Nakagami-m with an integer $m$, DPSK and BFSK over Rayleigh, within $10^{-9}$),
  the numerical Laplace transforms of the densities ($10^{-6}$) and a simulation over
  Rice and Nakagami-m fading (within the sampling error of 6 %); neither paper publishes
  a numerical value. `ser_mgf` gives the same results on PSK and QAM.
- `comnum_hardware::optical::delay_interferometer`, the Mach–Zehnder delay
  interferometer of differential detection: the constructive and destructive ports
  $(E[n] \pm E[n - D])/2$, the delay circular over the block; with
  `balanced_photodiode` its output is $R\,\Re\{E[n] E^{*}[n - D]\}$, the DPSK
  receiver.
- Three more examples of Optilux (April 2021, under Octave) as validation cards, their
  outputs recorded by `tools/record_optilux.py --mode examples` in
  `validation/optilux/` (the outputs, not the GPL code):
  - `optilux_dm_link`, its example 19: OOK through five spans of 100 km of
    transmission fibre with slope and 1 km of compensating fibre in the Manakov
    equation. With Optilux's symmetric step, comnum's `ManakovSsfm` takes the same 101
    steps of the four-wave-mixing rule and gives the same field to the arithmetic
    (NMSE 1.5e-26 after five spans); the example's default asymmetric step, which
    comnum does not have, is 2.1e-6 from comnum's converged solution.
  - `optilux_dpsk`, its example 15: binary DPSK through the integrator over one
    symbol, the delay interferometer and balanced detection, the BER within 3.5 % of
    $0.5 e^{-\mathrm{SNR}}$ from 3 to 8 dB and within 6 % of Optilux's estimates. Under
    Octave the example returns 0.475 at every SNR (Octave compares complex numbers by
    their moduli), and its differential encoder leaves the second bit against the
    wrong reference, a floor of 9.8e-4 on its BER; both are recorded on the card.
  - `optilux_wdm_b2b`, its example 16: five channels of PDM 16-QAM at 37.5 GHz back
    to back, comnum's chain above 147 dB where Optilux's numerical floor is 75.9 dB.

  The comparison of example 19 shows that Optilux's fields map to comnum's by
  $b(t) = a^{*}(-t)$, which keeps every frequency at its bin: the conjugate alone, the
  mapping of the previous Optilux comparisons, is exact without third-order dispersion
  only (with the slope it reverses the sign of $\beta_{3}$, NMSE 1.8e-5 after one span).
  No result of comnum changes.
- The Raman solver takes the attenuation and the effective area of the fibre against
  frequency, `Raman::alpha_spectrum_db_km` and `Raman::aeff_spectrum_um2` (tables of
  `(Hz, value)` points, linear between them and constant beyond; in a specification and
  in Python the `raman` keys `alpha_spectrum: {frequency_thz, alpha_db_km}` and
  `aeff_spectrum: {frequency_thz, aeff_um2}`), and `Raman::alpha_db_km_at` and
  `Raman::aeff_um2_at`. The attenuation applies to the signals and to the pumps without
  their own `alpha_db_km`, and two waves couple through the mean of their effective areas
  (exact for Gaussian modes; GNPy's `effective_area_overlap`). The power profiles carry
  them to `ssfm`, `manakov`, the generalised GN model and `design_pumps`. Compared with
  GNPy 3.0.1 on an S+C+L span (161 channels from 1490 to 1620 nm, a co-pump and four
  counter-pumps, GNPy's attenuation table and effective areas; recorded in
  `tests/oracle/raman_profile_scl_*`, GNPy's Euler steps of 0.5 and 0.25 m extrapolated
  to a zero step): net gains and pumps within 2e-6 dB, spontaneous noise within 3e-5 dB
  (GNPy alone at 0.25 m: 3e-4 dB on the gains, 8e-4 dB on the pumps); the photon flux of a lossless S+C+L span is conserved within 1e-9 (co-pumps) and
  1e-5 (counter-pumps). Empty tables, the default, change no result.
- `Ofdm` takes optional complex weights of its active subcarriers, `weights` (Rust:
  `Option<Vec<C64>>`, Python: `Ofdm(..., weights=w)` and the property `Ofdm.weights`), for
  power loading or a precoder per subcarrier: the transmitter sends $w_{k} X_{k}$
  (`Ofdm::to_time`), the receiver divides by $w_{k}$ (`Ofdm::to_active`, 0 on a subcarrier of
  zero weight), the power of the samples is the mean of $|w_{k}|^{2}$. The default, `None`,
  changes no result; a struct literal that moved a configuration with `..ofdm` and used it
  afterwards now needs `..ofdm.clone()`.
- `ofdm_rx` takes `estimation: none`: no equaliser, the channel taken as the identity, so
  that the detector sees the subcarriers as received, $Y_{k} = H_{k} X_{k} + W_{k}$; and
  `tdl` and `rayleigh` take a `seed`, which draws the channel from its own stream, the same
  realisation in every condition and trial, to compare receivers on one channel. The
  specification `specs/tutorial/02_ofdm.yaml` looks at one trial of 16-QAM OFDM over the ETU
  channel along the chain, without an equaliser (a symbol error rate of 0.91), with zero
  forcing on the known channel (an EVM of 8.6e-4, no error out of 2400 symbols) and on
  the channel estimated by LMMSE (1.1e-3); `specs/tutorial/03_mimo.yaml` looks at 4 x 4
  spatial multiplexing of 16-QAM over one Rayleigh matrix with the detectors mr, zf,
  mmse, zf_sic and sphere (symbol error rates of 0.76, 0.068, 0.053, 0.0028 and 0 at
  18 dB); the playground has a selector of the traced condition above the scope tabs.
  These one-trial specifications are grouped with `01_awgn` in `specs/tutorial/`, with nine
  more of the figures of a course in digital communications: `04_nyquist` (the raised
  cosine, roll-offs from 0.05 to 1), `05_constellations` (BPSK to 64-QAM at the same
  Eb/N0), `06_carrier_sync` (frequency offset and phase noise, foe and bps),
  `07_timing_sync` (a clock 100 ppm slow, with and without the Gardner loop),
  `08_equalisation` (three echoes, CMA then DD-LMS), `09_diversity` (Rayleigh fading
  on one, two and four antennas), `10_iq_imbalance`, `11_adc` (1 to 6 bits) and
  `12_cpm` (MSK and GMSK); they are first in the explorer of the playground and listed
  in Getting started ("Seeing the signals along the chain").
- A convergence card for the split step, `hager2021_convergence` (CI): on the link of
  Fig. 8 of Häger & Pfister (2021) cut to two spans, every technique of `Ssfm` (the
  midpoint phase, the effective length, the trapezoidal mean, Bosco's logarithmic steps,
  single precision) against the solver's own solution with steps of 25 m, which halving
  the step changes by 1.2e-14 (`validation/tests/fiber/hager2021.rs`). Every scheme is of
  order 2 (2.01 to 2.10) and tends to the same field; the paper's 500 logarithmic steps
  per span leave an error 66 dB below the noise of the amplifiers in the band of the
  channel; logarithmic steps have 20 dB more field error than uniform ones at 100 steps
  per span. The gallery example `plot_08_split_step_techniques` takes 500 uniform steps
  per span as the reference on the full link of Fig. 8 (the specification then follows
  the published curves within 0.07 dB up to 6 dBm) and gives the effective SNR that every
  technique loses against it with the DBP receiver at 6 dBm, with its computation time:
  uniform steps lose 0.01 dB with about 22 steps per span (12 ms), the logarithmic steps
  need about 45, the trapezoidal mean about 50 at four times the time per step; the user
  guide (optical, "How many steps") gives the table.
- Validation of the multi-pump Raman solver against Kidorf, Rottwitt, Nissov, Ma &
  Rabarijaona (*IEEE Photon. Technol. Lett.* 11(5), 1999): eight counter-pumps from 1416
  to 1502 nm in 45 km of pure silica core fibre for 100 signals from 1520 to 1619 nm
  (`validation/tests/fiber/kidorf1999.rs`, cards `kidorf1999_fig5`, `kidorf1999_fig4`,
  `kidorf1999_fig2`), with the gain spectrum of its Fig. 1 read and extended beyond
  19.1 THz, and the loss spectrum, which the paper does not give, assumed. The
  pump-to-pump transfer of Fig. 5 is reproduced (the 1502 nm pump ends 20.70 dB above the
  1416 nm one against 20.99 read), but every far-end pump power is 0.49 to 1.05 dB below
  the figure; the optical SNR in 100 GHz is 34.87 and 39.87 dB against 34.6 and 39.1;
  the ripple is 1.46 dB against 1.1 (Fig. 4) and 12.57 against 10.5 dB for evenly spaced
  pumps (Fig. 2). These three gaps are not explained (badge orange).
- Validation of the two nonlinear steps against Table 2 of Shao, Liang & Kumar (*IEEE
  Photonics J.* 6(4), 2014; the reference of Optilux's step): the error of a single step
  of 0.5 to 60 km on 32-QAM at 10 and 25 Gbaud (`validation/tests/fiber/shao2014.rs`,
  card `shao2014_table2`, campaign). The midpoint step reproduces the paper's scheme I
  within 12 % at 10 Gbaud and a factor 2.7 at 25 Gbaud, with its order in the step; the
  effective-length step, eq. (21) of the paper as written, has 2 to 4.9 times less error
  than the paper's scheme II, which is not explained (badge orange). The
  minimum-area-mismatch step distribution of its Table 1 is not implemented.
- `RamanProfile::ase_backward_psd`, the spontaneous Raman noise emitted towards the
  input of the span (Bromage 2004, eq. (6) along $-z$), returned by
  `comnum.raman_profile`; the mirror image of the forward noise of the reversed span
  (unit test). The conventions of the Raman module (the depolarised gain, the noise in
  both directions, the noise figures, the double Rayleigh backscattering) and the
  convergence of its solver (second order in the step: $5 \cdot 10^{-3}$, $1.3 \cdot
  10^{-3}$, $3.2 \cdot 10^{-4}$, $7.9 \cdot 10^{-5}$ and $1.9 \cdot 10^{-5}$ dB at 0.8,
  0.4, 0.2, 0.1 and 0.05 km on a span with three 500 mW counter-pumps and 40 channels)
  are written in the fibre validation guide (section 4).
- The pump-power optimiser `Raman::design_pumps` (`comnum_channel::optical::raman::design`):
  the launch powers of pumps at given wavelengths and directions that bring the on-off
  gain of the signals closest to a target per signal, by the two stages of Perlin &
  Winful (*J. Lightw. Technol.* 20(2), 2002) at fixed wavelengths (Hu, Marks & Menyuk,
  *J. Lightw. Technol.* 22(6), 2004): the integrated pump powers that fit the targets
  (`DesignObjective::LeastSquares`, non-negative least squares, or `Minimax`, the
  largest gain error, the flatness of both papers), then the launch powers whose
  solved profiles have these integrals (Newton's method on the logarithms of the powers
  with a finite-difference Jacobian), alternated until the integrals match within
  `DESIGN_TOLERANCE`. `PumpDesign` returns the pumps, the target integrals, the profile
  and the ripple (the peak-to-peak spread of the on-off gain minus its target).
  `comnum.raman_design` is the Python function. `comnum_math::linalg` gains `nnls`
  (Lawson & Hanson 1974, ch. 23), `nnls_minimax` (Lawson's iteratively reweighted least
  squares; Rice & Usow 1968) and `lstsq`. Validated against Hu et al. 2004, Table I,
  case I (`validation/cards/hu2004_table1.yaml`, the gain and loss profiles of its Fig. 1
  read from the rasters): 8 of the 9 ripples of its case I within 0.1 dB plus half the value (0.29, 1.35, 0.045, 0.43, 1.82, 0.021, 0.10 and 0.37 dB against 0.180, 1.015, 0.019, 0.435, 1.167, 0.008, 0.080 and 0.255), 2 pumps over 80 nm 5.7 dB against 2.77, not explained; and against Perlin & Winful 2002, Fig. 2
  (`validation/cards/perlin2002_fig2.yaml`), the 4- and 8-pump designs at the pump
  wavelengths read on the figure: the 4-pump design within 0.85 dB on every launch power (with the polarisation factor 1, not given by the paper), 503 mW of pump against about 530 and a ripple of 0.86 dB against 0.90; the 8-pump design 0.48 dB against 0.22, its three long-wavelength pumps ill-conditioned at the ±1 nm of the reading.
- `RamanProfile::noise_figure_db` (Bromage 2004, eq. (9): signal-spontaneous beating
  and shot noise from the spontaneous noise of the solver), `effective_noise_figure_db`
  (eq. (12), the noise figure minus the loss of the span, negative for a pumped span),
  `span_loss_db` and `integral_w_km` (the integrated power of a wave, the quantity of the
  gain identity of Hu, Marks & Menyuk 2004, eq. (2)); `comnum.raman_profile` returns
  `noise_figure_db` and `effective_noise_figure_db`. The Bromage and Hu tests reuse
  them. Validated against Islam, *IEEE J. Sel. Topics Quantum Electron.* 8(3), 2002:
  Sec. II-A (`validation/cards/islam2002_sec2a.yaml`): a lossless undepleted amplifier
  has the noise figure $2 - 1/G$ of a fully inverted amplifier within 10⁻³ dB (with the
  thermal factor at 300 K, $(1 + \eta) 2 (G - 1)/G + 1/G$); Fig. 3
  (`validation/cards/islam2002_fig3.yaml`): the output power of a depleted single-pump
  DCF amplifier (20 mW of signal, 0.1 to 1.15 W of pump, 13.5 dB/(W·km) over 5.64 km;
  counter-propagating and 0.63 dB/km of pump loss assumed, the paper gives neither)
  within 1 mW at 0.1 and 0.2 W and 3 to 5.6 % above the reading beyond, the conversion
  efficiency within 2.5 points of what the paper's panel (a) implies (its panel (b)
  reads 8 to 10 points lower at 0.1 and 0.2 W, inconsistent with (a)); a co-propagating
  pump saturates at 47 % of conversion against the 59 % of the figure.
- `Raman::solve` converges on strongly depleted amplifiers (a 1 W counter-pump on a
  20 mW signal in 5.64 km of DCF, 52 dB of small-signal gain): when the sweeps from the
  loss-only guess do not converge, it continues from a fraction of the pump powers
  (halved until the sweeps converge, then doubled with the previous solution as the
  guess). Converged results are unchanged (the sweeps are the same).
- Double Rayleigh backscattering of the Raman-pumped spans: `Raman::rayleigh_db_km`
  (the Rayleigh backscatter coupling of the signals, $10 \log_{10}$ of $\kappa = \alpha_{R}
  S$ in 1/km; `None`, the default, leaves it out) and, on every profile, the effective
  Rayleigh reflection coefficient `RamanProfile::double_rayleigh` (and
  `double_rayleigh_at` for another coupling), the closed form of Bromage 2004, eqs.
  (13)–(15), on the solved gain profile: $\kappa^{2} \int_{0}^{L} G^{-2}(z) \int_{z}^{L}
  G^{2}(z')\,dz'\,dz$. The links count it as a noise, the co-polarised fraction 5/9 of
  $R^{2} P$ (Bromage 2004, eq. (16); `MPI_COPOLARISED_FRACTION`): `Ssfm` and
  `ManakovSsfm` add the multiple-path interference of every slice with the
  spontaneous Raman noise (`RamanProfile::mpi_psd`), `GnModel::snr` divides by it too
  (`GnModel::mpi_power`). The `raman` mapping of the specifications and of Python gains
  the key `rayleigh_db_km`, `comnum.raman_profile` the output `double_rayleigh`.
  Validated against Islam, *IEEE J. Sel. Topics Quantum Electron.* 8(3), 2002, Fig.
  6(b) (`validation/cards/islam2002_fig6b.yaml`): the coefficient against the on-off
  gain of SMF-28 of 80 and 100 km and of two dispersion-compensating fibres within the
  reading of 1.5 dB at 16 of the 20 points, 1.6 to 3 dB off at four (not explained: the
  paper's model is not written). `Raman::coefficient` (the signed coefficient
  $C_{kj}$ of the power equations) and `RamanGain::flat` (a constant efficiency, the
  single number of the data sheets) are public. No existing result changes: without
  `rayleigh_db_km` the noise is zero.
- `comnum_math::nlse::NonlinearStep::EffectiveLength`, a third nonlinear step of the
  split-step engine next to `Midpoint` (the default, unchanged) and `Trapezoidal`:
  Optilux's scheme (Shao, Liang & Kumar, *IEEE Photonics J.* 6(4), 2014, cited by its
  `fiber`), the phase of the power at the start of the nonlinear block over the
  effective length `(1 - e^{-αh})/α` of the step, the attenuation of the whole step
  after it. The scalar `Ssfm` gains the field `nonlinear` (double precision only for
  the new step and the trapezoidal one), `comnum.Ssfm` and `comnum.ManakovSsfm` the
  string `nonlinear_step="effective_length"`, the blocks `ssfm` and `manakov` the same
  value. With it comnum reproduces Optilux's fields to machine precision
  (`tests/oracle/test_optilux_oracle.py`: NMSE 4·10⁻²⁸ after one span and 3·10⁻²⁶
  after 10 × 80 km at 1 km steps, against 1.2·10⁻¹⁰ and 1.5·10⁻⁸ with the midpoint
  step). On that field (16-QAM at 32 GBd, 4 dBm, 10 × 80 km) the NMSE against the
  step-converged solution (comnum at 0.05 km) makes it the most accurate of the three
  schemes at every step, 2.8 to 3.5 times below the midpoint step and 12 to 39 times
  below the trapezoidal one: 3.8·10⁻¹¹, 6.7·10⁻¹⁰, 1.1·10⁻⁸, 2.3·10⁻⁷ and 3.7·10⁻⁶ at 0.25,
  0.5, 1, 2 and 4 km (midpoint 1.3·10⁻¹⁰, 2.3·10⁻⁹, 3.7·10⁻⁸, 6.4·10⁻⁷ and 1.0·10⁻⁵;
  trapezoidal 1.5·10⁻⁹, 2.3·10⁻⁸, 3.5·10⁻⁷, 4.6·10⁻⁶ and 4.4·10⁻⁵). The default stays
  the midpoint step: no published result changes.
- Optilux's Manakov propagation recorded: `tools/record_optilux.py --mode manakov`
  runs its `fiber` in the unique-field mode with `ismanakov` (no PMD, no birefringence)
  on a dual-polarisation WDM field generated by comnum (five 16-QAM channels at 32 GBd
  spaced by 50 GHz, 2 dBm per channel, seed 1) over the same link, into
  `tests/oracle/optilux_manakov.{json,npz}`, compared by
  `tests/oracle/test_optilux_manakov_oracle.py`: the linear span to machine precision;
  with the effective-length step the Kerr spans too (NMSE 6·10⁻²⁷ after one span,
  7·10⁻²⁵ after ten: Optilux's dual-polarisation operator is comnum's Manakov rotation);
  with the midpoint step 6·10⁻¹⁰ and 7·10⁻⁸, the weighting of the attenuation within the
  step only. On this WDM field the step error (3.3·10⁻³ at 1 km against the solution
  at 0.05 km) comes from the walk-off of the channels, and the two weightings are within
  0.1 % of each other from 0.25 to 4 km; OptiCommPy's trapezoidal step is 0.39 from
  Optilux after ten spans. The recorder takes the sampling rate and the number of
  polarisations from the field; the scalar fixture re-recorded by the new script is
  unchanged (its `.json` names the equation and the layout).
- Playground: a **Share** button puts the specification of the editor, compressed, in
  the fragment of the address (`#yaml=…`); the link opens it in the editor, to run on
  **Run**, with nothing stored on a server.
- Block `scope` (`comnum-spec`): a view of the signal at a point of the link
  (constellation, spectrum, eye or time) taken in one traced trial and nothing in a
  campaign; `Spec::trace(condition, trial)` runs that trial of a campaign (the same
  random stream) and returns the signals of its scopes (`ScopeTrace`, `Frame::traces`), the
  spectrum computed by `comnum_dsp::spectrum::psd`. The playground draws one tab per
  scope and the chain of blocks; `specs/tutorial/01_awgn.yaml` is a one-trial example of
  16-QAM over AWGN.
- Browser playground (`playground/`): a static page where a specification is edited
  (CodeMirror) and run in the browser, the Rust engine compiled to WebAssembly by
  `wasm-pack` from the new crate `bindings/comnum-wasm` (not published), laid out as a
  workbench (an explorer of the specifications of `specs/` and `specs/validation/`, the
  editor and the plot side by side, one tab per curve when the grid gives several, a
  terminal panel, a status bar, light and dark, the
  colours of the logo), a Run button, the curves plotted
  (Plotly, log scale for the error rates, confidence intervals) as the conditions
  complete in a Web Worker, the published points and closed forms of the expectations
  drawn over the simulated curve, a terminal panel with the lines of `comnum run` and
  `comnum verify` as the conditions complete, the errors of the specification marked
  in the editor, and a probe that tells when the browser has installed its optimised
  code for the module (V8 runs a fresh module in its baseline tier, about five times
  slower, for some twenty seconds). `just playground` builds the
  module, `just playground-serve` serves the page, and the CI job `docs-python`
  publishes it under `/playground/` of the documentation site on every push to `main`. The engine is the native one on one
  thread: the runner of `comnum-sim` runs the trials of a batch one after the other on
  `wasm32-unknown-unknown` (no thread there), with the records merged in trial order as
  on every target, and the new module `comnum_sim::clock` (`Stopwatch`, `unix_time_s`,
  `set_clock`) replaces `std::time::Instant`, which has no clock in the browser, in the
  runner, the progress bar, the profile of a link and the search. No result changes;
  the `qam_awgn` example takes 3.6 s in Chrome against 2.0 s natively on one core.
  `comnum_spec::verify::Expectation` gains `name`, `source`, `metric` and
  `expected_on`, the expected value on a condition before any run.
- Library benchmark on a GPU: OptiCommPy's CuPy split-step (`optic.models.modelsGPU.ssfm`)
  runs in the mode `gpu` of scenario 5, in complex128 and complex64, next to Sionna on
  the device and comnum on the CPU; a scenario names its GPU-capable libraries in
  `GPU_LIBS`. `runpod.sh` installs OptiCommPy and the CuPy wheel of the image's CUDA
  version. Results on the laptop unchanged. The scenarios 2 and 3 name the Rayleigh
  block's `coherence_samples` (the field was renamed after the recorded run), and the
  GPU mode gives Sionna the device as `cuda:0`, the form its `config.device` accepts.
  Inside a container the thread pools of the modes `all` and `gpu` are sized to the CPU
  quota (cgroup `cpu.max`, the affinity mask) instead of the host's core count, which
  oversubscribed a RunPod pod; the quota is recorded as `cpus_available`.
  Sionna's `config.device` is set to `cpu` in the modes `1` and `all` (its own default
  is the first CUDA device when there is one: on the pod the CPU modes ran on the GPU,
  0.7 ms per 10⁶ bits) and to `cuda:0` in the mode `gpu`, without
  `torch.set_default_device`, whose device context slowed every operation.
  The results of two RunPod pods (`results/rtx4090/`, `results/h100/`) are recorded,
  and the benchmark page becomes an overview, `docs/python/benchmarks.rst` (the
  machines with their provenance, the CPU comparison with charts, then what a GPU
  changes, the limits), generated with its SVG charts by `tools/benchmarks_page.py`
  from the headline cases; every number moves to `docs/python/benchmarks_details.rst`.
- Optilux (Apr 2021, GPL-3.0, under Octave) as a recorded oracle of the split-step:
  `tools/record_optilux.py` runs its `fiber` and `ampliflat` (`tools/record_optilux.m`)
  on the field of the benchmark scenario and `tests/oracle/test_optilux_oracle.py`
  compares: machine precision without the Kerr effect, NMSE 1.2·10⁻¹⁰ after one span
  and 1.5·10⁻⁸ after 10 × 80 km at 1 km steps (Optilux's nonlinear step uses the
  effective length of the step), both solvers within 4·10⁻⁸ of the solution at 0.05 km.
  Two validation cards on Optilux, run by `validation/tests/fiber/optilux.rs` from the
  recordings of `validation/optilux/` (`tools/record_optilux.py`): `optilux_ssfm`, the
  same three cases on a field of 2⁸ symbols (NMSE 2·10⁻²⁸, 1.2·10⁻¹⁰, 1.4·10⁻⁸), and
  `optilux_ase_link`, the amplified link of its example 21 (`tools/record_optilux_ase.m`:
  PDM QPSK through 50 spans of 150 km with amplifiers of 30 dB gain and 6 dB noise
  figure), the SNR of comnum's chain within 0.15 dB of Optilux's estimates and 0.03 dB
  of the example's formula, the BER within 3 % of the formula; the example re-draws the
  noise of the last span only, so its own BER estimates are biased (noted on the card).

- The digital back-propagation with long steps: `Dbp::steps_per_link` back-propagates the
  link in equal steps that may cover several spans (the amplifiers restoring the loss of
  their span, a step of $s$ spans carrying the phase of $s$ spans at its middle), and
  `Dbp::power_filter` takes the nonlinear phase of every step on the power filtered by
  real taps, the weighted DBP of Rafique et al. (*Opt. Express* 19(10), 2011, eq. (2))
  and the enhanced split step of Häger & Pfister (*IEEE J. Sel. Areas Commun.* 39(1),
  2021, eq. (9)); `gaussian_power_filter` gives Gaussian taps of unit sum, and the
  solver takes any taps (`SplitStep::with_power_filter`, scalar and Manakov). The `dbp`
  block takes `steps_per_link`, `power_filter_taps` and `power_filter_sigma` (samples),
  and so does `Ssfm.backpropagate` in Python. On 25 x 80 km at 10.7 GBd and 2 dBm, four
  steps for the link leave a residual of 0.206 of the field power with the instantaneous
  power and 0.071 with Gaussian weights of 5 samples (0.426 for linear equalisation).
  The defaults change no result.

- `RamanGain::with_pump_scaling(false)` takes the efficiency of a pump from its offset
  alone, without the factor $f_{p}/f_{\mathrm{ref}}$: the coupling of GNPy up to its
  version 2.4 (the `raman` key `gain: {..., pump_scaling: false}` in a specification and
  in Python); `RamanGain::scaled` multiplies a spectrum by a factor. The default changes
  no result. Validated against Soltani et al. (*J. Lightw. Technol.* 40(12), 2022, Table
  III and Fig. 5, card `soltani2022_fig5`, CI): the power maps of four designs with four
  co- and four counter-pumps over 80 km within 0.39 dB of the figure along the span and
  0.17 to 0.33 dB above it on average at 80 km (0.91 dB at most) without the pump
  scaling, 0.70 to 0.88 dB with it. GNPy 3.0.1 recorded on the backward amplifier of
  Yankov et al. (*J. Lightw. Technol.* 41(2), 2023, Fig. 5): within 2e-6 dB; neither tool
  reproduces that figure nor its Fig. 10 with the parameters the paper gives
  (`validation/literature.yaml`, `yankov2023`).

### Changed

- **Breaking:** `comnum_dsp::spectrum::welch(x, fs, nfft, window, hop)` becomes
  `welch(x, fs, &Welch)`; the window now sets the length of the segments. `psd` and
  `periodogram` keep their signatures and their values, bit for bit. Migration:
  `welch(x, fs, nfft, Some(&w), hop)` → `welch(x, fs, &Welch { window: w.to_vec(), hop,
  ..Welch::new(Window::Rectangular, nfft) })`; the validation tests of Ding 2004 and
  Saul 2004 keep their taps and their numbers.
- The tutorials *Raman amplification: one pump, then eight* (`optical/plot_13`) and
  *The split-step Fourier method, against exact solutions and OptiCommPy*
  (`optical/plot_09`) are rewritten in one order: the scenario (with its link diagram),
  the model and its assumptions, how the library solves it, the results against the
  literature, then the reference tool on the same figures and the computation time of
  both. The hand-written relaxation of the Raman page is gone; the single-pump part
  comes before the eight-pump design.
- `comnum_dsp::filter::Butterworth` is `comnum_dsp::filter::Iir`, with the constructors
  `Iir::butterworth` (the former `Butterworth::lowpass`, unchanged results) and
  `Iir::bessel`; the Python `butterworth_lowpass` is unchanged.
- README.md and the home page of the Python documentation open on the playground, with
  a screenshot of a validation campaign run in the browser
  (`docs/python/_static/readme/playground.png`); the README is shorter (the domains in
  fewer words, positioning, stability and authorship in one section).
- The recorded Manakov comparison with Optilux (`tests/oracle/optilux_manakov.npz`) is
  0.5 MB instead of 4.0 MB: three channels at 8 samples per symbol and 2⁹ symbols
  instead of five at 16 and 2¹¹, the sampling conditions kept (256 GS/s for a band of
  135 GHz, a window of 16 ns for a walk-off of 11 ns). The agreement is the same:
  7e-28 and 7e-26 with Optilux's nonlinear step after one and ten spans, 2e-10 and 2e-8
  with the midpoint step, both solvers 4.1e-4 from the converged solution at 1 km.
- `README.md` is shorter (195 lines for 351): a first result in ten lines, the three
  examples condensed, and the summary of the maturity table in place of the table,
  which stays in `docs/MATURITY.md` and in the documentation.
- `GardnerLoop::run` returns a `Result`: a loop that diverges (a signal far from unit
  power, gains too large) is `Error::Numerical` instead of samples that are not numbers
  or a call that never returns (Python: `gardner_clock_recovery` raises `ArithmeticError`).
- `resample_fft` treats the bin at the Nyquist frequency of the shorter length as
  `scipy.signal.resample` does: shared between the two bins $\pm N/2$ when the block
  gets longer, the two bins added when it gets shorter. A real block stays real (the
  imaginary part reached 0.85 on a block of 8 samples with a component at half the
  sampling rate); a block without energy in that bin is unchanged.
- `information_rates` observes a real constellation (PAM, OOK) on its axis: the real
  part of the samples, the variance of the real noise in the metric $e^{-(y-x)^{2}/2N}$
  and in the SNR it reports, the channel of `theory_mi`. 4-PAM at 5 dB over real noise:
  an MI of 0.9866 against the theory, where the complex metric gave 0.8175. QAM and PSK
  are unchanged.
- `ManakovPmd` with `coarse_steps` takes the nonlinear phase of a section on the power
  at its start, $(8/9) \gamma P(0) L_{\mathrm{eff}}$: it took it on the power after the
  loss of the section, $e^{-\alpha L_{c}}$ too little (0.0061 rad instead of 0.2446 for
  10 mW over one section of 80 km, 0.234 with 80 sections). `backpropagate_with_pmd`
  inverts the same steps. `ManakovPmd::propagate` now refuses PMD sections that do not
  cover the span (those of `PmdLink::with_mean_dgd`, of unit length, simulated 10 km of
  a span of 80 km without a word).
- Two blocks of the same type without a `label` record their values under their own
  names (`probe_3.snr_db` and `probe_5.snr_db`, the names of the profile): they were
  merged under `probe.snr_db`, the mean of the two. Blocks with a `label` are unchanged.
- A specification refuses: an expectation whose `interval` is not a level between 0 and
  1; a `min_trials` above `max_trials` without a target (it was left out); a
  `skip_below` along a name that is not swept; an axis of the grid of more than a
  million values, a `linspace` that is not three numbers with a whole count, a key that
  is not one of an axis; a closed form of an order above 65536 or of more than 10000
  points. `comnum check` and `--fast-dev-run` set every condition up (the `skip_below`
  shortcut is not installed for one trial), and `check` refuses a `skip_below` on a
  metric that the link does not report. `comnum verify` and `check` refuse the options
  they do not take (`--fast-dev-run`, `--profile`; `--threads`, `--max-seconds`), and
  `verify --json` lists the conditions that the time budget cut short (`time_limited`).
- The CSV report is written again under a wider header when a later condition brings a
  column the first did not have (a metric that some cases only report): the value was
  left out of its row.
- `Ssfm::propagate_f32` checks the sampling as `propagate` does and refuses any step
  rule (it took the fixed steps without a word). The amplifier of a span without loss
  does nothing with or without a generator (it was an error with one).
- The scalar split step (`Ssfm`, the `ssfm` block) with Raman amplification gives its
  field the spontaneous Raman noise of one polarisation, half of
  `RamanProfile::ase_psd`: it gave it the noise of both, 3 dB more than a polarisation
  of the Manakov solver and than the ASE of its own EDFA, which is that of one
  polarisation. The Manakov solver, the generalised GN model and the profiles compared
  with GNPy (which counts both polarisations against the power of both) are unchanged.
- `Rapp::scale_for_output_backoff` is an error for a back-off that the block cannot
  reach (a burst with silent samples), where it returned an infinite scale.
- `sequences::lfsr` leaves out a tap at or beyond its order (it read past the register
  or panicked); `LdpcCode::from_rows`, `without_encoder` and `from_core_rows` refuse a
  variable listed twice in a check; `Trellis::feedforward` refuses more than 30
  generators; `Pdsch::check` is public and the Python `NrPdsch` checks its parameters
  when it is built; `ce_ofdm::theory::occupied_bandwidth` takes `sigma` up to 30 rad.
- Python: the functions that take bits refuse a value that is not 0 or 1 before the
  cast to `uint8` (`ber([256, 257, 0, 1], [0, 1, 0, 1])` returned 0.0), those that take
  indices a value that the cast to integers changes. `run_spec`, `verify_spec` and
  `search_spec` stop on Ctrl-C after the batch under way (`RunOptions::cancel`,
  `comnum_sim::callbacks::Cancel`); the block of a chain, `information_rates`,
  `monte_carlo_gmi` and `resample_fft` release the GIL.

### Fixed

- The relaxation of the Raman solver (`Raman::solve`) sets its under-relaxation factor
  from the sign of successive corrections instead of from the growth of the change: the
  fixed-point iteration of a depleted amplifier has a dominant eigenvalue near −1, so
  the corrections alternate and the plain sweeps converge at a rate near 1 without the
  change ever growing; the factor is now divided by one plus the ratio of the last two
  changes when two corrections are anti-correlated, and doubled back when they are
  correlated. The DCF amplifier of Islam 2002, Fig. 3, at 350 mW of pump failed after
  500 sweeps ("change 1.26e-9"); it now converges in about 30. The converged profiles
  are the same (the fixed point does not depend on the factor).

- The noise of `awgn_ebn0` and `awgn` (`reference: signal`) in a chain is set on the
  expected power of the signal, declared by the blocks that produce it (the energy of
  the constellation under the probabilities of the source; `pulse_shape`, `mimo_tx`,
  `ofdm_tx` from theirs), and no longer on the power measured on the samples of each
  trial, which follows the symbols drawn: with 16-QAM at 10 dB the BER of frames of 16
  symbols was 6.9 % above the exact one (7.2 % for 64-QAM at 14 dB), of 64 symbols 2.0 %;
  it is now within 0.12 % (the Monte Carlo interval). `pulse_shape` scales the shaped
  symbols to unit expected power (`E_s ||h||^2 / sps`) instead of the power of the trial.
  A block that changes the samples without declaring their power leaves the measured
  power, as before. The validation specifications are unchanged for PSK and the optical
  links (bit for bit) and move within their Monte Carlo spread for QAM (0.9 % at most).
  The function `awgn_ebn0` keeps the measured power of its input and takes the expected
  one as `power`. Found by comparing a coded chain block by block with Sionna
  (`tests/oracle/test_sionna_chain.py`), which agrees with it to the arithmetic.
- Playground: on a logarithmic axis, an error rate of zero was left out by Plotly, so a
  curve with no error at any condition was drawn empty (the tutorials, one trial each:
  the SER of `04_nyquist`, `06_carrier_sync`, `10_iq_imbalance` and `13_text_fsk`). A
  condition with no error now breaks the line and is drawn at the upper bound of its
  confidence interval, an open triangle pointing down; the caption says so. The linear
  axis is unchanged.
- The step rule `StepRule::Fwm` (the default of `ManakovPmd`) restarted from the step
  cut at the end of a section of the birefringence: the steps shrank at every section
  and did not recover. 80 km of standard fibre in ten sections: 46142 steps, 80 without
  sections; with 16 sections the propagation did not end. The rule now grows from its
  own last step over the length advanced. Without birefringence the steps, and every
  result, are unchanged to the last bit.
- The bound on the nonlinear phase of a step (`StepRule::NonlinearPhase`, and
  `max_nl_phase_rad` of `StepRule::Fwm`) is on the magnitude of the phase: a medium of
  negative $\gamma$ (`Medium::negated`, a back-propagation) took the whole length in one
  step.
- `PolarCode::new`: the check node of the Gaussian approximation, written
  $1 - (1 - \phi)^{2}$, is exactly 0 once the mean LLR exceeds 140, and its inverse the
  largest LLR: channels were ranked above better ones (`PolarCode::new(8, 4, 16.0)` gave
  the positions 2, 4, 5, 6 instead of 3, 5, 6, 7; 389 pairs out of order for
  $N = 4096$, $K = 2048$ at a design of 6 dB). The codes designed at 0 to 4 dB for
  $N$ = 64 to 4096 and the rates 1/4, 1/2 and 3/4 keep their positions, but one position
  of $(4096, 1024)$ at 4 dB; the NR codes take their table and are unchanged.
- The min-sum rules of the LDPC decoder gave posteriors that are not numbers for
  infinite channel LLRs (known bits): 21 to 23 wrong blocks out of 300 with the flooding
  schedule. An infinite LLR is taken as $\pm 10^{30}$.
- `comnum verify` passed an expectation whose expected value was infinite under `rtol`
  (`expected inf, measured 6.96`: ok), and one checked by `interval` on a mean of fewer
  than two values (an interval without bounds).
- `gauss_hermite(n)` returned repeated nodes and wrong weights from 199 points (weights
  that are not numbers at 1000): the roots are now separated by a Sturm count before
  Newton's method. Up to 198 points the nodes and weights are unchanged to the last bit.
- `gamma_p(a, x)` and `beta_inc` truncated their series for large parameters
  (`gamma_p(1e8, 1e8)` = 0.341 instead of 0.500); `hyp1f2` returned the rounding errors
  of its alternating terms for a large negative argument ($-6 \cdot 10^{4}$ at
  $z = -987$, where the value is 0.032) and now returns NaN when fewer than six digits
  are left; `tone_outlier_probability` integrated a peak narrower than its panels for
  $2 \rho N$ above $10^{7}$ (0.648 instead of 0 for $N = 2^{24}$ at 20 dB);
  `fresnel` of an infinite argument is $\pm(1/2, 1/2)$; `effective_length` of a negative
  attenuation (a gain) is the integral, not the length.
- Panics on inputs that are now errors or handled: `ofdm_rx` after a channel block
  placed before `ofdm_tx` (an index past the realisation), `resample` to more than
  $10^{9}$ samples, a `capture` offset or a `periodic_offset` start near the largest
  integer, `--max-seconds` beyond a duration, a batch of more trials than the memory
  holds (a batch has at most $2^{20}$ trials; the results do not depend on it),
  `LdpcCode::from_alist` with sizes its file does not hold, `QuadrantQam::demap_bits`
  and `Sphere::detect` on a sample that is not a number or a channel without column,
  `lmmse_mse` with correlations that are not square, `run_with` with a reference shorter
  than the signal, `linear` and `LowPassInterpolator::new` with positions that do not
  increase, `rational_ratio` with a rate below 1 Hz, `gaussian_mse` with 64 bits or
  more, `Ofdm::papr_db_per_block` and `Pts::factors` with fields that `check` refuses.
  `Cumulants::features` stays finite when the noise variance reaches the measured
  power, `gain_limited` on a zero pilot, `NormalApproximation::bsc(0)`,
  `Constellation::normalized` without energy, `GnModel::ase_psd` without loss,
  `los_probability` of an InF scenario with clutter below the terminal (above 1).
- The playground says when its engine does not load (it stayed on "loading the
  engine…"), inflates the specification of a shared link up to 1 MB only, escapes the
  names of a specification in the texts of the plots (Plotly renders links there), and
  inspects an edit before the run that follows it within 300 ms.
- `tools/api_index.py` stopped at the first `#[cfg(test)]` of a file: the public items
  after a test-only item (`parse_constellation`, `Mapping`, `NameOr`,
  `CeOfdm::received_phase`, …) were missing from `docs/API.md` and from the check of the
  duplicated names. The check of the KaTeX headers of `just check-rust` looked at the
  last crate only. The release publishes the crates after the wheels are built and the
  installed wheel has run a link, installs that wheel without the index, and
  `tools/publish_crates.sh` no longer takes any `429` of the output of cargo for a rate
  limit.

## [0.3.1] — 2026-11-06

### Fixed

- `validation/cards/goldsmith1997_adaptive_mqam.yaml` wrote the target BER of the two
  Fig. 10 cases as `1e-06`, which YAML 1.1 reads as a string: `tests/test_cards.py`
  failed in CI. The value is `1.0e-6`, unchanged.

## [0.3.0] — 2026-11-06

Eight references reproduced and recorded as validation cards (Gardner 1986, Zheng & Xiao
2003, Goldsmith & Chua 1997, Ding et al. 2014, ten Brink 2001, MacKay 1999, Savory 2010,
Nissel, Schwarz & Rupp 2017), the JSON output and the guide of `comnum` for programs and
agents, and the logarithmic step distributions of the split-step method. No existing
result changes.

### Added

- `comnum_waveform::sir`: the signal-to-interference ratio of any multicarrier scheme
  with a one-tap equaliser over a doubly-selective WSSUS channel with Jakes' Doppler, in
  closed form from its pulses (`DoublySelective::sir_qam`, `sir_oqam`; Nissel, Schwarz &
  Rupp, *IEEE J. Sel. Areas Commun.* 35(8), 2017, eqs. (35)-(40)); `Ofdm::pulse` and
  `Ofdm::window`; `ofdm::budget::jakes_ici_sir`, the exact ICI of CP-OFDM under Jakes'
  fading (eq. (42)) whose small-Doppler limit is `doppler_noise_power`;
  `fbmc::Prototype::Hermite` (Haas & Belfiore 1997, eqs. (10)-(11)) and
  `Prototype::localisation` (eqs. (4)-(5)); `comnum_math::{hyp1f2, hermite_h}`. Cards
  `nissel2017jsac_eq42` (CI: the CP-OFDM points of Figs. 5-8 at 500 km/h within 0.2 dB
  and the labelled spacings to the kHz) and `nissel2017jsac_figs5_8` (campaign:
  the SIR of OFDM, FBMC-OQAM and FBMC-QAM at the optimal spacing over four channels, 36 of 39 points at 100-500 km/h within 1 dB of Figs. 5-8). `nissel2017_fig4` gains the FBMC curve of Nissel & Rupp with the Hermite prototype (8.56e-3 against 8.5e-3 at 250 km/h).

- `comnum_fec::exit`: EXIT charts of parallel concatenated codes (ten Brink, *IEEE
  Trans. Commun.* 49(10), 2001): the J function and its inverse, the mutual information
  of LLRs, the transfer curve of a recursive systematic code measured with the BCJR
  (`ExitCurve`) and the pinch-off limit by bisection (`pinch_off_db`). Card
  `tenbrink2001_pinch_off` (campaign): Table IV within 0.02 dB on the diagonal and the
  pairs with C2, C2/C1 1.61 against 1.49 dB (the end of the chart is not given).

- `comnum_fec::density_evolution::correction_effect_threshold`: the zero of the
  correction effect of the simple decoder (MacKay, *IEEE Trans. Inf. Theory* 45(2), 1999,
  eq. (57)). Card `mackay1999` (campaign): Fig. 6(b) within 1.6 %, the BP transitions of
  Fig. 6, and the BER of the (504, 252) and (1008, 504) codes of Fig. 11 within a factor
  1.4 with PEG codes.

- `comnum_dsp::compensation::iq`: the quadrature imbalance of a coherent front end
  removed by Gram-Schmidt (`gram_schmidt`) or Löwdin (`lowdin`) orthonormalisation,
  and `iq_correlation` (Savory, *IEEE J. Sel. Topics Quantum Electron.* 16(5), 2010, eqs.
  (6)-(8)). Card `savory2010_eqs6_8` (CI): the correlation sin 2 theta, Gram-Schmidt
  leaving the signal turned by theta, Löwdin restoring it (Fig. 3).

- `comnum_mimo::noma`: downlink NOMA with users dropped at random in a disc (Ding, Yang,
  Fan & Poor, *IEEE Signal Process. Lett.* 21(12), 2014): the gain CDF (eq. (3)) and
  its Gauss-Chebyshev form (4), the SIC thresholds, the exact outage of the ordered
  users (eq. (9)) and its high-SNR form (11), the orthogonal random user; and
  `comnum_math::gauss_chebyshev`. Card `ding2014_outage`: the table of Fig. 3 (eq. (11)
  to four digits) and a Monte Carlo with SIC within 0.03 decade of Fig. 1(a).

- `comnum_mapping::link_adaptation`: variable-rate variable-power MQAM over Rayleigh
  fading (Goldsmith & Chua, *IEEE Trans. Commun.* 45(10), 1997): the BER bound (17) and
  the power gap K, the capacity with water-filling in time (eq. (7)), continuous-rate
  (eq. (25)) and discrete-rate (eqs. (31)-(32)) adaptive MQAM, the average fade region
  durations (eqs. (34)-(35)) and the BER under an SNR estimation error (eq. (42)), in
  closed form with exponential integrals. Card `goldsmith1997_adaptive_mqam` (CI): Table
  II within 1.3 %, Figs. 3, 5 and 10 within their reading.

- `comnum_channel::multipath::rayleigh_level_crossing_rate` and
  `rayleigh_average_fade_duration` (Zheng & Xiao, *IEEE Trans. Commun.* 51(6), 2003, eq.
  (19)). Card `zheng2003_statistics`: the sum-of-sinusoids fading of `Tdl` with 8
  sinusoids has the correlations of Theorem 1 (within 0.02 of J0) and the level-crossing
  rate and fade duration of eqs. (19) within 3.5 % from -20 to 0 dB (5 to 6 % at +5 dB,
  within 0.8 % with 64 sinusoids).

- `comnum_dsp::sync::timing::gardner_s_curve` and `gardner_gain`: the S-curve
  $(4/T) G_{R} \sin(2\pi\tau/T)$ and the gain $8\pi G_{R}/T^{2}$ of Gardner's detector for a
  raised-cosine pulse (Gardner, *IEEE Trans. Commun.* 34(5), 1986, eqs. (15) and (29)).
  Card `gardner1986_scurve`: the Monte Carlo mean of `gardner_ted` within 0.003 of the
  S-curve for roll-offs 0.35 to 1, and its independence from the carrier phase (eq. (33)).

- `comnum_fec::density_evolution`: density evolution of regular LDPC ensembles
  (Richardson & Urbanke, *IEEE Trans. Inf. Theory* 47(2), 2001): Gallager's algorithms
  A (eq. (6)) and B (Example 4) and the ternary algorithm E (Example 5) on the BSC
  (`hard_decision_error`, `hard_decision_threshold`), and discretized belief propagation
  on the BSC and the binary-input AWGN channel (`BpDensityEvolution`: the variable node
  by FFT, the check node pair by pair on the LLR grid), with thresholds by bisection.
  Validated against their Tables I and II (cards `richardson2001_table1`, in CI, and
  `richardson2001_bp`, a campaign): the twelve thresholds of belief propagation within
  the rounding of the tables ((3, 6): 0.8808 and 0.0841 against 0.88 and 0.084), 14 of
  the 18 hard-decision thresholds within the rounding of the table, the four others
  within 0.002 (A and B for (3, 6): 0.0395, printed 0.04).

- `comnum --json` for programs and agents (`comnum_spec::cli::agent`): `run`, `check`
  and `verify` print one compact JSON document per specification on standard output
  (the metrics with their confidence intervals, counts and totals; the provenance:
  version, seed, threads, confidence, a fingerprint of the specification and the
  reports written), and the errors as JSON with a kind, a hint and a suggestion for a
  misspelt block or parameter (or the block that takes a parameter given to another).
  `--max-seconds S` bounds the wall time of a run, 300 s by default with `--json`
  (`0` for none), spread over its conditions; a condition it cut short says
  `time_limited`. A specification `-` is read from standard input. Output without
  `--json` is unchanged.
- `comnum guide` and `crates/comnum-spec/GUIDE_AGENTS.md`: the guide for programs and
  agents (the loop blocks, check, run, verify; the format; the JSON; the pitfalls), its
  specifications checked by the tests; `llms.txt` at the root points to it.

- The logarithmic step-size distribution of Bosco et al. (*IEEE Photon. Technol. Lett.*
  12(5), 2000, eq. (6)): `comnum_math::nlse::logarithmic_steps`, the propagation rule
  `StepRule::Logarithmic(n)` (the `ssfm` block and `Ssfm(steps_per_span=)` in double
  precision, the `manakov` block and `ManakovSsfm(step_rule="logarithmic")`), and the
  back-propagation `Dbp::distribution` (`StepDistribution`, the `dbp` block and
  `Ssfm.backpropagate(step_distribution=)`). `SplitStep::with_lengths` runs steps of
  different lengths. Checked by eq. (6) to 1e-10 and by the floor 1/K of the
  fictitious four-wave mixing of eq. (5) and Fig. 3 (mean 0.92/K, where equal steps
  reach peaks of 1). On one span of 80 km at 6 dBm, the back-propagation with 2 and 4
  logarithmic steps leaves 22 % and 28 % less residual than equal steps, at the full
  nonlinear phase; with 16 steps equal steps are four times better. The forward model
  of Fig. 5 of Häger & Pfister (500 logarithmic steps per span) gives the curves of the
  200 equal steps of `specs/validation/hager2021_fig5.yaml` within 0.01 dB. No existing
  result changes; `Ssfm::dbp` no longer claims the fixed steps of `step_km` as the exact
  forward steps when another rule propagated the field.
- The modified logarithmic steps of Zhang, Li & Dong (2013) for the back-propagation:
  `StepDistribution::ModifiedLogarithmic(factor)`, the `dbp` block
  (`step_distribution: modified_logarithmic`, `step_factor`, 0.4 by default) and
  `Ssfm.backpropagate(step_distribution="modified_logarithmic", step_factor=)`; checked
  by Example 1 of Häger & Pfister (2021, Sec. IV-C: 2 steps over 100 km, about 30 and
  70 km). `specs/validation/hager2021_fig8.yaml` (a campaign of 100 s) reproduces Fig. 8
  of Häger & Pfister (32 GBd over 10 × 100 km): linear equalisation within 0.06 dB, DBP
  with 2, 4 and 500 steps per span within 0.15 dB, except the DBP with 4 steps from 5 to
  8 dBm, 0.3 to 1.1 dB above the figure. With uniform or Bosco's steps
  the DBP with 2 steps falls 1.7 to 4.9 dB below the figure: the steps decide the curve.
- `NonlinearLength::Step` of the back-propagation (`comnum_dsp::compensation::dbp`), the
  `dbp` block `nonlinear_length: step` and `Ssfm.backpropagate(nonlinear_length="step")`:
  the nonlinear step takes the power at the middle of the step times the step, the
  convention of the code of Häger & Pfister, instead of the power integrated over the
  step (`effective`, the default, unchanged). With it their Fig. 8 is reproduced: the
  DBP with 4 steps per span is within 0.09 dB up to 6 dBm and 0.24 and 0.33 dB above at
  7 and 8 dBm, against 0.29 to 1.07 dB above from 5 to 8 dBm with the default.

### Fixed

- `tools/publish_crates.sh` stopped at the first rate limit of crates.io instead of
  waiting: the error names a date ("try again after Wed, 04 Nov 2026 21:58:29 GMT"), the
  script looked for a number of seconds, and the `grep` that found nothing ended the
  script under `set -euo pipefail` (the first run of v0.2.0 published five crates). The
  delay is read from the date or the seconds, 10 minutes otherwise, and the reading
  cannot fail. The workflow `publish-crates.yml`, started by hand, publishes the crates
  of a tag already pushed with the script of the branch.

## [0.2.0] — 2026-11-04

The first public release: the Rust crates on crates.io, the Python package `comnum` on
PyPI and the command line `comnum`.

### Crates and layers

- Fourteen crates in five layers whose dependencies point downward only
  (`docs/ARCHITECTURE.md`, decisions in `docs/adr/`): `comnum-core` and `comnum-math` (0),
  `comnum-dsp` (1), `comnum-fec`, `comnum-mapping`, `comnum-waveform`, `comnum-mimo`, `comnum-channel`,
  `comnum-hardware`, `comnum-metrics` (2), `comnum-sim` (3), `comnum-spec`, `comnum-systems` and the
  facade `comnum` (4), with the features `optical` and `spec`.
- `comnum-core`: the multi-stream containers (`Bits`, `Llr`, `Symbols`, `Labels`,
  `Signal`, `DualPol`), the verb traits (`Encode`, `Decode`, `Map`, `Demap`, `Modulate`,
  `Demodulate`, `Precode`, `Detect`, `Propagate`, `Impair`), the unit newtypes, one
  error type for every crate, and the generator `SimRng` (xoshiro256\*\*) with one
  stream per `(seed, experiment, condition, trial)`.
- `comnum-math`: special functions, Gauss–Hermite quadrature, FFT plans, complex linear
  algebra (QR, Cholesky, SVD), nearest-point search, the split-step solvers of the NLSE
  and the Manakov equation, GF(2) and GF(2^m), exact integers, the Gray code,
  bisection and golden-section search.
- MSRV 1.85, edition 2024, licence MIT OR Apache-2.0; no `unsafe` in the library.

### Blocks

- Mapping: QAM, PSK, PAM, OOK and custom constellations with Gray labels, decisions,
  exact and max-log LLRs; sources (fair bits, PRBS, uniform, Maxwell–Boltzmann and
  Gaussian symbols); differential M-PSK; the closed forms of the error rates and of
  the information rates (MI, GMI, with priors).
- Coding: CRCs and the Gold scrambler of 5G NR; block, random and QPP interleavers;
  convolutional codes (Viterbi, BCJR) and their puncturing (IEEE 802.11, DVB-S); LTE
  turbo codes with the 188 QPP interleavers of TS 36.212; the LDPC code of 5G NR (both base
  graphs, lifting, filler bits, the circular buffer and the bit interleaver) and its
  polar code (the polar sequence, puncturing, shortening, repetition, parity-check bits,
  the input and coded-bit interleavers), from the tables of TS 38.212; LDPC codes (PEG, repeat-accumulate, alist files; sum-product,
  normalised and offset min-sum, flooding or layered); polar codes (SC, CRC-aided
  SCL); Reed–Solomon codes over any field with erasures; shortened binary BCH codes;
  constant-composition distribution matching; BI-AWGN capacity and the normal
  approximation.
- Waveforms: OFDM and DFT-spread OFDM with resource grids, pilots, LS and LMMSE
  channel estimation, Schmidl–Cox synchronisation and MIMO-OFDM detection; the
  distribution of the PAPR and its reduction (clipping and filtering, SLM, PTS, tone
  reservation, ACE, companding); constant-envelope OFDM (Thompson et al. 2008); 5G NR
  (and LTE) numerologies and slot modulation, the synchronisation signal block (PSS,
  SSS, PBCH DMRS), the cell search and the DMRS of the PDSCH over a slot, checked
  against py3gpp;
  continuous-phase modulation (CPFSK, MSK, GMSK, raised-cosine pulses) with sequence,
  quadrature and differential detection.
- MIMO: ZF, MMSE, SIC, ML, sphere and K-best detection with soft outputs; message
  passing for large systems, LAMA (Jeon et al. 2018) and OAMP (Ma & Ping 2017), with
  their state evolution and the recovery thresholds of LAMA (detectors `amp` and
  `oamp`); the receiver of a link, orthogonal space-time block codes, eigenmode and zero-forcing precoding,
  capacity.
- Channels: AWGN; flat Rayleigh and Rician fading, SISO and MIMO, with Kronecker
  correlation; tapped delay lines (EPA, EVA, ETU, ITU-R M.1225) with Doppler; the CDL
  profiles of 3GPP TR 38.901 between antenna arrays; optical fibre (linear, split-step
  Fourier in double or single precision, Manakov with PMD), EDFA, distributed Raman
  amplification and inter-channel stimulated Raman scattering, the GN and EGN models
  (their integration grid follows the width of the band, and the phased-array factor
  of the coherent accumulation is integrated exactly over every cell).
- Blind estimation: fourth-order cumulants, modulation classification by cumulants
  (Swami & Sadler 2000) and by likelihood (Wei & Mendel 2000), the M2M4 SNR (Pauluzzi &
  Beaulieu 2000), the symbol rate by cyclostationarity (Gardner 1991); the `classify`
  block.
- Hardware: power amplifiers (Rapp, Saleh, memory polynomial), Wiener phase noise,
  frequency offset, IQ imbalance; DAC and ADC (uniform quantisation with clipping,
  effective number of bits, clock jitter, bandwidth, zero-order hold) with the closed
  forms of their noise; lasers, phase, Mach–Zehnder and IQ modulators,
  photodiodes with shot and thermal noise, the 90° hybrid, the coherent receiver, the
  WDM transmitter.
- Receiver DSP: pulse shaping and FIR filtering, resampling, chromatic-dispersion
  compensation (exact, frequency sampling, Savory's FIR, the least-squares FIR of Eghbali
  et al. 2014 over the whole band or the band of the signal), digital back-propagation (one and two polarisations), the n×n
  adaptive equaliser (CMA, RDE, NLMS, DD-LMS, Kikuchi's initialisation), carrier
  recovery (fourth-power FOE, Viterbi–Viterbi, blind phase search, DD-PLL), Gardner
  clock recovery, frame synchronisation, digital predistortion.
- Metrics: error counts and rates, SNR, EVM, MI and GMI estimators, the rates of a
  receiver's posterior, PAPR and CCDF, Welch PSD, ACLR.
- Systems: the DVB-S2 physical layer (ETSI EN 302 307-1) from the BBFRAME to the
  scrambled PLFRAME, with its BCH and LDPC codes and the 28 MODCODs; probabilistic
  amplitude shaping (Böcherer, Steiner & Schulte 2015) with the bit mapper of the
  paper.

- The SNR-loss budget of an OFDM receiver of Speth, Fechtel, Fock & Meyr (*IEEE Trans.
  Commun.* 47(11), 1999): `comnum_waveform::ofdm::budget` (`estimator_loss_db`,
  `estimator_gain`, `noise_budget`, `timing_noise_power`, `cfo_noise_power`,
  `doppler_noise_power`, `max_cfo`, `max_doppler`), and the sampling clock offset
  `comnum_hardware::oscillator::{sampling_offset, ClockOffset}` (block `clock_offset`;
  Python `ofdm_budget`, `ofdm_timing_noise`, `clock_offset`, `blocks.ClockOffset`).
  Validated against the paper (`validation/tests/synchronisation/speth1999.rs`, card `speth1999`): Figs.
  2 and 7 within their reading precision, Fig. 3 (AWGN) and eqs. (40), (47) by
  simulation within 0.85 %. No existing result changes.

- The two-dimensional Wiener interpolation of pilots of Hoeher, Kaiser & Robertson
  (*Proc. IEEE ICASSP* 1997): `comnum_waveform::ofdm::wiener` (`Wiener2d` on any pilot
  set, the `n_taps` nearest pilots by their weighted distance, `Correlation2d` with a
  uniform or Jakes Doppler spectrum and a uniform delay spectrum or a
  `PowerDelayProfile`); Python `Wiener2d`. Validated against Figs. 2 and 4 of the paper
  (`validation/tests/synchronisation/hoeher1997.rs`, within 3.6 % on the 2-D filters). The robust
  estimator of Li, Cimini & Sollenberger (*IEEE Trans. Commun.* 46(7), 1998),
  `ofdm::wiener::RobustDesign` (the MSE of eq. (57), the L-tap filter of eqs. (69)–(74);
  Python `RobustDesign`), validated against their Figs. 3 and 4 within 0.26 dB
  (`validation/tests/synchronisation/li1998.rs`): the figures count the taps of the design delay spread
  as floor(K t_max / T_s) + 1 where eq. (56) prints the ceiling. No existing result
  changes.

- The adaptive algorithms share their pieces (`docs/adr/0015-adaptive-error-laws-and-loop-filters.md`):
  `comnum_dsp::adaptive` holds the error laws (`ErrorLaw`: `ConstantModulus`,
  `RadiusDirected`, `Reference`, `Decision`), the update rules (`UpdateRule`: LMS,
  normalised, sign-error) and the loop filters (`LoopFilter`: `ProportionalIntegral`,
  `BilinearPi`). `AdaptiveEqualizer` runs any law with any rule (`run_with`, the field
  `update_rule`, block parameter `update_rule`, Python `update_rule=`); `GardnerLoop` and
  `ddpll` use the loop filters. The outputs of the equaliser, the Gardner loop and the
  DD-PLL are bit-identical before and after (33 arrays on fixed inputs).

- The rank-p LMMSE channel estimator of Edfors et al. (*IEEE Trans. Commun.* 46(7), 1998):
  `comnum_dsp::estimation::{LowRank, ls_noise_factor}` (the estimator of eqs. (8)–(9),
  its MSE with design mismatch, eq. (10), and its floor, eq. (11); beta of a
  constellation) and the channel of random delays of their Sec. II,
  `comnum_waveform::ofdm::estimation::RandomDelayProfile`; Python `LowRank`,
  `ls_noise_factor`, `random_delay_correlation`. Validated against Figs. 4–6 of the
  conference version (`validation/tests/synchronisation/edfors1998.rs`, within 5.9 % on the MSE; the
  synchronized channel needs M = 5 impulses, not given by the paper). No existing result
  changes.

- FM sound broadcasting, for measured signals: `comnum_dsp::fm` (the modulator, the
  polar discriminator, the pre- and de-emphasis of ITU-R BS.450-4, the de-emphasis within
  0.1 dB of the RC curve at 15 kHz); `comnum_systems::fm::mpx` (the stereophonic
  multiplex of the pilot-tone system, BS.450-4 Sec. 2.2: transmitter and stereo decoder,
  40 dB of separation); `comnum_systems::fm::rds` (the RDS of NRSC-4 / EN 50067: the
  biphase symbols and their demodulator by the Gardner loop and the Viterbi–Viterbi phase
  of order 2, the block code with the offsets of Table A.1, the synchronisation, the
  programme service name, the radiotext and the clock time with the characters of Figure
  E.1 and the dates of Annex G). `comnum_dsp::frontend::{resample_rational,
  resampling_filter}`: the filter of `select_channel` for signals already at baseband.
  Python: `fm_modulate`, `fm_discriminator`, `fm_preemphasis`, `fm_deemphasis`,
  `fm_multiplex`, `fm_stereo_decode`, `rds_group_bits`, `rds_differential_encode`,
  `rds_receive`, `resample_rational`. Checked end to end on a simulated station; no
  measured station yet (the indoor capture is at 4 dB of CNR). No existing result
  changes.

- The LTE downlink as a terminal reads it first, for measured signals: the PSS
  (Zadoff–Chu, `comnum_math::sequences::zadoff_chu`), the SSS, the CRS, the PBCH elements,
  transmit diversity on 2 and 4 ports and the grid with its empty DC subcarrier of TS
  36.211 (`comnum_waveform::ofdm::lte`); the BCH of TS 36.212 Sec. 5.3.1 (CRC masked by
  the number of ports, the tail-biting code (133, 171, 165), the rate matching) and the
  fields of the MIB (`comnum_systems::lte::{bch, mib}`); the frames of a cell for
  simulation (`lte::cell::Downlink`); the cell search at 1.92 MS/s (PSS over a grid of
  frequency offsets, the offset refined on the prefixes, SSS) and the MIB of every frame,
  its timing tracked on the PSS against the drift of the sampling clock
  (`lte::search::{cell_search, decode_mib}`). Tail biting in `comnum_fec::conv`
  (`Trellis::encode_tail_biting`, the wrap-around Viterbi algorithm `viterbi_tail_biting`
  of Shao, Lin & Fossorier 2003). A front end for captures, `comnum_dsp::frontend::
  select_channel`: the DC offset removed, the channel shifted to 0 Hz and resampled by the
  exact rational ratio of the two rates under an 80 dB Chebyshev-windowed filter. Python:
  `select_channel`, `zadoff_chu`, `lte_pss`, `lte_frame`, `lte_cell_search`,
  `lte_decode_mib`; the example `lte_mib` reads a SigMF recording (a HackRF capture). On a
  capture of a 20 MHz cell of band 28 (HackRF One at 15.36 MS/s, not committed) the MIB
  of 100 frames of 100 decodes, and the oscillator error measured on the carrier and on
  the frame timing agree (+17.0 and +16.8 ppm). `Crc::crc16` is also the CRC16 of LTE. No
  existing result changes.

- The PDSCH of 5G NR, `comnum_systems::nr`: the modulation mapper of TS 38.211 Sec. 5.1
  (QPSK to 1024-QAM), the MCS tables and the transport block size of TS 38.214 Sec.
  5.1.3, the transport channel of TS 38.212 Sec. 7.2 (TB CRC, code block segmentation,
  LDPC, rate matching per code block) with the soft buffers of a HARQ process, and one
  slot of a single-layer PDSCH with its DM-RS, a precoder per PRG and a receiver that
  estimates the precoded channel by robust 2-D Wiener filtering; `NrLdpc::combine` and
  `NrLdpc::decode_buffer` (soft combining of redundancy versions); `Tdl::draw_at` (the
  taps at given instants). Checked against TS 38.101-4 test 1-2 (TDLC300-100, 2 and 4
  RX): 70 % of the maximum throughput 2.09 and 1.99 dB below the requirements, within the
  range of the four companies of the RAN4 alignment (2018, anonymised in the card), the
  curves of two of them within 0.035 and 0.05 of throughput;
  `Pdsch::receive_known`, the receiver of a known channel; the documentation page `user_guide/nr_conformance` and the gallery example
  `systems/plot_06_nr_pdsch_conformance.py` (the curves recorded in
  `validation/results/ts38101_4_pdsch.json`) (`validation/tests/systems/ts38101_4.rs`, card
  `ts38101_4_pdsch`). No existing result changes
  (`Tdl::draw` is bit-identical).

- Python bindings of the NR PDSCH: `nr_mcs`, `nr_tbs`, `nr_constellation`,
  `NrTransportBlock`, `NrHarqProcess`, `NrPdsch`; the transmitter compared bit for bit
  with Sionna 2.2.0 (`TBEncoder`, three FRCs of TS 38.101-4, both base graphs, the
  scrambling) and py3gpp 0.6.0 (`nrTBS` on 108 allocations, the four redundancy versions,
  `nrPDSCH`), recorded in `tests/oracle/test_nr_pdsch_oracle.py`. py3gpp 0.6.0 is wrong on base
  graph 2 at Z_c = 64 and in `nrPDSCHIndices` (not used, documented).

- The path loss, line-of-sight probability, shadow fading and outdoor-to-indoor
  penetration of 3GPP TR 38.901 §7.4: `comnum_channel::pathloss` (`path_loss_db`,
  `shadow_fading_std_db`, `los_probability`, `uma_environment_height`,
  `building_penetration_db`, `breakpoint_m`) for RMa, UMa, UMi-Street canyon, InH-Office and
  the four indoor-factory sub-scenarios (Tables 7.4.1-1, 7.4.2-1, 7.4.3-1, 7.4.3-2), the
  breakpoints with the 3.0e8 m/s of the TR; Python `path_loss_db`, `shadow_fading_std_db`,
  `los_probability`, `uma_environment_height`, `building_penetration_db`. Equal to Sionna 2.2.0
  at 112 points (recorded, `tests/oracle/test_sionna_pathloss.py`).

- The TDL profiles of 3GPP TR 38.901 (TDL-A to TDL-E, Tables 7.7.2-1 to 7.7.2-5, derived
  from the CDL tables and scaled to a desired RMS delay spread, §7.7.3) and of the
  conformance tests of TS 38.101-4 (TDLA30, TDLB100, TDLC300, TDLD30, Annex B.2.1):
  `comnum_channel::multipath::Profile::{TdlA, …, TdlE, TdlA30, TdlB100, TdlC300, TdlD30}`,
  `Profile::{specular, with_delay_spread, tdl_params}`; the Ricean first tap of TDL-D, TDL-E and
  TDLD30, a specular component of Doppler 0.7 f_D (`TdlParams::specular`,
  `Tdl::specular`, `LOS_DOPPLER_RATIO`); block `tdl` with the names `TDLA30` … and
  `TDL-A` … and the parameter `delay_spread_s`; Python `power_delay_profile(name,
  delay_spread_s=)`, `TdlChannel(..., delay_spread_s=)`, `TdlChannel.specular`. The nine
  tables equal those of Sionna 2.2.0 (recorded, `tests/oracle/test_sionna_tdl.py`). Existing
  profiles and their realisations are unchanged (the random draws of a channel without a
  specular component are those of before).

- Fixed: 20 cluster angles of the CDL tables of `comnum_channel::cdl` were mistyped
  (CDL-A clusters 5–7 and 22, CDL-B 23, CDL-D 8–13, CDL-E 13–14; the worst, CDL-D 12 and
  13, had all four angles wrong). They now equal TR 38.901 V19.5.0 Tables 7.7.1-1 to
  7.7.1-5, checked entry by entry against the PDF and against the tables of Sionna 2.2.0
  (found on reading the report). The delays and powers,
  hence the power-delay profiles, were right; the spatial correlation and the Doppler of
  the CDL realisations change for these profiles.

- Training-based estimation of a flat MIMO channel (Biguesh & Gershman, *IEEE Trans.
  Signal Process.* 54(3), 2006): `comnum_mimo::estimation` with the LS, scaled LS,
  LMMSE and relaxed MMSE estimators of $S = H P + V$ (eqs. (4), (16), (26), (48)), the
  LS-SLS and LS-RMMSE variants that estimate the trace of $R_H$ from the LS estimate
  (eq. (17)), the closed-form MSE of every estimator for any training and a mismatched
  prior, the DFT training of eq. (10) and the water-filled training of the LMMSE (eqs.
  (41)–(44)), and the BLUE combination of the LS estimates of several training periods
  (Lemma 4, eq. (59)); Python `MimoTraining`, `blue_weights`, `blue_combine`,
  `blue_mse`. Validated against Figs. 1–4 and the paper's equations
  (`validation/tests/mimo/biguesh2006.rs`: 121 readings within 7.4 %, the Monte Carlo within
  1.9 % of the closed forms; Fig. 4 at t = r = 2 below 6 dB and Fig. 5 contradict the
  paper's own equations and are reported). No existing result changes.

- Four repetitions removed, the results unchanged: the iterations of the turbo decoder
  are one function, `comnum_fec::turbo::iterate`, shared by `TurboCode` (LTE) and
  `CcsdsTurbo`; `Trellis::recursive` is the case of one polynomial of
  `Trellis::recursive_parities`; the single-stream checks of the `Modulate` and
  `Demodulate` blocks of the waveforms (OFDM, UFMC, OTFS, CE-OFDM, FBMC) are
  `one_stream` and `check_input` of the crate; the LMMSE frequency interpolation of
  `ofdm::estimation::estimate` is the plan of `ofdm::wiener::Wiener2d` (one
  factorisation per set of taps, `Wiener2d::plan`, which also speeds `Wiener2d` up).
  The turbo decoders, the trellises and `estimate` are bit-identical before and after;
  the taps of `Wiener2d` now follow the order of the pilots (the same linear system,
  the validations of Hoeher et al. unchanged to five digits).

### Simulation

- `comnum-sim`: scenarios run on every condition of a grid by a parallel runner whose
  results do not depend on the thread count; stopping rules on errors, precision,
  trials and time; Wilson and normal intervals; callbacks, CSV and JSON reports with
  the version, the commit and the configuration.
- The confidence intervals of a proportion of Brown, Cai & DasGupta (*Statistical
  Science* 16(2), 2001): `comnum_sim::stats::BinomialInterval` (Wald, Wilson,
  Agresti–Coull, Jeffreys, Clopper–Pearson), `ErrorRate::interval`, the exact
  `coverage` and `expected_length` for X ~ Bin(n, p); in Python
  `ErrorRate.interval(method=...)`, `sim.interval_coverage` and `sim.interval_length`.
  `comnum_math` gains `ln_binomial_pmf` (shared with the Reed–Solomon error
  probabilities), `beta_inc` and `beta_inv`. Validated against the paper
  (`validation/tests/simulation/brown2001.rs`, cards `brown2001_coverage` and `brown2001_table5`):
  the Wald coverages of Tables 1–2 to the printed digits, eq. (3), the limits of Sec.
  3.2 and 4.1.1, the crossings of Fig. 8 and the 252 Jeffreys limits of Table 5; the
  infima of the Wilson coverage over gamma >= 5 and 10 lie 0.001 to 0.002 below the
  paper (not explained). The runner still reports the Wilson interval: no existing
  result changes. Gallery `simulation/plot_04_brown2001_fig5.py`.

### Specifications and command line

- `comnum-spec`: campaigns written as YAML, JSON or TOML files (grid, link of blocks,
  metrics, stopping rule, outputs), 57 blocks with typed parameters and ports,
  expectations checked against closed forms and published curves, the search of
  operating points, the time of every block (`profile`), recordings (SigMF, raw IQ,
  NPY) as sources and as dumps, and a JSON Schema of the blocks. SigMF 1.x: every
  sample format (little and big endian; unsigned types centred by 2^(b-1), as
  sigmf-python), several channels, capture headers, trailing bytes, non-conforming
  datasets, `.sigmf` archives, centre frequencies and annotations; checked against
  sigmf-python.
- Blocks of other crates join the registry with `comnum_spec::blocks::register` (ADR 0006).
- Link theory: the bit error rates of equalisation with an imperfect channel estimate
  and of DPSK over Jakes' fading (Chang & Su 2002); the output series and in-band
  distortion of a nonlinear amplifier driven by OFDM (Banelli & Cacopardi 2000); the
  Bessel function J0; the exact Gray BER of PAM and rectangular QAM (Cho & Yoon 2002)
  and the density of the phase of a carrier in noise.
- CE-OFDM receivers and theory: the basic linear and enhanced receivers of Ahmed &
  Zeidler (2015) and the near-optimum GAMP receiver of López Morales et al. (2022); the
  spectrum and the powers of the intermodulation products (Guerreiro et al. 2015), the
  99 % bandwidth (Pacheco & Hatzinakos 2006), the optimum asymptotic gain (Guerreiro et
  al. 2016), the Bussgang analysis of the linear receivers per subcarrier and the effect
  of a cycle slip (Ahmed et al. 2012); the block `ce_ofdm_rx` takes a `receiver`.
  Reproduced against Figs. 1 of Guerreiro et al. 2016 and Pacheco & Hatzinakos 2006,
  Fig. 3 of López Morales et al. 2022 and Fig. 6 of Ahmed & Zeidler 2015
  (`validation/tests/multicarrier/ce_ofdm.rs`); a misprint in eq. (8) of Ahmed & Zeidler 2015.
- Chirp spread spectrum, the modulation of LoRa (`comnum_waveform::css`, Python `Css`):
  the chirps of Chiani & Elzanaty (2019) at any oversampling, with the waveform of
  Vangelista (2017) and FSK for comparison, the noncoherent DFT receiver, a same-SF
  interferer; the exact SER and its approximations, the cross-correlation, the spectrum
  in Fresnel functions and its lines, the interference pattern in closed form and the
  SER and FER under interference (Afisiadis et al. 2020). Reproduces Table I of Chiani
  & Elzanaty, Figs. 2 and 7 of Afisiadis et al. and Fig. 1 of Vangelista; a sign
  misprint in eq. (58) of Afisiadis et al. Adds `comnum_math::bessel_i0e`.
- Ergodic and outage capacity of Rayleigh MIMO channels in closed form
  (`comnum_mimo::capacity::{ergodic_rayleigh, ergodic_rayleigh_limit, outage_rayleigh,
  outage_capacity_rayleigh, wishart_eigenvalue_density}`, Python `ergodic_capacity`,
  `outage_probability`, `outage_capacity`), after Telatar (1999): Theorem 2, eqs. (13)
  and (16)–(18), Figs. 1–4. Adds `comnum_math::{erf, ln_gamma, gamma_p, expint_e1}`.
- Capacity and cutoff rate of CM and BICM over AWGN and Rayleigh fading
  (`comnum_mapping::bicm`, Python `cm_capacity`, `bicm_capacity`, `cm_cutoff_rate`,
  `bicm_cutoff_rate`) and set-partitioning labels (`Constellation::set_partitioning`),
  after Caire, Taricco & Biglieri (1998): Figs. 4–7; the "more than 3 dB" of Sec. III-C
  is 2.55 dB. The kernels of `theory::mi` and `theory::gmi` are shared with it.
- Pilot-based gain correction of OFDM against a cochannel interferer
  (`comnum_waveform::ofdm::correction`, Python `gain_limited_correction`,
  `sdr_gain_limited`, `sdr_optimum_correction`), after Cimini (1985): eqs. (20), (21),
  (25), Figs. 3–7 by simulation of his system; eq. (19) lacks a $-1$, the coherence
  bandwidth of eq. (23) is $1/(4\Delta)$, and the "6–7 dB" of the text is 4.5 dB on
  Fig. 5.
- The comb interpolations of Coleri et al. (2002): second order (eq. (19), with
  $\alpha = l/L$), not-a-knot cubic spline, the band-limited interpolator of MATLAB
  `interp` and the time-domain interpolation (`comnum_dsp::estimation::{
  quadratic_interpolation, spline_interpolation, lowpass_interpolation}`,
  `FrequencyInterpolation::{SecondOrder, Spline, LowPass, TimeDomain}`, Python
  `ofdm_estimate(method=...)`); their ranking of Sec. VI-B holds only when the comb
  oversamples the channel.
- Filtered multicarrier: FBMC/OQAM with the PHYDYAS prototype, polyphase modulator and
  demodulator, OQAM staggering and the intrinsic interference (`comnum_waveform::fbmc`,
  Python `Fbmc`, `oqam_stagger`, `oqam_destagger`), and UFMC with Dolph–Chebyshev
  sub-band filters (`comnum_waveform::ufmc`, `comnum_dsp::window::chebyshev`, Python `Ufmc`,
  `chebyshev_window`), after Farhang-Boroujeny (2011) and Schaich & Wild (2014).
  Bussgang's complex gain and distortion power of any memoryless amplifier
  (`comnum_hardware::gaussian_input::bussgang`, Python `amplifier_bussgang`). Reproduces
  Tables 1–3 and Figs. 7, 10, 11 of Bouhadda et al. (2014) (the curves of their Fig. 7
  are at an input back-off of 8 dB, not 4 dB) and Figs. 2 and 4 of Nissel & Rupp
  (2017) for OFDM and CP-OFDM; their eqs. (16)–(17) are the Rayleigh closed forms
  already in `comnum_mapping`.
- OTFS with rectangular pulses and one prefix per frame (`comnum_waveform::otfs`: ISFFT
  and Heisenberg transform, the sparse effective channel of Theorem 1 of Raviteja et al.
  2019 and the general one of their eq. (13)), and the delay–Doppler channel of
  discrete paths with one Doppler shift each (`comnum_channel::multipath::DelayDoppler`,
  realised as `Taps`); detection with the MMSE detector of `comnum-mimo`. Python `Otfs`,
  `delay_doppler_paths`.
- Optical wireless channels (`comnum_channel::owc`): the indoor channel of a rectangular
  room with Lambertian emitters and reflections of every order, computed recursively on
  the elements of the surfaces (Barry et al. 1993), with the illuminance of LED lights,
  the −3 dB bandwidth and the split of on–off keying into signal and interference
  (`owc::indoor`); free-space optics with log-normal, gamma–gamma and negative
  exponential turbulence, pointing errors and the attenuation of fog (`owc::atmospheric`,
  `Fso` implements `Propagate`); the PIN-FET receiver of Komine & Nakagawa (2004)
  (`comnum_hardware::optical::PinFetReceiver`), gamma variates (`SimRng::gamma`) and the
  modified Bessel function $K_{\nu}$ (`comnum_math::{bessel_k, ln_bessel_k}`). Reproduces
  the powers of the four configurations of Barry et al. (1993) and the bandwidths of
  three of them, Figs. 3, 4, 6, 8 and 9 of Komine & Nakagawa (2004), and Figs. 3 and 6–8
  of Al-Habash, Andrews & Phillips (2001), whose exponent 7/6 of eqs. (19) and (26) is
  5/6. Python `OwcRoom`, `OwcIllumination`, `OwcImpulseResponse`, `PinFetReceiver`,
  `Fso`, `GammaGamma`, `PointingError` and helpers.
- Validation cards (`validation/cards/`): one file per algorithm with its inputs, the
  expected outputs and their tolerance, and the exact source of the expectation, run by
  `tests/test_cards.py` and checked by a JSON Schema.
- DRY pass: `comnum_math::{gaussian_nodes, log_sum_exp_iter, normal_pdf, simpson}`,
  `comnum_math::fft::filter`, `comnum_dsp::signal::map_envelope` and
  `comnum_dsp::compensation::dpd::polynomial_term` replace copies across the crates.
- Comparisons with other libraries: the reference vectors of Sionna (CRC, convolutional
  and turbo codes, bit for bit), py3gpp (5G NR), sigmf-python, next to OptiCommPy,
  GNPy and AFF3CT; a documentation page gathers them.
- The command `comnum` (`cargo install comnum-spec`): `run`, `check`, `verify`,
  `conditions`, `blocks`, `schema`.
- `specs/`: the example campaigns, and `specs/validation/` checked against the
  literature.

### Validation

- The closed form of the ISRS GN model of Semrau, Killey & Bayvel (*JLT* 37(9), 2019),
  `comnum_channel::optical::gn::isrs_closed_form_eta` (eqs. (5), (10), (11): the SPM and
  the XPM of every interferer with the first-order tilt of inter-channel stimulated Raman
  scattering, the SPM accumulated as $n^{1 + \varepsilon}$) and the coherence factor
  $\varepsilon$ of Poggiolini (*JLT* 30(24), 2012, eq. (22)), `coherence_factor`;
  `comnum.gn_isrs_closed_form` in Python. Validated against the dashed curves of Figs.
  4a, 4b and 5 of the paper on its 251-channel, 10 THz link (cards `semrau2019_fig4a`,
  `semrau2019_fig4b`, `semrau2019_fig5`): within 0.12 dB without ISRS and 0.25 dB with
  it away from the band edges, the change by ISRS against the power transfer within
  0.14 dB, ε = 0.151 against 0.15. Found: the last term of eq. (10) of the preprint is
  not dimensionless and is left out (the closed form is 0.35 to 0.7 dB below the paper's
  at the band edges under ISRS); eq. (3) gives a power transfer of 6.5 dB where the text
  says 6.3. No existing result changes.
- The DGD of `PmdLink` against Foschini & Poole (*JLT* 9(11), 1991): Maxwellian (Sec. V,
  Fig. 3: the mean, the mean over the rms, the quartiles, the density at the mode within
  1 % of the figure), the components of the input PMD vector i.i.d., the mean DGD of
  `PmdLink::random` growing as the square root of the length (eq. (18)); cards
  `foschini1991_fig3` and `foschini1991_eq18`. Found: the output PMD vector of the model
  is not isotropic (no rotation follows the last section); the DGD is unaffected. The
  module "EDFA and PMD" reaches level A. Ip & Kahn 2008 (`ip2008`) and Saul 2004
  (`saul2004`) are the references of the next validations.
- `upfirdn` convolved the upsampled signal by FFT whatever its length: a 120 s capture
  at 2 MS/s through `select_channel` to 153.6 kHz (up 48, down 625) asked for 11.5 G
  samples and was killed. Beyond 64 Mi upsampled samples the direct polyphase sum runs
  instead, which allocates nothing (the capture in seconds); the results are unchanged
  below. Found by the AIS receiver on a capture.
- AIS, the automatic identification system of ships (ITU-R M.1371-5):
  `comnum_systems::ais` (the packets of Annex 2 through GMSK at 9600 bit/s with NRZI,
  a receiver for a channel of a capture: polar discriminator, half-bit integrator,
  frequency offset removed, a bit clock from the zero crossings; the messages 1-5, 18
  and 24 of Annex 8; the `!AIVDM` sentences of NMEA 0183) and `comnum_systems::hdlc`
  (the HDLC framing of ISO/IEC 13239: flag, bit stuffing, the CRC-16/X-25 frame check
  sequence, NRZI). Python `ais_transmit`, `ais_receive`, `ais_decode`,
  `ais_position_report`, `ais_aivdm`, `ais_messages`, `ais_front_end_rate`; the Rust
  example `ais` on a SigMF recording. Checked by the CRC catalogue (check value and
  residue), the recorded decoding of pyais 3.3.1 (`tests/oracle/test_ais_oracle.py`),
  and a simulated ship through a capture at 2 MS/s; 9 packets of 10 at 10 dB of SNR in
  the 25 kHz channel. No ship decoded from a capture yet (30 s indoors: no packet).
- Windowed OFDM and the output back-off of a Rapp amplifier, for Figs. 8 and 9 of Saul
  (*Proc. IEEE VTC2004-Fall*, 2004): `Ofdm::windowed` (the raised-cosine window of whole
  blocks over the guard interval, the postfix of a block overlapping the ramp of the next;
  Python `Ofdm.windowed`) and `Rapp::scale_for_output_backoff` (the input scale for an
  output back-off, eq. (3) of the paper, by bisection; Python `pa_rapp(obo_db=)`). Cards
  `saul2004_fig8` and `saul2004_fig9`, orange: the recursive-clipping curves (`ClipFilter`)
  of the PSD after the amplifier against the Eb/N0 loss are reproduced (QPSK within 0.2 dB
  from -31 to -78 dBc, 16-QAM at both ends), the PSD floors of ACE too (-67.4 and -47.0
  against -67 and -46.5 dBc), but comnum's clipping-based `Ace` reaches them at a third
  of the paper's loss: the paper's smart gradient projection extends the points further.
  `Card::inputs_matching` lets a test take the abscissae of a figure from its card. No
  existing result changes.
- The receiver of Ip & Kahn (*JLT* 26(20), 2008, Fig. 3(b)) and its Fig. 12 (BP with one
  step per span against the distance): `PulseShape::Rz` (the field of the 50 %
  sinusoidal carver, `pulse_shape("rz")`), `comnum_dsp::filter::Butterworth` (a low-pass
  of any order by the bilinear transform, second-order sections; Python
  `butterworth_lowpass`), `comnum_dsp::equalizer::ls_equalizer` (the fractionally
  spaced least-squares equaliser of a block on known symbols), and
  `comnum_metrics::phase_error_std` (the s.d. of the phase error after the constant
  gain and phase; Python `phase_error_std`). Card `ip2008_fig12`, orange: the AWGN limit
  of the ASE (closed form within 8 % of the figure, measured at 3 samples per symbol
  within 0.6 % of the closed form), BP-SSFM10 at M/K = 3 up to 50 spans and the claims
  of the text are reproduced; the nonlinear penalty of the figure is larger than
  comnum's at every distance (linear equalisation 0.114 against 0.204 rad at 25 spans),
  not explained: the model reproduces Häger & Pfister 2021 within 0.13 dB, the
  equaliser is not the cause, and no single scale of the nonlinearity reproduces the
  whole figure. No existing result changes.
- `GardnerLoop::run` panicked when a loud signal drove its timing back before its
  first two output samples (an index below zero; reachable from Python by
  `gardner_clock_recovery`): the output index now stays at 2 at least. Found by the RDS
  demodulator; the results of a signal of moderate level do not change.
- TS 36.211 V18.0.2 and TS 36.212 V18.1.0 downloaded: Table 6.11.2.1-1 (the 168 SSS
  indices) verbatim in `ofdm/lte.rs::the_sss_indices_are_table_6_11_2_1_1`; the 188 rows
  of the QPP table of the LTE turbo code (Table 5.1.3-3), transcribed from Sionna, are
  identical to those of the standard (literature entries `ts36211`, `ts36212`).
- No Rust panic reaches Python (ADR 0016): `tests/test_no_panic.py` calls every
  function and every method of the package with degenerate arguments and fails on a
  `PanicException`. It found two: `Constellation::energy_with` and `LowRank::mse_floor`
  now return `Result` (`Error::Shape` for probabilities or a correlation of another
  size; `ValueError` in Python). The length and index preconditions of the kernels
  (FFT, `matvec`, the split-step solvers) stay documented panics.
- A result is checked in one place (`docs/ARCHITECTURE.md`, "Where a test goes"):
  `tests/test_performance.py` no longer repeats what CI checks elsewhere, the error
  rates of QAM, PSK and PAM over AWGN and the mutual information of 16-QAM (the
  specifications `proakis_awgn` and `information_rates` of `ci_specs`) and the
  diversity of Alamouti and zero forcing, directly and as a chain
  (`specs/mimo_diversity.yaml`): 17 cases and 137 lines fewer. The Python tests marked
  `slow` (the WDM links, the dual-polarisation back-propagation, 79 of the 105 s of the
  suite) run on one runner of CI, Linux with Python 3.12, instead of nine.
- The levels of `docs/MATURITY.md` are computed, not written: every item of evidence of
  `validation/maturity.yaml` declares its kind (the evidence of the cards, and `self`
  for self-consistency), the level is A with a recording, table, curve or claim, else
  B with a closed form, else C; `maturity_table.py --check` fails on an item whose kind
  is none of the kinds of the cards it cites. The space-time block codes move from A to
  B (their evidence is the designs of Tarokh et al. and the closed form of MRC); the
  other 67 modules keep their level.
- Every validation card says what its expected values are, `evidence`: a closed form,
  a table (numbers printed verbatim), a curve (points read on a figure), a claim of
  the text (a range) or a recording of a tool, apart from where they come from
  (`source.kind`: paper, standard or tool; `closed_form` is no longer a source).
  `cards.py --check` holds a recording to a tool and every tolerance but an exact one
  to its `why`; `docs/LITERATURE.md` has a column *Evidence* (27 documents with a
  closed form, 19 with a table, 29 with a curve, 10 with a claim, 2 with a recording).
- The tree has one folder per notion at its root: `benches/` moves to
  `benchmarks/rust/` and the speed against OptiCommPy to `benchmarks/opticommpy/` (with
  `aff3ct/` and `libraries/`); the synthetic capture of `data/` to `examples/data/`; the
  recipes of the `justfile` and the examples write their reports under
  `target/results/` instead of `results/` at the root (`comnum run` keeps `results/` by
  default, in the directory where it is run).
- `docs/api-duplicates.txt` gives every accepted name the number of modules that may
  define it and its reason (the 100 names that had none reviewed: no copy among them);
  `api_index.py --duplicates --check` fails when a name is defined in more modules than
  accepted, so that a new copy of `decode` or `estimate` no longer passes unseen.
- `cards.py --check` fails on a validation test named after an entry of
  `validation/literature.yaml` that loads no card; the 15 tests that still keep their
  published values in the code are listed in `validation/cards/uncarded.txt`, a list
  that only shrinks.
- The four source files of more than 1 200 lines split by notion, the public paths
  unchanged (`docs/ARCHITECTURE.md`, "File size"; `tools/test_layout.py` warns above
  1 200 lines): `comnum_channel::multipath::{taps, tdl, delay_doppler, echoes}`,
  `comnum_math::nlse::manakov`, `comnum_fec::ccsds::{ldpc, turbo}`, and the MIMO
  bindings (`amp`, `estimation`); the same 667 unit tests.
- `just check` is three recipes (`check-rust`, `check-tests`, `check-python`) that the
  jobs of CI run as they are, so that the two cannot differ; the validation
  specifications of CI are listed once (`ci_specs` of the `justfile`); `just regen`
  rewrites every generated file; the Python environment is `uv sync --locked` at the
  versions of `uv.lock` (`just setup-py`), locally and in CI.
- One place per kind of test (`docs/ARCHITECTURE.md`, "Where a test goes"), checked by
  `tools/test_layout.py` in `just check`: the 72 files of `validation/tests/` grouped into
  eleven theme folders, each one test binary (`cargo test -p comnum-validation --test
  <theme>`), which halves the build of the validation tests (28.7 s to 12.8 s) with the
  same 188 tests; the harness of TS 38.101-4 moved to `comnum_validation::ts38101_4`, its
  exploration of the RAN4 alignment conditions to the example
  `validation/examples/ts38101_4_alignment.rs`; the Python tests that compare with a
  recorded tool gathered in `tests/oracle/` beside their recordings. The `mod literature`
  checks of one item against one document stay next to the code.
- `literature` unit tests check the tables, examples and closed forms of the documents
  of `references/` (ITU-R M.1225, 3GPP TS 38.212 and TR 38.901, IEEE 802.11-2020, ETSI
  EN 300 421 and EN 300 744, CCSDS 131.0-B, and the papers they cite).
- `specs/validation/`: Proakis & Salehi over AWGN, information rates by quadrature,
  Häger & Pfister 2021 Fig. 5, the required SNR, MSK against BPSK, Thompson et al.
  2008 eq. (15), and Table 13 of EN 302 307-1 for the 28 DVB-S2 MODCODs.
- `comnum-validation`: the channel codes against 17 recorded AFF3CT configurations; the
  diversity orders of the MIMO detectors against Yang & Hanzo 2015, Table X; the CCDM,
  the information rates of shaping and PAS on the DVB-S2 codes against Schulte &
  Böcherer 2016, Böcherer, Steiner & Schulte 2015 and Liang & Kahn 2025; the EGN model
  against Carena et al. 2014, Fig. 1(a), and against the fourth-order noise of Dar et
  al. 2014, Sec. 3 (the EGN correction of the cross-channel interference gives 0.07 to
  0.72 dB less, and the split-step simulation of the paper's link confirms its values); the massive-MIMO uplink against Ngo, Larsson & Marzetta 2013, Figs. 1
  and 4; the RIS against Basar et al. 2019, Figs. 6 and 7; the blind phase search
  against the linewidth tolerances of Pfau, Hoffmann & Noé 2009, Table I; the limits,
  uncoded baselines and the 64-state convolutional code against Costello & Forney 2007;
  the step rule of the Manakov solver against Fig. 7 of Musetti et al. 2018; the
  self- and cross-channel interference of the Manakov solver against the band integral of
  the GN model (Poggiolini 2012); the PMD vectors, mean delays and random walk of the
  PMD sections against Gordon & Kogelnik 2000, and their pulse broadening against
  Sunnerud, Karlsson & Andrekson 2000; the scalar
  and Manakov split-step solvers against the exact two-soliton collision
  (Hirota 1973) of Sinkin et al. 2003, and the Manakov solver against the exact
  inelastic collision of two Manakov solitons of Radhakrishnan et al. 1997, and their
  cross-phase modulation against the walk-off theory of Chiang et al. 1996.
- The Python tests compare the blocks with the recorded outputs of OptiCommPy 0.11 and
  GNPy 3.0 (`tests/oracle/`) and reproduce the classical results of the textbooks.
- The DVB-S and DVB-T transmitters against the recorded outputs of the gr-dtv module of
  GNU Radio 3.10.12 (`tools/record_gr_dtv.py`, `tests/oracle/test_gr_dtv.py`): the outer coding
  and the I and Q pairs of the five punctured rates bit for bit, the cells of five DVB-T
  configurations (2K and 8K, QPSK to 64-QAM, rates 1/2 to 7/8, pilots and TPS) and the
  samples of four 2K symbols within 6e-8 after one real gain; the DVB-S2 PLFRAMEs of
  the 28 MODCODs in normal frames, the 24 of short frames with pilots and three Gold
  codes within 4e-8 at unit gain. No existing result changes.
- `docs/MATURITY.md` grades the evidence of every module.

- MIMO: the maximum-ratio (matched-filter) detector, `Linear::mr` and `"mr"` of
  `DetectorKind`, `mimo_detect`, `mimo_llr` and `mimo_estimate`, with the variance of
  the interference of the other streams; `comnum_mimo::massive::Uplink`, the uplink of
  multi-user massive MIMO with perfect or estimated CSI and the closed-form bounds on
  the rates of MR and ZF of Ngo, Larsson & Marzetta (2013).
- Reconfigurable intelligent surface: `comnum_channel::ris` (the two Rayleigh hops of $N$
  elements without line of sight, the gain of a configuration, the MGF and the mean SNR
  of the co-phased elements in the Gaussian approximation), the co-phasing
  `comnum_mimo::precoding::ris_co_phasing`, and the SER of PSK and square QAM from the MGF
  of the SNR, `comnum_mapping::theory::ser_mgf` (Basar et al. 2019).
- `comnum_mapping::differential::QuadrantQam`: square QAM whose quadrant is
  differentially encoded and whose points inside a quadrant are Gray-labelled (Pfau et
  al. 2009, Sec. III-A), decoded whatever multiple of $\pi/2$ the carrier recovery
  leaves.
- `PmdLink::random` and `PmdLink::with_mean_dgd` divide out the spread of the section
  DGDs (mean square 1.04 times the square of their mean): the mean DGD of a link was 2 %
  above its target.
- `comnum_math::nlse::StepRule::Fwm`: the step rule of Musetti, Serena & Bononi (2018),
  the first step of a span bounding the four-wave-mixing phase across the signal
  bandwidth (measured by `signal_bandwidth`), the next ones growing with the loss
  (`StepUpdate`), with an optional bound on the nonlinear phase. The Manakov solver
  takes by default 20 rad and 0.02 rad (`StepRule::FWM_DEFAULT`) instead of OptiCommPy's
  0.02 rad of nonlinear phase alone, which leaves 0.45 dB of error on `wdm_gn` and
  `raman_wdm`; the parameters `step_rule`, `fwm_phase_rad` and `bandwidth_hz` of the
  block `manakov` and `step_rule`, `fwm_phase`, `bandwidth_hz` of `comnum.ManakovSsfm`
  (`docs/adr/0013-manakov-defaults.md`).
- `comnum_math::nlse::NonlinearStep`: the Manakov solver takes, by default, the nonlinear
  phase at the middle of the step (`Midpoint`, the scheme of the scalar solver), or the
  trapezoidal mean of OptiCommPy (`Trapezoidal`, the former default), which smooths
  the cross-phase modulation of channels that walk off within a step;
  `ManakovSsfm::nonlinear`, the parameter `nonlinear_step` of the block `manakov` and
  of `comnum.ManakovSsfm`. The results of the Manakov solver change: 0.9 dB more NLI
  than before on a five-channel link with steps of 0.5 km, within 0.17 dB of the GN
  model.
- `FiberParams::slope_ps_nm2_km` and `Medium::beta3_s3_km`: the dispersion slope and the
  third-order dispersion $\beta_{3} = (\lambda / 2\pi c)^{2} (S \lambda^{2} + 2 \lambda D)$
  it gives, a cubic phase in the linear step of every propagator of the engine (the
  scalar and Manakov split-step, the PMD link, the back-propagation); 0 by default, the
  former behaviour. The parameter `slope_ps_nm2_km` of the fibre of the specifications
  and of `comnum.FiberParams`.
- `comnum_math::nlse::SamplingCheck` and `sampling_check`: the sampling conditions of a
  split-step run (Musetti et al. 2018, Appendix B), a rate of at least $\frac{3}{2} B$
  and a block longer than the walk-off $|\beta_{2}| 2\pi B L$, checked before every
  propagation of `Ssfm` and `ManakovSsfm` (`check_sampling`, on by default; the parameter
  of the blocks `ssfm` and `manakov` and of the Python classes), which refuse a field
  that fails them with the rate or the block it needs.
- One split-step engine for every propagator (`docs/adr/0014-one-fibre-propagator.md`):
  `ManakovSplitStep::run_fields` runs one or two fields with the gain, the birefringent
  sections of a PMD link (`Birefringence`) and any step rule, and `Ssfm`, `ManakovSsfm`
  and `ManakovPmd` call it; the scalar solver with fixed steps gives the same samples as
  before, bit for bit. `Ssfm::rule` takes another step rule than the fixed steps.
- CCSDS 131.0-B-5, TM Synchronization and Channel Coding (2023): `comnum_fec::ccsds`
  with the interleaved Reed–Solomon codeblocks of Sec. 4 (`CcsdsRs`: E = 8 or 16, depths
  1 to 5 and 8, virtual fill, the dual basis of Annex F, `to_dual_basis`), the turbo
  codes of Sec. 6 (`CcsdsTurbo`: 16 states, the permutation of Sec. 6.3 g), rates 1/2 to
  1/6), the (8160, 7136) LDPC code of Sec. 7.3 and the nine AR4JA codes of Sec. 7.4
  (`CcsdsLdpc`, with the encoders of the standard, the virtual zeros and the punctured
  bits); `comnum_systems::ccsds` with the convolutional code of Sec. 3
  (`Convolutional`, $G_{2}$ inverted at rate 1/2, Table 3-1), the randomizers of
  Sec. 10.4, the markers of Sec. 9 and the channel access data unit (`cadu`). Python
  `comnum.CcsdsRs`, `CcsdsLdpc`, `CcsdsTurbo`, `CcsdsConvolutional`,
  `ccsds_randomizer`, `ccsds_marker`, `ccsds_cadu`, and `LdpcCode.is_codeword`.
  Validated exactly against Tables F-1, 3-1, 6-2, 7-5, Annex G, the parity checks of
  Table 7-1 and Sec. 7.4.2 and the bits printed for the randomizers and the markers
  (card `ccsds131_exact`); the standard gives no error-rate figure.
- `comnum_fec::conv::Trellis::recursive_parities` (a recursive systematic code with
  several parity outputs), `comnum_fec::ldpc::LdpcCode::without_encoder` (a decoder whose
  encoder is external) and `comnum_math::gf2::Matrix::inverse` and `mul_vec`.
- The `rs` block of the specifications takes the primitive polynomial `poly`: its CCSDS
  recipe built the code on the field of `0x11D` instead of $x^{8} + x^{7} + x^{2} + x + 1$
  (`0x187`); a specification that followed the recipe now builds the code of CCSDS.
- DVB-T, ETSI EN 300 744 V1.6.2 (`comnum_systems::dvbt::Dvbt`, Python `comnum.Dvbt`):
  the non-hierarchical transmitter (the outer coding shared with DVB-S, the inner code,
  the inner interleaver `InnerInterleaver` with the symbol interleaver
  `symbol_permutation`, the constellations of Figure 9 for alpha = 1, 2 and 4, the TPS
  with their BCH code, `Tps`) and a receiver that knows the channel; the OFDM frame in
  `comnum_waveform::ofdm::dvbt` (2K and 8K, guard intervals, the continual pilots and TPS
  carriers of Tables 7 and 8, the scattered pilots, the pilot PRBS, `DvbtFrame`); the
  static channels F1 and P1 of Annex B, `comnum_channel::multipath::Echoes` (Python
  `comnum.dvbt_channel_gains`). Validated bit for bit against Table C.1 and against
  Table A.1: the 15 C/N of the Gaussian channel within 0.12 dB, F1 within 0.26 dB, P1
  0.1 to 0.7 dB below (card `dvbt_tablea1`). Gallery `systems/plot_04_dvbt.py`.
- `comnum_systems::dvb::burst_encode` and `burst_decode`: the outer coding of a burst of
  packets with the flush of the interleaver, shared by DVB-S and DVB-T.
- DVB-S, ETSI EN 300 421 V1.1.2 (`comnum_systems::dvbs::Dvbs`, Python `comnum.Dvbs` and
  `comnum.dvb_packets`): the transmitter of Secs. 4.4 and 4.5 and a frame-aligned
  receiver, on bursts of transport packets. The coding it shares with DVB-T is
  `comnum_systems::dvb`: the energy dispersal (`energy_dispersal`, the PRBS of Figure 2,
  reset every 8 packets, the first sync byte inverted), RS(204, 188) (`outer_encode`,
  `outer_decode`), the convolutional interleaver I = 12, M = 17 and the inner code
  (171, 133) with $X$ sent before $Y$, punctured by Table 2 (`InnerRate`). Validated
  against Table 3 (the Eb/N0 of a BER of 2e-4 after the Viterbi decoder, 0.10 to
  0.22 dB below the table minus its 0.8 dB margin, card `dvbs_table3`), Table 2 (the
  patterns, the I and Q rows, the free distances), Figures 2, 4 and 5 and the rates of
  Tables C.1 and D.1. Gallery `systems/plot_03_dvbs.py`.
- `comnum_fec::interleaving::ConvolutionalInterleaver`: the convolutional (Forney)
  interleaver and deinterleaver of a stream, $I$ branches of depths $M j$ (Forney 1971).
- `dvbs2::bb_scramble` uses the PRBS of `comnum_systems::dvb::dispersal_prbs` (the same
  sequence; its output is unchanged).
- The DVB-S puncturers of `comnum_fec::puncture` cite Table 2 of EN 300 421 V1.1.2 (they
  cited Table 1, the system interfaces) and say that they send $Y$ before $X$.
- `comnum_mapping::source::O150Sequence`: the eight pseudo-random test sequences of
  ITU-T O.150 (05/96), Sec. 5, exactly (the polynomial, the inverted outputs of the
  sequences of 15, 23, 29 and 31 stages, the zero suppression of Sec. 5.5, the starting
  phase of Sec. 5.1), with `O150Sequence::iter` to stream a whole period; Python
  `comnum.o150_sequence(name, length)`. `prbs` takes the order 29. Validated over a whole
  period of every sequence against Table 1 (card `o150_sec5`); two misprints of the
  Recommendation (Secs. 5.5 and 5.8) in `validation/literature.yaml`.
- The blind phase search against Pfau, Hoffmann & Noé 2009, Fig. 7 (the penalty
  against the linewidth, 34 points) and Fig. 6 (the penalty against the number of test
  phases, the floors and the 4- and 16-QAM curves; the steep rise of 64- and 256-QAM at
  the smallest B is not reproduced): cards `pfau2009_fig7` and `pfau2009_fig6`. The
  link of `pfau2009_table1` starts its carrier at a random phase: on the grid of the
  test phases the quantisation of the phase cost nothing (256-QAM floor 0.34 dB,
  0.51 now, the paper 0.55).
- `comnum_fec::bounds::gaussian_limit_ebn0_db`: the Shannon limit on $E_{b}/N_{0}$ with
  Gaussian inputs, $(2^{\eta} - 1)/\eta$, $-1.59$ dB as $\eta \to 0$.
- The GN integral of a lossless span (distributed amplification) takes the limit $L^{2}$
  where its link function is 0/0, instead of NaN.

### Python package

- `comnum`: NumPy bindings of the blocks with explicit generators, one vocabulary for
  the arguments (`fs`, `fc_hz`, `noise_var`, `esn0_db`, …), the closed forms
  `theory_*`, the codes as classes that encode and decode whole blocks, typed with a
  generated stub.
- `comnum.Chain`: links of native and Python blocks, traced block by block, run as
  campaigns on the Rust runner, converted to and from specifications; the generated
  classes of `comnum.blocks`; `comnum.sim` for Python trials on the same runner;
  `Results`, `compare`, probes, profiles and `comnum.plot`.
- abi3 wheels for CPython 3.11 and later on Linux (manylinux, musllinux), macOS and
  Windows.

### Consistency of the API

A review of the whole library before the release settled its conventions
(`docs/ARCHITECTURE.md`) and removed the duplicated kernels:

- invalid input returns an error instead of panicking: the interpolators of
  `comnum_dsp::estimation`, `Ofdm::to_time` and `to_active`, `oqam_stagger` and
  `oqam_destagger`, the LLRs of `Constellation::llr` (and `llr_with_variances` for one
  noise variance per symbol), `theory::ber` and `ser` outside the orders they cover,
  `ber_rayleigh_mrc` without a branch, the closed forms of chirp spread spectrum, CE-OFDM
  and OTFS prefixes longer than a block, FBMC demodulation of a signal of another length;
- one kernel per method, one layer down: decibels (`db2amp`, `amp2db`), `qfuncinv`,
  `diric`, `try_simpson`, `gauss_legendre`, `linalg::solve_tridiagonal` and the unitary
  and centred FFT in `comnum-math`; cyclic prefixes, rotations, interpolation
  (`comnum_dsp::interpolation`, gathered from the estimators and the timing recovery),
  spectral estimation (`comnum_dsp::spectrum`) and Bussgang's decomposition
  (`comnum_dsp::nonlinear`, shared by clipping and the amplifiers) in `comnum-dsp`;
  `hard_decisions` and the seeded families of sequences (`rng::member`) in `comnum-core`,
  their QPSK draw in `comnum_mapping::source::qpsk`; `add_noise` in `comnum-channel`; the frequency correlation of a power-delay
  profile; the PRBS on the shared LFSR;
- the channel stays in `comnum-channel`: the delay–Doppler channel of OTFS
  (`DelayDoppler`, `DelayDopplerModel`), the validation tests draw their channels there;
- one API for the mutual information over AWGN and Rayleigh fading
  (`theory::constellation_mi`, `constellation_gmi`, the CM and BICM capacities),
  `theory::ber_exact`, and `ser_orthogonal_noncoherent` shared by noncoherent FSK and CSS;
- the modems share their vocabulary (`n_fft`, `n_active`, `n_cp`, `block_len`, public
  configurations checked by `check`) and the `Modulate`/`Demodulate` traits (UFMC, OTFS);
  `BlockCode` for BCH and the DVB-S2 FEC;
- names: `_lin` on linear SNRs, `noise_var`, `from_name` for the parsers that take
  arguments, `water_filling_powers`, `Domain` (real or complex message passing),
  `decode_alamouti`, the argument order `(rx, tx)` of the metrics and `(kind, m, …)` of
  the closed forms; Python `bandwidth_hz`, `smoothness`, `n_fft`, keyword-only options;
- Python bindings of OTFS (`Otfs`, `delay_doppler_paths`), `fading` for `theory_mi` and
  `theory_gmi`.
- the documentation follows one taxonomy, in the order of a link (foundations, coding and
  shaping, waveforms, MIMO, wireless channels, optical, hardware impairments, receiver
  DSP, metrics and analysis, systems and standards, simulation and specifications): the
  Python API reference, now complete (a test fails if an exported name is missing), the
  gallery, one sub-gallery per theme with the reproduced figures in their theme,
  `docs/LITERATURE.md` and `docs/MATURITY.md`; the maturity tables of `MATURITY.md`, of
  the README and of the Python documentation are generated from
  `validation/maturity.yaml` (`just maturity`, checked by `just check`).

### Conventions of the API (plan of 30 October 2026)

The rules of `docs/ARCHITECTURE.md` (naming conventions, errors) applied to the
crates; the Python API follows in the next section.

- Units in the names: `Cdl::{fc_hz, velocity_mps, delay_spread_s(), max_doppler_hz()}`,
  `Ray::doppler_hz`, `WdmSpectrum::freqs_hz`, `WdmTransmitter::freqs_hz`,
  `Numerology::subcarrier_spacing_hz`, `Photodiode::{temperature_k, dark_current_a}`,
  `SyncRule::Optimum { snr_lin }`, and the parameters `snr_lin`, `es_n0_lin`, `ts_s`,
  `f_hz`, `spacing_hz`, `offset_hz`, `delay_s`, `bandwidth_hz`, `spacing_s`
  (`fftfreq`); the keys of the specifications `offset_hz`, `omega_rad` (`cfo`),
  `sigma_rad` (`phase_noise`), `tau1_s`, `tau2_s` (`ddpll`), `max_nl_phase_rad`
  (`manakov`), `spacing_wavelengths` (`cdl`) and `coherence_samples` (`rayleigh`).
- One word per notion: `sps`, `rolloff` (`rrc_taps`, `rc_taps`), `noise_var`,
  `CeOfdm::n_subcarriers` and `CeOfdm::sps`, `OfdmFrame::n_data_symbols`.
- `Jacobian { Exact, MaxLog }` (`comnum_core::traits`, re-exported as
  `comnum_math::Jacobian`) for `max_star`, `bcjr`, `TurboDecoder`, `LabelHalves`,
  `llr_from_metrics`, `Constellation::llr` and its variants, `Dvbs2::llr` and the
  `Demap` trait; the specifications keep their key `max_log`.
- Errors: `Error::Shape` for lengths and empty inputs, `Error::Config` for values, in
  `lama`, `oamp`, `welch`, the symbol metrics, the blind estimators, the information
  rates, the frequency and frame synchronisation and the AWGN channel.
- Parameter structs: `TdlParams`, `CdlParams` and `ClusterTable`, `PortEstimation`
  (`estimate_port`), `FrameDetection` (`OfdmFrame::detect`), `MessagePassing` (`lama`,
  `oamp` and their state evolutions); `Ufmc` is built from `Default` by struct update;
  `PilotPattern::{block, comb, lattice}`; the CE-OFDM closed forms read the receiver of
  the modem.
- Containers: `stream`/`stream_mut` are slices on every container, `stream_view` the
  `ndarray` view; `Signal::len` and `Signal::resize`.
- Names: `Constellation::{map_bits, demap_bits}` and `Dpsk::{map_bits, demap_bits}`,
  `Ccdm::match_bits`, `CeOfdm::demodulate_with_receiver`, `pmd::ManakovPmd`,
  `theory::RateChannel`, `theory::ser_esn0` and `theory::ber_orthogonal_noncoherent`,
  the CE-OFDM `theory::{ser_esn0, ber_esn0}`; the DVB-S puncturers of rates 2/3, 3/4
  and 5/6 are aliases of the IEEE 802.11 patterns.
- The optical propagators work in place and return `Result`: `Ssfm::propagate`
  (`propagate_f32`, `propagate_with`), `Edfa::apply`, `PmdLink::apply` (on a `DualPol`),
  as `ManakovSsfm` and `ManakovPmd`.

### Conventions of the Python API (plan of 30 October 2026)

The Python rules of `docs/ARCHITECTURE.md` and the names of the crates, applied to the
package (0.2.0 is unreleased: the former names are not kept).

- Names of the crates: `Constellation.map_bits`/`demap_bits` and the same for `Dpsk`
  (were `modulate`/`demodulate`), `Ccdm.match_bits` (`matched`), `ManakovPmd`
  (`Manakov`), `CeOfdm(n_subcarriers)`, `CeOfdm.n_subcarriers` and the parameter
  `n_subcarriers` of the blocks `ce_ofdm_tx` and `ce_ofdm_rx` (`n_data`),
  `CeOfdm.ser_esn0`/`ber_esn0` (`ser`/`ber`), `theory_ser_esn0` (new), `lagrange_cubic`
  (`interpolate_cubic`), `snr_crb_nmse(sps=)` (`samples_per_symbol`),
  `CdlChannel(spacing_wavelengths=)` (`spacing`), `TurboCode(max_log=False)`
  (`exact=True`), `Photodiode(temperature_k=, dark_current_a=)` and its attributes
  (`temperature_c` in °C, `dark_current`), `NrLdpc(k, e)` and `NrPolar(k, e)` (`n`),
  `NrLdpc(max_iterations=)` and `Dvbs2.max_iterations` (`iterations`: both stop on a
  codeword).
- Closed forms named `theory_*`: `theory_cm_capacity`, `theory_bicm_capacity`,
  `theory_cm_cutoff_rate`, `theory_bicm_cutoff_rate`, `theory_biawgn_capacity`,
  `theory_normal_approximation`, `theory_shannon_limit_ebn0_db`,
  `theory_ergodic_capacity`, `theory_outage_probability`, `theory_outage_capacity`,
  `theory_css_ser`, `theory_css_ber`, `theory_css_ser_interference`, `theory_msk_psd`,
  `theory_sdr_gain_limited`, `theory_sdr_optimum_correction`,
  `theory_differential_phase_tail` and `theory_ce_ofdm_ber_optimum`; arrays for the SNR
  of `theory_css_ser_interference` and `theory_outage_probability` (the rate a number),
  for the frequency of `theory_jitter_snr_db` and `zero_order_hold_gain` and for
  `enob_from_sinad_db`; the linear SNRs `theory_phase_pdf(snr_lin)` and
  `theory_differential_phase_tail(esn0_lin)`.
- Stream-major arrays: `mimo_detect`, `mimo_llr` and `mimo_estimate` take the received
  streams `(n_rx, n)` and return `(n_tx, n)` (the LLRs `(n_tx, n · log2 M)`, the LLR
  sequence of every stream); the dual-polarisation fields of `ManakovPmd` and
  `ManakovSsfm` (`propagate`, `backpropagate`, `backpropagate_with_pmd`,
  `equalize_pmd`) are `(2, n)` arrays.
- One return type per function: `Ofdm.modulate(data)` and
  `Ofdm.modulate_with(data, reduction)` (the samples and the side information),
  `Ofdm.demodulate(samples)` and `Ofdm.demodulate_with(samples, reduction, side=)`;
  `papr_db(x)` (a float) and `papr_db_blocks(x, block_len)`; `mimo_channel` (one
  matrix) and `mimo_channels(n, n_rx, n_tx, rng)` (was `mimo_channel(n=)`);
  `mimo_capacity` an array `(n,)`; `ChannelTaps.frequency_response` always
  `(n_bins, n_rx, n_tx)`; `read_sigmf` the first channel by default (1-D),
  `channel=None` for every channel `(n_channels, n)`; `ManakovSsfm.propagate` the field
  only, its number of steps in `ManakovSsfm.last_steps`.
- The 5G NR and OFDM grids: `(n_subcarriers, n_symbols)` arrays with `(k, l)` pairs
  for the resource elements: `nr_ssb_indices` and the `indices` of `nr_pdsch_dmrs`
  (were the linear indices `l · K + k`), `ResourceGrid.map` (the grid), `extract` and
  `ofdm_estimate` (the grid, or the symbols of `Ofdm.demodulate`), `Ofdm.modulate` and
  `modulate_with` (a grid `(data_len, n_blocks)` too); the key
  `subcarrier_spacing_hz` of `nr_numerology`.
- The generator last: `GammaGamma.draw(n, rng)`, `PointingError.draw(n, rng)`,
  `Fso.gains(n, rng)`; an optional generator by keyword: `Ssfm.propagate(x, fs, *,
  precision, rng)`, `ManakovPmd.propagate(u, fs, *, rng)`,
  `ManakovSsfm.propagate(u, fs, *, rng)`.
- Keyword-only options: `fading` of the CM and BICM rates, `branches` of
  `theory_ber_rayleigh_mrc`, `rho2` and `sigma_ratio` of `theory_ber_imperfect_csi`,
  `lag` and `fs` of `cyclic_autocorrelation`, `fs` of `psd` and `periodogram`, `n_taps`
  of `cd_savory_taps`, `pulse` of `Cpm`, `approximation` of `theory_css_ser`, `pbch` of
  `nr_ssb_grid`, `iterations` of `message_passing`, `receiver` of
  `CeOfdm.subcarrier_snr` and `ber_receiver`, the arguments of `Chain.run` and
  `Chain.to_spec` but the grid (they were in two orders), `ax` of
  `comnum.plot.constellation`, `eye`, `time` and `psd`.
- Units in the names: `aclr_db(bandwidth_hz, offset_hz)`, `delay_fft(delay_s)`,
  `freq_shift(offset_hz)`, `gn_closed_form(spacing_hz)`, `wdm_grid(spacing_hz)`,
  `estimate_symbol_rate(f_min_hz, f_max_hz)`, `theory_jitter_snr_db(f_hz)`,
  `zero_order_hold_gain(f_hz)`, `write_sigmf(fc_hz=)`.
- `comnum.sim.Stop.to_spec()`, the `stop` mapping of a rule (`comnum_spec::stop_mapping`):
  `Chain.run` given a `Stop` runs a native chain on every core when a specification can
  write the rule. `comnum.sim.grid` expands its axes with `comnum_spec::grid_conditions`
  instead of a specification built for the purpose.
- Every fallible binding documents its exceptions (`Raises:`), those of the runner and
  of the specifications included; the checks that the crates make are no longer
  repeated in the bindings (`ddpll` pilots, `phase_noise` rate, `ResourceGrid.extract`).
- The palette has one name per colour: `COBALT` (`BLUE`) and `GREY_WARM` (`GREY`) are
  removed.

### Waveforms and hardware

- Verb traits: CE-OFDM (its receiver a field) and FBMC (the OQAM staggering inside)
  implement `Modulate` and `Demodulate`; every modem (`Ofdm`, `Ufmc`, `Otfs`, `CeOfdm`,
  `Fbmc`, `Css`, `Cpm`) carries its `sample_rate` (1 Hz by default) and
  `demodulate_into` refuses an input at another rate.
- Waveforms of symbol indices (ADR 0012): the container `Labels` (streams × indices),
  the traits `Modulate<In = Symbols>` and `Demodulate<Out = Symbols>`; `Css` (the field
  `sample_rate`) and `Cpm` (`Cpm::with_sample_rate`, `Cpm::sample_rate`) implement
  `Modulate<Labels>` and `Demodulate<Labels>` (the noncoherent decisions of CSS, the
  maximum-likelihood sequence detector of CPM), bit for bit their slice methods.
- `Demap` with priors and the Jacobian: `Demapping { log_priors, jacobian }` and the
  required method `Demap::demap_with_into` (`demap_into`, `demap_with`, `demap`
  provided); `Constellation` implements it on the kernel of `llr_into`, allocation-free
  up to `demapper::STACK_POINTS` points, and the specification block `demap` calls it
  (one variance per symbol keeps `llr_with_variances`).
- Placement: `WdmTransmitter` moves to `comnum_systems::wdm`; `wdm_grid` and
  `wdm_demultiplex` to `comnum_dsp::signal`; `Path` to `comnum_core::channel` (re-exported by
  `comnum_channel::multipath`); the envelope limiter to `comnum_dsp::nonlinear::limit_envelope`
  and the static predistorter to `comnum_dsp::compensation::dpd::static_predistort`
  (`Rapp::predistort` calls it).
- One kernel each: `Laser::carrier` (the laser and the WDM multiplex), `phase_noise` on
  `increment_sd`, `shot_noise_variance` and `thermal_noise_variance`,
  `ResourceGrid::data_indices`, the OFDM link on `Ofdm::modulate`/`demodulate`,
  `comnum_math::argmax`, `comnum_dsp::filter::{normalize_energy, response_at}`,
  `Signal::map_streams_in_place` for the in-place `Impair` blocks.
- `Otfs::effective_channel(&[Path])` returns a sparse `EffectiveChannel` (P entries per
  row; `to_dense` for the detectors that take a matrix).
- New: `nr::Carrier` with `demodulate`; `Photodiode::detect_signal` and
  `coherent_receiver_signal` on a `Signal`; `Rapp::bussgang`, `Saleh::bussgang`.
- Checks instead of NaN, panics or silent changes: `ResourceGrid::check` (a spacing of
  zero), `PowerDelayProfile::new`, `Css::lora`, `Rapp`/`Saleh`/`Mzm::check`, the
  laser, the phase noise, `ResourceGrid::extract`, `Cpm::min_distance2` (bounded search);
  the length mismatches of NR return `Error::Shape`.
- Numerics: the chirps of CSS are tabulated (within 10⁻¹¹ of the direct evaluation,
  closer to the exact phase; the error counts of the validation links are unchanged);
  `Cpm::min_distance2` integrates by Simpson's rule (within 10⁻¹¹ of the closed form of
  CPFSK, 4·10⁻⁶ before); `Laser::field` at zero linewidth no longer draws its null
  phase increments (its random stream changes there only).
- Migration: `Css::lora`, `PowerDelayProfile::{new, uniform}`, `Laser::field`,
  `phase_noise`, `increment_sd`, `Rapp::{amplify, predistort}`, `Saleh::amplify`,
  `ResourceGrid::extract` and `Cpm::min_distance2` return `Result`;
  `nr::modulate(nr, grid, k, n_fft, first)` is `nr::Carrier { numerology: nr,
  n_subcarriers: k, n_fft, first_symbol: first }.modulate(grid)`;
  `Otfs::effective_channel(&tuples, fs)` is `Otfs { sample_rate: Hertz(fs), .. }
  .effective_channel(&paths)?.to_dense()`; a full literal of `Ofdm`, `Ufmc`, `Otfs` or
  `CeOfdm` adds `sample_rate` (and `receiver` for `CeOfdm`), or starts from `new` (from
  `Ufmc::default` for UFMC); the
  fields of `PowerDelayProfile` are getters; `comnum_hardware::optical::{WdmTransmitter,
  wdm_grid, wdm_demultiplex}` are `comnum_systems::wdm::WdmTransmitter` and
  `comnum_dsp::signal::{wdm_grid, wdm_demultiplex}`.

### Documentation

- The library benchmark has a GPU mode (`run_all.py --threads gpu`, Sionna on the
  CUDA device, the other libraries on the CPU; `--results` writes another machine's
  results in a subdirectory of `results/`), `benchmarks/libraries/runpod.sh` runs it on
  a RunPod pod without compiling anything there (comnum from PyPI at the version of the
  checkout, or a wheel built on the laptop by `just runpod-wheel`, or `--source`;
  Sionna and the few packages of `requirements-gpu.txt`, the PyTorch of the image
  kept), packs the results, and `just runpod-fetch` brings them back and renders the
  benchmarks page, which renders every result set, the machine's GPU recorded next to
  its CPU.
- The README is a landing page: install, three examples with their figures (a coded
  link on the parallel runner, an optical link, a measured LTE signal from a HackRF
  capture; `tools/readme_figures.py` regenerates them), what the library covers, the
  evidence, the positioning and the stability policy. Its reference material moved
  to the documentation: the specifications of the repository and the operating points
  (user guide, *Specifications*), the receiver posteriors (*Analysing a campaign*),
  the deviations from OptiCommPy (*Comparisons*), the validation cards and registries
  (the new page *Why the results can be trusted*), the test suites and the good first
  contributions (`CONTRIBUTING.md`). The crate table lives in `docs/ARCHITECTURE.md`.
- The documentation index follows the four kinds of pages of Diátaxis (tutorials,
  guides, explanations, reference); a seventh tutorial, *A measured signal*, takes a
  capture through the front end, the LTE cell search and the FM receiver.
- `docs/ARCHITECTURE.md`, *API stability*: the contract of the Python API and of the
  specifications from 0.2.0; CI runs `cargo-semver-checks` on every pull request.
- The Python documentation (Sphinx): getting started, six tutorials, a user guide (with
  pages on the waveforms beyond OFDM and on optical wireless links), a
  gallery of classical results with a section that reproduces named figures of the
  literature, the API reference and the maturity table.
- The Rust API on docs.rs, every formula in LaTeX; `docs/API.md`, the generated index
  of every public item; `docs/ARCHITECTURE.md` and the ADRs.
- `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`,
  `THIRD_PARTY.md`.
- CI on Linux, macOS and Windows (`just check` runs its checks); a release workflow
  with a TestPyPI dry run; the long validations and the benchmarks in a workflow
  started by hand.
