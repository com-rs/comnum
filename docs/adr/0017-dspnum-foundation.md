# 0017 — dspnum, the foundation of comnum and sennum

Status: accepted (2026-12-18) — amends ADR 0006 (the direction of the dependencies)

## Context

The foundation of comnum (the error type, the generator, the units, the FFT, the linear
algebra, the special functions, the statistics, the windows, the spectra, the filters,
the resampling) has no meaning of a link, and sennum, a library of active sensing, uses
it alone for every generic block of sensing. Kept in comnum, it made sennum compile the
crates of mapping, tied the two release trains, and its placement rule ("what a link
could use") sent to comnum blocks that are not about links.

## Decision

The foundation moves to three crates published from a repository of their own,
`com-rs/dspnum` (https://github.com/com-rs/dspnum), extracted from this one with the history of every file: `dspnum-core`,
`dspnum-math`, `dspnum-signal`, with their own version. comnum depends on them and
re-exports every moved module at its current path:

- `comnum_core`: `error`, `rng`, `C64`, `signal::Signal`, and in `units` `Db`, `Hertz`,
  `Seconds` and the decibel conversions; `EbN0`, `EsN0`, the containers of a link
  (`Bits`, `Llr`, `Symbols`, `Labels`), `DualPol` and the hard decisions stay.
- `comnum_math`: `fft`, `geometry`, `linalg`, `polynomial`, `quadrature`, `search`,
  `sequences`, `special`, `stats`, the root functions and the physical constants;
  `bigint`, `bits`, `gf2`, `gf2m`, `log_domain`, `nearest`, `nlse`, `viterbi`,
  `effective_length` and `nm2hz` stay.
- `comnum_dsp`: `filter`, `resample`, `spectrum`, `window`, the normalisations and
  shifts of `signal`, and `sync::carrier::unwrap` (`dspnum_signal::phase::unwrap`); the
  cyclic prefix, the WDM grid, `interpolation` and every receiver block stay.
- `comnum_metrics`: `detection` and `errors::ls_gain` (`dspnum_math::stats::ls_gain`).

A block that means neither a link nor a sensor goes to dspnum, once a library above
needs it. dspnum has no Python package and depends on `ndarray`, `num-complex`,
`rustfft` and `thiserror` only. Its functions are compared with NumPy and SciPy in its
own repository (its ADR 0002).

## Consequences

- No path and no result of comnum changes: a type that crosses comnum and sennum is one
  type. The tests of the moved files run in dspnum; the validation and maturity tables
  of comnum cite them as `dspnum-math/src/<file>.rs::<test>`, found by `cargo
  metadata` in the crate Cargo resolved (`tools/_common.py`).
- dspnum is released before comnum: comnum 0.5.0 depends on dspnum 0.1.0 from
  crates.io (published on 18 December 2026). A change of dspnum is made and released
  there first; to try one before its release, point the workspace dependency at a
  local checkout on a branch, never on `main`.
- ADR 0006 still holds: nothing of comnum or dspnum depends on sennum.
