# 0018 — the optical amplifiers are components: `comnum-channel` depends on `comnum-hardware`

Status: accepted (2026-12-19) — new sibling dependency in layer 2

## Context

comnum models three kinds of optical amplifier, and they were in two crates:

- the erbium-doped fibre amplifier (`Edfa`) in `comnum_channel::optical::edfa`;
- the semiconductor optical amplifiers (`Soa`, `WidebandSoa`) in
  `comnum_hardware::optical`;
- Raman amplification in `comnum_channel::optical::raman`: distributed, the pumped
  transmission fibre itself, and lumped, a pumped module solved by the same equations.

The placement rule of the guide sends a medium to `comnum-channel` and a component to
`comnum-hardware`, and the crate table lists the amplifiers among the components. An
EDFA is a component, like a SOA. It sat in `comnum-channel` only because the loop over
the spans of a link (`fiber::amplified_spans`, shared by the split-step, Manakov and
PMD propagators), the GN model and the Raman link amplify with it after every span, and
two crates of layer 2 do not depend on each other without an ADR.

The split also hid a defect: the EDFA amplified any carrier, 1310 nm or 850 nm as well
as 1550 nm, because its only frequency served the energy of a photon in its ASE.
Nothing stated the band in which the model holds.

## Decision

- The EDFA, its band and the ASE density `ase_density` move to
  `comnum_hardware::optical::edfa`, next to the SOAs: every optical amplifier that is a
  device is in `comnum-hardware`.
- `comnum-channel` depends on `comnum-hardware` (feature `optical` of both) for the
  amplifiers of an amplified link only: the line EDFA of `Amplification::Edfa`, the
  EDFA that restores a span after Raman amplification and the ASE of the GN model.
  `comnum-hardware` never depends on `comnum-channel` (it depends on layers 0 and 1).
- Raman amplification stays in `comnum-channel`: distributed, it is the medium; lumped,
  it is a module that propagates through its own fibre with the solver of the medium.
- An amplifier states the band in which its model holds and refuses a carrier outside
  it with `Error::Config`. The EDFA covers the C band (1530–1565 nm) or the L band
  (1565–1625 nm) of ITU-T G-series Supplement 39, chosen by `ErbiumBand`; the line EDFA
  of a link takes the band of the carrier of the fibre. The wideband SOA and Raman
  amplification need no declared band: their gain is computed from the wavelength
  (the material gain of the SOA, the Raman gain spectrum of the pumps). The lumped SOA
  has no wavelength in its model; its documentation states that its parameters are
  those of a device at the carrier of the signal.

## Consequences

- Layer 2 has five sibling edges. `comnum-channel → comnum-hardware` is the only one
  between the medium and the components; a propagator that needs another component
  (a SOA in line, a filter of the line) takes it through the same edge.
- `comnum_channel::optical::edfa` disappears: users write
  `comnum_hardware::optical::edfa::Edfa` (the facade: `comnum::hardware::optical::edfa`).
  The struct gains the field `band`, so a struct literal needs `band` or
  `..Edfa::default()`. The Python class `comnum.Edfa` and the block `edfa` of the
  specifications keep their names and gain the parameter `band` (`"C"` by default).
- A link whose carrier is outside the C and L bands and that asks for EDFA
  amplification fails before its first span, instead of returning a gain that no
  erbium-doped amplifier gives.
- The gain of the EDFA stays flat over its band: its spectrum (the ripple, the tilt of
  a WDM comb) is not modelled. A model of the spectrum (Giles and Desurvire 1991) would
  replace the flat gain inside the band and keep the same refusal outside it.
