# Backlog

Items that are not yet specs. Each item says where it came from, what is missing, and what
"done" means. An item becomes a spec in `docs/specs/` before work starts. This file is not a
claim that anything listed is implemented; `pear-sim capabilities` is the source for that.

## From the ADE run BUCK-5V-3V3 (2026-12-13)

Source: the agentic development environment (pear-ade) designed a 5 V → 3.3 V, 2.4 MHz
synchronous buck and predicted its conducted emission with PEAR-sim 0.3.0. The ADE had to
write its own code around PEAR-sim for the items below.

### B1. Conducted-emission analysis (`analysis.emi_conducted` is `unsupported`)

- Missing: LISN as a declared helper (CISPR 16-1-2: 50 µH / 50 Ω, coupling capacitor), the
  receiver detectors (peak, quasi-peak, average) with their bandwidths, limit lines as data
  (CISPR 32 class A/B, 47 CFR 15.207), margin per harmonic and the worst margin as metrics.
- What the ADE did instead: an FFT of the LISN voltage and its own limit table.
- Done when: a model with two LISNs gives `emi.conducted.{plus,return}.worst_margin_db` with
  the detector and the limit stored in the run bundle, and a closed-form case (square-wave
  current into a known filter) agrees within a documented tolerance.

### B2. Windowed spectrum of a transient, with a steady-state check

- Found: a rectangular window over 60–300 periods let the slow start-up ringing of the input
  filter and the LISNs (kHz range) leak into the switching harmonics; the spectrum was more than
  20 dB too high. A Hann window over whole periods fixed it.
- Missing: a spectrum post-processor with an explicit window, whole-period alignment, and a
  published drift between two consecutive windows. Check whether
  `analysis.harmonics.event_aligned_fourier` can carry this, and refuse a spectrum when the
  drift is above a declared limit.

### B3. Linear AC analysis driven by a harmonic source set

- Missing: frequency-domain analysis of a linear network (no switches) at a list of
  frequencies, with a current or voltage source per frequency (the harmonics of a switching
  cell). The roadmap has "Small-signal/AC — Later, linear circuits first".
- What the ADE did instead: its own nodal analysis of filter + LISNs, fed by the harmonics of
  a PEAR-sim run of the switching cell alone. This "switching cell + linear network" split was
  much faster than the full transient and agreed with it within 0.1 dB at the worst harmonic.
- Done when: the split is a declared analysis, with the cut between the two parts stated and
  checked (the cut node must be stiff, or the method says it is not).

### B4. Stiff models with nanosecond parasitics

- Found: 1 nH loop inductance and 1 nF package capacitance (ringing near 135 MHz) in a 2.4 MHz
  converter took 18.5 s per 10 periods with `radau`; reaching steady state through the LISN
  and filter modes needs hundreds of periods.
- Missing: a faster stiff path (Rust backend for implicit methods), or periodic steady state
  (`analysis.steady_state.shooting`) proven on models with slow passive modes and fast
  parasitics. Done when a buck with input filter and LISNs reaches steady state in under one
  minute on two cores with a published residual.

### B5. Finite switching edges in the waveform

- Missing: rise and fall times in the switch-node voltage and the input current. The ideal
  switch puts all emission above about 10 MHz on the assumed edge, so conducted results above
  that and every radiated source need an edge model. `switching_transitions` is post-processing
  only and does not change the waveform.
- Done when: a switch can declare `rise_time`/`fall_time` (or a Coss-based transition) that the
  waveform and the spectrum use, with the trapezoid spectrum as the closed-form check.

### B6. Frequency- and bias-dependent passives

- Missing: ferrite bead impedance as a function of frequency and of DC current; MLCC
  capacitance against DC bias and ESR/ESL against frequency. The roadmap has
  "Frequency-dependent impedance — Later".
- What the ADE did instead: a bead as R_dc + (L ∥ R) and fixed corners (L × 0.3, C × 0.6).
- Done when: a passive takes a rational or tabulated Z(f), with a passivity check, and a
  DC-bias table, each with a datasheet provenance field.

### B7. Common-mode path helper

- Missing: a helper that adds the switch-node-to-chassis capacitance and the LISN ground return
  and splits the LISN voltages into common mode and differential mode. Physics is already
  covered by capacitors; the helper and the CM/DM metrics are not.

### Not PEAR-sim gaps (fixed or to fix in the ADE)

- Peak inductor current was missing from the ADE report because the ADE wrapper did not read
  it from the waveform. Fixed in pear-ade.
- The ADE did not use `passive_series_parasitics` (ESR, DCR), `on_resistance` or
  `analysis.harmonics.event_aligned_fourier`; it wrote resistors and its own FFT. Next ADE
  change uses them.
