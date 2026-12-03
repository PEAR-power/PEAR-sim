# Device-card compiler (`pear-sim card build`)

Status: experimental (`electrothermal.device_card_from_evidence` in the capability registry).

`device_cards` (model-format §7a) drive the post-processed loss and junction-temperature
estimate. Writing one by hand means reading a datasheet, resampling curves onto axes and
fitting a Foster network to the Zth figure — slow and error-prone. `pear-sim card build`
does the deterministic part of that work and leaves an audit trail.

```bash
uv run pear-sim card build evidence.json --out cards/imw120r045m1 --json
```

Example input: `examples/device_evidence/synthetic_switch.yaml`.

It writes `card.yaml` (a `device_cards` section to paste or merge into a model) and
`card-build.json` (`pear-sim/device-card-build/v0.1`: checks, confidence, warnings and the
SHA-256 of the evidence and of the card). The destination must be empty.

## What it does not do

It does not read PDFs. Curve points arrive as **declared evidence**
(`pear-sim/device-evidence/v0.1`, `schema/device-evidence.schema.json`), produced by a
person, a vector-PDF reader or an image digitizer outside PEARSim. Every curve declares its
`origin` — `table`, `vector_digitized`, `raster_digitized` or `manual_reading` — and its
provenance (source, page, figure). Keeping extraction outside the simulator keeps the runtime
dependency set (`numpy`, `scipy`, `PyYAML`, `jsonschema`) and its license unchanged.

## Evidence document

| Section | Content |
|---|---|
| `card_id`, `kind`, `provenance`, `validity` | as in a `device_cards` entry |
| `conduction.curves[]` | `{tj_c, points_v_a: [[V, A], …], origin, provenance}` — first quadrant |
| `conduction.current_axis_a` | optional; default 13 points from 0 to the smallest maximum current of the curves |
| `conduction.blends[]` | optional `{tj_c, between_c: [t1, t2], weight, basis}` — an explicit linear blend of two measured rows, e.g. a 100 °C row placed by the R_DS(on) table |
| `switching` | `test_voltage_v`, `test_temperature_c`, `curves.{e_on,e_off}` (switch) or `curves.e_rec` (diode) as `[[A, J], …]`, optional `current_axis_a`, `anchor_zero_current` |
| `thermal` | either `zth_curve {points_s_k_per_w, scale, origin}` + `stages` (1–16), or `foster_stages` |
| `checks[]` | datasheet table values to test the compiled card against: `v_on` (at `tj_c`, `current_a`), `e_on`/`e_off`/`e_rec` (at `current_a`, card test temperature), `rth_jc`, `foster_reference` (a printed Foster table); `tolerance` default 0.10 relative |

## Rules

- **Resampling** is piecewise linear. An axis point outside a curve's digitized range is an
  error (no extrapolation). Below the first digitized current, conduction is linear from
  `v_on(0) = 0` (the kernel convention) and counted in a warning; switching energies use the
  same rule only with `anchor_zero_current: true`.
- **Monotonicity.** Duplicate abscissae are averaged; a non-monotone digitized curve is
  repaired by a running maximum and the number of raised points is recorded per curve.
- **Foster fit.** Non-negative least squares on a 60-point log-spaced τ grid, collapsed to
  the requested number of stages and refined in log Z; the Zth plateau (median of the last
  third of the time range) is a soft constraint on ΣR. The fit error over the curve is
  recorded; above 5 % it is a warning and the thermal block is graded `low`.
- **Validation of the output.** The card is re-parsed by the same function a model loader
  uses (`parse_device_card`); a card the loader would refuse is an error.
- **Checks never correct.** A failing check stays failing in `card-build.json` and lowers the
  confidence. When two datasheet sources disagree (a figure and a table), the compiler shows
  the disagreement; choosing which one to trust is a human decision, made by editing the
  evidence.

## Confidence grade (per block, overall = weakest)

| Grade | Condition |
|---|---|
| `high` | every source is a table or vector-digitized, at least one check of the block was evaluated, all evaluated checks pass |
| `medium` | all checks pass, but a source is raster/manual, a row is a declared blend, a curve needed monotone repairs, or the block has no evaluated check |
| `low` | a check of the block fails, or the Zth fit deviates by more than 5 % |

The grade is bookkeeping about evidence and checks, not a measurement uncertainty.

## Declared omissions

Switching energies hold at the single declared test temperature (as everywhere in §7a); no
reverse (third-quadrant) conduction rows, gate-voltage dependence, Coss tables (see
`switching_transitions`) or case-to-heatsink path. Results on real devices:
`validation/device_cards/RESULTS.md`.
