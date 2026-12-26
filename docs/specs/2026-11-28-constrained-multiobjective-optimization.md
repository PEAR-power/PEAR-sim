# Constrained multi-objective design optimization: from one point per finalist to a front

Status: draft (2026-11-28), task brief for implementation. Priority: **high — first item after the
work in progress when this lands.** Source: maintainer review of `topology/comparison.py` and the
gradient engine against the literature on power-converter design optimization (2026-11-28).

## 📝 TLDR

PEARSim already has the hard part of a design optimizer: an exact gradient engine on the period map
(saltation for natural commutation, Jacobian checked against finite differences, device losses
differentiable) and a comparison layer with the right rules (oracle verdict at the landing point,
mode-structure trust region, dominated points retained, `OPTIMISTIC` on uneven loss
instrumentation). What it does not have:

1. **Constraints.** `optimize_finalist` is projected gradient descent on box bounds. A hard
   requirement (ripple, peak current, junction temperature) cannot steer the search; it can only
   be checked afterwards.
2. **A front per finalist.** Only the first objective is optimized; the others are measured at the
   landing point. Each topology contributes one point, so "the front" is a front of topologies,
   not of designs.
3. **More than one start.** The search is local from the model's own parameter values.
4. **Mass and volume.** `DesignSpec` declares `targets.mass_kg` and `targets.volume_l` as Pareto
   axes, but no model computes either, so the axis that matters most for weight-critical designs
   cannot be optimized at all.
5. **Discrete choices.** No way to compare a finalist across alternative device or core cards.

This brief adds them in five tasks (T1–T5) plus two small ones (T0, T6), in that order of value.
Every new capability enters the registry as `experimental`; every rule of
`docs/topology-comparison.md` keeps holding.

## Why this path (and not another)

- **Gradient-based, constrained, not evolutionary, for continuous parameters.** We have exact
  Jacobians at ~3 ms per solve; derivative-free methods throw that away. Comparable published work
  (discrete-time state-space steady state with gradient-based design optimization and discrete
  component selection, e.g. Baxter and Costinett, University of Tennessee) uses finite-difference
  gradients; exact ones are strictly better. Evolutionary search (NSGA-II) handles tight
  constraints poorly and belongs to the discrete/structural layer, if anywhere.
- **ε-constraint, not weighted sums.** Weighted sums only reach convex parts of a front and cluster
  points; they also contradict the rule that objectives are never summed. ε-constraint ("minimize
  A subject to B ≤ ε, sweep ε") is the standard alternative, costs one solve per point and, with
  warm starts along ε (continuation), is cheap here.
- **Component models before front machinery delivers value.** A loss-vs-mass front without mass
  models does not exist, and an optimizer exploits every missing loss term (it pushes frequency or
  inductance wherever the unmodeled cost lives). T4 is therefore second, not last.
- **No surrogate, no Bayesian optimization now.** Both pay off for expensive black boxes. Ours is
  cheap and differentiable.

## Tasks

### T0 — Documentation consistency (with T1)

`docs/component-roadmap.md` lists "Sensitivity/optimization: Deferred" while
`library.topology_comparison` already optimizes. Update the row (and the paragraph below it) to
describe what exists and point to this brief. No code.

### T1 — Constraints in `optimize_finalist`

- Comparison request gains `constraints: [{metric, min?, max?, unit}]` per request (shared) and
  optionally per finalist. Same metric spelling as objectives; units checked; unknown keys refused.
- Replace the inner loop with `scipy.optimize.minimize(method="SLSQP")` (or `trust-constr`; pick by
  test evidence and record the choice in the spec's resolved assumptions). Objective and constraint
  gradients come from the gradient engine's Jacobian rows; bounds stay as they are. Keep the
  existing scale-free normalization of θ (axes span decades).
- Keep everything that happens *after* the search: oracle run at the landing point, trust-region
  check, tier-health pair, flags. Constraint **verdicts** at the landing point come from the oracle,
  and any sampled-extremum constraint (`min`/`max`/`peak_to_peak`/`ripple`) is judged through
  `evidence.metric_fitness` — never by comparing the raw metric with the limit.
- Report the **active set** at the landing point: which constraints bind, their multipliers. This
  is the diagnostic an agent needs to propose a structural change ("thermal binds, not ripple").
- A landing point the optimizer calls feasible but the oracle does not is `infeasible` with both
  values in the record; it is never silently accepted.
- Tests: buck with a ripple ceiling lands on the ceiling (active), with a loose ceiling lands where
  the unconstrained run lands (inactive); a constraint violated by the oracle but not by the
  gradient tier is reported, not hidden; existing comparison tests unchanged.

### T2 — Component models for mass, volume and magnetics loss (inductor first)

- An optional card per magnetic component, same pattern as `core_losses.materials`: mandatory
  `provenance`, declared core geometry (effective area, path length, volume, mass, window area),
  material (iGSE parameters already supported), winding (turns as a design parameter, wire
  resistivity and fill). Inductance is derived from turns and gap, so the design variable becomes
  turns (and gap) instead of a free `L`; state this migration explicitly in the model format.
- Metrics: `mass(<id>)`, `volume(<id>)`, `p_core(<id>)`, `p_winding(<id>)`, `b_peak(<id>)`;
  `b_peak` is the natural saturation constraint for T1.
- Differentiate core loss on the closed-form steady trajectory, the way `gradient/losses.py`
  already does for devices: reuse the oracle's own iGSE implementation, never re-implement it.
- Capacitor and heat-sink cards follow (volume/mass per value from a declared table); they may be
  separate phases.
- `OPTIMISTIC` extends: a finalist optimized or compared on mass, volume or efficiency while one
  of its magnetics has no card is flagged; an objective on `mass` or `volume` with *any*
  component lacking a model is refused by name, not computed from the parts that have one.
- Cards shipped in the repository stay synthetic and say so (`electrothermal.loss_and_temperature`
  rule).

### T3 — ε-constraint front per finalist, with continuation

- Request gains, per comparison, `front: {primary, epsilon_on, points, range?}`: minimize `primary`
  subject to `epsilon_on` ≤ ε (or ≥, by sense) for `points` values of ε. Range defaults to the
  extremes found by optimizing each objective alone, both recorded.
- Warm-start each ε from the previous landing point. Every point gets its own oracle run,
  trust-region check and tier-health pair; a point that left the trust region is listed with its
  reason, not dropped.
- The record keeps every point including dominated ones. The cross-finalist front is the union.
- Two objectives first; more (or Pascoletti-Serafini for even spacing) only after measurement.

### T4 — Multi-start from a screened sample

- Request gains `starts: {method: sobol | lhs, count, keep, seed}`. Screen `count` points with
  lean runs (`simulate --lean` semantics, worker pool), keep the best `keep` by feasibility then
  primary objective, refine each with T1/T3.
- Deterministic: seeded `scipy.stats.qmc`, seed recorded in the request hash.
- Record which start produced each landing point; distinct landing points are a finding, not noise
  ("this finalist has at least two local optima").

### T5 — Discrete alternatives as declared card sets

- Request gains per finalist `card_sets: [{id, device_cards?, magnetic_cards?, ...}]`. The comparison
  enumerates the declared sets (no cartesian explosion by default; an explicit `product: true`
  opts in, with a hard cap) and runs T1/T3/T4 inside each.
- PEARSim does not ship or fetch a part catalogue. Card sets come from the caller; the record
  states that the result is exactly as good as the cards (same rule as today).
- This replaces the "snap to a real part" item listed as not implemented in
  `docs/topology-comparison.md`: enumeration of a short list is more robust than snapping, because
  catalogue space is discontinuous. Snapping can return later for large lists.

### T6 — Expose the linearized prediction (small)

CLI and MCP: given a model, a baseline θ and a candidate θ, return the gradient tier's predicted
change of each requested metric (J·Δθ) together with whether the candidate is inside the declared
mode sequence's trust region. Callers use it as a baseline against which other predictors (an
agent's own forecast of a change) can be scored. Same claim rules as tier health: a direction, not
a verdict.

## Acceptance (all tasks)

- `uv run pytest` and `uv run ruff check .` green per commit; conventional commits, one concern each.
- New request fields: JSON Schema + loader + docs + examples + tests in the same change; unknown
  keys refused; `CHANGELOG.md` entries under Unreleased.
- Capability registry: each task's capability `experimental`, with scope, statement and evidence
  lines pinned by tests.
- Evidence-equivalence check for any producer touched: the three boundary sweeps match a pre-change
  baseline except volatile fields.
- `evals/mcp`: at least one new graded task per user-facing addition (T1, T3), with a grader
  discrimination test (a scripted correct answer passes, a wrong one fails).
- `docs/topology-comparison.md` updated: statuses, what is rankable, the front, the active set.

## Resolved while implementing T0 and T1 (2026-12-26)

- **Question 1: SLSQP.** On the buck and boost entries it converged in 3 to 16 iterations, with a
  stationarity residual below 1e-3, and it backs away from a point the engine refuses.
  `trust-constr` was not tried: nothing in these runs asked for it.
- **The unconstrained search was not replaced.** T1 asks for SLSQP everywhere. A request without
  constraints keeps projected descent, so its record and `comparison_sha256` stay byte for byte
  what they were, and stored comparisons of other repositories still reproduce.
- **The gradient engine had no extrema.** The ripple ceiling T1 asks for needs them, so
  `gradient.solve` gained `extrema=`: `min`, `max`, `peak_to_peak` and `ripple` read from the
  closed-form cycle. They are only piecewise smooth and stay refused as objectives.
- **A search margin of 0.1 %.** Without it, a rounding difference at an active limit decides the
  verdict.
- **Open from T1:** constraints on junction temperature and losses (the engine's loss rows are not
  wired into the comparison), and the graded `evals/mcp` task: `topology compare` is not an MCP
  tool, so an MCP session cannot reach it. T6 should expose both.

## Open questions (decide while implementing; record answers in this file)

1. SLSQP or trust-constr for T1? Decide on the buck and boost entries by iteration count and
   behavior at the trust-region edge.
2. T2: is turns-and-gap as the design variable acceptable as a model-format change in 0.x, or should
   free `L` stay available with mass/volume refused for it?
3. T3: how is ε range chosen when one single-objective run is `infeasible`?
4. T4: is the screen allowed to use the gradient tier instead of lean oracle runs where the mode
   sequence is known to hold? (Cheaper, but the screen then never sees a structure change.)
