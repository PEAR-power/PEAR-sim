# Documentation

Start here:

- [Model format](model-format.md) — the YAML contract: components, controls, analyses, outputs.
- [Agent interface](agent-interface.md) — the MCP server, its tools and safety rules; CLI and Python API.
- [Python API](api.md) — the typed `pear_sim.api` surface.
- [Stability analysis](stability-analysis.md) — steady state, averaged small-signal models, loop gain and margins,
  closed-loop Floquet analysis and loop gain by injection.
- [Batch](batch.md) — screen many designs, rank them, re-run the finalists.
- [Sensitivity](sensitivity.md) — Morris screening and Sobol indices over parameter ranges.

How it works and why:

- [Architecture](architecture.md) — layers, data flow and the main design choices.
- [Architecture decision records](adr/) — kernel approach, cross-platform policy, naming.
- [Universality](universality.md) — what the kernel can represent and where it stops.
- [Compiled kernel](rust-core.md) — the optional Rust engine and its parity with the Python reference.

Evidence and validation:

- [Validation plan](validation-plan.md) — the test design and the limits of the evidence.
- [Benchmark harness](benchmark-harness.md), [numerical evidence](m2-numerical-evidence.md),
  [agent evidence](m2-agent-evidence.md), [boost boundary evidence](m2-boost-boundary-evidence.md),
  [three-phase SPWM](m3-spwm.md), [complementary PWM](m3-complementary-pwm.md).
- [Formal verification](formal-verification.md) — reachability proofs of voltage-band requirements for
  buck, boost and buck-boost automata (experimental, library only).
- [Oracle records](../validation/oracle-records/README.md),
  [switching-transition validation](../validation/switching_transitions/README.md),
  [agent evaluation](../evals/mcp/README.md).

Design-loop layer (experimental):

- [Design specification](design-spec.md), [topology library](topology-library.md),
  [topology comparison](topology-comparison.md), [component roadmap](component-roadmap.md),
  [device-card compiler](device-card-compiler.md) (datasheet evidence to `device_cards`).
