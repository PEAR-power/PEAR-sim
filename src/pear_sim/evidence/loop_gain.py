# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Retained loop-gain-by-injection bundles.

``run_loop_gain_analysis`` measures the loop gain of a closed-loop model on
its switching circuit (see :mod:`pear_sim.analysis.loop_gain`) and retains a
non-overwriting, hash-manifested bundle: ``loop_gain.json`` (points,
crossovers, margins, the orbit's largest multiplier, settle and amplitude)
and ``loop-gain-evidence.json`` (gate and claim boundary).

Everything that would make the numbers meaningless is refused BEFORE a
bundle is written: an orbit that is not locally stable, a limiter engaging
during an injection, an injection that changes the switching mode sequence.

Blocking gate:

- ``gain_crossover_in_sweep`` — |L| crosses 1 inside the requested band, so
  a phase margin exists. A sweep that misses the crossover fails rather than
  reporting a margin it never saw.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from pear_sim import __version__
from pear_sim.analysis.loop_gain import measure_loop_gain
from pear_sim.evidence.analysis_run import write_analysis_run
from pear_sim.evidence.benchmark_harness import prepare_destination, root_manifest, write_json
from pear_sim.run.contracts import model_hashes
from pear_sim.spec.model import load_model

__all__ = ["LoopGainArtifacts", "run_loop_gain_analysis"]

EVIDENCE_SCHEMA = "pear-sim/loop-gain-evidence/v0.1"


@dataclass(frozen=True)
class LoopGainArtifacts:
    output_dir: Path
    loop_gain_json: Path
    evidence_json: Path
    artifact_manifest: Path
    phase_margin_deg: float | None
    gain_margin: float | None
    overall_status: str


def run_loop_gain_analysis(
    model_file: str | Path,
    output_dir: str | Path,
    frequencies_hz: Iterable[float],
    *,
    inject_at: str | None = None,
    amplitude: float | None = None,
    initial_state: Mapping[str, float] | None = None,
    overrides: Mapping[str, str] | None = None,
) -> LoopGainArtifacts:
    model = load_model(model_file, None if not overrides else dict(overrides))
    requested_hz = [float(value) for value in frequencies_hz]
    # Plain floats once, for the measurement, the evidence file and the request
    # hash alike: a numpy scalar must not fail the JSON writer after the run.
    start_state = (
        None
        if initial_state is None
        else {name: float(value) for name, value in initial_state.items()}
    )
    result = measure_loop_gain(
        model,
        requested_hz,
        inject_at=inject_at,
        amplitude=amplitude,
        initial_state=start_state,
    )
    destination = prepare_destination(output_dir)
    data_path = destination / "loop_gain.json"
    write_json(data_path, result.as_dict())

    low = result.points[0].frequency_hz
    high = result.points[-1].frequency_hz
    found = bool(result.gain_crossovers)
    gates = [
        {
            "id": "gain_crossover_in_sweep",
            "status": "pass" if found else "fail",
            "blocking": True,
            "detail": (
                f"|L| = 1 at {result.gain_crossovers[0].frequency_hz!r} Hz"
                if found
                else f"|L| stays on one side of 1 over {low!r}-{high!r} Hz; widen the band"
            ),
        }
    ]
    overall = "pass" if all(gate["status"] == "pass" for gate in gates) else "fail"
    evidence_path = destination / "loop-gain-evidence.json"
    evidence = {
        "schema": EVIDENCE_SCHEMA,
        "kind": "closed-loop-gain-injection",
        "pear_sim_version": __version__,
        "model": str(Path(model_file)),
        "model_hashes": model_hashes(model),
        "injection_block": result.injection_block,
        "initial_state": start_state,
        "overrides": None if not overrides else dict(overrides),
        "gates": gates,
        "phase_margin_deg": result.phase_margin_deg,
        "gain_margin": result.gain_margin,
        "overall_status": overall,
        "claim_boundary": (
            "small-signal loop gain of the computed closed-loop periodic orbit "
            "of the exact resolved model at the injection point, on the "
            "reference solver; not large-signal behaviour, not robustness to "
            "parameter changes; verified against Floquet multipliers, not "
            "validated against hardware"
        ),
    }
    write_json(evidence_path, evidence)
    write_analysis_run(
        destination,
        model=model,
        evidence_path=evidence_path,
        evidence=evidence,
        # The measurement starts on the closed-loop orbit and needs its Floquet
        # verdict and multipliers (settle length), so it relies on both.
        capability_ids=[
            "analysis.small_signal.loop_gain_injected",
            "analysis.steady_state.closed_loop_floquet",
        ],
        # The sweep the caller asked for. The evidence file never recorded it,
        # so a margin could not be bound to the band it was searched in.
        analysis_request={
            "frequencies_hz": requested_hz,
            "inject_at": inject_at,
            "amplitude": None if amplitude is None else float(amplitude),
            "initial_state": start_state,
            "overrides": None if not overrides else dict(overrides),
        },
        not_claimed=[
            "not a transient run: the bundle holds no waveforms and no metrics",
            "SIMULATED: computed from the model, never measured on hardware",
            "small-signal only, around one computed closed-loop orbit: no "
            "large-signal behaviour and no robustness to parameter changes",
            "the control law is the model's discrete signal layer driving signal_pwm "
            "(one gate); an analog compensator or a complementary leg is not covered",
        ],
        files={"evidence": evidence_path.name, "loop_gain": data_path.name},
    )
    manifest_path = root_manifest(
        destination, evidence_path, subject_kind="closed-loop-gain-injection"
    )
    return LoopGainArtifacts(
        output_dir=destination,
        loop_gain_json=data_path,
        evidence_json=evidence_path,
        artifact_manifest=manifest_path,
        phase_margin_deg=result.phase_margin_deg,
        gain_margin=result.gain_margin,
        overall_status=overall,
    )
