# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""Loop gain by injection on the switching model, gated by Floquet.

The gate is a different method: scaling the controller by the measured gain
margin must put a Floquet multiplier on the unit circle, at the measured
phase-crossover frequency. Injection is a time-domain sinusoidal measurement;
Floquet is the eigenvalues of a saltation monodromy (itself pinned to a
closed-form oracle in test_closed_loop_floquet.py). Both share the kernel,
so this is verification, not validation against hardware.

Scaling kp and ki together scales L exactly: the orbit's circuit part does
not move (v(out) = vref, same duty), only the integrator register, which the
loop gain does not depend on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pear_sim.analysis.closed_loop import solve_closed_loop_steady_state
from pear_sim.analysis.loop_gain import (
    LoopGainError,
    _Bench,
    measure_loop_gain,
)
from pear_sim.spec.model import load_model

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "buck_closed_loop_floquet.yaml"
KP, KI = 0.002, 30.0


def _model(scale: float = 1.0):
    return load_model(EXAMPLE, {"kp": str(KP * scale), "ki": str(KI * scale)})


@pytest.fixture(scope="module")
def orbit():
    return solve_closed_loop_steady_state(_model())


@pytest.fixture(scope="module")
def measured(orbit):
    # One bracket around the LC resonance holds the -180 degree crossing.
    return measure_loop_gain(_model(), [2000.0, 3000.0], orbit=orbit)


def _floquet_at(orbit, scale: float):
    start = dict(zip(orbit.state_names, orbit.state, strict=True))
    # Same orbit, integrator rescaled so ki * integral still gives the duty.
    start["signal:int_prev"] /= scale
    return solve_closed_loop_steady_state(_model(scale), initial_state=start, tolerance=1e-12)


def test_gain_margin_puts_a_floquet_multiplier_on_the_unit_circle(orbit, measured) -> None:
    """Measured 2026-11-16: GM 2.4508206 at 2452.7533 Hz by injection;
    Floquet bisection puts |mu| = 1 at 2.4508203, 2452.7532 Hz (1.2e-7)."""

    (crossing,) = measured.phase_crossovers
    margin = crossing.gain_margin
    assert 2.0 < margin < 3.0

    at_margin = _floquet_at(orbit, margin)
    assert at_margin.stability != "not_assessed"
    assert abs(at_margin.max_multiplier_magnitude - 1.0) < 1e-5
    assert at_margin.multipliers[0].frequency_hz == pytest.approx(
        crossing.frequency_hz, rel=1e-4
    )
    # Discrimination: 3 % either side of the margin, the verdict flips.
    assert _floquet_at(orbit, 0.97 * margin).stability == "stable"
    assert _floquet_at(orbit, 1.03 * margin).stability == "unstable"


def test_a_short_settle_is_caught_by_the_floquet_gate(orbit, measured) -> None:
    """Mutation: settling 150 cycles instead of the derived ~1300 leaves the
    injection's own transient in the window. The margin moves by ~1e-3 —
    about 100x the gate's tolerance on |mu| above."""

    frequency = measured.phase_crossovers[0].frequency_hz
    short = _Bench(
        _model(),
        block="duty",
        amplitude=measured.amplitude,
        orbit=orbit,
        settle_tolerance=0.2,
        min_window_ticks=200,
        min_window_periods=4,
    )
    assert short.settle_cycles < 200 < measured.settle_cycles
    moved = 1.0 / short.measure(frequency).gain
    assert abs(moved / measured.gain_margin - 1.0) > 1e-4
    assert abs(_floquet_at(orbit, moved).max_multiplier_magnitude - 1.0) > 1e-5


def test_the_loop_is_the_same_loop_wherever_it_is_broken(orbit, measured) -> None:
    """A single loop has one loop gain: injecting at the error signal reads
    the same L as injecting at the duty (the saturate between them is linear
    inside its limits)."""

    frequency = measured.phase_crossovers[0].frequency_hz
    point = _Bench(
        _model(),
        block="err",
        amplitude=1e-3,
        orbit=orbit,
        settle_tolerance=1e-6,
        min_window_ticks=200,
        min_window_periods=4,
    ).measure(frequency)
    assert abs(point.value - complex(-measured.phase_crossovers[0].gain, 0.0)) < 1e-6


def test_phase_margin_of_the_example(orbit) -> None:
    result = measure_loop_gain(_model(), [80.0, 160.0], orbit=orbit)
    (crossing,) = result.gain_crossovers
    # The example's comment says PM ~92 deg (averaged model); this is the
    # switching model's own reading.
    assert crossing.phase_margin_deg == pytest.approx(92.41, abs=0.05)
    assert result.points[0].gain > 1.0 > result.points[1].gain


def test_an_amplitude_that_moves_the_mode_sequence_is_refused(orbit) -> None:
    """Measured: duty 4.5e-3 at 2.4 kHz tips the buck into DCM for some
    cycles; read as a gain it gave a margin of 3.42 instead of 2.45. No
    limiter engages, so only the mode-sequence check can see it."""

    with pytest.raises(LoopGainError, match="mode sequence"):
        measure_loop_gain(_model(), [2400.0, 2500.0], orbit=orbit, amplitude=4.5e-3)


def test_an_unstable_orbit_is_refused_and_pointed_at_floquet() -> None:
    model = load_model(EXAMPLE, {"kp": "0.08", "ki": "150"})
    with pytest.raises(LoopGainError, match="analyze floquet"):
        measure_loop_gain(model, [1000.0, 2000.0])


def test_refusals(orbit) -> None:
    model = _model()
    with pytest.raises(LoopGainError, match="outside"):
        measure_loop_gain(model, [1000.0, 25000.0], orbit=orbit, refine=False)
    with pytest.raises(LoopGainError, match="not a signal block"):
        measure_loop_gain(model, [1000.0, 2000.0], orbit=orbit, inject_at="nope")
    with pytest.raises(LoopGainError, match="at least two"):
        measure_loop_gain(model, [1000.0], orbit=orbit)


def test_the_bundle_records_the_sweep_it_was_asked_for(measured, monkeypatch, tmp_path) -> None:
    """The evidence file never held the requested band; run.json does, and its
    identity moves with it. The measurement is the module's real one (2-3 kHz,
    no gain crossover), so the retained status is a fail and stays a fail."""

    from pear_sim.evidence import loop_gain as bundle_writer
    from pear_sim.evidence.analysis_run import analysis_run_sha256

    asked: list[list[float]] = []

    def fake(model, frequencies, **_kwargs):
        asked.append(list(frequencies))
        return measured

    monkeypatch.setattr(bundle_writer, "measure_loop_gain", fake)
    overrides = {"kp": str(KP), "ki": str(KI)}
    runs = []
    for name, grid in (("a", [2000, 3000]), ("b", [2000, 3000]), ("c", [2000, 3500])):
        artifacts = bundle_writer.run_loop_gain_analysis(
            EXAMPLE, tmp_path / name, grid, overrides=overrides
        )
        runs.append(json.loads((artifacts.output_dir / "run.json").read_text(encoding="utf-8")))
    run = runs[0]
    assert asked[0] == [2000.0, 3000.0]
    assert run["schema"] == "pear-sim/analysis-run/v0.1"
    assert run["analysis_kind"] == "closed-loop-gain-injection"
    assert run["analysis_request"] == {
        "frequencies_hz": [2000.0, 3000.0],
        "inject_at": None,
        "amplitude": None,
        "initial_state": None,
        "overrides": overrides,
    }
    # The orbit and its Floquet verdict are part of every measurement.
    assert run["capabilities"] == [
        {"id": "analysis.small_signal.loop_gain_injected", "status": "experimental"},
        {"id": "analysis.steady_state.closed_loop_floquet", "status": "experimental"},
    ]
    assert run["overall_status"] == "fail"
    assert run["files"] == {"evidence": "loop-gain-evidence.json", "loop_gain": "loop_gain.json"}
    assert run["run_sha256"] == analysis_run_sha256(
        **{
            key: run[key]
            for key in (
                "model_sha256",
                "request_sha256",
                "backend",
                "pear_sim_version",
                "analysis_kind",
                "analysis_request_sha256",
            )
        }
    )
    # Silent for the same sweep, fires for another band.
    assert runs[1]["run_sha256"] == run["run_sha256"]
    assert runs[2]["run_sha256"] != run["run_sha256"]
    manifest = json.loads((tmp_path / "a" / "artifact-manifest.json").read_text(encoding="utf-8"))
    assert manifest["subject"]["sha256"] == run["evidence_sha256"]
    assert "run.json" in {entry["path"] for entry in manifest["artifacts"]}

    # A numpy scalar the measurement accepts must not break the request hash.
    import numpy as np

    scalar = bundle_writer.run_loop_gain_analysis(
        EXAMPLE,
        tmp_path / "scalar",
        np.array([2000.0, 3000.0], dtype=np.float32),
        amplitude=np.float32(0.001),
        initial_state={"il": np.float32(1.5)},
        overrides=overrides,
    )
    request = json.loads((scalar.output_dir / "run.json").read_text(encoding="utf-8"))[
        "analysis_request"
    ]
    assert request["amplitude"] == pytest.approx(0.001, rel=1e-6)
    assert request["initial_state"] == {"il": 1.5}
    assert request["frequencies_hz"] == [2000.0, 3000.0]
