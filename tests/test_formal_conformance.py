# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""The closeness measure of two hybrid trajectories (model validation).

The measure is checked on signals whose distance is known in closed form,
against a brute-force evaluation of the definition, and on the use it is made
for: the automaton model of a converter against the PEARSim solver's waveform
of the same circuit, and against a circuit with a different inductor.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pear_sim.core.solver import HybridSimulator
from pear_sim.formal.automaton import FormalModelError
from pear_sim.formal.conformance import SampledTrajectory, closeness, conformance_degree
from pear_sim.formal.converters import ConverterParameters, pwm_automaton
from pear_sim.formal.execution import simulate
from pear_sim.spec.model import load_model


def _pulse(time: np.ndarray, centre: float = 0.5, width: float = 0.05) -> np.ndarray:
    return np.exp(-(((time - centre) / width) ** 2))


def _arc(time: np.ndarray, value: np.ndarray) -> SampledTrajectory:
    return SampledTrajectory(time, np.zeros(time.shape[0], dtype=int), value)


def test_a_trajectory_is_at_distance_zero_from_itself() -> None:
    time = np.linspace(0.0, 1.0, 501)
    one = _arc(time, _pulse(time))
    assert closeness(one, one, tau=0.0) == 0.0
    assert closeness(one, one, tau=0.1) == 0.0


def test_a_time_shift_costs_nothing_once_tau_allows_it() -> None:
    """``y(t)`` against ``y(t - d)``: within ``tau >= d`` the two coincide; with
    ``tau = 0`` the distance is the largest change of ``y`` over a time ``d``."""

    time = np.linspace(0.0, 1.0, 4001)
    shift = 0.01
    first = _arc(time, _pulse(time))
    second = _arc(time, _pulse(time - shift))
    expected = float(np.max(np.abs(_pulse(time) - _pulse(time - shift))))
    assert 0.15 < expected < 0.2  # about shift * max|y'| = 0.01 * 17.2
    assert closeness(first, second, tau=0.0) == pytest.approx(expected, rel=1e-6)
    assert closeness(first, second, tau=shift) <= 1e-5  # what straight lines between samples cost
    assert closeness(first, second, tau=10 * shift) <= 1e-5
    half = closeness(first, second, tau=shift / 2)
    assert 0.3 * expected < half < 0.7 * expected  # monotone in tau, and no free lunch
    # symmetric in its two arguments
    assert closeness(second, first, tau=shift / 2) == half


def test_values_are_compared_with_the_euclidean_norm_and_optional_weights() -> None:
    time = np.linspace(0.0, 1.0, 11)
    zero = _arc(time, np.zeros((11, 2)))
    offset = _arc(time, np.tile([3.0, 4.0], (11, 1)))
    assert closeness(zero, offset, tau=0.0) == pytest.approx(5.0)
    assert closeness(zero, offset, tau=0.0, weights=np.array([1.0, 0.5])) == pytest.approx(
        math.hypot(3.0, 2.0)
    )


def test_jump_counts_must_match() -> None:
    """Points are compared only with points that have seen the same number of
    jumps: a trajectory that jumps once is not close to one that never does,
    however small the jump."""

    time = np.array([0.0, 0.5, 0.5, 1.0])
    jumping = SampledTrajectory(time, np.array([0, 0, 1, 1]), np.array([0.0, 0.5, 0.5001, 1.0]))
    smooth = _arc(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert closeness(jumping, smooth, tau=0.1) == math.inf
    assert closeness(jumping.without_jumps(), smooth, tau=0.0) == pytest.approx(1e-4, rel=1e-6)
    # limited to the part before the first jump the two agree
    assert closeness(jumping, smooth, tau=0.0, max_jumps=0, horizon=0.5) == pytest.approx(0.0, abs=1e-15)
    # the same jump 0.02 later: without a time tolerance the point (0.51, j = 0)
    # exists in one trajectory only; with it, the price is what the signal gained
    # in those 0.02 before jumping
    later = SampledTrajectory(
        np.array([0.0, 0.52, 0.52, 1.0]), np.array([0, 0, 1, 1]), np.array([0.0, 0.52, 0.5201, 1.0])
    )
    assert closeness(jumping, later, tau=0.0) == math.inf
    assert closeness(jumping, later, tau=0.02) == pytest.approx(0.02, rel=1e-9)


def _brute_force(first: SampledTrajectory, second: SampledTrajectory, tau: float) -> float:
    """The definition, evaluated on a dense resampling of the second trajectory."""

    worst = 0.0
    for a, b in ((first, second), (second, first)):
        for k in range(a.time.shape[0]):
            mask = b.jumps == a.jumps[k]
            if not np.any(mask):
                return math.inf
            time, value = b.time[mask], b.value[mask]
            low, high = max(a.time[k] - tau, time[0]), min(a.time[k] + tau, time[-1])
            if low > high:
                return math.inf
            grid = np.unique(np.concatenate([np.linspace(low, high, 4001), time[(time >= low) & (time <= high)]]))
            dense = np.column_stack([np.interp(grid, time, value[:, i]) for i in range(value.shape[1])])
            worst = max(worst, float(np.min(np.linalg.norm(dense - a.value[k], axis=1))))
    return worst


@pytest.mark.parametrize("seed", range(8))
def test_closeness_agrees_with_a_brute_force_evaluation_of_the_definition(seed: int) -> None:
    rng = np.random.default_rng(seed)

    def random_trajectory() -> SampledTrajectory:
        time = np.concatenate([[0.0], np.sort(rng.uniform(0.0, 1.0, size=30)), [1.0]])
        # strictly increasing times, so that np.interp in the reference is well defined
        time = time + np.arange(time.shape[0]) * 1e-9
        jumps = np.zeros(time.shape[0], dtype=int)
        jumps[12:] = 1
        jumps[23:] = 2
        return SampledTrajectory(time, jumps, np.cumsum(rng.normal(size=(time.shape[0], 2)), axis=0))

    first, second = random_trajectory(), random_trajectory()
    for tau in (0.02, 0.1, 0.5):
        expected = _brute_force(first, second, tau)
        measured = closeness(first, second, tau=tau)
        if math.isinf(expected):
            assert math.isinf(measured)
        else:
            # the reference samples each window at 4001 points of a path a few units long
            assert expected - 1e-9 <= measured + 0.02 and measured <= expected + 1e-9


def test_conformance_degree_is_the_worst_pair() -> None:
    time = np.linspace(0.0, 1.0, 101)
    base = _arc(time, np.sin(time))
    near = _arc(time, np.sin(time) + 0.01)
    far = _arc(time, np.sin(time) + 0.2)
    assert conformance_degree([(base, near), (base, far)], tau=0.0) == pytest.approx(0.2)
    assert conformance_degree([(base, near)], tau=0.0) == pytest.approx(0.01)
    with pytest.raises(FormalModelError):
        conformance_degree([], tau=0.0)


def test_malformed_input_is_refused() -> None:
    time = np.linspace(0.0, 1.0, 5)
    good = _arc(time, time)
    with pytest.raises(FormalModelError):
        SampledTrajectory(time[::-1], np.zeros(5, dtype=int), time)
    with pytest.raises(FormalModelError):
        SampledTrajectory(time, np.array([0, 1, 0, 1, 1]), time)
    with pytest.raises(FormalModelError):
        SampledTrajectory(time, np.zeros(5, dtype=int), np.array([0.0, 1.0, np.nan, 0.0, 0.0]))
    with pytest.raises(FormalModelError):
        SampledTrajectory(time, np.zeros(4, dtype=int), time)
    with pytest.raises(FormalModelError):
        SampledTrajectory(np.array([]), np.array([], dtype=int), np.array([]))
    with pytest.raises(FormalModelError):
        closeness(good, good, tau=-1.0)
    with pytest.raises(FormalModelError):
        closeness(good, good, tau=math.inf)
    with pytest.raises(FormalModelError):
        closeness(good, _arc(time, np.zeros((5, 2))), tau=0.0)
    with pytest.raises(FormalModelError):
        closeness(good, good, tau=0.0, weights=np.array([0.0]))


# ---------------------------------------------------------------------- model validation

BUCK = dict(vin=100.0, inductance=2.65e-3, capacitance=2.2e-3, load=10.0, r_inductor=0.5, r_switch=0.3)
FREQUENCY, DUTY, STOP = 60e3, 0.48, 2e-3


def _solver_waveform(tmp_path: Path, inductance: float) -> SampledTrajectory:
    """The PEARSim solver's (i_L, v_C) for the buck netlist; it carries no jump count."""

    text = f"""schema: pear-sim/v0.1
name: formal_conformance
circuit:
  ground: gnd
  components:
    - {{id: vin, type: voltage_source, p: in, n: gnd, value: {BUCK['vin']} V}}
    - {{id: q1, type: ideal_switch, p: in, n: sx, control: pwm, initial: on}}
    - {{id: rs, type: resistor, p: sx, n: sw, value: {BUCK['r_switch']} ohm}}
    - {{id: d1, type: diode, p: gnd, n: sw, initial: off}}
    - {{id: l1, type: inductor, p: sw, n: lx, value: {inductance} H, initial_current: 0 A}}
    - {{id: rl, type: resistor, p: lx, n: out, value: {BUCK['r_inductor']} ohm}}
    - {{id: c1, type: capacitor, p: out, n: gnd, value: {BUCK['capacitance']} F, initial_voltage: 0 V}}
    - {{id: load, type: resistor, p: out, n: gnd, value: {BUCK['load']} ohm}}
controls:
  pwm: {{type: pwm, frequency: {FREQUENCY} Hz, duty: {DUTY * 100} %, phase: 0 s}}
analysis:
  transient: {{start: 0 s, stop: {STOP} s, output_step: {1 / FREQUENCY / 16} s, solver: dopri5, rtol: 1.0e-10, atol: 1.0e-12, max_step: {1 / FREQUENCY / 16} s}}
outputs: [v(out), i(l1)]
"""
    path = tmp_path / f"buck_{inductance}.yaml"
    path.write_text(text, encoding="utf-8")
    result = HybridSimulator(load_model(path)).simulate()
    value = np.column_stack([result.signals["i(l1)"], result.signals["v(out)"]])
    return SampledTrajectory(result.time, np.zeros(result.time.shape[0], dtype=int), value)


def test_the_automaton_conforms_to_the_solver_and_a_wrong_inductor_does_not(tmp_path: Path) -> None:
    automaton = pwm_automaton("buck", ConverterParameters(**BUCK), duty=DUTY, period=1.0 / FREQUENCY)
    run = simulate(automaton, [0.0, 0.0], STOP, max_step=1.0 / FREQUENCY / 16)
    model = SampledTrajectory(run.time, run.jumps, run.states).without_jumps()
    tau = 1.0 / FREQUENCY / 16  # one output step of either side

    same = closeness(model, _solver_waveform(tmp_path, BUCK["inductance"]), tau=tau)
    other = closeness(model, _solver_waveform(tmp_path, 1.2 * BUCK["inductance"]), tau=tau)
    peak = float(np.abs(run.states).max())
    assert peak > 10.0  # volts and amperes of a real start-up
    # the solver's output grid does not hold the switching instants, so a straight
    # line cuts each corner of the current ripple: at most slope * step / 4, with a
    # slope below (Vin / L) = 3.8e4 A/s and a step of 1.04 us
    assert same < 0.01
    # a 20 % larger inductor changes the start-up current by amperes; no time
    # tolerance of one sample can hide that
    assert other > 1.0 and other > 100.0 * same
