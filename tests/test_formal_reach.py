# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""Evidence that the reachability analysis encloses what it says it encloses.

Three kinds of test:

* each building block (flow step, crossing window) against solutions computed
  independently with SciPy, including time-varying parameters;
* whole analyses against executions of the automaton with sampled constant
  parameters and with parameters switching between their extremes: every sampled
  state must lie in a segment;
* mutation tests: the same check must fail when a term of the enclosure is
  removed, otherwise it would prove nothing.

A passing sample test is evidence, not a proof; the argument is in the module
docstring of :mod:`pear_sim.formal.reach`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

import pear_sim.formal.reach as reach_module
from pear_sim.formal.automaton import (
    Edge,
    FormalModelError,
    HybridAutomaton,
    Mode,
    state_at_least,
    state_at_most,
)
from pear_sim.formal.converters import (
    ConverterParameters,
    hysteretic_buck_automaton,
    pulse_frequency_automaton,
    pwm_automaton,
)
from pear_sim.formal.execution import simulate
from pear_sim.formal.reach import (
    Flow,
    ReachOptions,
    a_priori_box,
    crossing_window,
    flow_step,
    reach,
    step_maps,
)
from pear_sim.formal.verify import sample_set
from pear_sim.formal.zonotope import Zonotope

STATE_TOLERANCE = 1e-7  # absolute; the simulations carry about 1e-12 of error
TIME_TOLERANCE = 1e-12


def _toleranced(tolerance: float, **nominal: float) -> ConverterParameters:
    return ConverterParameters(
        **{
            name: (value * (1.0 - tolerance), value * (1.0 + tolerance)) if value else value
            for name, value in nominal.items()
        }
    )


# ---------------------------------------------------------------------- building blocks


def _random_mode(rng: np.random.Generator, n: int, uncertain: bool) -> Mode:
    a = rng.normal(size=(n, n)) * 300.0
    b = rng.normal(size=n) * 1000.0
    a_rad = np.abs(rng.normal(size=(n, n))) * 15.0 if uncertain else np.zeros((n, n))
    b_rad = np.abs(rng.normal(size=n)) * 50.0 if uncertain else np.zeros(n)
    return Mode("m", a, a_rad, b, b_rad)


def _solution(mode: Mode, x0: np.ndarray, duration: float, pieces: int, rng: np.random.Generator):
    """States at the piece boundaries of one solution whose parameters jump
    between extreme values ``pieces`` times."""

    n = mode.dimension
    states = [x0]
    for _ in range(pieces):
        a = mode.a_mid + mode.a_rad * rng.choice([-1.0, 1.0], size=(n, n))
        b = mode.b_mid + mode.b_rad * rng.choice([-1.0, 1.0], size=n)
        augmented = np.zeros((n + 1, n + 1))
        augmented[:n, :n] = a
        augmented[:n, n] = b
        step = expm(augmented * (duration / pieces))
        states.append(step[:n, :n] @ states[-1] + step[:n, n])
    return states


@pytest.mark.parametrize("seed", range(12))
def test_flow_step_encloses_solutions_with_time_varying_parameters(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 2 if seed % 3 else 3
    mode = _random_mode(rng, n, uncertain=True)
    region = Zonotope(rng.normal(size=n) * 5.0, rng.normal(size=(n, 3)))
    duration = 2e-4
    flow = flow_step(mode, region, duration, step_maps(mode, duration))
    assert flow is not None
    for _ in range(60):
        xi = rng.choice([-1.0, 1.0], size=3) if rng.uniform() < 0.5 else rng.uniform(-1, 1, size=3)
        pieces = int(rng.integers(1, 6))
        states = _solution(mode, region.center + region.generators @ xi, duration, pieces, rng)
        assert flow.end.contains_point(states[-1], 1e-9)
        for state in states:
            assert flow.tube.contains_point(state, 1e-9)
    # the end set is not much wider than what the parameter ranges force
    grown = flow.end.radius().max()
    assert grown <= 2.0 * (region.radius().max() + duration * np.abs(mode.a_rad).sum() * 10.0 + 1.0)


def test_flow_step_adds_only_rounding_for_exact_data() -> None:
    rng = np.random.default_rng(3)
    mode = _random_mode(rng, 2, uncertain=False)
    start = Zonotope.point(np.array([1.5, -2.0]))
    duration = 1e-4
    flow = flow_step(mode, start, duration, step_maps(mode, duration))
    assert flow is not None
    exact = _solution(mode, start.center, duration, 1, rng)[-1]
    assert flow.end.contains_point(exact, 0.0)
    assert np.all(flow.end.radius() <= 1e-11 * (1.0 + np.abs(exact)))


def test_a_priori_box_refuses_a_step_that_is_too_long() -> None:
    mode = Mode("m", np.array([[0.0, 1e4], [1e4, 0.0]]), np.zeros((2, 2)), np.zeros(2), np.zeros(2))
    assert a_priori_box(mode, np.array([1.0, 1.0]), np.array([1.0, 1.0]), 1.0) is None
    box = a_priori_box(mode, np.array([1.0, 1.0]), np.array([1.0, 1.0]), 1e-6)
    assert box is not None
    center, radius, _f_mid, _f_rad = box
    exact = math.exp(1e4 * 1e-6)  # both states grow as exp(1e4 t)
    assert np.all(center + radius >= exact) and np.all(center - radius <= 1.0)


@pytest.mark.parametrize("seed", range(6))
def test_crossing_window_brackets_the_true_crossing_times(seed: int) -> None:
    rng = np.random.default_rng(seed)
    mode = Mode(
        "m",
        np.array([[-50.0, -400.0], [300.0, -30.0]]),
        np.full((2, 2), 2.0),
        np.array([-2000.0, 0.0]),
        np.array([20.0, 5.0]),
    )
    guard = state_at_most(0, 2, 0.0)  # the surface x0 == 0, approached from x0 > 0
    region = Zonotope(np.array([0.6, 1.0]), np.array([[0.05, 0.0], [0.0, 0.1]]))
    duration = 5e-4
    flow = flow_step(mode, region, duration, step_maps(mode, duration))
    assert flow is not None
    window = crossing_window(region, guard, flow, duration)
    assert window is not None and 0.0 < window[0] < window[1] < duration
    for _ in range(40):
        start = sample_set(region, rng)
        a = mode.a_mid + mode.a_rad * rng.choice([-1.0, 1.0], size=(2, 2))
        b = mode.b_mid + mode.b_rad * rng.choice([-1.0, 1.0], size=2)
        augmented = np.zeros((3, 3))
        augmented[:2, :2] = a
        augmented[:2, 2] = b
        times = np.linspace(0.0, duration, 2001)
        first = np.array([(expm(augmented * t) @ np.append(start, 1.0))[0] for t in times[::40]])
        k = int(np.argmax(first <= 0.0))
        assert first[k] <= 0.0  # this solution does reach the surface within the step
        coarse_hi, coarse_lo = times[::40][k], times[::40][k - 1]
        assert coarse_hi >= window[0] and coarse_lo <= window[1]


def test_crossing_window_makes_no_statement_when_the_approach_is_not_monotone() -> None:
    mode = Mode("m", np.zeros((2, 2)), np.zeros((2, 2)), np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    region = Zonotope(np.array([1.0, 0.0]), 0.1 * np.eye(2))
    flow = flow_step(mode, region, 1e-3, step_maps(mode, 1e-3))
    assert flow is not None
    assert crossing_window(region, state_at_most(0, 2, 0.0), flow, 1e-3) is None
    # moving away from a surface that is far: an empty window, not "None"
    away = Mode("m", np.zeros((2, 2)), np.zeros((2, 2)), np.array([-1.0, 0.0]), np.zeros(2))
    flow = flow_step(away, region, 1e-3, step_maps(away, 1e-3))
    assert flow is not None
    window = crossing_window(region, state_at_most(0, 2, 0.0), flow, 1e-3)
    assert window is not None and window[0] > window[1]


# ---------------------------------------------------------------------- whole analyses

BUCK = dict(vin=24.0, inductance=2.65e-3, capacitance=2.2e-3, load=10.0, r_inductor=0.8)
BUCK_PWM = dict(
    vin=100.0, inductance=2.65e-3, capacitance=2.2e-3, load=10.0, r_inductor=1.7, r_switch=0.3
)
BUCK_LIGHT = dict(
    vin=100.0, inductance=100e-6, capacitance=1e-6, load=1000.0, r_inductor=0.2, r_switch=0.1
)
BOOST = dict(vin=12.0, inductance=100e-6, capacitance=47e-6, load=20.0, r_inductor=0.05, r_switch=0.02)
BOOST_LIGHT = dict(
    vin=12.0, inductance=20e-6, capacitance=47e-6, load=400.0, r_inductor=0.05, r_switch=0.02
)
INVERTING = dict(
    vin=24.0, inductance=500e-6, capacitance=100e-6, load=24.0, r_inductor=0.1, r_switch=0.05
)
INVERTING_LIGHT = dict(
    vin=24.0, inductance=50e-6, capacitance=100e-6, load=200.0, r_inductor=0.1, r_switch=0.05
)
PULSED = dict(vin=12.0, inductance=100e-6, capacitance=220e-6, load=100.0, r_inductor=0.05)

# name: (parameters, automaton factory, initial box, reach options, simulation step)
SCENARIOS = {
    "buck_hysteretic": (
        _toleranced(0.01, **BUCK),
        lambda p: hysteretic_buck_automaton(p, v_ref=12.0, band=0.3),
        ([0.0, 0.0], [0.1, 0.1]),
        dict(step=2e-5, t_end=0.02),
        1e-5,
    ),
    "buck_pwm": (
        _toleranced(0.01, **BUCK_PWM),
        lambda p: pwm_automaton("buck", p, duty=0.576, period=1 / 60e3),
        ([0.0, 0.0], [0.0, 0.0]),
        dict(step=1 / 60e3, t_end=150 / 60e3),
        1 / 60e3 / 8,
    ),
    "buck_pwm_discontinuous": (
        _toleranced(0.002, **BUCK_LIGHT),
        lambda p: pwm_automaton("buck", p, duty=0.2, period=1 / 20e3),
        ([0.0, 0.0], [0.0, 0.0]),
        dict(step=1 / 20e3 / 8, t_end=40 / 20e3),
        1 / 20e3 / 16,
    ),
    "boost_pwm": (
        _toleranced(0.001, **BOOST),
        lambda p: pwm_automaton("boost", p, duty=0.4, period=1 / 50e3),
        ([0.0, 12.0], [0.0, 12.0]),
        dict(step=1 / 50e3 / 2, t_end=120 / 50e3),
        1 / 50e3 / 16,
    ),
    "boost_pwm_discontinuous": (
        _toleranced(0.002, **BOOST_LIGHT),
        lambda p: pwm_automaton("boost", p, duty=0.3, period=1 / 50e3),
        ([0.0, 12.0], [0.0, 12.0]),
        dict(step=1 / 50e3 / 8, t_end=100 / 50e3),
        1 / 50e3 / 16,
    ),
    "buck_boost_pwm": (
        _toleranced(0.002, **INVERTING),
        lambda p: pwm_automaton("buck_boost", p, duty=0.5, period=1 / 20e3),
        ([0.0, 0.0], [0.05, 0.05]),
        dict(step=1 / 20e3 / 4, t_end=60 / 20e3),
        1 / 20e3 / 16,
    ),
    "buck_boost_pwm_discontinuous": (
        _toleranced(0.01, **INVERTING_LIGHT),
        lambda p: pwm_automaton("buck_boost", p, duty=0.3, period=1 / 20e3),
        ([0.0, 0.0], [0.0, 0.0]),
        dict(step=1 / 20e3 / 8, t_end=60 / 20e3),
        1 / 20e3 / 16,
    ),
    "boost_pulse_frequency": (
        _toleranced(0.01, **PULSED),
        lambda p: pulse_frequency_automaton("boost", p, v_low=24.0, i_peak=2.0),
        ([0.0, 23.9], [0.0, 24.0]),
        dict(step=2e-6, t_end=1.5e-3),
        2e-6,
    ),
    "buck_boost_pulse_frequency": (
        _toleranced(0.01, **PULSED),
        lambda p: pulse_frequency_automaton("buck_boost", p, v_low=15.0, i_peak=2.0),
        ([0.0, 14.9], [0.0, 15.0]),
        dict(step=2e-6, t_end=1.5e-3),
        2e-6,
    ),
}


def _uncovered(result, automaton, build, parameters, initial, t_end, sim_step, runs=4, per_run=250):
    """Simulated states that no segment contains, and the number checked. Even
    runs hold sampled constant parameters, odd runs switch them between extremes."""

    missing, checked = [], 0
    for run in range(runs):
        rng = np.random.default_rng([run, 7])
        start = sample_set(initial, rng)
        if run % 2 == 0 or not automaton.is_uncertain:
            trajectory = simulate(build(parameters.sample(rng)), start, t_end, max_step=sim_step)
        else:
            trajectory = simulate(
                automaton, start, t_end, max_step=sim_step, schedule="switching", rng=rng
            )
        usable = np.flatnonzero(trajectory.time < t_end * (1.0 - 1e-9))
        for k in rng.choice(usable, size=min(per_run, usable.shape[0]), replace=False):
            checked += 1
            if not result.covers(
                trajectory.time[k], trajectory.mode[k], trajectory.states[k],
                tolerance=STATE_TOLERANCE, time_tolerance=TIME_TOLERANCE,
            ):
                missing.append((float(trajectory.time[k]), int(trajectory.mode[k])))
    return missing, checked


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_simulated_state_lies_in_a_segment(name: str) -> None:
    parameters, build, (low, high), options, sim_step = SCENARIOS[name]
    automaton = build(parameters)
    initial = Zonotope.from_box(np.array(low), np.array(high))
    result = reach(automaton, initial, ReachOptions(**options))
    assert result.status == "bounded", result.reason
    assert result.horizon == options["t_end"]
    missing, checked = _uncovered(
        result, automaton, build, parameters, initial, options["t_end"], sim_step
    )
    assert checked >= 600
    assert missing == []
    # every mode of the automaton that a simulation visits has segments
    assert {segment.mode for segment in result.segments} >= {0, 1}


@pytest.mark.parametrize("name", ["buck_pwm_discontinuous", "boost_pwm_discontinuous"])
def test_discontinuous_cases_really_use_the_third_topology(name: str) -> None:
    parameters, build, (low, high), options, _sim_step = SCENARIOS[name]
    automaton = build(parameters)
    result = reach(automaton, Zonotope.from_box(np.array(low), np.array(high)), ReachOptions(**options))
    assert automaton.mode_index("idle") in {segment.mode for segment in result.segments}


def _mutated_step_maps(mode, duration):
    maps = step_maps(mode, duration)
    return type(maps)(maps.e_mid, maps.e_rad, maps.g_mid, maps.g_rad, np.zeros_like(maps.psi))


def _mutated_flow_step(mode, region, duration, maps):
    flow = flow_step(mode, region, duration, maps)
    return None if flow is None else Flow(flow.end, flow.end, flow.f_mid, flow.f_rad)


@pytest.mark.parametrize(
    ("attribute", "replacement"),
    [("step_maps", _mutated_step_maps), ("flow_step", _mutated_flow_step)],
    ids=["no-parameter-term", "no-tube"],
)
def test_the_simulation_check_detects_a_broken_enclosure(monkeypatch, attribute, replacement) -> None:
    """Remove the parameter-uncertainty term of the end set, or return the end
    set in place of the tube: simulated states must then fall outside."""

    parameters, build, (low, high), options, sim_step = SCENARIOS["buck_pwm"]
    automaton = build(parameters)
    initial = Zonotope.from_box(np.array(low), np.array(high))
    monkeypatch.setattr(reach_module, attribute, replacement)
    result = reach(automaton, initial, ReachOptions(**options))
    missing, checked = _uncovered(
        result, automaton, build, parameters, initial, options["t_end"], sim_step
    )
    # the sets of this case are wide (1 % tolerance), so most samples still fall
    # inside a broken enclosure; what matters is that a clear share does not
    assert checked >= 600 and len(missing) >= 0.03 * checked


def test_nominal_enclosure_is_tight() -> None:
    """With exact parameters and one start state the enclosure follows the
    simulated waveform: the bounds over a window exceed the simulated extremes
    only by the first-order width of the tubes."""

    period = 1 / 60e3
    automaton = pwm_automaton("buck", ConverterParameters(**BUCK_PWM), duty=0.576, period=period)
    start = np.array([0.0, 0.0])
    result = reach(automaton, Zonotope.point(start), ReachOptions(step=period / 4, t_end=200 * period))
    trajectory = simulate(automaton, start, 200 * period, max_step=period / 32)
    window = (trajectory.time >= 150 * period) & (trajectory.time <= 190 * period)
    for index in (0, 1):
        low, high = result.bounds(index, 150 * period, 190 * period)
        sim_low, sim_high = trajectory.states[window, index].min(), trajectory.states[window, index].max()
        assert low <= sim_low and sim_high <= high
        ripple = np.ptp(trajectory.states[(trajectory.time >= 189 * period), index])
        assert sim_low - low <= 0.5 * ripple + 1e-3 * abs(sim_low)
        assert high - sim_high <= 0.5 * ripple + 1e-3 * abs(sim_high)


def test_time_varying_parameters_widen_the_enclosure_but_not_without_bound() -> None:
    """The price of treating tolerances as free to vary in time, measured: the
    enclosure of the output is wider than the spread of constant-parameter
    simulations, by a factor that this test pins as a regression guard."""

    parameters, build, (low, high), options, sim_step = SCENARIOS["buck_pwm"]
    automaton = build(parameters)
    result = reach(automaton, Zonotope.point(np.array(low)), ReachOptions(**options))
    late = 0.8 * options["t_end"]
    values = []
    for run in range(6):
        rng = np.random.default_rng([run, 11])
        trajectory = simulate(build(parameters.sample(rng, 1.0)), low, options["t_end"], max_step=sim_step)
        values.append(trajectory.states[trajectory.time >= late, 1])
    spread = max(v.max() for v in values) - min(v.min() for v in values)
    bound_low, bound_high = result.bounds(1, late, options["t_end"])
    assert bound_low <= min(v.min() for v in values) and max(v.max() for v in values) <= bound_high
    assert 1.0 <= (bound_high - bound_low) / spread <= 6.0


# ---------------------------------------------------------------------- fixed point


def test_hysteretic_buck_reaches_a_fixed_point_that_covers_a_long_simulation() -> None:
    parameters = _toleranced(0.01, **BUCK)
    build = lambda p: hysteretic_buck_automaton(p, v_ref=12.0, band=0.3)  # noqa: E731
    automaton = build(parameters)
    initial = Zonotope.point(np.array([0.0, 0.0]))
    result = reach(automaton, initial, ReachOptions(step=2e-5, t_end=0.1, subsume_after=0.012))
    assert result.status == "fixed_point" and result.horizon == math.inf
    assert result.statistics["subsumed"] >= 1
    assert max(segment.t_hi for segment in result.segments) < 0.05  # stopped long before t_end
    low, high = result.bounds(1, 0.012)
    assert 11.0 < low < 11.7 and 12.3 < high < 13.2
    # four times longer than anything the analysis explored
    missing, checked = _uncovered(result, automaton, build, parameters, initial, 0.2, 1e-5, per_run=400)
    assert checked >= 1200 and missing == []


def test_open_loop_pwm_reaches_a_fixed_point() -> None:
    period = 1 / 60e3
    automaton = pwm_automaton("buck", _toleranced(0.01, **BUCK_PWM), duty=0.576, period=period)
    result = reach(
        automaton, Zonotope.point(np.array([0.0, 0.0])),
        ReachOptions(step=period, t_end=0.1, subsume_after=0.025),
    )
    assert result.status == "fixed_point"
    low, high = result.bounds(1, 0.025)
    assert 41.0 < low < 48.0 < high < 55.0


def test_without_subsumption_the_same_analysis_is_only_bounded() -> None:
    automaton = hysteretic_buck_automaton(ConverterParameters(**BUCK), v_ref=12.0, band=0.3)
    result = reach(automaton, Zonotope.point(np.array([0.0, 0.0])), ReachOptions(step=2e-5, t_end=0.03))
    assert result.status == "bounded" and result.horizon == 0.03
    assert result.statistics["subsumed"] == 0 and result.statistics["widened"] == 0


# ---------------------------------------------------------------------- failing closed


def test_resource_limits_and_long_steps_give_inconclusive() -> None:
    automaton = hysteretic_buck_automaton(ConverterParameters(**BUCK), v_ref=12.0, band=0.3)
    start = Zonotope.point(np.array([0.0, 0.0]))
    few = reach(automaton, start, ReachOptions(step=2e-5, t_end=0.03, max_symbolic_states=2))
    assert few.status == "inconclusive" and "symbolic states" in few.reason and few.horizon == 0.0
    short = reach(automaton, start, ReachOptions(step=2e-5, t_end=0.03, max_segments=50))
    assert short.status == "inconclusive" and "segments" in short.reason
    coarse = reach(automaton, start, ReachOptions(step=0.5, t_end=1.0))
    assert coarse.status == "inconclusive" and "a-priori enclosure" in coarse.reason
    small = reach(automaton, start, ReachOptions(step=2e-5, t_end=0.03, max_magnitude=5.0))
    assert small.status == "inconclusive" and "diverged" in small.reason


def test_unsupported_automata_and_options_are_refused() -> None:
    zero = np.zeros((2, 2))
    mode = Mode("a", zero, zero, np.zeros(2), np.zeros(2), clock_limit=1.0)
    keeps_clock = HybridAutomaton("x", ("p", "q"), (mode,), (Edge("a", "a", on_clock=True),), "a")
    with pytest.raises(FormalModelError, match="must reset the clock"):
        reach(keeps_clock, Zonotope.point(np.zeros(2)), ReachOptions(step=0.1, t_end=1.0))
    two = HybridAutomaton(
        "x", ("p", "q"), (mode,),
        (Edge("a", "a", on_clock=True, reset_clock=True), Edge("a", "a", on_clock=True, reset_clock=True)),
        "a",
    )
    with pytest.raises(FormalModelError, match="more than one clock edge"):
        reach(two, Zonotope.point(np.zeros(2)), ReachOptions(step=0.1, t_end=1.0))
    stuck = HybridAutomaton(
        "x", ("p", "q"),
        (Mode("a", zero, zero, np.array([1.0, 0.0]), np.zeros(2), (state_at_most(0, 2, 1.0),)),),
        (), "a",
    )
    with pytest.raises(FormalModelError, match="executions would stop there"):
        reach(stuck, Zonotope.point(np.zeros(2)), ReachOptions(step=0.1, t_end=1.0))
    with pytest.raises(FormalModelError, match="states"):
        reach(two, Zonotope.point(np.zeros(3)), ReachOptions(step=0.1, t_end=1.0))
    for bad in (
        dict(step=0.0, t_end=1.0), dict(step=1.0, t_end=math.inf), dict(step=1.0, t_end=1.0, widening=0.0),
        dict(step=1.0, t_end=1.0, subsume_after=-1.0), dict(step=1.0, t_end=1.0, max_generators=2),
        dict(step=1.0, t_end=1.0, max_segments=0), dict(step=1.0, t_end=1.0, max_magnitude=0.0),
    ):
        with pytest.raises(FormalModelError):
            ReachOptions(**bad)


def test_a_state_that_enters_inside_a_guard_leaves_at_once() -> None:
    """Entering ``off`` with negative inductor current: the diode cannot conduct,
    so the execution goes straight on to ``idle`` — in the analysis as in the
    simulation."""

    period = 1e-4
    automaton = pwm_automaton("buck", ConverterParameters(**BUCK), duty=0.5, period=period)
    start = np.array([-0.5, 30.0])  # output above the supply: the current stays negative
    result = reach(automaton, Zonotope.point(start), ReachOptions(step=period / 4, t_end=3 * period))
    trajectory = simulate(automaton, start, 3 * period, max_step=period / 16)
    idle = automaton.mode_index("idle")
    assert np.any(trajectory.mode == idle)
    for k in np.flatnonzero(trajectory.time < 3 * period * (1 - 1e-9)):
        assert result.covers(
            trajectory.time[k], trajectory.mode[k], trajectory.states[k],
            tolerance=STATE_TOLERANCE, time_tolerance=TIME_TOLERANCE,
        )


def test_bounds_and_envelope_report_what_the_segments_hold() -> None:
    automaton = hysteretic_buck_automaton(ConverterParameters(**BUCK), v_ref=12.0, band=0.3)
    result = reach(automaton, Zonotope.point(np.array([0.0, 0.0])), ReachOptions(step=2e-5, t_end=0.01))
    edges = np.linspace(0.0, 0.01, 21)
    low, high = result.envelope(1, edges)
    assert np.all(low <= high)
    assert low.min() == pytest.approx(result.bounds(1, 0.0, 0.01)[0])
    assert high.max() == pytest.approx(result.bounds(1, 0.0, 0.01)[1])
    with pytest.raises(FormalModelError):
        result.bounds(1, 5.0, 6.0)
    assert np.all(np.isnan(result.envelope(1, np.array([5.0, 6.0]))[0]))
    assert not result.covers(0.005, 0, np.array([1e3, 1e3]))
    assert result.covers(0.0, 0, np.array([0.0, 0.0]))


def test_state_guard_needs_an_edge_helper_is_exercised() -> None:
    # keep the half-space helpers honest: at_least is the complement of at_most
    assert state_at_least(0, 2, 1.0).is_complement_of(state_at_most(0, 2, 1.0))
