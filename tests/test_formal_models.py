# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""The hybrid-automaton converter models against two independent references.

The automaton equations are typed by hand from the source paper's appendix. They
are checked against (1) the state matrices the PEARSim circuit compiler derives
from an equivalent netlist and (2) the waveforms of the PEARSim hybrid solver,
which integrates that netlist with its own event handling. Neither shares code
with :mod:`pear_sim.formal`.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from pear_sim.core.circuit import Circuit
from pear_sim.core.solver import HybridSimulator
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
    mode_coefficients,
    pulse_frequency_automaton,
    pwm_automaton,
)
from pear_sim.formal.execution import ExecutionError, HybridTrajectory, simulate
from pear_sim.spec.model import load_model

NETLISTS = {
    "buck": """
    - {{id: vin, type: voltage_source, p: in, n: gnd, value: {vin} V}}
    - {{id: q1, type: ideal_switch, p: in, n: sx, control: pwm, initial: on}}
    - {{id: rs, type: resistor, p: sx, n: sw, value: {rs} ohm}}
    - {{id: d1, type: diode, p: gnd, n: sw, initial: off}}
    - {{id: l1, type: inductor, p: sw, n: lx, value: {l} H, initial_current: 0 A}}
    - {{id: rl, type: resistor, p: lx, n: out, value: {rl} ohm}}
    - {{id: c1, type: capacitor, p: out, n: gnd, value: {c} F, initial_voltage: {v0} V}}
    - {{id: load, type: resistor, p: out, n: gnd, value: {r} ohm}}
""",
    "boost": """
    - {{id: vin, type: voltage_source, p: in, n: gnd, value: {vin} V}}
    - {{id: l1, type: inductor, p: in, n: lx, value: {l} H, initial_current: 0 A}}
    - {{id: rl, type: resistor, p: lx, n: sw, value: {rl} ohm}}
    - {{id: q1, type: ideal_switch, p: sw, n: sx, control: pwm, initial: on}}
    - {{id: rs, type: resistor, p: sx, n: gnd, value: {rs} ohm}}
    - {{id: d1, type: diode, p: sw, n: out, initial: off}}
    - {{id: c1, type: capacitor, p: out, n: gnd, value: {c} F, initial_voltage: {v0} V}}
    - {{id: load, type: resistor, p: out, n: gnd, value: {r} ohm}}
""",
    "buck_boost": """
    - {{id: vin, type: voltage_source, p: in, n: gnd, value: {vin} V}}
    - {{id: q1, type: ideal_switch, p: in, n: sx, control: pwm, initial: on}}
    - {{id: rs, type: resistor, p: sx, n: sw, value: {rs} ohm}}
    - {{id: l1, type: inductor, p: sw, n: lx, value: {l} H, initial_current: 0 A}}
    - {{id: rl, type: resistor, p: lx, n: gnd, value: {rl} ohm}}
    - {{id: d1, type: diode, p: out, n: sw, initial: off}}
    - {{id: c1, type: capacitor, p: gnd, n: out, value: {c} F, initial_voltage: {v0} V}}
    - {{id: load, type: resistor, p: gnd, n: out, value: {r} ohm}}
""",
}
OUTPUT_SIGN = {"buck": 1.0, "boost": 1.0, "buck_boost": -1.0}

CASES = {
    # topology: (parameters, duty, switching frequency, initial v_C, stop time)
    "buck": (dict(vin=100.0, l=2.65e-3, c=2.2e-3, r=10.0, rl=0.5, rs=0.3), 0.48, 60e3, 0.0, 2e-3),
    "boost": (dict(vin=12.0, l=100e-6, c=47e-6, r=20.0, rl=0.05, rs=0.02), 0.4, 50e3, 12.0, 2e-3),
    "buck_boost": (dict(vin=24.0, l=500e-6, c=100e-6, r=24.0, rl=0.1, rs=0.05), 0.5, 20e3, 0.0, 3e-3),
    # light loads: the diode stops conducting every cycle (discontinuous conduction)
    "buck_dcm": (dict(vin=100.0, l=100e-6, c=1e-6, r=1000.0, rl=0.2, rs=0.1), 0.2, 20e3, 0.0, 2e-3),
    "boost_dcm": (dict(vin=12.0, l=20e-6, c=47e-6, r=400.0, rl=0.05, rs=0.02), 0.3, 50e3, 12.0, 2e-3),
    "buck_boost_dcm": (dict(vin=24.0, l=50e-6, c=100e-6, r=200.0, rl=0.1, rs=0.05), 0.3, 20e3, 0.0, 3e-3),
}


def _topology(case: str) -> str:
    return case.removesuffix("_dcm")


def _parameters(values: dict) -> ConverterParameters:
    return ConverterParameters(
        vin=values["vin"], inductance=values["l"], capacitance=values["c"], load=values["r"],
        r_inductor=values["rl"], r_switch=values["rs"],
    )


def _netlist(tmp_path: Path, case: str) -> Path:
    values, duty, fsw, v0, stop = CASES[case]
    components = NETLISTS[_topology(case)].format(v0=v0, **values)
    text = (
        "schema: pear-sim/v0.1\n"
        f"name: formal_{case}\n"
        "circuit:\n  ground: gnd\n  components:" + components +
        "controls:\n"
        f"  pwm: {{type: pwm, frequency: {fsw} Hz, duty: {duty * 100} %, phase: 0 s}}\n"
        "analysis:\n"
        f"  transient: {{start: 0 s, stop: {stop} s, output_step: {1 / fsw / 16} s, "
        f"solver: dopri5, rtol: 1.0e-10, atol: 1.0e-12, max_step: {1 / fsw / 16} s}}\n"
        "outputs: [v(out), i(l1)]\n"
    )
    path = tmp_path / f"{case}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------- equations


@pytest.mark.parametrize("case", ["buck", "boost", "buck_boost"])
def test_mode_matrices_match_the_circuit_compiler(tmp_path: Path, case: str) -> None:
    values = CASES[case][0]
    circuit = Circuit(load_model(_netlist(tmp_path, case)))
    assert [component.id for component in circuit.state_components] == ["l1", "c1"]
    coefficients = mode_coefficients(case, _parameters(values))
    compiled = {
        "on": circuit.compile({"pwm": True}, {"d1": False}),
        "off": circuit.compile({"pwm": False}, {"d1": True}),
    }
    for name, mode in compiled.items():
        a, b = coefficients[name]
        np.testing.assert_allclose(a.mid, mode.a, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(b.mid, mode.c, rtol=1e-12, atol=1e-9)
    idle = circuit.compile({"pwm": False}, {"d1": False}, constrained_inductors=["l1"])
    a, b = coefficients["idle"]
    assert idle.active_state_indices == (1,)
    np.testing.assert_allclose(a.mid[1, 1], idle.a[1, 1], rtol=1e-12)
    assert np.all(a.mid[0] == 0.0) and a.mid[1, 0] == 0.0 and np.all(b.mid == 0.0)


def test_buck_matrices_are_the_papers_appendix() -> None:
    """Equations (12)-(14) of the paper, evaluated here in exact rational arithmetic."""

    ind, c, r, rl, rs, vin = (Fraction(v) for v in (2.65e-3, 2.2e-3, 10.0, 0.5, 0.3, 100.0))
    expected = {
        "on": ([[-(rl + rs) / ind, -1 / ind], [1 / c, -1 / (r * c)]], [vin / ind, 0]),
        "off": ([[-rl / ind, -1 / ind], [1 / c, -1 / (r * c)]], [0, 0]),
        "idle": ([[0, 0], [0, -1 / (r * c)]], [0, 0]),
    }
    coefficients = mode_coefficients("buck", _parameters(CASES["buck"][0]))
    for name, (a_exact, b_exact) in expected.items():
        a, b = coefficients[name]
        for i in range(2):
            assert abs(Fraction(b.mid[i]) - b_exact[i]) <= Fraction(b.rad[i])
            for j in range(2):
                assert abs(Fraction(a.mid[i, j]) - a_exact[i][j]) <= Fraction(a.rad[i, j])
        # point parameters: the radius is rounding only
        assert a.rad.max() <= 1e-12 * np.abs(a.mid).max()


@pytest.mark.parametrize("topology", ["buck", "boost", "buck_boost"])
def test_interval_coefficients_contain_every_sampled_parameter_combination(topology: str) -> None:
    ranged = ConverterParameters(
        vin=(22.0, 26.0), inductance=(0.8e-3, 1.2e-3), capacitance=(90e-6, 110e-6),
        load=(8.0, 12.0), r_inductor=(0.05, 0.2), r_switch=(0.0, 0.05),
    )
    enclosure = mode_coefficients(topology, ranged)
    rng = np.random.default_rng(0)
    for _ in range(300):
        point = mode_coefficients(topology, ranged.sample(rng))
        for name in ("on", "off", "idle"):
            assert enclosure[name][0].contains(point[name][0].mid)
            assert enclosure[name][1].contains(point[name][1].mid)
    # structural zeros stay exact, so no spurious coupling is introduced
    assert enclosure["idle"][0].rad[0, 0] == 0.0 and enclosure["idle"][0].rad[0, 1] == 0.0
    assert enclosure["on"][0].rad.max() > 0.0


def test_parameter_validation_and_splitting() -> None:
    with pytest.raises(FormalModelError):
        ConverterParameters(vin=24.0, inductance=0.0, capacitance=1e-6, load=10.0)
    with pytest.raises(FormalModelError):
        ConverterParameters(vin=24.0, inductance=1e-3, capacitance=1e-6, load=10.0, r_inductor=-1.0)
    ranged = ConverterParameters(vin=24.0, inductance=(1e-3, 2e-3), capacitance=(1e-6, 3e-6), load=10.0)
    assert set(ranged.ranges()) == {"inductance", "capacitance"} and not ranged.is_point
    assert ranged.nominal().is_point and ranged.nominal().inductance == 1.5e-3
    boxes = ranged.split({"inductance": 2, "capacitance": 3, "load": 4})
    assert len(boxes) == 6
    lows = sorted({box.interval("inductance").lo for box in boxes})
    highs = sorted({box.interval("inductance").hi for box in boxes})
    assert lows[0] == 1e-3 and highs[-1] == 2e-3 and lows[1] == highs[0]
    with pytest.raises(FormalModelError):
        ranged.split({"nonsense": 2})


# ---------------------------------------------------------------------- automaton rules


def test_automaton_validation_fails_closed() -> None:
    zero = np.zeros((2, 2))
    mode = Mode("a", zero, zero, np.zeros(2), np.zeros(2))
    timed = Mode("b", zero, zero, np.zeros(2), np.zeros(2), clock_limit=1.0)
    guard = (state_at_most(0, 2, 0.0),)
    with pytest.raises(FormalModelError, match="either a state guard or the clock"):
        HybridAutomaton("x", ("p", "q"), (mode,), (Edge("a", "a"),), "a")
    with pytest.raises(FormalModelError, match="no clock_limit"):
        HybridAutomaton("x", ("p", "q"), (mode,), (Edge("a", "a", on_clock=True),), "a")
    with pytest.raises(FormalModelError, match="Only a clock edge may reset the clock"):
        HybridAutomaton("x", ("p", "q"), (mode,), (Edge("a", "a", guard=guard, reset_clock=True),), "a")
    with pytest.raises(FormalModelError, match="no clock edge leaves it"):
        HybridAutomaton("x", ("p", "q"), (timed,), (), "b")
    with pytest.raises(FormalModelError, match="Unknown initial mode"):
        HybridAutomaton("x", ("p", "q"), (mode,), (), "zz")
    with pytest.raises(FormalModelError, match="non-negative"):
        Mode("c", zero, -np.ones((2, 2)), np.zeros(2), np.zeros(2))


@pytest.mark.parametrize("topology", ["buck", "boost", "buck_boost"])
def test_converter_automata_have_an_edge_for_every_invariant_boundary(topology: str) -> None:
    parameters = ConverterParameters(vin=24.0, inductance=1e-3, capacitance=1e-4, load=10.0)
    automata = [
        pwm_automaton(topology, parameters, duty=0.4, period=1e-4),
        pulse_frequency_automaton(topology, parameters, v_low=12.0, i_peak=2.0),
    ]
    if topology == "buck":
        automata.append(hysteretic_buck_automaton(parameters, v_ref=12.0, band=0.3))
    for automaton in automata:
        assert automaton.unmatched_invariants() == []
    lonely = HybridAutomaton(
        "x", ("p", "q"),
        (Mode("a", np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(2), np.zeros(2),
              (state_at_least(0, 2, 0.0),)),),
        (), "a",
    )
    assert len(lonely.unmatched_invariants()) == 1


# ---------------------------------------------------------------------- executions


def _state_at(automaton: HybridAutomaton, trajectory: HybridTrajectory, t: float) -> np.ndarray:
    """Exact state at time ``t``: propagate from the last sample at or before it."""

    k = int(np.searchsorted(trajectory.time, t, side="right")) - 1
    mode = automaton.modes[trajectory.mode[k]]
    augmented = np.zeros((3, 3))
    augmented[:2, :2] = mode.a_mid
    augmented[:2, 2] = mode.b_mid
    step = expm(augmented * (t - trajectory.time[k]))
    return step[:2, :2] @ trajectory.states[k] + step[:2, 2]


@pytest.mark.parametrize("case", list(CASES))
def test_automaton_execution_matches_the_pearsim_solver(tmp_path: Path, case: str) -> None:
    values, duty, fsw, v0, stop = CASES[case]
    model = load_model(_netlist(tmp_path, case))
    result = HybridSimulator(model).simulate()
    automaton = pwm_automaton(_topology(case), _parameters(values), duty=duty, period=1.0 / fsw)
    trajectory = simulate(automaton, [0.0, v0], stop, max_step=1.0 / fsw / 16)

    # skip the samples that sit on a PWM edge, where "before or after the edge" is ambiguous
    times = result.time[3::16][:-1]
    states = np.array([_state_at(automaton, trajectory, t) for t in times])
    current = np.interp(times, result.time, result.signals["i(l1)"])
    voltage = OUTPUT_SIGN[_topology(case)] * np.interp(times, result.time, result.signals["v(out)"])
    scale_i = max(1.0, np.abs(current).max())
    scale_v = max(1.0, np.abs(voltage).max())
    assert np.abs(states[:, 0] - current).max() <= 2e-6 * scale_i
    assert np.abs(states[:, 1] - voltage).max() <= 2e-6 * scale_v
    assert np.abs(current).max() > 0.5 and np.abs(voltage).max() > 5.0  # not a trivial run
    # the light-load cases must exercise the third topology (both switches off); the
    # start-up of the boost case also passes through it, which the solver confirms above
    visits_idle = bool(np.any(trajectory.mode == automaton.mode_index("idle")))
    if case.endswith("_dcm"):
        assert visits_idle
    if case == "buck":
        assert not visits_idle


def test_clock_edges_fall_on_the_pwm_instants() -> None:
    automaton = pwm_automaton(
        "buck", _parameters(CASES["buck"][0]), duty=0.25, period=1e-4
    )
    trajectory = simulate(automaton, [0.0, 0.0], 1e-3, max_step=1e-5)
    jump_times = trajectory.time[1:][np.diff(trajectory.jumps) == 1]
    expected = np.sort(np.concatenate([np.arange(10) * 1e-4 + 0.25e-4, np.arange(1, 10) * 1e-4]))
    np.testing.assert_allclose(jump_times, expected, rtol=0.0, atol=1e-15)
    assert np.all(np.diff(trajectory.time) >= 0.0)


def test_hysteretic_buck_switches_on_its_thresholds() -> None:
    parameters = ConverterParameters(
        vin=24.0, inductance=2.65e-3, capacitance=2.2e-3, load=10.0, r_inductor=0.8
    )
    automaton = hysteretic_buck_automaton(parameters, v_ref=12.0, band=0.3)
    trajectory = simulate(automaton, [0.0, 0.0], 0.03, max_step=1e-5)
    before = np.flatnonzero(np.diff(trajectory.jumps) == 1)
    names = [automaton.modes[i].name for i in trajectory.mode]
    seen = set()
    for k in before:
        source, target = names[k], names[k + 1]
        seen.add((source, target))
        i_l, v_c = trajectory.states[k]
        if (source, target) == ("on", "off"):
            assert v_c == pytest.approx(12.3, abs=1e-9)
        elif target == "on":
            assert v_c == pytest.approx(11.7, abs=1e-9)
        else:
            assert i_l == pytest.approx(0.0, abs=1e-9) and trajectory.states[k + 1][0] == 0.0
    assert seen == {("on", "off"), ("off", "idle"), ("idle", "on")}
    late = trajectory.time > 0.02
    assert 11.5 < trajectory.states[late, 1].min() and trajectory.states[late, 1].max() < 12.7


def test_idle_mode_is_the_rc_discharge() -> None:
    parameters = ConverterParameters(vin=24.0, inductance=1e-3, capacitance=1e-4, load=50.0)
    a, b = mode_coefficients("boost", parameters)["idle"]
    automaton = HybridAutomaton(
        "rc", ("i_L", "v_C"), (Mode("idle", a.mid, a.rad, b.mid, b.rad),), (), "idle"
    )
    trajectory = simulate(automaton, [0.0, 10.0], 5e-3, max_step=1e-4)
    np.testing.assert_allclose(
        trajectory.states[:, 1], 10.0 * np.exp(-trajectory.time / (50.0 * 1e-4)), rtol=1e-12
    )
    assert np.all(trajectory.states[:, 0] == 0.0) and trajectory.jumps[-1] == 0


def test_switching_schedule_stays_between_the_extreme_constant_systems() -> None:
    ranged = ConverterParameters(vin=(22.0, 26.0), inductance=1e-3, capacitance=1e-4, load=50.0)
    a, b = mode_coefficients("boost", ranged)["on"]
    automaton = HybridAutomaton("l", ("i_L", "v_C"), (Mode("on", a.mid, a.rad, b.mid, b.rad),), (), "on")
    rng = np.random.default_rng(1)
    trajectory = simulate(automaton, [0.0, 0.0], 1e-3, max_step=1e-5, schedule="switching", rng=rng)
    slope = trajectory.states[-1, 0] / 1e-3
    assert 22.0 / 1e-3 * (1 - 1e-9) <= slope <= 26.0 / 1e-3 * (1 + 1e-9)
    assert not np.allclose(np.diff(trajectory.states[:, 0]), np.diff(trajectory.states[:, 0])[0])
    with pytest.raises(ExecutionError):
        simulate(automaton, [0.0, 0.0], 1e-3, max_step=1e-5, schedule="switching")
    with pytest.raises(ExecutionError):
        simulate(automaton, [0.0], 1e-3, max_step=1e-5)
