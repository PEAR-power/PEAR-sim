# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""Evidence for the constant-parameter analysis of :mod:`pear_sim.formal`.

With constant parameters the analysis states more than "the state is in the
set": for every parameter vector ``delta`` the state is in the *slice* of the set
for that ``delta``. The tests therefore ask slice by slice:

* the affine coefficient forms against the circuit matrices of sampled values;
* each building block (step maps, flow step, cut with a switching surface,
  enclosure of several sets) against independently computed solutions;
* whole analyses against executions with sampled constant parameters;
* mutation tests: the slice check must fail when the first-order effect of the
  parameters is dropped, when the dependence is mirrored, or when it is carried
  through a switching surface unchanged.

A passing sample test is evidence, not a proof; the argument is in the module
docstring of :mod:`pear_sim.formal.reach`.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import expm

import pear_sim.formal.reach as reach_module
from pear_sim.formal.affine import Symbols, as_arrays
from pear_sim.formal.automaton import FormalModelError, HybridAutomaton, Mode
from pear_sim.formal.cases import CASES
from pear_sim.formal.converters import (
    ConverterParameters,
    hysteretic_buck_automaton,
    parameter_vector,
    pulse_frequency_automaton,
    pwm_automaton,
)
from pear_sim.formal.execution import ExecutionError, simulate
from pear_sim.formal.intervals import Interval
from pear_sim.formal.reach import (
    ReachOptions,
    crossing_slice,
    enclose,
    flow_step,
    reach,
    reset_image,
    step_maps,
)
from pear_sim.formal.verify import BandRequirement, sample_set, verify_band, verify_converter
from pear_sim.formal.zonotope import (
    ParametricZonotope,
    Zonotope,
    contains_for_every_parameter,
    parametric_parts,
)

STATE_TOLERANCE = 1e-7  # absolute; the simulations carry about 1e-12 of error
TIME_TOLERANCE = 1e-12


def _toleranced(tolerance: float, **nominal: float) -> ConverterParameters:
    return ConverterParameters(
        **{
            name: (value * (1.0 - tolerance), value * (1.0 + tolerance)) if value else value
            for name, value in nominal.items()
        }
    )


BUCK_PWM = dict(
    vin=100.0, inductance=2.65e-3, capacitance=2.2e-3, load=10.0, r_inductor=1.7, r_switch=0.3
)
BUCK = dict(vin=24.0, inductance=2.65e-3, capacitance=2.2e-3, load=10.0, r_inductor=0.8)
BOOST = dict(
    vin=12.0, inductance=100e-6, capacitance=47e-6, load=20.0, r_inductor=0.05, r_switch=0.02
)
BOOST_LIGHT = dict(
    vin=12.0, inductance=20e-6, capacitance=47e-6, load=400.0, r_inductor=0.05, r_switch=0.02
)
INVERTING = dict(
    vin=24.0, inductance=500e-6, capacitance=100e-6, load=24.0, r_inductor=0.1, r_switch=0.05
)
PULSED = dict(vin=12.0, inductance=100e-6, capacitance=220e-6, load=100.0, r_inductor=0.05)


# ---------------------------------------------------------------------- affine forms


def test_a_product_of_two_parameters_is_exact_up_to_rounding() -> None:
    symbols = Symbols()
    x = symbols.symbol("x", Interval(2.0, 3.0))
    y = symbols.symbol("y", Interval(10.0, 12.0))
    form = x * y
    assert symbols.names == ["x", "y", "x*y"]
    assert form.rem <= 1e-13  # the bilinear term has its own symbol: only rounding is left
    rng = np.random.default_rng(0)
    for _ in range(200):
        vx, vy = rng.uniform(2.0, 3.0), rng.uniform(10.0, 12.0)
        delta = symbols.delta({"x": vx, "y": vy})
        exact = Fraction(vx) * Fraction(vy)
        assert abs(Fraction(form.value(delta)) - exact) <= Fraction(form.rem) + Fraction(1, 10**12)
        assert form.interval().lo <= float(exact) <= form.interval().hi


def test_a_square_keeps_its_second_order_term_as_a_remainder() -> None:
    symbols = Symbols()
    x = symbols.symbol("x", Interval(2.0, 3.0))
    form = x * x
    assert symbols.names == ["x"]  # no symbol for delta_x squared
    assert form.rem >= 0.25  # radius squared: 0.5 ** 2
    for value in np.linspace(2.0, 3.0, 41):
        delta = symbols.delta({"x": value})
        assert abs(form.value(delta) - value * value) <= form.rem * (1.0 + 1e-12)


def test_a_time_varying_quantity_has_no_symbol_and_sums_keep_the_parts_apart() -> None:
    symbols = Symbols()
    x = symbols.symbol("x", Interval(1.0, 2.0))
    noise = symbols.varying(Interval(-0.5, 0.5))
    form = x + noise - symbols.constant(1.0)
    assert symbols.names == ["x"]
    assert list(form.terms) == [0] and form.terms[0] == pytest.approx(0.5)
    assert form.rem == pytest.approx(0.5)
    assert form.mid == pytest.approx(0.5)
    mid, par, rem = as_arrays([form, symbols.constant(3.0)], len(symbols))
    assert mid.tolist() == pytest.approx([0.5, 3.0])
    assert par.shape == (1, 2) and par[0].tolist() == pytest.approx([0.5, 0.0])
    assert rem[0] >= 0.5 and rem[1] == 0.0
    with pytest.raises(ValueError, match="different registries"):
        _ = x + Symbols().constant(1.0)
    with pytest.raises(ValueError, match="outside its interval"):
        symbols.delta({"x": 2.5})
    with pytest.raises(ValueError, match="No value"):
        symbols.delta({})


# ---------------------------------------------------------------------- the model


@pytest.mark.parametrize("topology", ["buck", "boost", "buck_boost"])
def test_constant_coefficients_are_the_circuit_matrices_of_the_sampled_values(topology) -> None:
    ranges = _toleranced(0.1, **BOOST)
    automaton = pwm_automaton(topology, ranges, duty=0.4, period=2e-5, constant=True)
    assert automaton.parameter_semantics == "constant"
    assert automaton.parameters == len(automaton.symbols) > 6  # six ranges and their products
    rng = np.random.default_rng(1)
    for _ in range(40):
        values = ranges.sample(rng)
        delta = parameter_vector(topology, ranges, values)
        exact = pwm_automaton(topology, values, duty=0.4, period=2e-5)
        for mode, reference in zip(automaton.modes, exact.modes, strict=True):
            a, b = mode.coefficients(delta)
            scale_a = np.abs(reference.a_mid) + 1e-300
            scale_b = np.abs(reference.b_mid) + 1e-300
            assert np.all(np.abs(a - reference.a_mid) <= mode.a_rad + 1e-12 * scale_a)
            assert np.all(np.abs(b - reference.b_mid) <= mode.b_rad + 1e-12 * scale_b)
            # the remainder is rounding only: nothing is left to vary in time
            assert np.all(mode.a_rad <= 1e-12 * np.max(np.abs(mode.a_mid)))


def test_the_automaton_says_which_parameters_are_constant() -> None:
    ranges = _toleranced(0.05, **BOOST)
    varying = pwm_automaton("boost", ranges, duty=0.4, period=2e-5)
    assert varying.parameter_semantics == "time_varying" and varying.symbols == ()
    mixed = pwm_automaton("boost", ranges, duty=0.4, period=2e-5, constant=("vin", "load"))
    assert mixed.parameter_semantics == "mixed"
    assert set(mixed.symbols) == {"vin", "1/load"}
    assert set(mixed.time_varying) == {"inductance", "capacitance", "r_inductor", "r_switch"}
    assert any("constant in time" in note for note in mixed.notes)
    # the constant part and the rest together cover the interval model
    for constant_mode, interval_mode in zip(mixed.modes, varying.modes, strict=True):
        assert np.all(constant_mode.a_spread >= interval_mode.a_rad * (1.0 - 1e-9))
    fixed = pwm_automaton("boost", ConverterParameters(**BOOST), duty=0.4, period=2e-5, constant=True)
    assert fixed.parameter_semantics == "time_varying" and fixed.symbols == ()
    with pytest.raises(FormalModelError):
        pwm_automaton("boost", ranges, duty=0.4, period=2e-5, constant=("frequency",))


def test_modes_and_automata_refuse_inconsistent_parameter_data() -> None:
    a, zero = -np.eye(2), np.zeros((2, 2))
    with pytest.raises(FormalModelError, match="come together"):
        Mode("m", a, zero, np.zeros(2), np.zeros(2), a_par=np.zeros((1, 2, 2)))
    with pytest.raises(FormalModelError):
        Mode("m", a, zero, np.zeros(2), np.zeros(2), a_par=np.zeros((1, 2, 2)), b_par=np.zeros((2, 2)))
    mode = Mode(
        "m", a, zero, np.zeros(2), np.zeros(2),
        a_par=np.array([[[0.1, 0.0], [0.0, 0.2]]]), b_par=np.array([[1.0, 0.0]]),
    )
    assert mode.parameters == 1 and mode.is_uncertain
    assert np.all(mode.a_spread >= np.array([[0.1, 0.0], [0.0, 0.2]]))
    assert mode.coefficients(np.array([-1.0]))[0].tolist() == [[-1.1, 0.0], [0.0, -1.2]]
    with pytest.raises(FormalModelError):
        HybridAutomaton("x", ("p", "q"), (mode,), (), "m", symbols=())
    automaton = HybridAutomaton("x", ("p", "q"), (mode,), (), "m", symbols=("k",))
    assert automaton.parameter_semantics == "constant"


def test_the_executor_with_a_parameter_vector_matches_the_circuit_with_those_values() -> None:
    ranges = _toleranced(0.05, **BOOST)
    automaton = pwm_automaton("boost", ranges, duty=0.4, period=2e-5, constant=True)
    values = ranges.sample(np.random.default_rng(3))
    delta = parameter_vector("boost", ranges, values)
    ours = simulate(automaton, [0.0, 12.0], 1e-3, max_step=2e-6, delta=delta)
    reference = simulate(
        pwm_automaton("boost", values, duty=0.4, period=2e-5), [0.0, 12.0], 1e-3, max_step=2e-6
    )
    assert ours.states.shape == reference.states.shape
    assert np.max(np.abs(ours.states - reference.states)) < 1e-8
    nominal = simulate(automaton, [0.0, 12.0], 1e-3, max_step=2e-6)
    assert np.max(np.abs(ours.states[-1] - nominal.states[-1])) > 1e-2  # delta does something
    with pytest.raises(ExecutionError, match="one per constant parameter"):
        simulate(automaton, [0.0, 12.0], 1e-3, max_step=2e-6, delta=np.zeros(2))
    with pytest.raises(ExecutionError):
        simulate(automaton, [0.0, 12.0], 1e-3, max_step=2e-6, delta=2.0 * np.ones(automaton.parameters))
    with pytest.raises(FormalModelError, match="fixed parameter values"):
        parameter_vector("boost", ranges, ranges)


# ---------------------------------------------------------------------- sets


def test_a_parametric_set_is_the_union_of_its_slices_and_knows_them_apart() -> None:
    free = Zonotope(np.array([1.0, 2.0]), np.array([[0.1, 0.0], [0.0, 0.2]]))
    sens = np.array([[1.0, 0.0], [0.5, 0.3]])
    region = ParametricZonotope.of(free, sens)
    assert isinstance(region, ParametricZonotope) and region.order == 4
    assert ParametricZonotope.of(free, np.zeros((2, 2))) is free
    assert parametric_parts(free, 2)[1].shape == (2, 2)
    with pytest.raises(ValueError):
        parametric_parts(region, 3)
    rng = np.random.default_rng(4)
    for _ in range(50):
        delta, xi = rng.uniform(-1, 1, 2), rng.uniform(-1, 1, 2)
        assert region.contains_point(free.center + free.generators @ xi + sens @ delta, 1e-12)
    # a cut that removes nothing keeps the slices; one that removes something
    # returns a plain set
    assert region.intersect_halfspace(np.array([1.0, 0.0]), 10.0) is region
    cut = region.intersect_halfspace(np.array([1.0, 0.0]), 1.5)
    assert cut is not None and not isinstance(cut, ParametricZonotope)

    wider = ParametricZonotope.of(free.add_box(np.array([0.01, 0.01])), sens)
    mirrored = ParametricZonotope.of(free.add_box(np.array([0.01, 0.01])), -sens)
    assert contains_for_every_parameter(wider, region)
    # the union of the mirrored set is the same, but its slices are elsewhere
    assert mirrored.contains_zonotope(region)
    assert not contains_for_every_parameter(mirrored, region)
    # a plain set holds its states for every delta
    plain = Zonotope.from_box(np.array([-2.0, -2.0]), np.array([4.0, 5.0]))
    assert contains_for_every_parameter(plain, region)
    assert not contains_for_every_parameter(region, plain)


def _slice_holds(region: Zonotope, point: np.ndarray, delta: np.ndarray, tolerance: float = 1e-9) -> bool:
    free, sens = parametric_parts(region, delta.shape[0])
    return free.contains_point(point - sens @ delta, tolerance)


def test_enclosing_parametric_sets_keeps_a_common_dependence() -> None:
    rng = np.random.default_rng(5)
    sens = np.array([[1.0, 0.2, 0.0], [0.3, 0.5, 0.4]])
    first = ParametricZonotope.of(Zonotope(np.array([0.0, 0.0]), 0.05 * np.eye(2)), sens)
    second = ParametricZonotope.of(Zonotope(np.array([0.1, 0.0]), 0.05 * np.eye(2)), sens + 0.01)
    plain = Zonotope(np.array([0.0, 0.1]), 0.02 * np.eye(2))
    assert enclose([first]) is first
    for pieces in ([first, second], [first, second, plain], [plain, first]):
        merged = enclose(pieces)
        assert isinstance(merged, ParametricZonotope)
        if plain not in pieces:
            # nearly equal dependences: the free part stays far smaller than the
            # union. (A plain piece holds its states for every delta, so the free
            # part must hold it shifted by every H delta.)
            assert np.all(merged.free.radius() < 0.4 * merged.radius())
        for piece in pieces:
            free, own = parametric_parts(piece, 3)
            for _ in range(60):
                delta, xi = rng.uniform(-1, 1, 3), rng.choice([-1.0, 1.0], size=free.order)
                point = free.center + free.generators @ xi + own @ delta
                assert _slice_holds(merged, point, delta)
    # a large plain set next to a small parametric one: the dependence is not
    # worth keeping, and no slice may be lost either way
    large = Zonotope(np.array([0.0, 0.0]), 5.0 * np.eye(2))
    merged = enclose([first, large])
    assert contains_for_every_parameter(merged, first) and contains_for_every_parameter(merged, large)


@pytest.mark.parametrize("seed", range(8))
def test_the_cut_with_a_surface_holds_every_slice_on_the_surface(seed: int) -> None:
    rng = np.random.default_rng([seed, 11])
    free = Zonotope(rng.normal(size=2), rng.normal(size=(2, 3)) * 0.3)
    sens = rng.normal(size=(2, 4)) * 0.2
    tube = ParametricZonotope.of(free, sens)
    normal = rng.normal(size=2)
    offset = float(normal @ free.center) + 0.05
    direction = rng.normal(size=2)
    cut = crossing_slice(tube, normal, offset, direction)
    assert isinstance(cut, ParametricZonotope)
    # the dependence that is left runs along the surface
    assert np.max(np.abs(normal @ cut.sens)) < 1e-12
    low, high = -cut.support(-normal), cut.support(normal)
    assert low == pytest.approx(offset, abs=1e-9) and high == pytest.approx(offset, abs=1e-9)
    # the mutation: cut only the free part and keep the dependence as it was, as
    # if the parameters did not move the crossing
    naive_free = free.intersect_hyperplane(normal, offset)
    naive = None if naive_free is None else ParametricZonotope.of(naive_free, sens)
    found = escaped = 0
    for _ in range(400):
        delta, xi = rng.uniform(-1, 1, 4), rng.uniform(-1, 1, 3)
        # move one free coefficient so that the state lies on the surface
        pivot = int(np.argmax(np.abs(normal @ free.generators)))
        xi[pivot] = 0.0
        point = free.center + free.generators @ xi + sens @ delta
        xi[pivot] = (offset - normal @ point) / (normal @ free.generators[:, pivot])
        if abs(xi[pivot]) > 1.0:
            continue
        point = free.center + free.generators @ xi + sens @ delta
        found += 1
        assert _slice_holds(cut, point, delta)
        escaped += naive is None or not _slice_holds(naive, point, delta)
    assert found >= 50
    assert escaped >= 0.5 * found
    # a plain tube is cut as before; a direction along the surface gives a plain set
    assert not isinstance(crossing_slice(free, normal, offset, direction), ParametricZonotope)
    along = np.array([-normal[1], normal[0]])
    assert not isinstance(crossing_slice(tube, normal, offset, along), ParametricZonotope)
    assert crossing_slice(tube, normal, offset + 100.0, direction) is None


def test_a_reset_keeps_the_dependence() -> None:
    free = Zonotope(np.array([1.0, 2.0]), 0.1 * np.eye(2))
    sens = np.array([[0.5], [0.25]])
    matrix = np.array([[0.0, 0.0], [0.0, 1.0]])
    image = reset_image(ParametricZonotope.of(free, sens), matrix)
    assert isinstance(image, ParametricZonotope)
    assert image.sens.tolist() == [[0.0], [0.25]]
    assert image.box()[0][0] == pytest.approx(0.0, abs=1e-12)
    assert not isinstance(reset_image(free, matrix), ParametricZonotope)


# ---------------------------------------------------------------------- one flow step


def _parametric_mode(rng: np.random.Generator, n: int, count: int, noise: bool) -> Mode:
    a = rng.normal(size=(n, n)) * 300.0
    b = rng.normal(size=n) * 1000.0
    a_par = rng.normal(size=(count, n, n)) * 12.0
    b_par = rng.normal(size=(count, n)) * 40.0
    a_rad = np.abs(rng.normal(size=(n, n))) * 3.0 if noise else np.zeros((n, n))
    b_rad = np.abs(rng.normal(size=n)) * 10.0 if noise else np.zeros(n)
    return Mode("m", a, a_rad, b, b_rad, a_par=a_par, b_par=b_par)


def _augmented(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = a.shape[0]
    matrix = np.zeros((n + 1, n + 1))
    matrix[:n, :n] = a
    matrix[:n, n] = b
    return matrix


@pytest.mark.parametrize("seed", range(8))
def test_step_maps_enclose_the_exponential_for_every_parameter_vector(seed: int) -> None:
    rng = np.random.default_rng([seed, 21])
    n, count, duration = 3, 4, 2e-4
    mode = _parametric_mode(rng, n, count, noise=False)
    maps = step_maps(mode, duration)
    assert maps.l_mid.shape == (count, n, n + 1)
    worst = 0.0
    for _ in range(60):
        delta = rng.choice([-1.0, 1.0], size=count) if rng.uniform() < 0.5 else rng.uniform(-1, 1, count)
        exact = expm(_augmented(*mode.coefficients(delta)) * duration)
        linear = np.tensordot(delta, maps.l_mid, axes=1)
        state_error = np.abs(exact[:n, :n] - maps.e_mid - linear[:, :n])
        offset_error = np.abs(exact[:n, n] - maps.g_mid - linear[:, n])
        state_bound = maps.e_rad + maps.lam_rad + maps.r_state
        offset_bound = maps.g_rad + maps.lam_rad_offset + maps.r_offset
        assert np.all(state_error <= state_bound + 1e-13)
        assert np.all(offset_error <= offset_bound + 1e-10)
        worst = max(worst, float(np.max(state_error / (state_bound + 1e-300))))
    # the bound is of the size of what it bounds, not a blanket
    assert worst > 0.02
    # without sensitivities the maps are the ones of the interval model
    plain = step_maps(mode, duration, sensitivities=False)
    assert plain.l_mid is None and np.array_equal(plain.e_mid, maps.e_mid)


def _slice_solution(mode: Mode, x0: np.ndarray, delta: np.ndarray, duration: float, pieces: int, rng):
    """States at the piece boundaries of one solution with constant ``delta`` whose
    time-varying remainder jumps between extreme values."""

    n = mode.dimension
    a0, b0 = mode.coefficients(delta)
    states = [x0]
    for _ in range(pieces):
        a = a0 + mode.a_rad * rng.choice([-1.0, 1.0], size=(n, n))
        b = b0 + mode.b_rad * rng.choice([-1.0, 1.0], size=n)
        step = expm(_augmented(a, b) * (duration / pieces))
        states.append(step[:n, :n] @ states[-1] + step[:n, n])
    return states


@pytest.mark.parametrize("seed", range(10))
def test_a_flow_step_encloses_the_solutions_of_every_slice(seed: int) -> None:
    rng = np.random.default_rng([seed, 22])
    n, count, duration = 2, 3, 1e-4
    mode = _parametric_mode(rng, n, count, noise=seed % 2 == 0)
    free = Zonotope(rng.normal(size=n), rng.normal(size=(n, 3)) * 0.1)
    sens = rng.normal(size=(n, count)) * 0.2 if seed % 3 else np.zeros((n, count))
    region = ParametricZonotope.of(free, sens)
    maps = step_maps(mode, duration)
    flow = flow_step(mode, region, duration, maps)
    assert flow is not None and isinstance(flow.end, ParametricZonotope)
    wrong_sign = ParametricZonotope.of(flow.end.free, -flow.end.sens)
    escaped = 0
    for _ in range(40):
        delta = rng.choice([-1.0, 1.0], size=count)
        xi = rng.choice([-1.0, 1.0], size=free.order)
        x0 = free.center + free.generators @ xi + sens @ delta
        states = _slice_solution(mode, x0, delta, duration, 4, rng)
        assert _slice_holds(flow.end, states[-1], delta)
        for state in states:
            assert _slice_holds(flow.tube, state, delta)
        escaped += not _slice_holds(wrong_sign, states[-1], delta)
    # the check tells slices apart: with the dependence mirrored many states escape
    assert escaped >= 5
    # the first-order effect of the parameters is in the dependence, not in the
    # free part: the free part of the end set is hardly larger than the start's
    assert np.all(flow.end.free.radius() < 3.0 * free.radius() + 0.05 * flow.end.radius())


# ---------------------------------------------------------------------- whole analyses

# name: (topology, parameters, automaton factory, initial box, reach options, simulation step)
SCENARIOS = {
    "buck_pwm": (
        "buck", _toleranced(0.03, **BUCK_PWM),
        lambda p, c: pwm_automaton("buck", p, duty=0.576, period=1 / 60e3, constant=c),
        ([0.0, 0.0], [0.0, 0.0]), dict(step=1 / 60e3, t_end=150 / 60e3), 1 / 60e3 / 8,
    ),
    "buck_hysteretic": (
        "buck", _toleranced(0.05, **BUCK),
        lambda p, c: hysteretic_buck_automaton(p, v_ref=12.0, band=0.3, constant=c),
        ([0.0, 0.0], [0.1, 0.1]), dict(step=2e-5, t_end=0.02), 1e-5,
    ),
    "boost_pwm": (
        "boost", _toleranced(0.003, **BOOST),
        lambda p, c: pwm_automaton("boost", p, duty=0.4, period=1 / 50e3, constant=c),
        ([0.0, 12.0], [0.0, 12.0]), dict(step=1 / 50e3 / 2, t_end=120 / 50e3), 1 / 50e3 / 16,
    ),
    "boost_pwm_discontinuous": (
        "boost", _toleranced(0.01, **BOOST_LIGHT),
        lambda p, c: pwm_automaton("boost", p, duty=0.3, period=1 / 50e3, constant=c),
        ([0.0, 12.0], [0.0, 12.0]), dict(step=1 / 50e3 / 8, t_end=100 / 50e3), 1 / 50e3 / 16,
    ),
    "buck_boost_pwm": (
        "buck_boost", _toleranced(0.005, **INVERTING),
        lambda p, c: pwm_automaton("buck_boost", p, duty=0.5, period=1 / 20e3, constant=c),
        ([0.0, 0.0], [0.05, 0.05]), dict(step=1 / 20e3 / 4, t_end=60 / 20e3), 1 / 20e3 / 16,
    ),
    "boost_pulse_frequency": (
        "boost", _toleranced(0.05, **PULSED),
        lambda p, c: pulse_frequency_automaton("boost", p, v_low=24.0, i_peak=2.0, constant=c),
        ([0.0, 23.9], [0.0, 24.0]), dict(step=2e-6, t_end=1.5e-3), 2e-6,
    ),
}


def _uncovered(result, automaton, topology, parameters, initial, t_end, sim_step, runs=4, per_run=250):
    """Simulated states that are not in the slice of any segment for the
    parameters of their execution, and the number checked. Even runs take sampled
    component values, odd runs any vector of the parameter box (in which the
    product symbols are free, as the analysis assumes)."""

    missing, checked = [], 0
    for run in range(runs):
        rng = np.random.default_rng([run, 9])
        start = sample_set(initial, rng)
        if run % 2 == 0:
            delta = parameter_vector(topology, parameters, parameters.sample(rng))
        else:
            delta = rng.choice([-1.0, 1.0], size=automaton.parameters)
        trajectory = simulate(automaton, start, t_end, max_step=sim_step, delta=delta)
        usable = np.flatnonzero(trajectory.time < t_end * (1.0 - 1e-9))
        for k in rng.choice(usable, size=min(per_run, usable.shape[0]), replace=False):
            checked += 1
            if not result.covers(
                trajectory.time[k], trajectory.mode[k], trajectory.states[k],
                tolerance=STATE_TOLERANCE, time_tolerance=TIME_TOLERANCE, delta=delta,
            ):
                missing.append((float(trajectory.time[k]), int(trajectory.mode[k])))
    return missing, checked


def _analysed(name: str):
    topology, parameters, build, (low, high), options, sim_step = SCENARIOS[name]
    automaton = build(parameters, True)
    initial = Zonotope.from_box(np.array(low), np.array(high))
    result = reach(automaton, initial, ReachOptions(**options))
    return result, automaton, topology, parameters, initial, options["t_end"], sim_step


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_simulated_state_lies_in_the_slice_of_its_parameters(name: str) -> None:
    result, automaton, topology, parameters, initial, t_end, sim_step = _analysed(name)
    assert result.status == "bounded", result.reason
    assert any(isinstance(segment.region, ParametricZonotope) for segment in result.segments)
    missing, checked = _uncovered(result, automaton, topology, parameters, initial, t_end, sim_step)
    assert checked >= 600
    assert missing == []


def _without_sensitivities(mode, duration, *, sensitivities=True):
    maps = step_maps(mode, duration, sensitivities=sensitivities)
    if maps.l_mid is None:
        return maps
    return type(maps)(
        maps.e_mid, maps.e_rad, maps.g_mid, maps.g_rad, maps.psi, np.zeros_like(maps.l_mid),
        maps.lam, maps.lam_rad, maps.lam_rad_offset, maps.r_state, maps.r_offset,
    )


def test_the_slice_check_detects_a_missing_first_order_term(monkeypatch) -> None:
    """Drop the first-order effect of the parameters from the end set: simulated
    states must then fall outside their slices."""

    monkeypatch.setattr(reach_module, "step_maps", _without_sensitivities)
    result, automaton, topology, parameters, initial, t_end, sim_step = _analysed("buck_pwm")
    missing, checked = _uncovered(result, automaton, topology, parameters, initial, t_end, sim_step)
    assert checked >= 600 and len(missing) >= 0.03 * checked


def test_constant_parameters_give_a_much_smaller_enclosure_than_time_varying_ones() -> None:
    widths = {}
    for constant in (False, True):
        case = CASES["open_loop_buck"](0.01, constant=constant)
        result = reach(case.build(case.parameters), case.initial, case.options)
        assert result.status == "fixed_point", result.reason
        widths[constant] = [
            high - low
            for low, high in (result.bounds(i, case.requirement.after) for i in (0, 1))
        ]
    assert widths[True][0] < 0.35 * widths[False][0]  # inductor current
    assert widths[True][1] < 0.6 * widths[False][1]  # capacitor voltage, ripple included


def test_a_fixed_point_with_constant_parameters_covers_a_long_simulation() -> None:
    case = CASES["hysteretic_buck"](0.05, constant=True)
    automaton = case.build(case.parameters)
    result = reach(automaton, case.initial, case.options)
    assert result.status == "fixed_point", result.reason
    assert result.statistics["subsumed"] >= 1
    rng = np.random.default_rng(6)
    for run in range(3):
        delta = parameter_vector("buck", case.parameters, case.parameters.sample(rng))
        trajectory = simulate(automaton, [0.0, 0.0], 0.3, max_step=1e-5, delta=delta)
        for k in rng.choice(trajectory.time.shape[0], size=300, replace=False):
            assert result.covers(
                trajectory.time[k], trajectory.mode[k], trajectory.states[k],
                tolerance=STATE_TOLERANCE, time_tolerance=TIME_TOLERANCE,
            ), (run, trajectory.time[k])


# ---------------------------------------------------------------------- verdicts


def test_verdicts_state_the_parameter_semantics_of_the_automaton() -> None:
    requirement = BandRequirement(state_index=1, lower=41.0, upper=55.0, after=0.025)
    options = ReachOptions(step=1 / 60e3, t_end=0.1, subsume_after=0.025)
    ranges = _toleranced(0.03, **BUCK_PWM)
    start = Zonotope.point(np.array([0.0, 0.0]))

    def build(constant):
        return lambda p: pwm_automaton("buck", p, duty=0.576, period=1 / 60e3, constant=constant)

    constant = verify_band(build(True)(ranges), start, requirement, options)
    assert (constant.status, constant.scope, constant.parameter_semantics) == (
        "proved", "all_time", "constant",
    )
    # the same ranges are out of reach when the parameters may vary in time
    varying = verify_band(build(False)(ranges), start, requirement, options)
    assert (varying.status, varying.parameter_semantics) == ("not_proved", "time_varying")
    mixed = verify_band(build(("vin", "load"))(_toleranced(0.01, **BUCK_PWM)), start, requirement, options)
    assert (mixed.status, mixed.parameter_semantics) == ("proved", "mixed")

    # a band that needs sub-ranges (whole range: 45.63 .. 51.38 V, three parts of
    # the supply range: 45.76 .. 51.30 V): the statement stays "constant"
    tight = BandRequirement(state_index=1, lower=45.7, upper=51.34, after=0.025)
    whole = verify_converter(build(True), ranges, start, tight, options)
    assert whole.status == "not_proved" and whole.parameter_semantics == "constant"
    parts = verify_converter(build(True), ranges, start, tight, options, split={"vin": 3})
    assert (parts.status, parts.parameter_semantics) == ("proved", "constant")
    assert len(parts.reach_results) == 3

    # a violated band is found by simulation with constant parameters
    wrong = BandRequirement(state_index=1, lower=48.5, upper=55.0, after=0.025)
    falsified = verify_converter(build(True), ranges, start, wrong, options, falsify_runs=4)
    assert (falsified.status, falsified.parameter_semantics) == ("falsified", "constant")
    assert falsified.counterexample is not None and falsified.counterexample.parameters is not None


def test_cases_take_constant_parameters_and_say_so() -> None:
    case = CASES["pulse_frequency_boost"](0.1, constant=True)
    assert any("constant in time" in line for line in case.assumed)
    assert case.build(case.parameters).parameter_semantics == "constant"
    verdict = case.verify()
    assert (verdict.status, verdict.scope, verdict.parameter_semantics) == (
        "proved", "all_time", "constant",
    )
    default = CASES["pulse_frequency_boost"]()
    assert any("free to vary in time" in line for line in default.assumed)
    assert default.build(default.parameters).parameter_semantics == "time_varying"
