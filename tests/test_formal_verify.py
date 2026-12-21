# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""The three verdicts of a band requirement and what each of them rests on."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pear_sim.formal.automaton import FormalModelError
from pear_sim.formal.cases import CASES, hysteretic_buck, open_loop_buck
from pear_sim.formal.execution import simulate
from pear_sim.formal.reach import ReachOptions
from pear_sim.formal.verify import (
    BandRequirement,
    replay,
    sample_set,
    search_counterexample,
    verify_band,
    verify_converter,
)
from pear_sim.formal.zonotope import Zonotope


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_case_is_proved_for_all_time_and_agrees_with_simulation(name: str) -> None:
    case = CASES[name]()
    verdict = case.verify(falsify_runs=2)
    assert verdict.status == "proved"
    assert verdict.scope == "all_time"
    assert verdict.parameter_semantics == "time_varying"
    assert verdict.counterexample is None
    low, high = verdict.bounds
    assert case.requirement.lower <= low < high <= case.requirement.upper
    assert verdict.margin == pytest.approx(
        min(low - case.requirement.lower, case.requirement.upper - high)
    )
    assert verdict.reach_results[0].status == "fixed_point"
    # the proved enclosure holds for executions that run past the explored part
    # of the analysis: constant sampled parameters and switching ones
    automaton = case.build(case.parameters)
    for run in range(2):
        rng = np.random.default_rng([run, 11])
        if run:
            trajectory = simulate(
                automaton, case.initial.center, 2.0 * case.requirement.after + 0.01,
                max_step=case.simulation_step, schedule="switching", rng=rng,
            )
        else:
            trajectory = simulate(
                case.build(case.parameters.sample(rng)), case.initial.center,
                2.0 * case.requirement.after + 0.01, max_step=case.simulation_step,
            )
        late = trajectory.states[trajectory.time >= case.requirement.after, 1]
        assert low - 1e-7 <= late.min() and late.max() <= high + 1e-7


def test_the_paper_cases_state_what_they_took_from_the_paper_and_what_they_assumed() -> None:
    for case in (open_loop_buck(), hysteretic_buck()):
        assert "L = 2.65 mH" in case.stated and "C = 2.2 mF" in case.stated
        assert any("r_L" in line for line in case.assumed)
        assert any("free to vary in time" in line for line in case.assumed)
    assert open_loop_buck().requirement == BandRequirement(1, 41.0, 55.0, 0.025)
    assert hysteretic_buck().requirement == BandRequirement(1, 9.0, 15.0, 0.012)
    assert open_loop_buck(0.0).parameters.is_point
    with pytest.raises(FormalModelError):
        open_loop_buck(1.0)


def test_without_a_fixed_point_the_proof_ends_at_the_horizon() -> None:
    case = hysteretic_buck(0.0)
    options = ReachOptions(step=2e-5, t_end=0.02)
    verdict = verify_band(case.build(case.parameters), case.initial, case.requirement, options)
    assert (verdict.status, verdict.scope) == ("proved", "until_t_end")
    assert verdict.reach_results[0].horizon == pytest.approx(0.02)


def test_a_horizon_that_ends_before_the_requirement_starts_proves_nothing() -> None:
    case = hysteretic_buck(0.0)
    verdict = verify_band(
        case.build(case.parameters), case.initial, case.requirement,
        ReachOptions(step=2e-5, t_end=0.01),
    )
    assert (verdict.status, verdict.scope, verdict.bounds) == ("not_proved", "none", None)
    assert "horizon" in verdict.reason


def test_not_proved_is_not_falsified() -> None:
    """A band between the simulated extremes and the enclosure: the analysis
    cannot prove it and twelve simulations do not violate it. The verdict says
    exactly that."""

    case = hysteretic_buck(0.03)
    requirement = replace(case.requirement, upper=13.0)
    verdict = verify_converter(
        case.build, case.parameters, case.initial, requirement, case.options,
        falsify_runs=6, falsify_step=case.simulation_step,
    )
    assert verdict.status == "not_proved"
    assert verdict.scope == "none"
    assert verdict.counterexample is None
    assert verdict.bounds[1] > 13.0 and verdict.margin < 0.0


def test_a_violated_band_is_falsified_by_a_simulation_that_can_be_replayed() -> None:
    case = hysteretic_buck(0.03)
    requirement = replace(case.requirement, upper=12.5)  # the overshoot passes 12.6 V
    verdict = verify_converter(
        case.build, case.parameters, case.initial, requirement, case.options,
        falsify_runs=3, falsify_step=case.simulation_step,
    )
    assert verdict.status == "falsified"
    assert verdict.parameter_semantics == "constant"
    assert verdict.reach_results == ()  # no reachability run was needed
    found = verdict.counterexample
    assert found is not None and found.value > 12.5 and found.time >= requirement.after
    assert found.parameters is not None and found.parameters.is_point
    for name, (low, high) in case.parameters.ranges().items():
        assert low <= getattr(found.parameters, name) <= high
    trajectory = replay(case.build(found.parameters), case.initial, found)
    assert np.any(trajectory.states[trajectory.time == found.time, 1] == found.value)


def test_switching_parameters_are_searched_and_replayed_too() -> None:
    case = hysteretic_buck(0.03)
    automaton = case.build(case.parameters)
    requirement = replace(case.requirement, upper=12.5)
    found = search_counterexample(
        automaton, case.initial, requirement, t_end=0.03, max_step=case.simulation_step,
        runs=3, seed=5, schedule="switching",
    )
    assert found is not None and found.schedule == "switching" and found.rng_seed[0] == 5
    again = search_counterexample(
        automaton, case.initial, requirement, t_end=0.03, max_step=case.simulation_step,
        runs=3, seed=5, schedule="switching",
    )
    assert (again.time, again.value) == (found.time, found.value)
    trajectory = replay(automaton, case.initial, found)
    assert np.any(trajectory.states[trajectory.time == found.time, 1] == found.value)
    # and nothing is found where the band holds
    assert search_counterexample(
        automaton, case.initial, case.requirement, t_end=0.03,
        max_step=case.simulation_step, runs=2, schedule="switching",
    ) is None


def test_splitting_the_parameter_ranges_proves_more_and_says_what_it_covers() -> None:
    """+-5 % with a 14.5 V limit: not provable on the full ranges, provable when
    the inductance range is analysed in two halves. The verdict then covers
    parameters that stay inside one half, not ones that wander across both."""

    case = hysteretic_buck(0.05)
    requirement = replace(case.requirement, upper=14.5)
    whole = verify_converter(case.build, case.parameters, case.initial, requirement, case.options)
    assert whole.status == "not_proved" and whole.parameter_semantics == "time_varying"
    parts = verify_converter(
        case.build, case.parameters, case.initial, requirement, case.options,
        split={"inductance": 2},
    )
    assert (parts.status, parts.scope) == ("proved", "all_time")
    assert parts.parameter_semantics == "within_one_part"
    assert len(parts.reach_results) == 2
    assert parts.bounds[1] <= 14.5 < whole.bounds[1]
    # a split that does not help is reported as not proved, with the same semantics
    failed = verify_converter(
        case.build, case.parameters, case.initial, requirement, case.options, split={"load": 2},
    )
    assert (failed.status, failed.parameter_semantics) == ("not_proved", "within_one_part")


def test_requirements_and_options_that_would_void_the_argument_are_refused() -> None:
    case = hysteretic_buck(0.0)
    automaton = case.build(case.parameters)
    with pytest.raises(FormalModelError, match="subsume_after"):
        verify_band(
            automaton, case.initial, case.requirement,
            ReachOptions(step=2e-5, t_end=0.05, subsume_after=0.005),
        )
    with pytest.raises(FormalModelError, match="state"):
        verify_band(automaton, case.initial, BandRequirement(2, 0.0, 1.0), case.options)
    for bad in (
        dict(state_index=1, lower=1.0, upper=1.0),
        dict(state_index=1, lower=0.0, upper=float("inf")),
        dict(state_index=1, lower=0.0, upper=1.0, after=-1.0),
        dict(state_index=-1, lower=0.0, upper=1.0),
    ):
        with pytest.raises(FormalModelError):
            BandRequirement(**bad)


def test_an_inconclusive_analysis_is_never_reported_as_proved() -> None:
    case = hysteretic_buck(0.0)
    verdict = verify_band(
        case.build(case.parameters), case.initial, case.requirement,
        replace(case.options, max_symbolic_states=3),
    )
    assert (verdict.status, verdict.scope, verdict.bounds, verdict.margin) == (
        "not_proved", "none", None, None,
    )
    assert "inconclusive" in verdict.reason


def test_sample_set_draws_points_of_the_zonotope() -> None:
    rng = np.random.default_rng(3)
    region = Zonotope(np.array([1.0, -2.0]), np.array([[0.5, 0.2], [0.0, 0.3]]))
    corners = 0
    for _ in range(200):
        point = sample_set(region, rng)
        coefficients = np.linalg.solve(region.generators, point - region.center)
        assert np.all(np.abs(coefficients) <= 1.0 + 1e-12)
        corners += bool(np.allclose(np.abs(coefficients), 1.0))
    assert 60 <= corners <= 140  # about half of the draws are vertices
    single = Zonotope.point(np.array([1.0, 2.0]))
    assert np.array_equal(sample_set(single, rng), single.center)
