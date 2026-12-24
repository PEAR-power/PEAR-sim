# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Requirement checks on top of the reachability analysis.

A requirement is a band on one state from a time on (the paper's "output voltage
within ``Vref +- gamma`` after the start-up time"). Three outcomes exist and they
are not symmetric:

``proved``
    every execution satisfies the band, by the enclosure argument of
    :mod:`pear_sim.formal.reach`. ``scope`` says for how long: ``all_time`` (a fixed
    point was found) or ``until_t_end``.
``falsified``
    a simulated execution leaves the band by more than a tolerance. This is a
    floating-point simulation, not a proof; the counterexample is reported so
    that it can be re-run.
``not_proved``
    neither. The analysis is an over-approximation, so this does not mean the
    requirement is violated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Mapping

import numpy as np

from pear_sim.formal.automaton import FormalModelError, HybridAutomaton
from pear_sim.formal.converters import ConverterParameters
from pear_sim.formal.execution import HybridTrajectory, simulate
from pear_sim.formal.reach import ReachOptions, ReachResult, reach
from pear_sim.formal.zonotope import Zonotope

VERDICTS = ("proved", "not_proved", "falsified")


@dataclass(frozen=True)
class BandRequirement:
    """``lower <= x[state_index] <= upper`` for every time ``t >= after``."""

    state_index: int
    lower: float
    upper: float
    after: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lower) and math.isfinite(self.upper) and self.lower < self.upper):
            raise FormalModelError("A band needs finite limits with lower < upper")
        if not (math.isfinite(self.after) and self.after >= 0.0):
            raise FormalModelError("A band needs a non-negative start time")
        if self.state_index < 0:
            raise FormalModelError("A band needs a non-negative state index")


@dataclass(frozen=True, eq=False)
class Counterexample:
    """A simulated execution that leaves the band, with what is needed to run it
    again (:func:`replay`): the start state, the simulation settings, the seed of
    the random generator and, when they were sampled, the constant parameters."""

    initial_state: np.ndarray
    schedule: str
    rng_seed: tuple[int, ...]
    t_end: float
    max_step: float
    time: float
    value: float
    parameters: ConverterParameters | None = None


@dataclass(frozen=True, eq=False)
class Verdict:
    status: str
    scope: str
    parameter_semantics: str
    bounds: tuple[float, float] | None
    margin: float | None
    reason: str
    reach_results: tuple[ReachResult, ...] = ()
    counterexample: Counterexample | None = None


def _check(result: ReachResult, requirement: BandRequirement) -> tuple[bool, tuple[float, float] | None, str]:
    if result.status == "inconclusive":
        return False, None, f"reachability inconclusive: {result.reason}"
    if result.horizon < requirement.after:
        return False, None, "the analysis horizon ends before the requirement starts"
    low, high = result.bounds(requirement.state_index, requirement.after, math.inf)
    if requirement.lower <= low and high <= requirement.upper:
        return True, (low, high), "the enclosure lies inside the band"
    return False, (low, high), f"the enclosure [{low:g}, {high:g}] is not inside the band"


def _scope(result: ReachResult) -> str:
    return "all_time" if result.status == "fixed_point" else "until_t_end"


def _margin(bounds: tuple[float, float] | None, requirement: BandRequirement) -> float | None:
    if bounds is None:
        return None
    return min(bounds[0] - requirement.lower, requirement.upper - bounds[1])


def verify_band(
    automaton: HybridAutomaton,
    initial: Zonotope,
    requirement: BandRequirement,
    options: ReachOptions,
) -> Verdict:
    """Prove the band for every execution from ``initial`` or report ``not_proved``.

    What the parameters of the automaton may do is the automaton's own statement
    (:attr:`~pear_sim.formal.automaton.HybridAutomaton.parameter_semantics`) and is
    copied to the verdict. A fixed-point search must not start before the
    requirement does: the states of a dropped entry set are covered by segments
    labelled with earlier times.
    """

    if requirement.state_index >= automaton.dimension:
        raise FormalModelError("The requirement names a state the automaton does not have")
    if options.subsume_after is not None and options.subsume_after < requirement.after:
        raise FormalModelError(
            "ReachOptions.subsume_after must not be earlier than the requirement's start time"
        )
    result = reach(automaton, initial, options)
    proved, bounds, reason = _check(result, requirement)
    return Verdict(
        "proved" if proved else "not_proved",
        _scope(result) if proved else "none",
        automaton.parameter_semantics,
        bounds,
        _margin(bounds, requirement),
        reason,
        (result,),
    )


def sample_set(region: Zonotope, rng: np.random.Generator, corner_probability: float = 0.5) -> np.ndarray:
    """A point of the zonotope; extreme coefficients are drawn often because
    violations usually sit at the boundary."""

    if not region.order:
        return region.center.copy()
    if rng.uniform() < corner_probability:
        xi = rng.choice([-1.0, 1.0], size=region.order)
    else:
        xi = rng.uniform(-1.0, 1.0, size=region.order)
    return region.center + region.generators @ xi


def search_counterexample(
    automaton: HybridAutomaton,
    initial: Zonotope,
    requirement: BandRequirement,
    *,
    t_end: float,
    max_step: float,
    runs: int,
    seed: int = 0,
    schedule: str = "nominal",
    tolerance: float = 1e-6,
) -> Counterexample | None:
    """Simulate ``runs`` executions and return the first that leaves the band by
    more than ``tolerance`` (relative to the band width) after ``requirement.after``."""

    slack = tolerance * (requirement.upper - requirement.lower)
    for run in range(runs):
        rng = np.random.default_rng([seed, run])
        start = sample_set(initial, rng)
        trajectory = simulate(
            automaton, start, t_end, max_step=max_step, schedule=schedule,
            rng=rng if schedule == "switching" else None,
        )
        late = trajectory.time >= requirement.after
        values = trajectory.states[late, requirement.state_index]
        outside = (values < requirement.lower - slack) | (values > requirement.upper + slack)
        if np.any(outside):
            index = int(np.flatnonzero(outside)[0])
            return Counterexample(
                start, schedule, (seed, run), t_end, max_step,
                float(trajectory.time[late][index]), float(values[index]),
            )
    return None


def replay(
    automaton: HybridAutomaton, initial: Zonotope, counterexample: Counterexample
) -> HybridTrajectory:
    """Run the execution of a counterexample again.

    ``automaton`` is the automaton the counterexample was found on: for a verdict
    with ``parameter_semantics == "constant"`` the one built from
    ``counterexample.parameters``, otherwise the one that was checked.
    """

    rng = np.random.default_rng(list(counterexample.rng_seed))
    sample_set(initial, rng)  # the search drew the start state from the same generator
    return simulate(
        automaton, counterexample.initial_state, counterexample.t_end,
        max_step=counterexample.max_step, schedule=counterexample.schedule,
        rng=rng if counterexample.schedule == "switching" else None,
    )


def verify_converter(
    build: Callable[[ConverterParameters], HybridAutomaton],
    parameters: ConverterParameters,
    initial: Zonotope,
    requirement: BandRequirement,
    options: ReachOptions,
    *,
    split: Mapping[str, int] | None = None,
    falsify_runs: int = 0,
    falsify_step: float | None = None,
    seed: int = 0,
) -> Verdict:
    """Check a band for a converter whose parameters are ranges.

    Order of work: (1) simulations with sampled constant parameters and with
    parameters switching between their extremes — a violation ends the check as
    ``falsified``; (2) one reachability analysis on the full ranges; (3) if that
    fails and ``split`` is given, one analysis per sub-range.

    ``parameter_semantics`` of the verdict states what was covered:

    ``time_varying``
        any variation inside the ranges;
    ``within_one_part``
        the parameters stay inside one of the sub-ranges for all time (which
        includes every constant value), because the parts were analysed separately;
    ``constant``
        every parameter keeps one value for all time, anywhere in its range (the
        automaton was built with constant parameters; sub-ranges do not weaken
        this, because a constant value lies in one of them);
    ``mixed``
        the parameters the automaton lists as constant keep one value, the others
        vary in time — inside one sub-range when the analysis was split.
    """

    automaton = build(parameters)
    if falsify_runs > 0:
        step = falsify_step if falsify_step is not None else options.step
        horizon = options.t_end
        for run in range(falsify_runs):
            rng = np.random.default_rng([seed, run, 1])
            sampled = parameters.sample(rng)
            found = search_counterexample(
                build(sampled), initial, requirement,
                t_end=horizon, max_step=step, runs=1, seed=seed + run,
            )
            if found is not None:
                return Verdict(
                    "falsified", "none", "constant", None, None,
                    "a simulation with constant parameters leaves the band",
                    counterexample=replace(found, parameters=sampled),
                )
        if automaton.is_uncertain and automaton.parameter_semantics != "constant":
            # the executor switches what may vary in time; constant parameters stay
            # at the middle of their ranges
            found = search_counterexample(
                automaton, initial, requirement, t_end=horizon, max_step=step,
                runs=falsify_runs, seed=seed, schedule="switching",
            )
            if found is not None:
                return Verdict(
                    "falsified", "none", automaton.parameter_semantics, None, None,
                    "a simulation with parameters switching inside their ranges leaves the band",
                    counterexample=found,
                )

    whole = verify_band(automaton, initial, requirement, options)
    if whole.status == "proved" or not split:
        return whole
    semantics = whole.parameter_semantics
    if semantics == "time_varying":
        semantics = "within_one_part"
    results: list[ReachResult] = []
    low, high = math.inf, -math.inf
    scope = "all_time"
    for part in parameters.split(split):
        verdict = verify_band(build(part), initial, requirement, options)
        results.extend(verdict.reach_results)
        if verdict.status != "proved":
            return Verdict(
                "not_proved", "none", semantics, verdict.bounds, verdict.margin,
                f"one of the sub-ranges is not proved: {verdict.reason}", tuple(results),
            )
        assert verdict.bounds is not None  # a proved verdict carries its enclosure
        low, high = min(low, verdict.bounds[0]), max(high, verdict.bounds[1])
        if verdict.scope != "all_time":
            scope = "until_t_end"
    return Verdict(
        "proved", scope, semantics, (low, high), _margin((low, high), requirement),
        "every sub-range is proved", tuple(results),
    )


__all__ = [
    "BandRequirement",
    "Counterexample",
    "VERDICTS",
    "Verdict",
    "replay",
    "sample_set",
    "search_counterexample",
    "verify_band",
    "verify_converter",
]
