# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Declared limits in the search of one finalist, and what the oracle says of them.

Two different things happen to a constraint, and they never replace each other:

* the **search** (SLSQP on the gradient engine) is steered by it, and the
  active set at the landing point is reported: which limits bind, and by how
  much the objective would move per unit of each limit;
* the **verdict** comes from the oracle run at the landing point. A sampled
  extremum goes through ``evidence.metric_fitness``, the one place that rule
  lives, so a grid too coarse to see a peak cannot clear a limit.

The search aims ``SEARCH_MARGIN`` inside each limit. An optimum normally lies
ON a limit, where a rounding difference between the two tiers would decide the
verdict; with the margin the oracle can judge the declared limit itself, with
no tolerance added to it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize, nnls

from pear_sim.analysis.gradient import GradientResult, MetricSpec
from pear_sim.analysis.gradient.engine import EXTREMUM_STATISTICS
from pear_sim.errors import PearSimError
from pear_sim.evidence.metric_fitness import fitness_context, judge_sampled_bound
from pear_sim.spec.units import UnitError, parse_quantity

#: Fraction of a limit's magnitude the search keeps clear of it.
SEARCH_MARGIN = 1e-3
#: A limit counts as active when the landing point is within this fraction of
#: the limit's magnitude of where the search was allowed to go.
_ACTIVE_TOLERANCE = 1e-4
_STATISTICS = ("mean", "rms", *EXTREMUM_STATISTICS)
_DIMENSION_BY_OUTPUT = {"v": "voltage", "i": "current"}


class ConstraintError(PearSimError):
    """A declared constraint is malformed."""

    code = "topology.constraint_invalid"


@dataclass(frozen=True)
class Constraint:
    """``minimum <= metric <= maximum`` in SI units; at least one side is stated."""

    metric: str
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.minimum is None and self.maximum is None:
            raise ConstraintError(f"constraint on {self.metric!r} states neither min nor max")
        for value in (self.minimum, self.maximum):
            if value is not None and not math.isfinite(value):
                raise ConstraintError(f"constraint on {self.metric!r}: a limit must be finite")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum >= self.maximum
        ):
            raise ConstraintError(f"constraint on {self.metric!r}: min must be below max")
        if self.spec.statistic not in _STATISTICS:
            raise ConstraintError(
                f"constraint on {self.metric!r}: the statistic must be one of "
                + ", ".join(_STATISTICS)
            )

    @property
    def spec(self) -> MetricSpec:
        statistic, separator, rest = self.metric.partition("(")
        if not separator or not rest.endswith(")"):
            raise ConstraintError(
                f"constraint metric {self.metric!r} must read '<statistic>(<output>)', "
                "e.g. 'peak_to_peak(v(out))'"
            )
        return MetricSpec(rest[:-1], statistic)

    @classmethod
    def from_dict(cls, raw: Any, *, name: str) -> "Constraint":
        if not isinstance(raw, dict):
            raise ConstraintError(f"{name} must be a mapping")
        unknown = sorted(set(raw) - {"metric", "min", "max", "unit"})
        if unknown:
            raise ConstraintError(f"{name}: unknown field(s): {', '.join(unknown)}")
        metric, unit = raw.get("metric"), raw.get("unit")
        if not isinstance(metric, str):
            raise ConstraintError(f"{name}.metric must be a string")
        if not isinstance(unit, str) or not unit:
            raise ConstraintError(f"{name}.unit is required, e.g. 'mV'")
        probe = cls(metric, minimum=0.0)  # checks the metric's form before its unit
        dimension = _DIMENSION_BY_OUTPUT.get(probe.spec.output.partition("(")[0])
        if dimension is None:
            raise ConstraintError(
                f"{name}: {probe.spec.output!r} is not a voltage v(...) or a current i(...)"
            )
        limits: dict[str, float | None] = {}
        for key in ("min", "max"):
            value = raw.get(key)
            if value is None:
                limits[key] = None
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConstraintError(f"{name}.{key} must be a number")
            if not math.isfinite(value):
                raise ConstraintError(f"{name}.{key} must be finite")
            try:
                quantity = parse_quantity(f"{value!r} {unit}", dimension, name=f"{name}.{key}")
            except UnitError as exc:
                raise ConstraintError(str(exc)) from exc
            limits[key] = float(quantity.value)
        return cls(metric, minimum=limits["min"], maximum=limits["max"])

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"metric": self.metric}
        if self.minimum is not None:
            payload["min"] = self.minimum
        if self.maximum is not None:
            payload["max"] = self.maximum
        return payload


@dataclass(frozen=True)
class _Side:
    """One limit as ``slack(metric) >= 0``, already moved inside by the margin."""

    metric: str
    side: str  # "min" | "max"
    limit: float
    aim: float
    scale: float

    def slack(self, value: float) -> float:
        return (value - self.aim if self.side == "min" else self.aim - value) / self.scale

    @property
    def sign(self) -> float:
        return 1.0 if self.side == "min" else -1.0


def _sides(constraints: tuple[Constraint, ...], start: dict[str, float]) -> tuple[_Side, ...]:
    sides = []
    for item in constraints:
        for side, limit in (("min", item.minimum), ("max", item.maximum)):
            if limit is None:
                continue
            # A limit of zero has no magnitude to take a fraction of; the
            # metric's own size at the start stands in for it.
            scale = abs(limit) or abs(start[item.metric]) or 1.0
            margin = SEARCH_MARGIN * scale
            aim = limit + margin if side == "min" else limit - margin
            sides.append(_Side(item.metric, side, limit, aim, scale))
    return tuple(sides)


@dataclass(frozen=True)
class SearchOutcome:
    """Where the constrained search stopped and why."""

    theta: np.ndarray
    result: GradientResult
    path: tuple[tuple[np.ndarray, float, float], ...]
    """(theta, minimised objective, largest objective derivative) per accepted iterate."""
    feasible: bool
    """The gradient tier's opinion, against the DECLARED limits. Not a verdict."""
    active: tuple[dict[str, Any], ...]
    active_bounds: tuple[dict[str, Any], ...]
    stationarity_residual: float
    converged: bool
    message: str
    refused_steps: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": "SLSQP",
            "search_margin_rel": SEARCH_MARGIN,
            "converged": self.converged,
            "message": self.message,
            "feasible_by_gradient_tier": self.feasible,
            "refused_steps": self.refused_steps,
            "active_set": [dict(item) for item in self.active],
            "active_bounds": [dict(item) for item in self.active_bounds],
            "stationarity_residual": self.stationarity_residual,
        }


def constrained_search(
    evaluate: Callable[[np.ndarray], GradientResult],
    *,
    theta: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    theta_names: tuple[str, ...],
    objective_metric: str,
    maximize: bool,
    constraints: tuple[Constraint, ...],
    max_iterations: int,
) -> SearchOutcome:
    """Minimise (or maximise) one metric inside bounds and declared limits.

    Axes are normalised to their bounded span, because theta entries differ by
    decades; the objective and each limit are divided by their own magnitude.
    A point the engine refuses, or where the declared sequence no longer
    holds, is a wall: it is given a worse objective than any visited point and
    violated limits, so the line search backs away from it. The landing point
    is always one the engine evaluated.
    """

    span = np.maximum(upper - lower, np.finfo(float).tiny)
    sense = -1.0 if maximize else 1.0
    cache: dict[bytes, GradientResult | None] = {}
    refused = 0

    def at(z: np.ndarray) -> GradientResult | None:
        nonlocal refused
        z = np.clip(z, 0.0, 1.0)
        key = z.tobytes()
        if key not in cache:
            try:
                result: GradientResult | None = evaluate(lower + z * span)
                if result is None or result.jacobian is None:
                    result = None
                elif not all(math.isfinite(v) for v in result.metrics.values()) or not np.all(
                    np.isfinite(result.jacobian.as_array())
                ):
                    result = None
            except PearSimError:
                result = None
            refused += result is None
            cache[key] = result
        return cache[key]

    z0 = (np.clip(theta, lower, upper) - lower) / span
    first = at(z0)
    if first is None:
        raise ConstraintError("the engine cannot evaluate the starting point")
    sides = _sides(constraints, first.metrics)
    scale = abs(first.metrics[objective_metric]) or 1.0

    def row(result: GradientResult, metric: str) -> np.ndarray:
        assert result.jacobian is not None
        index = result.jacobian.metric_names.index(metric)
        return np.asarray(result.jacobian.values[index], dtype=float) * span

    def objective(z: np.ndarray) -> float:
        result = at(z)
        if result is None:
            seen = [abs(r.metrics[objective_metric]) for r in cache.values() if r is not None]
            return 10.0 * max(seen) / scale + 1.0
        return sense * result.metrics[objective_metric] / scale

    def objective_gradient(z: np.ndarray) -> np.ndarray:
        result = at(z)
        return np.zeros(len(z)) if result is None else sense * row(result, objective_metric) / scale

    def slacks(z: np.ndarray) -> np.ndarray:
        result = at(z)
        if result is None:
            return np.full(len(sides), -1.0)
        return np.array([s.slack(result.metrics[s.metric]) for s in sides])

    def slack_gradients(z: np.ndarray) -> np.ndarray:
        result = at(z)
        if result is None:
            return np.zeros((len(sides), len(z)))
        return np.array([s.sign * row(result, s.metric) / s.scale for s in sides])

    path: list[np.ndarray] = []
    solution = minimize(
        objective,
        z0,
        jac=objective_gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(z0),
        constraints=[{"type": "ineq", "fun": slacks, "jac": slack_gradients}],
        callback=lambda z: path.append(np.clip(np.array(z, dtype=float), 0.0, 1.0)),
        options={"maxiter": max_iterations, "ftol": 1e-10},
    )

    # The landing point: the solver's own, unless it stopped on a refused or
    # violating point; then the best of what was visited, feasible first.
    def rank(key: bytes) -> tuple[float, float]:
        z = np.frombuffer(key)
        violation = max(0.0, -float(np.min(slacks(z))))
        # One part in 1e6 of a limit is the solver's own accuracy, and well
        # inside the margin; below it only the objective decides.
        return (violation if violation > 1e-6 else 0.0, objective(z))

    landing = np.clip(np.asarray(solution.x, dtype=float), 0.0, 1.0)
    if at(landing) is None or rank(landing.tobytes())[0] > 0.0:
        landing = np.array(
            np.frombuffer(min((k for k, r in cache.items() if r is not None), key=rank))
        )
    result = at(landing)
    assert result is not None

    def holds(item: Constraint) -> bool:
        value = result.metrics[item.metric]
        return (item.minimum is None or value >= item.minimum) and (
            item.maximum is None or value <= item.maximum
        )

    # The multipliers are computed here from the landing point's own Jacobian
    # (not taken from the solver, whose scaling and SciPy version would leak
    # into the record): grad f = sum(lambda * grad g) with lambda >= 0.
    gradient = objective_gradient(landing)
    columns: list[np.ndarray] = []
    owners: list[tuple[str, Any]] = []
    values, rows = slacks(landing), slack_gradients(landing)
    for index, side in enumerate(sides):
        if values[index] <= _ACTIVE_TOLERANCE:
            columns.append(rows[index])
            owners.append(("limit", side))
    for index, name in enumerate(theta_names):
        unit = np.zeros(len(landing))
        if landing[index] <= 1e-9:
            unit[index] = 1.0
            owners.append(("bound", (name, "min")))
            columns.append(unit)
        elif landing[index] >= 1.0 - 1e-9:
            unit[index] = -1.0
            owners.append(("bound", (name, "max")))
            columns.append(unit)
    norm = float(np.linalg.norm(gradient))
    if columns:
        matrix = np.column_stack(columns)
        sizes = np.linalg.norm(matrix, axis=0)
        sizes[sizes == 0.0] = 1.0
        weights, residual = nnls(matrix / sizes, gradient)
        weights = weights / sizes
    else:
        weights, residual = np.zeros(0), norm
    active, active_bounds = [], []
    for (kind, owner), weight in zip(owners, weights, strict=True):
        if kind == "limit":
            active.append(
                {
                    "metric": owner.metric,
                    "side": owner.side,
                    "limit": owner.limit,
                    "gradient_value": result.metrics[owner.metric],
                    # Improvement of the objective per SI unit the limit is relaxed.
                    "multiplier": float(weight) * scale / owner.scale,
                }
            )
        else:
            active_bounds.append({"parameter": owner[0], "side": owner[1]})

    steps = []
    for z in path:
        visited = at(z)
        if visited is not None:
            steps.append(
                (
                    lower + z * span,
                    sense * visited.metrics[objective_metric],
                    float(np.max(np.abs(row(visited, objective_metric) / span))),
                )
            )
    return SearchOutcome(
        theta=lower + landing * span,
        result=result,
        path=tuple(steps),
        feasible=all(holds(item) for item in constraints),
        active=tuple(active),
        active_bounds=tuple(active_bounds),
        stationarity_residual=residual / norm if norm else 0.0,
        converged=bool(solution.success),
        message=str(solution.message),
        refused_steps=refused,
    )


def judge_constraints(
    constraints: tuple[Constraint, ...],
    oracle: dict[str, Any],
    gradient: dict[str, float],
) -> tuple[dict[str, Any], ...]:
    """The oracle's verdict on every declared limit, the gradient's value beside it.

    ``oracle`` maps an output to its ``metrics.json`` record. The verdict is
    ``pass``, ``fail`` or ``not_comparable`` (the grid cannot decide it).
    """

    verdicts = []
    for item in constraints:
        spec = item.spec
        record = oracle[spec.output]
        sampled = float(record[spec.statistic])
        judged = judge_sampled_bound(
            spec.statistic,
            fitness_context(record),
            sampled,
            lower=item.minimum,
            upper=item.maximum,
        )
        if judged.unfit_reason is not None:
            verdict = "not_comparable"
        elif (item.minimum is not None and judged.value < item.minimum) or (
            item.maximum is not None and judged.value > item.maximum
        ):
            verdict = "fail"
        else:
            verdict = "pass"
        payload = {
            **item.as_dict(),
            "verdict": verdict,
            "oracle_value": judged.value,
            "gradient_value": gradient[item.metric],
        }
        if judged.unfit_reason is not None:
            payload["reason"] = judged.unfit_reason
        verdicts.append(payload)
    return tuple(verdicts)


__all__ = [
    "SEARCH_MARGIN",
    "Constraint",
    "ConstraintError",
    "SearchOutcome",
    "constrained_search",
    "judge_constraints",
]
