# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Conformance of two hybrid trajectories (Definitions 3.2 and 3.3 of the paper).

Two trajectories ``y1`` and ``y2`` over hybrid time ``(t, j)`` are
``(T, J, tau, eps)``-close when every point ``y1(t, j)`` with ``t <= T`` and ``j <= J``
has a point ``y2(s, j)`` with the same jump count, ``|t - s| <= tau`` and
``|y1(t, j) - y2(s, j)| <= eps``, and the same holds with the roles exchanged. For
a given ``tau`` the smallest such ``eps`` measures how far apart the two are; the
paper calls the pair ``(tau, eps)`` the conformance degree and uses it to compare a
model with measurements.

This is a comparison of sampled data, not a proof: between samples the
trajectories are taken as straight lines, and nothing is claimed about
executions that were not sampled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pear_sim.formal.automaton import FormalModelError


@dataclass(frozen=True, eq=False)
class SampledTrajectory:
    """Samples ``value[k]`` at hybrid time ``(time[k], jumps[k])``.

    ``time`` is non-decreasing and ``jumps`` is non-decreasing; consecutive samples
    with the same jump count are joined by a straight line.
    """

    time: np.ndarray
    jumps: np.ndarray
    value: np.ndarray

    def __post_init__(self) -> None:
        time = np.array(self.time, dtype=float)
        jumps = np.array(self.jumps, dtype=int)
        value = np.array(self.value, dtype=float)
        if value.ndim == 1:
            value = value[:, None]
        if time.ndim != 1 or jumps.shape != time.shape or value.shape[0] != time.shape[0]:
            raise FormalModelError("A sampled trajectory needs one time, jump count and value per sample")
        if not time.shape[0]:
            raise FormalModelError("A sampled trajectory needs at least one sample")
        if not (np.all(np.isfinite(time)) and np.all(np.isfinite(value))):
            raise FormalModelError("A sampled trajectory must be finite")
        if np.any(np.diff(time) < 0.0) or np.any(np.diff(jumps) < 0):
            raise FormalModelError("Hybrid time must be non-decreasing in t and in j")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "jumps", jumps)
        object.__setattr__(self, "value", value)

    def without_jumps(self) -> "SampledTrajectory":
        """The same samples as one continuous arc (for data that has no jump
        count, such as a measurement or another simulator's waveform)."""

        return SampledTrajectory(self.time, np.zeros_like(self.jumps), self.value)


def _distance_to_arc(
    point_time: float, point: np.ndarray, time: np.ndarray, value: np.ndarray, tau: float
) -> float:
    """Distance from ``point`` to the polyline ``(time, value)`` restricted to
    ``[point_time - tau, point_time + tau]``; infinity when the window is empty."""

    low, high = point_time - tau, point_time + tau
    if time[-1] < low or time[0] > high:
        return math.inf
    first = max(int(np.searchsorted(time, low, side="right")) - 1, 0)
    last = min(int(np.searchsorted(time, high, side="left")), time.shape[0] - 1)
    best = math.inf
    inside = (time[first:last + 1] >= low) & (time[first:last + 1] <= high)
    if np.any(inside):
        gaps = value[first:last + 1][inside] - point
        best = float(np.min(np.sqrt(np.sum(gaps * gaps, axis=1))))
    if last > first:
        t0, t1 = time[first:last], time[first + 1:last + 1]
        v0, v1 = value[first:last], value[first + 1:last + 1]
        span = t1 - t0
        moving = span > 0.0
        if np.any(moving):
            t0, t1, v0, v1, span = t0[moving], t1[moving], v0[moving], v1[moving], span[moving]
            # part of each piece that lies in the time window, as a parameter range
            a = np.clip((low - t0) / span, 0.0, 1.0)
            b = np.clip((high - t0) / span, 0.0, 1.0)
            usable = b >= a
            direction = v1 - v0
            length = np.sum(direction * direction, axis=1)
            along = np.sum((point - v0) * direction, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                s = np.where(length > 0.0, along / np.where(length > 0.0, length, 1.0), a)
            s = np.clip(s, a, b)
            gaps = v0 + direction * s[:, None] - point
            distance = np.sqrt(np.sum(gaps * gaps, axis=1))
            if np.any(usable):
                best = min(best, float(np.min(distance[usable])))
    return best


def _one_sided(
    first: SampledTrajectory, second: SampledTrajectory, tau: float, horizon: float, max_jumps: int
) -> float:
    arcs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for count in np.unique(second.jumps):
        mask = second.jumps == count
        arcs[int(count)] = (second.time[mask], second.value[mask])
    worst = 0.0
    for k in range(first.time.shape[0]):
        if first.time[k] > horizon or first.jumps[k] > max_jumps:
            continue
        arc = arcs.get(int(first.jumps[k]))
        if arc is None:
            return math.inf
        worst = max(worst, _distance_to_arc(float(first.time[k]), first.value[k], arc[0], arc[1], tau))
        if worst == math.inf:
            break
    return worst


def closeness(
    first: SampledTrajectory,
    second: SampledTrajectory,
    *,
    tau: float,
    horizon: float = math.inf,
    max_jumps: int | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """Smallest ``eps`` for which the two are ``(horizon, max_jumps, tau, eps)``-close;
    infinity when some point has no partner with the same jump count within ``tau``.

    ``weights`` scale the value components before the Euclidean distance is taken
    (for outputs with different units).
    """

    if not (tau >= 0.0 and math.isfinite(tau)):
        raise FormalModelError("tau must be finite and non-negative")
    if first.value.shape[1] != second.value.shape[1]:
        raise FormalModelError("The trajectories have different output dimensions")
    if weights is not None:
        scale = np.asarray(weights, dtype=float)
        if scale.shape != (first.value.shape[1],) or np.any(scale <= 0.0):
            raise FormalModelError("weights must be positive, one per output")
        first = SampledTrajectory(first.time, first.jumps, first.value * scale)
        second = SampledTrajectory(second.time, second.jumps, second.value * scale)
    limit = max_jumps if max_jumps is not None else int(max(first.jumps[-1], second.jumps[-1]))
    return max(
        _one_sided(first, second, tau, horizon, limit),
        _one_sided(second, first, tau, horizon, limit),
    )


def conformance_degree(
    pairs: list[tuple[SampledTrajectory, SampledTrajectory]],
    *,
    tau: float,
    horizon: float = math.inf,
    max_jumps: int | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """The largest :func:`closeness` over pairs of trajectories that were produced
    under the same input (Definition 3.3 restricted to the sampled pairs)."""

    if not pairs:
        raise FormalModelError("conformance_degree needs at least one pair of trajectories")
    return max(
        closeness(a, b, tau=tau, horizon=horizon, max_jumps=max_jumps, weights=weights)
        for a, b in pairs
    )


__all__ = ["SampledTrajectory", "closeness", "conformance_degree"]
