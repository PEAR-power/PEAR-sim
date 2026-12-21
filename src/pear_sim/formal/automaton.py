# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Hybrid automaton with affine modes, half-space invariants and guards, one clock.

The model class is the one of Beg, Abbas, Johnson and Davoudi, "Model Validation
and Formal Verification of PWM DC-DC Converters" (Definition 2.1), narrowed to what
a switching converter needs and what the reachability analysis handles soundly:

* every mode has affine dynamics ``dx/dt = A x + b`` with ``A`` and ``b`` known up to
  an entrywise radius (the interval matrices of the paper's Section IV);
* invariants and guards are conjunctions of half-spaces ``normal . x <= offset``;
* one clock ``tau`` (``d tau/dt = 1``). A mode may bound it (``tau <= clock_limit``);
  an edge either waits for the clock to reach that limit (``on_clock``) or carries a
  state guard, never both;
* a reset is a linear map of the state; only a clock edge may reset the clock.

Semantics: a state guard is taken when its half-spaces hold while the source
invariant still holds. With the usual complementary pair (invariant ``v <= k``,
guard ``v >= k``) that is exactly the switching surface ``v == k``. A clock edge is
taken exactly when ``tau`` reaches the limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from pear_sim.errors import ModelError


class FormalModelError(ModelError):
    """A hybrid automaton is malformed or outside the supported class."""

    code = "formal.model_invalid"


@dataclass(frozen=True)
class Halfspace:
    """``normal . x <= offset``."""

    normal: tuple[float, ...]
    offset: float

    def __post_init__(self) -> None:
        normal = tuple(float(v) for v in self.normal)
        if not normal or not all(math.isfinite(v) for v in normal) or not any(normal):
            raise FormalModelError("A half-space needs a finite, non-zero normal")
        if not math.isfinite(float(self.offset)):
            raise FormalModelError("A half-space needs a finite offset")
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "offset", float(self.offset))

    def complement_boundary(self) -> "Halfspace":
        """The closed opposite side: ``normal . x >= offset``."""

        return Halfspace(tuple(-v for v in self.normal), -self.offset)

    def is_complement_of(self, other: "Halfspace") -> bool:
        return self.offset == -other.offset and self.normal == tuple(-v for v in other.normal)

    def value(self, state: np.ndarray) -> float:
        """``normal . x - offset``: non-positive inside."""

        return float(np.dot(self.normal, state)) - self.offset


def state_at_most(index: int, dimension: int, bound: float) -> Halfspace:
    normal = [0.0] * dimension
    normal[index] = 1.0
    return Halfspace(tuple(normal), bound)


def state_at_least(index: int, dimension: int, bound: float) -> Halfspace:
    normal = [0.0] * dimension
    normal[index] = -1.0
    return Halfspace(tuple(normal), -bound)


def _array(values, shape: tuple[int, ...], what: str) -> np.ndarray:
    array = np.array(values, dtype=float)
    if array.shape != shape:
        raise FormalModelError(f"{what} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise FormalModelError(f"{what} must be finite")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class Mode:
    """One circuit configuration: ``dx/dt = A x + b``, ``|A - a_mid| <= a_rad``,
    ``|b - b_mid| <= b_rad`` entrywise."""

    name: str
    a_mid: np.ndarray
    a_rad: np.ndarray
    b_mid: np.ndarray
    b_rad: np.ndarray
    invariant: tuple[Halfspace, ...] = ()
    clock_limit: float | None = None

    def __post_init__(self) -> None:
        a_mid = np.array(self.a_mid, dtype=float)
        if a_mid.ndim != 2 or a_mid.shape[0] != a_mid.shape[1] or not a_mid.shape[0]:
            raise FormalModelError(f"Mode {self.name!r}: the state matrix must be square")
        n = a_mid.shape[0]
        object.__setattr__(self, "a_mid", _array(self.a_mid, (n, n), "a_mid"))
        object.__setattr__(self, "a_rad", _array(self.a_rad, (n, n), "a_rad"))
        object.__setattr__(self, "b_mid", _array(self.b_mid, (n,), "b_mid"))
        object.__setattr__(self, "b_rad", _array(self.b_rad, (n,), "b_rad"))
        if np.any(self.a_rad < 0.0) or np.any(self.b_rad < 0.0):
            raise FormalModelError(f"Mode {self.name!r}: radii must be non-negative")
        for halfspace in self.invariant:
            if len(halfspace.normal) != n:
                raise FormalModelError(f"Mode {self.name!r}: invariant dimension mismatch")
        if self.clock_limit is not None and not (
            math.isfinite(self.clock_limit) and self.clock_limit > 0.0
        ):
            raise FormalModelError(f"Mode {self.name!r}: clock_limit must be positive")

    @property
    def dimension(self) -> int:
        return int(self.a_mid.shape[0])

    @property
    def is_uncertain(self) -> bool:
        return bool(np.any(self.a_rad > 0.0) or np.any(self.b_rad > 0.0))


@dataclass(frozen=True, eq=False)
class Edge:
    """Discrete transition. ``on_clock`` edges fire when the clock reaches the
    source mode's limit; the others fire on ``guard``."""

    source: str
    target: str
    guard: tuple[Halfspace, ...] = ()
    on_clock: bool = False
    reset_clock: bool = False
    reset_matrix: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.reset_matrix is not None:
            matrix = np.array(self.reset_matrix, dtype=float)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                raise FormalModelError("An edge reset must be a square matrix")
            if not np.all(np.isfinite(matrix)):
                raise FormalModelError("An edge reset must be finite")
            matrix.setflags(write=False)
            object.__setattr__(self, "reset_matrix", matrix)


@dataclass(frozen=True, eq=False)
class HybridAutomaton:
    name: str
    state_names: tuple[str, ...]
    modes: tuple[Mode, ...]
    edges: tuple[Edge, ...]
    initial_mode: str
    notes: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        n = len(self.state_names)
        names = [mode.name for mode in self.modes]
        if not self.modes or len(set(names)) != len(names):
            raise FormalModelError("Mode names must be unique and at least one mode is required")
        if self.initial_mode not in names:
            raise FormalModelError(f"Unknown initial mode {self.initial_mode!r}")
        for mode in self.modes:
            if mode.dimension != n:
                raise FormalModelError(
                    f"Mode {mode.name!r} has {mode.dimension} states, the automaton has {n}"
                )
        by_name = {mode.name: mode for mode in self.modes}
        for edge in self.edges:
            if edge.source not in by_name or edge.target not in by_name:
                raise FormalModelError(f"Edge {edge.source!r} -> {edge.target!r} names no mode")
            if edge.on_clock == bool(edge.guard):
                raise FormalModelError(
                    f"Edge {edge.source!r} -> {edge.target!r} needs either a state guard "
                    "or the clock, not both and not neither"
                )
            if edge.on_clock and by_name[edge.source].clock_limit is None:
                raise FormalModelError(
                    f"Clock edge from {edge.source!r}, which has no clock_limit"
                )
            if edge.reset_clock and not edge.on_clock:
                raise FormalModelError(
                    "Only a clock edge may reset the clock: a reset at a state-dependent "
                    "instant would make the clock value depend on the state"
                )
            for halfspace in edge.guard:
                if len(halfspace.normal) != n:
                    raise FormalModelError("Guard dimension mismatch")
            if edge.reset_matrix is not None and edge.reset_matrix.shape != (n, n):
                raise FormalModelError("Reset dimension mismatch")
        for mode in self.modes:
            if mode.clock_limit is not None and not any(
                edge.on_clock and edge.source == mode.name for edge in self.edges
            ):
                raise FormalModelError(
                    f"Mode {mode.name!r} bounds the clock but no clock edge leaves it"
                )

    @property
    def dimension(self) -> int:
        return len(self.state_names)

    @property
    def has_clock(self) -> bool:
        return any(mode.clock_limit is not None for mode in self.modes)

    @property
    def is_uncertain(self) -> bool:
        return any(mode.is_uncertain for mode in self.modes)

    def mode_index(self, name: str) -> int:
        for index, mode in enumerate(self.modes):
            if mode.name == name:
                return index
        raise FormalModelError(f"Unknown mode {name!r}")

    def edges_from(self, name: str) -> tuple[Edge, ...]:
        return tuple(edge for edge in self.edges if edge.source == name)

    def unmatched_invariants(self) -> list[tuple[str, Halfspace]]:
        """Invariant half-spaces with no edge guarded by their complement.

        A trajectory that reaches such a boundary cannot continue. The converter
        models built by :mod:`pear_sim.formal.converters` have none; the
        reachability analysis does not prove the absence of such deadlocks.
        """

        missing: list[tuple[str, Halfspace]] = []
        for mode in self.modes:
            for halfspace in mode.invariant:
                if not any(
                    any(guard.is_complement_of(halfspace) for guard in edge.guard)
                    for edge in self.edges_from(mode.name)
                ):
                    missing.append((mode.name, halfspace))
        return missing


__all__ = [
    "Edge",
    "FormalModelError",
    "Halfspace",
    "HybridAutomaton",
    "Mode",
    "state_at_least",
    "state_at_most",
]
