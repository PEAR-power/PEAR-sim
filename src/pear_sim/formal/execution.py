# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""One execution of a hybrid automaton (a single trajectory, not a set).

This is the reference the reachability analysis is tested against, so it shares
no code with it: each mode is integrated with SciPy's matrix exponential, and a
guard crossing is located by bracketed root finding on the exact affine flow.

It answers "what does this one system do"; it proves nothing about other
parameter values. Two parameter schedules are offered because the reachability
analysis covers both: ``"nominal"`` holds the midpoint matrices, ``"switching"``
redraws every matrix entry inside its interval at each sampling step (parameters
that vary in time, the differential inclusion the analysis bounds).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

from pear_sim.errors import SimulationError
from pear_sim.formal.automaton import Edge, HybridAutomaton


class ExecutionError(SimulationError):
    """The automaton execution could not continue."""

    code = "formal.execution_failed"


@dataclass(frozen=True, eq=False)
class HybridTrajectory:
    """Samples of one execution in hybrid time ``(t, j)``.

    ``jumps[k]`` is the number of discrete transitions taken before sample ``k``.
    A transition contributes two samples with equal time: the state before it
    (``jumps == j``) and after it (``jumps == j + 1``).
    """

    state_names: tuple[str, ...]
    mode_names: tuple[str, ...]
    time: np.ndarray
    jumps: np.ndarray
    mode: np.ndarray
    states: np.ndarray

    def output(self, index: int) -> np.ndarray:
        return self.states[:, index]


#: A state may sit this far (relative to the offset) outside an invariant before
#: the execution is declared blocked; guard crossings are located to rounding.
_INVARIANT_SLACK = 1e-9


def _affine_step(a: np.ndarray, b: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray]:
    n = a.shape[0]
    augmented = np.zeros((n + 1, n + 1))
    augmented[:n, :n] = a
    augmented[:n, n] = b
    transition = expm(augmented * duration)
    return transition[:n, :n], transition[:n, n]


def _guard_value(edge: Edge, state: np.ndarray) -> float:
    """Non-positive exactly when every half-space of the guard holds."""

    return max(halfspace.value(state) for halfspace in edge.guard)


def simulate(
    automaton: HybridAutomaton,
    initial_state: np.ndarray,
    t_end: float,
    *,
    max_step: float,
    schedule: str = "nominal",
    rng: np.random.Generator | None = None,
    max_jumps: int = 1_000_000,
    delta: np.ndarray | None = None,
) -> HybridTrajectory:
    """Run the automaton from ``initial_state`` in its initial mode until ``t_end``.

    ``max_step`` is the sampling step and the resolution at which guard crossings
    are bracketed; a guard that becomes true and false again inside one step is
    missed, so the step must resolve the dynamics.

    ``delta`` fixes the constant parameters of the automaton (default: all zero,
    the midpoints). ``schedule`` says what the time-varying part of the
    coefficients does: ``"nominal"`` keeps it at zero, ``"switching"`` draws a new
    extreme value for every entry at every step.
    """

    if schedule not in {"nominal", "switching"}:
        raise ExecutionError(f"Unknown parameter schedule {schedule!r}")
    if schedule == "switching" and rng is None:
        raise ExecutionError("The switching schedule needs a random generator")
    if not (t_end > 0.0 and max_step > 0.0):
        raise ExecutionError("t_end and max_step must be positive")
    x = np.array(initial_state, dtype=float)
    if x.shape != (automaton.dimension,):
        raise ExecutionError("Initial state has the wrong dimension")
    if delta is not None:
        delta = np.array(delta, dtype=float)
        if delta.shape != (automaton.parameters,) or not np.all(np.abs(delta) <= 1.0):
            raise ExecutionError(
                f"delta needs {automaton.parameters} values in [-1, 1], one per constant parameter"
            )

    mode_index = automaton.mode_index(automaton.initial_mode)
    edges_by_mode = [automaton.edges_from(mode.name) for mode in automaton.modes]
    cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}

    def coefficients(index: int) -> tuple[np.ndarray, np.ndarray]:
        mode = automaton.modes[index]
        a, b = mode.coefficients(delta)
        if schedule == "nominal":
            return a, b
        a = a + mode.a_rad * rng.choice([-1.0, 1.0], size=mode.a_mid.shape)
        b = b + mode.b_rad * rng.choice([-1.0, 1.0], size=mode.b_mid.shape)
        return a, b

    def step_map(index: int, a, b, duration: float):
        if schedule != "nominal":
            return _affine_step(a, b, duration)
        key = (index, duration)
        if key not in cache:
            if len(cache) > 4096:
                cache.clear()
            cache[key] = _affine_step(a, b, duration)
        return cache[key]

    t, tau, jumps = 0.0, 0.0, 0
    times, counts, modes, states = [t], [jumps], [mode_index], [x.copy()]

    def record() -> None:
        times.append(t)
        counts.append(jumps)
        modes.append(mode_index)
        states.append(x.copy())

    def take(edge: Edge) -> None:
        nonlocal mode_index, jumps, tau, x
        if edge.reset_matrix is not None:
            x = edge.reset_matrix @ x
        if edge.reset_clock:
            tau = 0.0
        mode_index = automaton.mode_index(edge.target)
        jumps += 1
        if jumps > max_jumps:
            raise ExecutionError(f"More than {max_jumps} transitions before t = {t_end}")
        record()

    while t < t_end:
        mode = automaton.modes[mode_index]
        state_edges = [edge for edge in edges_by_mode[mode_index] if not edge.on_clock]
        # a guard that already holds on entry fires at once
        fired = next((edge for edge in state_edges if _guard_value(edge, x) <= 0.0), None)
        if fired is not None:
            take(fired)
            continue
        blocked = [h for h in mode.invariant if h.value(x) > _INVARIANT_SLACK * (1.0 + abs(h.offset))]
        if blocked:
            raise ExecutionError(
                f"At t = {t:g} the state left the invariant of mode {mode.name!r} and no "
                "edge is enabled; the automaton has no execution beyond this point"
            )
        duration = min(max_step, t_end - t)
        clock_expires = False
        if mode.clock_limit is not None and tau + duration >= mode.clock_limit:
            duration = mode.clock_limit - tau
            clock_expires = True
        if duration > 0.0:
            a, b = coefficients(mode_index)
            transition, offset = step_map(mode_index, a, b, duration)
            x_next = transition @ x + offset
            crossing: tuple[float, Edge] | None = None
            for edge in state_edges:
                if _guard_value(edge, x_next) <= 0.0:
                    def residual(s: float, edge=edge) -> float:
                        phi, gam = _affine_step(a, b, s)
                        return _guard_value(edge, phi @ x + gam)

                    instant = brentq(residual, 0.0, duration, xtol=1e-15 * max(duration, 1e-30),
                                     rtol=8.9e-16, maxiter=200)
                    if crossing is None or instant < crossing[0]:
                        crossing = (float(instant), edge)
            if crossing is not None:
                instant, edge = crossing
                phi, gam = _affine_step(a, b, instant)
                x = phi @ x + gam
                t += instant
                tau += instant
                record()
                take(edge)
                continue
            x = x_next
            t += duration
            tau += duration
            record()
        if clock_expires:
            clock_edges = [edge for edge in edges_by_mode[mode_index] if edge.on_clock]
            take(clock_edges[0])

    return HybridTrajectory(
        automaton.state_names,
        tuple(mode.name for mode in automaton.modes),
        np.array(times),
        np.array(counts, dtype=int),
        np.array(modes, dtype=int),
        np.array(states),
    )


__all__ = ["ExecutionError", "HybridTrajectory", "simulate"]
