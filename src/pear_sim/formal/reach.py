# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Reachability analysis of a hybrid automaton with zonotopes.

:func:`reach` returns a list of *segments* ``(mode, [t_lo, t_hi], set)`` such that
every execution of the automaton that starts in the initial set satisfies: whenever
the execution is in mode ``q`` at time ``t`` with state ``x``, some segment has that
mode, ``x`` in its set and ``t_lo <= t <= t_hi``. How far in time this holds is the
``status`` of the result:

``bounded``
    up to ``ReachOptions.t_end``;
``fixed_point``
    for all time, with the time condition weakened from ``subsume_after`` on: for
    ``t >= subsume_after`` the segment either contains ``t`` or ends after
    ``subsume_after``. Every later entry into a mode was shown to lie inside a set
    that had already been explored (see "Fixed point" below);
``inconclusive``
    no statement: a resource limit was hit or a step could not be enclosed. The
    analysis never reports less than it explored and never guesses.

Executions (the semantics that is over-approximated)
----------------------------------------------------
A state flows in mode ``q`` while it satisfies the invariant of ``q`` and the clock
is at most the clock limit; parameters may take any value in their ranges and may
vary with time. A state-guard edge may be taken whenever its guard holds; the
clock edge is taken when the clock reaches the limit. A state that enters a mode
outside its invariant cannot flow there and can only leave through an edge whose
guard it satisfies. Guards are treated as "may" transitions, so the result also
covers the executor of :mod:`pear_sim.formal.execution`, which takes them at the
first opportunity.

One flow step (why the sets are enclosures)
-------------------------------------------
Write the mode as ``dx/dt = A0 x + b0 + w(t)`` with ``A0, b0`` the midpoints and
``|w(t)| <= A_rad |x(t)| + b_rad`` entrywise. For a step ``h`` from a set ``X``:

1. *A-priori box.* A box ``B`` with ``X + [0, h] F(B) ⊆ B``, where ``F(B)`` is an
   interval enclosure of every right-hand side on ``B``, contains every solution
   on ``[0, h]`` (the Picard iterates of each solution stay in ``B``).
2. *End set.* By variation of constants ``x(h) = e^{A0 h} x(0) + Γ b0 + ∫ e^{A0 (h-s)}
   w(s) ds``; the last term is bounded entrywise by ``(∫ e^{|A0| s} ds) ω`` with
   ``ω = A_rad sup|B| + b_rad``. The matrix exponentials are interval enclosures
   (:func:`pear_sim.formal.intervals.expm_enclosure`).
3. *Tube.* ``x(s) = x(0) + s f`` for some ``f`` in the hull of ``F(B)`` (mean value
   of the derivative), so ``X ⊕ {s f : 0 <= s <= h, f in F(B)}`` contains the
   solution on the whole step.

Guards are intersected with the tube (a hyperplane cut when the guard is the
complement of an invariant half-space, a half-space cut otherwise). In an automaton
without a clock the pieces found along a flow are enclosed by one set
(:func:`enclose`); with a clock each piece is followed separately, because the
time at which it left decides how long it stays in the next mode.

Time and the clock
------------------
Times are exact rationals. The clock is only reset by clock edges, so it equals
``t - t_reset`` for an exactly known ``t_reset`` and a clock edge fires at an exactly
known time; a floating-point step that cannot hit that time is completed by a tube
over the remaining sliver. A mode entered through a state guard is entered at a time
known only as an interval ``[t_lo, t_hi]``; the flow is indexed by the time spent in
the mode, and the clock exit is the union over the possible remaining times.

Fixed point
-----------
From ``ReachOptions.subsume_after`` on, an entry set that is contained in an
earlier entry set of the same mode with the same clock value is dropped: its
executions are executions from the earlier set shifted in time. Only entry sets
later than ``subsume_after`` are used for this, so for every time ``t >=
subsume_after`` the state lies in a segment with ``t_hi >= subsume_after``. To make
containment reachable some entry sets are widened first (which only enlarges the
result).

Limits of the statement: the arithmetic model of
:mod:`pear_sim.formal.intervals` (argued and tested, not machine-checked); the
automaton is taken as given — whether it describes a circuit is a separate
question; absence of deadlock is not proved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from pear_sim.formal.automaton import Edge, FormalModelError, Halfspace, HybridAutomaton, Mode
from pear_sim.formal.intervals import UNIT_ROUNDOFF, expm_enclosure, gamma, round_up
from pear_sim.formal.zonotope import Zonotope

STATUSES = ("bounded", "fixed_point", "inconclusive")
_ENCLOSURE_ROUNDS = 40
_REFINE_ROUNDS = 4


@dataclass(frozen=True)
class ReachOptions:
    """Settings of one analysis.

    ``step`` is the longest flow step; ``t_end`` the horizon. With ``subsume_after``
    set, the analysis looks for a fixed point from that time on and may stop before
    ``t_end``. ``widening`` is the relative amount (of the largest state magnitude
    seen so far) by which an entry set is enlarged when it becomes a reference for
    containment. The ``max_*`` fields are resource limits; reaching one makes the
    result ``inconclusive``.
    """

    step: float
    t_end: float
    subsume_after: float | None = None
    widening: float = 1e-3
    max_generators: int = 200
    segment_generators: int = 24
    max_symbolic_states: int = 50_000
    max_segments: int = 200_000
    max_magnitude: float = 1e9

    def __post_init__(self) -> None:
        if not (math.isfinite(self.step) and self.step > 0.0):
            raise FormalModelError("ReachOptions.step must be positive and finite")
        if not (math.isfinite(self.t_end) and self.t_end > 0.0):
            raise FormalModelError("ReachOptions.t_end must be positive and finite")
        if self.subsume_after is not None and not (
            math.isfinite(self.subsume_after) and self.subsume_after >= 0.0
        ):
            raise FormalModelError("ReachOptions.subsume_after must be non-negative")
        if not (math.isfinite(self.widening) and self.widening > 0.0):
            raise FormalModelError("ReachOptions.widening must be positive")
        if self.max_generators < 8 or self.segment_generators < 4:
            raise FormalModelError("ReachOptions: generator limits are too small")
        if self.max_symbolic_states < 1 or self.max_segments < 1:
            raise FormalModelError("ReachOptions: resource limits must be positive")
        if not self.max_magnitude > 0.0:
            raise FormalModelError("ReachOptions.max_magnitude must be positive")


@dataclass(frozen=True, eq=False)
class Segment:
    """States that may be occupied in ``mode`` at some time in ``[t_lo, t_hi]``."""

    mode: int
    t_lo: float
    t_hi: float
    region: Zonotope
    lower: np.ndarray
    upper: np.ndarray


class ReachResult:
    """Outcome of :func:`reach`; see the module docstring for what it states."""

    def __init__(
        self,
        automaton: HybridAutomaton,
        options: ReachOptions,
        status: str,
        reason: str,
        segments: list[Segment],
        statistics: dict[str, int],
    ) -> None:
        self.automaton = automaton
        self.options = options
        self.status = status
        self.reason = reason
        self.segments = tuple(segments)
        self.statistics = dict(statistics)
        n = automaton.dimension
        self._mode = np.array([s.mode for s in segments], dtype=int)
        self._t_lo = np.array([s.t_lo for s in segments], dtype=float)
        self._t_hi = np.array([s.t_hi for s in segments], dtype=float)
        self._lower = np.array([s.lower for s in segments], dtype=float).reshape(-1, n)
        self._upper = np.array([s.upper for s in segments], dtype=float).reshape(-1, n)

    @property
    def horizon(self) -> float:
        """Time up to which the segments cover every execution."""

        if self.status == "fixed_point":
            return math.inf
        if self.status == "bounded":
            return self.options.t_end
        return 0.0

    def bounds(
        self, state_index: int, t_from: float = 0.0, t_to: float = math.inf
    ) -> tuple[float, float]:
        """Lower and upper bound of one state over ``[t_from, t_to]`` (all modes).

        The window is not clipped to :attr:`horizon`; a caller that states a
        property must compare the two.
        """

        mask = (self._t_hi >= t_from) & (self._t_lo <= t_to)
        if not np.any(mask):
            raise FormalModelError("No segment overlaps the requested time window")
        return (
            float(np.min(self._lower[mask, state_index])),
            float(np.max(self._upper[mask, state_index])),
        )

    def envelope(self, state_index: int, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bounds of one state on each interval ``[edges[k], edges[k + 1]]``; NaN
        where no segment overlaps."""

        edges = np.asarray(edges, dtype=float)
        low = np.full(edges.shape[0] - 1, np.nan)
        high = np.full(edges.shape[0] - 1, np.nan)
        for k in range(edges.shape[0] - 1):
            mask = (self._t_hi >= edges[k]) & (self._t_lo <= edges[k + 1])
            if np.any(mask):
                low[k] = np.min(self._lower[mask, state_index])
                high[k] = np.max(self._upper[mask, state_index])
        return low, high

    def covers(
        self,
        time: float,
        mode: int,
        state: np.ndarray,
        *,
        tolerance: float = 0.0,
        time_tolerance: float = 0.0,
    ) -> bool:
        """Whether a segment of ``mode`` around ``time`` contains ``state``.

        This is the question a simulated execution asks of the result. The
        tolerances exist because the simulation itself carries rounding and
        integration error; they are absolute (per state unit and seconds).
        """

        x = np.asarray(state, dtype=float)
        timed = (self._t_lo <= time + time_tolerance) & (self._t_hi >= time - time_tolerance)
        after = self.options.subsume_after
        if self.status == "fixed_point" and after is not None and time >= after:
            # an execution whose entry set was dropped as contained in an earlier one
            # is covered by that one's segments, which carry earlier times
            timed = timed | (self._t_hi >= after)
        mask = (
            (self._mode == mode)
            & timed
            & np.all(self._lower <= x + tolerance, axis=1)
            & np.all(self._upper >= x - tolerance, axis=1)
        )
        return any(
            self.segments[index].region.contains_point(x, tolerance)
            for index in np.flatnonzero(mask)
        )


# ---------------------------------------------------------------------- one flow step


@dataclass(frozen=True, eq=False)
class _StepMaps:
    e_mid: np.ndarray
    e_rad: np.ndarray
    g_mid: np.ndarray
    g_rad: np.ndarray
    psi: np.ndarray


def step_maps(mode: Mode, duration: float) -> _StepMaps:
    """Enclosures of ``e^{A0 h}``, ``Γ b0 = ∫ e^{A0 s} ds b0`` and an upper bound of
    ``∫ |e^{A0 s}| ds`` on ``[0, h]``."""

    n = mode.dimension
    augmented = np.zeros((n + 1, n + 1))
    augmented[:n, :n] = mode.a_mid
    augmented[:n, n] = mode.b_mid
    transition = expm_enclosure(augmented, duration)
    majorant = np.zeros((2 * n, 2 * n))
    majorant[:n, :n] = np.abs(mode.a_mid)
    majorant[:n, n:] = np.eye(n)
    integral = expm_enclosure(majorant, duration)
    return _StepMaps(
        transition.mid[:n, :n],
        transition.rad[:n, :n],
        transition.mid[:n, n],
        transition.rad[:n, n],
        integral.upper()[:n, n:],
    )


def derivative_box(mode: Mode, center: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint and radius of a box that contains ``A x + b`` for every ``x`` in
    ``center +- radius`` and every ``A``, ``b`` of the mode."""

    magnitude = np.abs(center) + radius
    middle = mode.a_mid @ center + mode.b_mid
    spread = np.abs(mode.a_mid) @ radius + mode.a_rad @ magnitude + mode.b_rad
    rounding = gamma(mode.dimension + 2) * (np.abs(mode.a_mid) @ np.abs(center) + np.abs(mode.b_mid))
    return middle, round_up(spread + rounding)


def a_priori_box(
    mode: Mode, lower: np.ndarray, upper: np.ndarray, duration: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Box ``center +- radius`` that no solution starting in ``[lower, upper]``
    leaves within ``duration``, with the derivative box on it; ``None`` when the
    step is too long for such a box to be found."""

    lo, hi = lower.copy(), upper.copy()
    for _ in range(_ENCLOSURE_ROUNDS):
        center = 0.5 * (lo + hi)
        radius = round_up(np.maximum(hi - center, center - lo))
        f_mid, f_rad = derivative_box(mode, center, radius)
        f_hi = np.nextafter(f_mid + f_rad, np.inf)
        f_lo = np.nextafter(f_mid - f_rad, -np.inf)
        rise = np.nextafter(duration * np.maximum(f_hi, 0.0), np.inf)
        fall = np.nextafter(duration * np.minimum(f_lo, 0.0), -np.inf)
        new_hi = np.nextafter(upper + rise, np.inf)
        new_lo = np.nextafter(lower + fall, -np.inf)
        box_hi = np.nextafter(center + radius, -np.inf)
        box_lo = np.nextafter(center - radius, np.inf)
        if np.all(new_hi <= box_hi) and np.all(new_lo >= box_lo):
            return center, radius, f_mid, f_rad
        pad = 0.1 * (new_hi - new_lo) + 8.0 * UNIT_ROUNDOFF * np.maximum(np.abs(new_lo), np.abs(new_hi))
        pad = pad + 1e-300
        lo = np.minimum(lo, new_lo) - pad
        hi = np.maximum(hi, new_hi) + pad
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            return None
    return None


@dataclass(frozen=True, eq=False)
class Flow:
    """One flow step: sets containing every solution during the step (``tube``) and
    at its end (``end``), and the box ``f_mid +- f_rad`` of every derivative on it."""

    tube: Zonotope
    end: Zonotope
    f_mid: np.ndarray
    f_rad: np.ndarray


def flow_step(mode: Mode, region: Zonotope, duration: float, maps: _StepMaps) -> Flow | None:
    """Flow ``region`` for ``duration``; ``None`` when no a-priori box is found."""

    lower, upper = region.box()
    enclosure = a_priori_box(mode, lower, upper, duration)
    if enclosure is None:
        return None
    center, radius, f_mid, f_rad = enclosure
    omega = round_up(mode.a_rad @ (np.abs(center) + radius) + mode.b_rad)
    end = region.affine(maps.e_mid, maps.e_rad, maps.g_mid, maps.g_rad, round_up(maps.psi @ omega))
    drift = (0.5 * duration) * f_mid
    middle = region.center + drift
    slack = duration * f_rad + 4.0 * UNIT_ROUNDOFF * (np.abs(middle) + np.abs(drift))
    tube = Zonotope(middle, np.hstack([region.generators, drift[:, None]])).add_box(round_up(slack))
    return Flow(tube, end, f_mid, f_rad)


def crossing_window(
    region: Zonotope, guard: Halfspace, flow: Flow, duration: float
) -> tuple[float, float] | None:
    """Part ``[s_lo, s_hi]`` of a step in which solutions from ``region`` can reach
    the surface ``guard.normal . x == guard.offset`` from the side where the guard
    is false.

    With ``g(x) = normal . x - offset`` and every derivative of ``g`` on the step
    in ``[rate_lo, rate_hi]``, ``rate_hi < 0``: a solution that starts at ``g0 >= 0``
    has ``g0 + s rate_lo <= g(x(s)) <= g0 + s rate_hi``, so it reaches zero no
    earlier than ``g0 / |rate_lo|`` and no later than ``g0 / |rate_hi|``. Returns
    ``None`` when the approach is not monotone (no statement) and an empty window
    ``s_lo > s_hi`` when the surface is not reached within the step.
    """

    normal = np.array(guard.normal)
    spread = float(round_up(np.abs(normal) @ flow.f_rad))
    rate_mid = float(normal @ flow.f_mid)
    rounding = float(round_up(gamma(len(normal) + 2) * (np.abs(normal) @ np.abs(flow.f_mid))))
    rate_hi = float(np.nextafter(rate_mid + spread + rounding, np.inf))
    rate_lo = float(np.nextafter(rate_mid - spread - rounding, -np.inf))
    if not rate_hi < 0.0:
        return None
    slack = 4.0 * UNIT_ROUNDOFF * abs(guard.offset)
    g_hi = float(np.nextafter(region.support(normal) - guard.offset + slack, np.inf))
    g_lo = float(np.nextafter(-region.support(-normal) - guard.offset - slack, -np.inf))
    earliest = float(np.nextafter(max(g_lo, 0.0) / -rate_lo, -np.inf))
    latest = float(np.nextafter(max(g_hi, 0.0) / -rate_hi, np.inf))
    return max(earliest, 0.0), min(latest, duration)


# ---------------------------------------------------------------------- the search


class _Stop(Exception):
    """The analysis cannot continue soundly; carries the reason."""


@dataclass(eq=False)
class _Symbolic:
    mode: int
    region: Zonotope
    t_lo: Fraction
    t_hi: Fraction
    clock_zero: Fraction


def _float_down(value: Fraction) -> float:
    result = float(value)
    return float(np.nextafter(result, -np.inf)) if Fraction(result) > value else result


def _float_up(value: Fraction) -> float:
    result = float(value)
    return float(np.nextafter(result, np.inf)) if Fraction(result) < value else result


def enclose(pieces: list[Zonotope]) -> Zonotope:
    """One set containing all ``pieces``: the smaller of the two enclosures."""

    if len(pieces) == 1:
        return pieces[0]
    boxes = [piece.box() for piece in pieces]
    box = Zonotope.from_box(
        np.min([low for low, _high in boxes], axis=0), np.max([high for _low, high in boxes], axis=0)
    )
    return min((Zonotope.hull(pieces), Zonotope.cover(pieces), box), key=Zonotope.measure)


def _restrict(region: Zonotope | None, halfspaces: tuple[Halfspace, ...]) -> Zonotope | None:
    for halfspace in halfspaces:
        if region is None:
            return None
        region = region.intersect_halfspace(np.array(halfspace.normal), halfspace.offset)
    return region


class _Search:
    def __init__(self, automaton: HybridAutomaton, options: ReachOptions) -> None:
        self.automaton = automaton
        self.options = options
        self.timed = automaton.has_clock
        self.t_end = Fraction(options.t_end)
        self.step = Fraction(options.step)
        self.segments: list[Segment] = []
        self.maps: dict[tuple[int, float], _StepMaps] = {}
        self.waiting: list[_Symbolic] = []
        self.anchors: dict[int, list[Zonotope]] = {}
        self.since_anchor: dict[int, int] = {}
        self.anchor_gap: dict[int, int] = {}
        self.scale = np.zeros(automaton.dimension)
        self.truncated = False
        self.statistics = {
            "symbolic_states": 0,
            "merged": 0,
            "subsumed": 0,
            "widened": 0,
            "flow_steps": 0,
            "jumps": 0,
            "max_generators": 0,
        }
        self.state_edges: list[tuple[Edge, ...]] = []
        self.clock_edge: list[Edge | None] = []
        for mode in automaton.modes:
            edges = automaton.edges_from(mode.name)
            clock_edges = [edge for edge in edges if edge.on_clock]
            if len(clock_edges) > 1:
                raise FormalModelError(f"Mode {mode.name!r} has more than one clock edge")
            if clock_edges and not clock_edges[0].reset_clock:
                raise FormalModelError(
                    f"The clock edge of mode {mode.name!r} must reset the clock"
                )
            self.clock_edge.append(clock_edges[0] if clock_edges else None)
            self.state_edges.append(tuple(edge for edge in edges if not edge.on_clock))
        unmatched = automaton.unmatched_invariants()
        if unmatched:
            name, halfspace = unmatched[0]
            raise FormalModelError(
                f"Mode {name!r}: no edge leaves through the invariant boundary "
                f"{halfspace.normal} . x <= {halfspace.offset}; executions would stop there"
            )

    # -- bookkeeping

    def record(self, mode: int, t_lo: Fraction, t_hi: Fraction, region: Zonotope) -> None:
        if len(self.segments) >= self.options.max_segments:
            raise _Stop(f"more than {self.options.max_segments} segments")
        lower, upper = region.box()
        self.scale = np.maximum(self.scale, np.maximum(np.abs(lower), np.abs(upper)))
        if np.any(self.scale > self.options.max_magnitude):
            raise _Stop(
                f"the reach set grew beyond {self.options.max_magnitude:g}; the "
                "over-approximation diverged (smaller step, narrower parameter ranges "
                "or a smaller initial set may help)"
            )
        stored = region
        if stored.order > self.options.segment_generators:
            stored = stored.reduce(self.options.segment_generators)
        self.segments.append(
            Segment(
                mode,
                float(np.nextafter(_float_down(t_lo), -np.inf)),
                float(np.nextafter(_float_up(t_hi), np.inf)),
                stored,
                lower,
                upper,
            )
        )

    def trim(self, region: Zonotope) -> Zonotope:
        """Order reduction in batches: reducing at every step would box the same
        content again and again while the flow rotates it, which grows without
        bound for an under-damped circuit. Halving the count only when the limit is
        reached boxes each contribution once while it is recent."""

        self.statistics["max_generators"] = max(self.statistics["max_generators"], region.order)
        if region.order > self.options.max_generators:
            region = region.reduce(max(self.options.max_generators // 2, region.dimension + 1))
        return region

    def step_maps(self, mode_index: int, duration: float) -> _StepMaps:
        key = (mode_index, duration)
        maps = self.maps.get(key)
        if maps is None:
            if len(self.maps) > 4096:
                self.maps.clear()
            maps = step_maps(self.automaton.modes[mode_index], duration)
            self.maps[key] = maps
        return maps

    def flow(self, mode_index: int, region: Zonotope, duration: float, *, cached: bool) -> Flow:
        mode = self.automaton.modes[mode_index]
        maps = self.step_maps(mode_index, duration) if cached else step_maps(mode, duration)
        flow = flow_step(mode, region, duration, maps)
        if flow is None:
            raise _Stop(
                f"no a-priori enclosure for a step of {duration:g} s in mode {mode.name!r}; "
                "reduce ReachOptions.step"
            )
        self.statistics["flow_steps"] += 1
        return flow

    def advance(
        self, mode_index: int, region: Zonotope, duration: Fraction
    ) -> tuple[list[tuple[Zonotope, Flow, Fraction, Fraction]], Zonotope]:
        """Flow for exactly ``duration``: per part of the step the set it starts
        from, its flow and the times it covers; and a set that contains the state
        at ``duration``."""

        h = _float_down(duration)
        parts: list[tuple[Zonotope, Flow, Fraction, Fraction]] = []
        end = region
        if h > 0.0:
            flow = self.flow(mode_index, region, h, cached=True)
            parts.append((region, flow, Fraction(0), Fraction(h)))
            end = flow.end
        rest = duration - Fraction(h)
        if rest > 0:
            # the exact end time is not a floating-point number: cover what is left
            flow = self.flow(mode_index, end, _float_up(rest), cached=True)
            parts.append((end, flow, Fraction(h), duration))
            end = flow.tube
        return parts, end

    def crossing(
        self, mode_index: int, edge: Edge, start: Zonotope, flow: Flow, duration: Fraction
    ) -> tuple[Zonotope, Fraction, Fraction] | None:
        """States from which ``edge`` may be taken during one part of a step, with
        the part ``[begin, finish]`` of it in which that happens (relative to the
        start of the part)."""

        mode = self.automaton.modes[mode_index]
        piece = self.cut(flow.tube, edge, mode)
        if piece is None:
            return None
        surface = next(
            (g for g in edge.guard if any(g.is_complement_of(inv) for inv in mode.invariant)),
            None,
        )
        begin, span = Fraction(0), _float_up(duration)
        if surface is None:
            return piece, begin, duration
        for _ in range(_REFINE_ROUNDS):
            window = crossing_window(start, surface, flow, span)
            if window is None:
                break
            s_lo, s_hi = window
            if s_lo > s_hi:
                return None
            if s_hi - s_lo > 0.5 * span:
                break
            if s_lo > 0.0:
                start = self.flow(mode_index, start, s_lo, cached=False).end
                begin += Fraction(s_lo)
            span = max(float(np.nextafter(s_hi - s_lo, np.inf)), 1e-300)
            flow = self.flow(mode_index, start, span, cached=False)
            piece = self.cut(flow.tube, edge, mode)
            if piece is None:
                return None
        return piece, begin, min(begin + Fraction(span), duration)

    def cut(self, tube: Zonotope, edge: Edge, mode: Mode) -> Zonotope | None:
        """States of the tube from which ``edge`` may be taken."""

        region: Zonotope | None = tube
        used: list[Halfspace] = []
        for guard in edge.guard:
            if region is None:
                return None
            partner = next((inv for inv in mode.invariant if guard.is_complement_of(inv)), None)
            if partner is not None:
                used.append(partner)
                region = region.intersect_hyperplane(np.array(guard.normal), guard.offset)
            else:
                region = region.intersect_halfspace(np.array(guard.normal), guard.offset)
        rest = tuple(inv for inv in mode.invariant if inv not in used)
        return _restrict(region, rest)

    def emit(
        self, edge: Edge, pieces: list[Zonotope], t_lo: Fraction, t_hi: Fraction, clock_zero: Fraction
    ) -> None:
        region = enclose(pieces)
        if edge.reset_matrix is not None:
            region = region.affine(edge.reset_matrix)
        region = self.trim(region)
        self.statistics["jumps"] += 1
        self.waiting.append(
            _Symbolic(self.automaton.mode_index(edge.target), region, t_lo, t_hi, clock_zero)
        )

    # -- the worklist

    def pop(self) -> _Symbolic:
        best = min(
            range(len(self.waiting)),
            key=lambda i: (self.waiting[i].t_lo, self.waiting[i].mode, self.waiting[i].t_hi),
        )
        state = self.waiting.pop(best)
        group = [state]
        t_lo, t_hi = state.t_lo, state.t_hi
        grew = True
        while grew:
            grew = False
            for other in list(self.waiting):
                if (
                    other.mode == state.mode
                    and other.clock_zero == state.clock_zero
                    and other.t_lo <= t_hi
                    and other.t_hi >= t_lo
                    and (not self.timed or (other.t_lo == other.t_hi == t_lo == t_hi))
                ):
                    self.waiting.remove(other)
                    group.append(other)
                    t_lo, t_hi = min(t_lo, other.t_lo), max(t_hi, other.t_hi)
                    grew = True
        if len(group) == 1:
            return state
        self.statistics["merged"] += len(group) - 1
        region = enclose([member.region for member in group])
        return _Symbolic(state.mode, region, t_lo, t_hi, state.clock_zero)

    def subsumed(self, state: _Symbolic) -> bool:
        """Drop a late entry set that an earlier one contains; otherwise decide
        whether this one becomes a (widened) reference."""

        after = self.options.subsume_after
        if after is None or state.t_lo < Fraction(after):
            return False
        if self.automaton.has_clock and not (state.t_lo == state.t_hi == state.clock_zero):
            return False  # the clock value on entry is not a single known number
        anchors = self.anchors.setdefault(state.mode, [])
        if any(anchor.contains_zonotope(state.region) for anchor in anchors):
            self.statistics["subsumed"] += 1
            return True
        count = self.since_anchor.get(state.mode, 0) + 1
        gap = self.anchor_gap.get(state.mode, 1)
        if count >= gap:
            state.region = state.region.add_box(round_up(self.options.widening * self.scale))
            anchors.append(state.region)
            self.statistics["widened"] += 1
            self.since_anchor[state.mode] = 0
            self.anchor_gap[state.mode] = 2 * gap if len(anchors) > 1 else 1
        else:
            self.since_anchor[state.mode] = count
        return False

    def explore(self, state: _Symbolic) -> None:
        mode_index = state.mode
        mode = self.automaton.modes[mode_index]
        self.record(mode_index, state.t_lo, state.t_hi, state.region)
        # a state that enters inside a guard may leave at once
        for edge in self.state_edges[mode_index]:
            part = _restrict(state.region, edge.guard)
            if part is not None:
                self.emit(edge, [part], state.t_lo, state.t_hi, state.clock_zero)
        region = _restrict(state.region, mode.invariant)
        if region is None:
            return

        expiry: Fraction | None = None
        stay_min = stay_max = Fraction(0)
        if mode.clock_limit is not None:
            expiry = state.clock_zero + Fraction(mode.clock_limit)
            stay_min, stay_max = expiry - state.t_hi, expiry - state.t_lo
            if stay_min < 0:
                raise FormalModelError(
                    f"Mode {mode.name!r} can be entered after its clock limit; "
                    "this automaton is outside the supported class"
                )
        guard_pieces: dict[int, list[tuple[Zonotope, Fraction, Fraction]]] = {}
        clock_pieces: list[Zonotope] = []
        complete = True
        dwell = Fraction(0)
        if expiry is not None and stay_max == 0:
            clock_pieces.append(region)
            region = None
        while region is not None:
            if state.t_lo + dwell > self.t_end:
                self.truncated = True
                complete = False
                break
            leaving = False
            if expiry is None:
                target = dwell + self.step
            elif dwell < stay_min:
                target = min(dwell + self.step, stay_min)
            else:
                target = min(dwell + self.step, stay_max)
                leaving = True
            parts, end = self.advance(mode_index, region, target - dwell)
            for start, flow, begin, finish in parts:
                t_lo = state.t_lo + dwell + begin
                t_hi = state.t_hi + dwell + finish
                if expiry is not None:
                    t_hi = min(t_hi, expiry)
                inside = _restrict(flow.tube, mode.invariant)
                if inside is None:
                    continue
                self.record(mode_index, t_lo, t_hi, inside)
                for number, edge in enumerate(self.state_edges[mode_index]):
                    found = self.crossing(mode_index, edge, start, flow, finish - begin)
                    if found is not None:
                        piece, first, last = found
                        guard_pieces.setdefault(number, []).append(
                            (piece, t_lo + first, min(state.t_hi + dwell + begin + last, t_hi))
                        )
                if leaving:
                    clock_pieces.append(inside)
            dwell = target
            region = _restrict(end, mode.invariant)
            if region is None:
                break
            if expiry is not None and dwell >= stay_max:
                if stay_min == stay_max:
                    clock_pieces.append(region)
                break
            region = self.trim(region)

        for number, pieces in guard_pieces.items():
            edge = self.state_edges[mode_index][number]
            if self.timed:
                # with a clock, what happens next depends on when the edge was taken:
                # keep each piece with its own time window
                for piece, lo, hi in pieces:
                    self.emit(edge, [piece], lo, hi, state.clock_zero)
            else:
                self.emit(
                    edge,
                    [piece for piece, _lo, _hi in pieces],
                    min(lo for _piece, lo, _hi in pieces),
                    max(hi for _piece, _lo, hi in pieces),
                    state.clock_zero,
                )
        if clock_pieces and complete and expiry is not None:
            edge = self.clock_edge[mode_index]
            assert edge is not None  # a clock-bounded mode has a clock edge (automaton check)
            self.emit(edge, clock_pieces, expiry, expiry, expiry)

    def run(self, initial: Zonotope) -> tuple[str, str]:
        start = self.automaton.mode_index(self.automaton.initial_mode)
        self.waiting.append(_Symbolic(start, initial, Fraction(0), Fraction(0), Fraction(0)))
        try:
            while self.waiting:
                state = self.pop()
                if state.t_lo > self.t_end:
                    self.truncated = True
                    continue
                if self.subsumed(state):
                    continue
                if self.statistics["symbolic_states"] >= self.options.max_symbolic_states:
                    raise _Stop(f"more than {self.options.max_symbolic_states} symbolic states")
                self.statistics["symbolic_states"] += 1
                self.explore(state)
        except _Stop as stop:
            return "inconclusive", str(stop)
        if self.truncated:
            return "bounded", f"explored up to t = {self.options.t_end:g} s"
        return "fixed_point", "every later entry set is contained in an explored one"


def reach(automaton: HybridAutomaton, initial: Zonotope, options: ReachOptions) -> ReachResult:
    """Over-approximate every execution that starts in ``initial`` in the initial
    mode at time zero with the clock at zero."""

    if initial.dimension != automaton.dimension:
        raise FormalModelError(
            f"The initial set has {initial.dimension} states, the automaton {automaton.dimension}"
        )
    search = _Search(automaton, options)
    status, reason = search.run(initial)
    search.statistics["segments"] = len(search.segments)
    return ReachResult(automaton, options, status, reason, search.segments, search.statistics)


__all__ = [
    "Flow",
    "ReachOptions",
    "ReachResult",
    "STATUSES",
    "Segment",
    "a_priori_box",
    "crossing_window",
    "derivative_box",
    "flow_step",
    "reach",
    "step_maps",
]
