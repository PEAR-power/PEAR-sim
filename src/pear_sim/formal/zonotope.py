# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Zonotopes: the set representation of the reachability analysis.

A zonotope is ``{c + G xi : -1 <= xi_j <= 1}`` for a centre ``c`` and a generator
matrix ``G`` (one generator per column). Every operation here returns a zonotope
that CONTAINS the exact result of the operation on the exact input set — including
the rounding error of the floating-point arithmetic that computed it, which is
bounded with :func:`pear_sim.formal.intervals.gamma` and added as an axis-aligned
box. Operations never return a smaller set for convenience.

What each operation costs in tightness:

* affine map, Minkowski sum with a box, translation: exact up to rounding;
* intersection with a half-space or a hyperplane, enclosure of several zonotopes,
  order reduction: over-approximations (the result may be strictly larger).

The methods follow published constructions: Girard (HSCC 2005) for the order
reduction, the coefficient-range contraction of constrained zonotopes (Scott,
Raimondo, Marseglia, Braatz, Automatica 2016) for the half-space cut, a
parallelotope along principal axes for the enclosure of several sets. No code
from another reachability tool is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from pear_sim.formal.intervals import UNIT_ROUNDOFF, IntervalMatrix, gamma, round_up


def _box_generators(radius: np.ndarray) -> np.ndarray:
    radius = np.asarray(radius, dtype=float)
    keep = np.flatnonzero(radius > 0.0)
    columns = np.zeros((radius.shape[0], keep.shape[0]))
    columns[keep, np.arange(keep.shape[0])] = radius[keep]
    return columns


def _parallelotope(points: np.ndarray, spreads: np.ndarray, basis: np.ndarray) -> "Zonotope":
    """Parallelotope with edge directions ``basis`` (columns) that contains every
    box ``points[k] +- spreads[k]``.

    With ``M`` an approximate inverse of the basis ``V``, every point is
    ``r + V M (x - r) + (I - V M)(x - r)``: the coefficients ``M (x - r)`` are
    bounded per box, and the last term, which is rounding only, is bounded with
    interval arithmetic and added as a box.
    """

    n = points.shape[1]
    inverse = basis.T.copy()
    product = IntervalMatrix(basis) @ IntervalMatrix(inverse)
    residual = (IntervalMatrix(np.eye(n)) + product.scaled(-1.0)).sup_abs()
    reference = np.mean(points, axis=0)
    offsets = points - reference
    reach = np.abs(offsets) + spreads
    projected = offsets @ inverse.T
    spread = spreads @ np.abs(inverse).T
    slack = round_up(gamma(2 * n + 4) * (reach @ np.abs(inverse).T))
    lower = np.min(np.nextafter(projected - spread - slack, -np.inf), axis=0)
    upper = np.max(np.nextafter(projected + spread + slack, np.inf), axis=0)
    extent = round_up(np.max(reach, axis=0) * (1.0 + 4.0 * UNIT_ROUNDOFF))
    middle = 0.5 * (lower + upper)
    half = round_up(np.maximum(upper - middle, middle - lower))
    center = reference + basis @ middle
    generators = basis * half
    error = residual @ extent
    error = error + gamma(n + 2) * (np.abs(basis) @ np.abs(middle))
    error = error + 2.0 * UNIT_ROUNDOFF * (np.abs(center) + np.sum(np.abs(generators), axis=1))
    return Zonotope(center, np.hstack([generators, _box_generators(round_up(error))]))


def _parallelotope_of_sets(pieces: Sequence["Zonotope"], basis: np.ndarray) -> "Zonotope":
    """As :func:`_parallelotope`, for zonotopes: the coefficients of a piece along
    the basis are ``M (c - r) +- sum_j |M g_j|``."""

    n = basis.shape[0]
    inverse = basis.T.copy()
    product = IntervalMatrix(basis) @ IntervalMatrix(inverse)
    residual = (IntervalMatrix(np.eye(n)) + product.scaled(-1.0)).sup_abs()
    reference = np.mean([piece.center for piece in pieces], axis=0)
    lower = np.full(n, np.inf)
    upper = np.full(n, -np.inf)
    extent = np.zeros(n)
    for piece in pieces:
        offset = piece.center - reference
        reach = np.abs(offset) + np.sum(np.abs(piece.generators), axis=1)
        projected = inverse @ offset
        spread = np.sum(np.abs(inverse @ piece.generators), axis=1)
        slack = round_up(gamma(n + piece.order + 4) * (np.abs(inverse) @ reach))
        lower = np.minimum(lower, np.nextafter(projected - spread - slack, -np.inf))
        upper = np.maximum(upper, np.nextafter(projected + spread + slack, np.inf))
        extent = np.maximum(extent, round_up(reach * (1.0 + 4.0 * UNIT_ROUNDOFF)))
    middle = 0.5 * (lower + upper)
    half = round_up(np.maximum(upper - middle, middle - lower))
    center = reference + basis @ middle
    generators = basis * half
    error = residual @ extent
    error = error + gamma(n + 2) * (np.abs(basis) @ np.abs(middle))
    error = error + 2.0 * UNIT_ROUNDOFF * (np.abs(center) + np.sum(np.abs(generators), axis=1))
    return Zonotope(center, np.hstack([generators, _box_generators(round_up(error))]))


@dataclass(frozen=True, eq=False)
class Zonotope:
    """``{center + generators @ xi : |xi_j| <= 1}``."""

    center: np.ndarray
    generators: np.ndarray

    def __post_init__(self) -> None:
        center = np.array(self.center, dtype=float)
        generators = np.array(self.generators, dtype=float)
        if center.ndim != 1:
            raise ValueError("Zonotope centre must be a vector")
        if generators.ndim != 2 or generators.shape[0] != center.shape[0]:
            raise ValueError("Zonotope generators must be a matrix with one row per state")
        if not (np.all(np.isfinite(center)) and np.all(np.isfinite(generators))):
            raise ValueError("Zonotope data must be finite")
        if generators.shape[1]:
            generators = generators[:, np.any(generators != 0.0, axis=0)]
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "generators", generators)

    # ------------------------------------------------------------------ construction

    @staticmethod
    def point(values: np.ndarray) -> "Zonotope":
        values = np.asarray(values, dtype=float)
        return Zonotope(values, np.zeros((values.shape[0], 0)))

    @staticmethod
    def from_box(lower: np.ndarray, upper: np.ndarray) -> "Zonotope":
        """Smallest representable zonotope containing the box ``[lower, upper]``."""

        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        if lower.shape != upper.shape or np.any(lower > upper):
            raise ValueError("Box bounds must have equal shapes with lower <= upper")
        center = 0.5 * (lower + upper)
        radius = np.maximum(upper - center, center - lower)
        exact = lower == upper
        radius = np.where(exact, 0.0, round_up(radius))
        return Zonotope(center, _box_generators(radius))

    # ------------------------------------------------------------------ basic facts

    @property
    def dimension(self) -> int:
        return int(self.center.shape[0])

    @property
    def order(self) -> int:
        return int(self.generators.shape[1])

    def radius(self) -> np.ndarray:
        """Upper bound of the half-width of the set along every axis."""

        if not self.order:
            return np.zeros(self.dimension)
        return round_up(np.sum(np.abs(self.generators), axis=1))

    def magnitude(self) -> np.ndarray:
        """Upper bound of ``|x_i|`` over the set."""

        return round_up(np.abs(self.center) + self.radius())

    def box(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounding box, rounded outward."""

        radius = self.radius()
        return (
            np.nextafter(self.center - radius, -np.inf),
            np.nextafter(self.center + radius, np.inf),
        )

    def _support_parts(self, direction: np.ndarray) -> tuple[float, float]:
        d = np.asarray(direction, dtype=float)
        value = float(d @ self.center) + float(np.sum(np.abs(d @ self.generators)))
        scale = float(np.abs(d) @ np.abs(self.center))
        scale += float(np.abs(d) @ np.sum(np.abs(self.generators), axis=1))
        error = float(round_up(gamma(self.dimension + self.order + 2) * scale))
        return value, error

    def support(self, direction: np.ndarray) -> float:
        """Upper bound of ``max direction . x`` over the set."""

        value, error = self._support_parts(direction)
        return float(np.nextafter(value + error, np.inf))

    def support_lower(self, direction: np.ndarray) -> float:
        """Lower bound of the same maximum (for containment tests)."""

        value, error = self._support_parts(direction)
        return float(np.nextafter(value - error, -np.inf))

    # ------------------------------------------------------------------ exact operations

    def add_box(self, radius: np.ndarray) -> "Zonotope":
        """Minkowski sum with the box ``[-radius, radius]``."""

        radius = np.asarray(radius, dtype=float)
        if np.any(radius < 0.0):
            raise ValueError("Box radius must be non-negative")
        if not np.any(radius > 0.0):
            return self
        return Zonotope(self.center, np.hstack([self.generators, _box_generators(radius)]))

    def affine(
        self,
        matrix: np.ndarray,
        matrix_radius: np.ndarray | None = None,
        offset: np.ndarray | None = None,
        offset_radius: np.ndarray | None = None,
        extra_radius: np.ndarray | None = None,
    ) -> "Zonotope":
        """Set containing ``M x + t`` for every ``x`` in the set, every ``M`` within
        ``matrix +- matrix_radius`` and every ``t`` within ``offset +- offset_radius``,
        widened by ``extra_radius``."""

        matrix = np.asarray(matrix, dtype=float)
        center = matrix @ self.center
        scale = np.abs(matrix) @ self.magnitude()
        if offset is not None:
            center = center + np.asarray(offset, dtype=float)
        generators = matrix @ self.generators
        box = gamma(matrix.shape[1] + 2) * scale + 2.0 * UNIT_ROUNDOFF * np.abs(center)
        if matrix_radius is not None:
            box = box + np.asarray(matrix_radius, dtype=float) @ self.magnitude()
        if offset_radius is not None:
            box = box + np.asarray(offset_radius, dtype=float)
        if extra_radius is not None:
            box = box + np.asarray(extra_radius, dtype=float)
        return Zonotope(center, np.hstack([generators, _box_generators(round_up(box))]))

    # ------------------------------------------------------------------ over-approximations

    def reduce(self, max_generators: int) -> "Zonotope":
        """At most ``max_generators`` generators: the least box-like ones are kept,
        the rest are replaced by their bounding box (Girard's reduction)."""

        n = self.dimension
        if max_generators < n + 1:
            raise ValueError("max_generators must exceed the state dimension")
        if self.order <= max_generators:
            return self
        g = self.generators
        score = np.sum(np.abs(g), axis=0) - np.max(np.abs(g), axis=0)
        order = np.argsort(score)
        boxed = order[: self.order - (max_generators - n)]
        kept = np.sort(order[self.order - (max_generators - n):])
        radius = round_up(np.sum(np.abs(g[:, boxed]), axis=1))
        return Zonotope(self.center, np.hstack([g[:, kept], _box_generators(radius)]))

    @staticmethod
    def hull(pieces: Sequence["Zonotope"]) -> "Zonotope":
        """Parallelotope, cut to the bounding box, that contains every set of ``pieces``.

        The edge directions are the principal axes of all centres and generators
        taken together, so sets that lie on one switching surface give a set on
        that surface.
        """

        pieces = list(pieces)
        if not pieces:
            raise ValueError("hull needs at least one zonotope")
        if len(pieces) == 1:
            return pieces[0]
        n = pieces[0].dimension
        if any(piece.dimension != n for piece in pieces):
            raise ValueError("Zonotope dimensions differ")
        centers = np.array([piece.center for piece in pieces])
        offsets = centers - np.mean(centers, axis=0)
        data = np.hstack([piece.generators for piece in pieces] + [offsets.T])
        basis = np.eye(n)
        if np.any(data):
            scaled = data / float(np.max(np.abs(data)))
            candidate = np.linalg.eigh(scaled @ scaled.T)[1][:, ::-1]
            if np.all(np.isfinite(candidate)):
                basis = candidate
        result = _parallelotope_of_sets(pieces, basis)
        # a slanted parallelotope can stick out of the bounding box of the pieces;
        # every piece is inside that box, so cutting with it loses nothing
        boxes = [piece.box() for piece in pieces]
        low = np.min([box[0] for box in boxes], axis=0)
        high = np.max([box[1] for box in boxes], axis=0)
        for axis in range(n):
            unit = np.zeros(n)
            unit[axis] = 1.0
            for normal, offset in ((unit, high[axis]), (-unit, -low[axis])):
                trimmed = result.intersect_halfspace(normal, offset)
                if trimmed is not None:
                    result = trimmed
        return result

    def measure(self) -> float:
        """Area of a planar set, product of the box widths otherwise. A heuristic
        size, used only to choose between two valid enclosures."""

        if self.dimension == 2 and self.order:
            g = self.generators
            cross = np.abs(np.outer(g[0], g[1]) - np.outer(g[1], g[0]))
            return float(2.0 * np.sum(cross))
        return float(np.prod(2.0 * self.radius()))

    @staticmethod
    def cover(pieces: Sequence["Zonotope"]) -> "Zonotope":
        """The largest piece, widened by a box until it contains the others.

        Unlike :meth:`hull` this keeps the shape of the largest piece, which
        matters when one set is split and merged again at every switching cycle:
        enclosing it by a fresh parallelotope each time would compound. The box
        ``|c_k - c| + radius_k`` certainly suffices; smaller multiples of it are
        accepted only when :meth:`contains_zonotope` certifies them.
        """

        pieces = list(pieces)
        if not pieces:
            raise ValueError("cover needs at least one zonotope")
        if len(pieces) == 1:
            return pieces[0]
        sizes = [(piece.measure(), float(np.sum(piece.radius()))) for piece in pieces]
        base = pieces[max(range(len(pieces)), key=lambda index: sizes[index])]
        others = [piece for piece in pieces if piece is not base]
        need = np.zeros(base.dimension)
        for piece in others:
            need = np.maximum(need, round_up(np.abs(piece.center - base.center) + piece.radius()))
        best = base.add_box(need)
        low, high = 0, 40  # exponents k of the factor 2**-k; k = 0 is certain
        while low < high:
            middle = (low + high + 1) // 2
            candidate = base.add_box(need * 2.0**-middle)
            if all(candidate.contains_zonotope(piece) for piece in others):
                best, low = candidate, middle
            else:
                high = middle - 1
        return best

    def _constraint(self, normal: np.ndarray, offset: float) -> tuple[np.ndarray, float, float]:
        """Coefficients of ``normal . x <= offset`` in generator coordinates.

        Returns ``alpha`` (one entry per generator), an upper bound ``beta`` with
        ``sum(alpha_j xi_j) <= beta`` for every point of the set that satisfies the
        constraint, and the rounding slack that was added to ``beta``.
        """

        a = np.asarray(normal, dtype=float)
        g = gamma(self.dimension + 2)
        alpha = a @ self.generators
        alpha_error = g * (np.abs(a) @ np.abs(self.generators))
        projected = float(a @ self.center)
        beta = float(offset) - projected
        beta_error = g * float(np.abs(a) @ np.abs(self.center))
        beta_error += 2.0 * UNIT_ROUNDOFF * (abs(float(offset)) + abs(projected))
        slack = float(round_up(beta_error + float(np.sum(alpha_error))))
        return alpha, float(np.nextafter(beta + slack, np.inf)), slack

    def intersect_halfspace(self, normal: np.ndarray, offset: float) -> "Zonotope | None":
        """Zonotope containing ``{x in set : normal . x <= offset}``; ``None`` when
        that intersection is certainly empty.

        Two enclosures are available and the smaller one is returned: the
        coefficient contraction of :meth:`_contract` (any dimension, keeps the
        generators) and, for planar sets, a parallelotope around the cut polygon
        (:meth:`_planar_cut`).
        """

        a = np.asarray(normal, dtype=float)
        if self.dimension != 2 or not self.order:
            return self._contract(a, offset)
        if self.support(a) <= offset:
            return self
        contracted = self._contract(a, offset)
        if contracted is None:
            return None
        cut = self._planar_cut(((a, float(offset)),))
        if cut is None:
            return None
        return cut if cut.measure() < contracted.measure() else contracted

    def _planar_cut(
        self, constraints: Sequence[tuple[np.ndarray, float]]
    ) -> "Zonotope | None":
        """Enclosure of a planar set cut by half-spaces ``normal . x <= offset``,
        from the polygon of the set; ``None`` when the cut is certainly empty.

        The computed vertices ``P`` differ from the true ones by at most ``delta``
        per coordinate, so the set lies in ``conv(P) + box(delta)`` and its cut lies
        in ``(conv(P) cut by the constraint relaxed by |normal| . delta) +
        box(delta)``. Where an edge of ``conv(P)`` leaves the relaxed half-space,
        the crossing point is replaced by a point at or beyond it on the same
        edge (the division is rounded towards the outside), which keeps a
        superset. The remaining points are enclosed by a rectangle with one side
        along the first constraint (:func:`_parallelotope`).
        """

        polygon = self.vertices_2d()
        magnitude = np.abs(self.center) + 2.0 * np.sum(np.abs(self.generators), axis=1)
        delta = round_up(gamma(4 * self.order + 16) * magnitude)
        for normal, offset in constraints:
            a = np.asarray(normal, dtype=float)
            relaxed = float(np.nextafter(offset + float(round_up(np.abs(a) @ delta)), np.inf))
            value = polygon @ a - relaxed
            error = round_up(gamma(6) * (np.abs(polygon) @ np.abs(a) + abs(relaxed)))
            inside = value <= error
            if not np.any(inside):
                return None
            if np.all(inside):
                continue
            count = polygon.shape[0]
            crossing = np.flatnonzero(inside != np.roll(inside, -1))
            added = []
            for index in crossing:
                following = (index + 1) % count
                near, far = (index, following) if inside[index] else (following, index)
                span = float(np.nextafter((value[far] - value[near]) - (error[near] + error[far]), -np.inf))
                step = 1.0
                if span > 0.0:
                    ratio = (error[near] - value[near]) / span
                    step = min(1.0, max(0.0, float(np.nextafter(ratio * (1.0 + 4.0 * UNIT_ROUNDOFF), np.inf))))
                added.append(polygon[near] + step * (polygon[far] - polygon[near]))
            position = np.concatenate([np.flatnonzero(inside).astype(float), crossing + 0.5])
            points = np.vstack([polygon[inside], np.array(added)])
            polygon = points[np.argsort(position, kind="stable")]
        spread = delta + round_up(
            8.0 * UNIT_ROUNDOFF * (len(constraints) + 1) * np.max(np.abs(polygon), axis=0)
        )
        # edges along and across the first constraint: a rectangle turned any other
        # way would stick out of the half-space it was just cut with
        first = np.asarray(constraints[0][0], dtype=float)
        unit = first / float(np.hypot(first[0], first[1]))
        basis = np.array([[unit[0], -unit[1]], [unit[1], unit[0]]])
        return _parallelotope(polygon, np.tile(spread, (polygon.shape[0], 1)), basis)

    def _contract(self, normal: np.ndarray, offset: float) -> "Zonotope | None":
        """Half-space cut by coefficient contraction: each coefficient range
        ``[-1, 1]`` is contracted by what the constraint implies when every other
        coefficient is at its most favourable value."""

        if not self.order:
            alpha, beta, _slack = self._constraint(normal, offset)
            return self if beta >= 0.0 else None
        alpha, beta, _slack = self._constraint(normal, offset)
        magnitude = np.abs(alpha)
        total = float(round_up(np.sum(magnitude)))
        if -total > beta:
            return None
        lower = -np.ones(self.order)
        upper = np.ones(self.order)
        room = np.nextafter(beta + np.nextafter(total - magnitude, np.inf), np.inf)
        positive = alpha > 0.0
        negative = alpha < 0.0
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            bound = np.where(magnitude > 0.0, room / np.where(magnitude > 0.0, magnitude, 1.0), 2.0)
        bound = np.nextafter(bound + 8.0 * UNIT_ROUNDOFF * np.abs(bound), np.inf)
        upper[positive] = np.clip(bound[positive], -1.0, 1.0)
        lower[negative] = np.clip(-bound[negative], -1.0, 1.0)
        if not (np.any(upper < 1.0) or np.any(lower > -1.0)):
            return self
        middle = 0.5 * (lower + upper)
        half = round_up(0.5 * (upper - lower)) + 2.0 * UNIT_ROUNDOFF
        half = np.where((lower == -1.0) & (upper == 1.0), 1.0, half)
        center = self.center + self.generators @ middle
        generators = self.generators * half
        error = gamma(self.order + 2) * (np.abs(self.generators) @ np.abs(middle))
        error = error + 2.0 * UNIT_ROUNDOFF * (
            np.abs(center) + np.sum(np.abs(generators), axis=1)
        )
        return Zonotope(center, np.hstack([generators, _box_generators(round_up(error))]))

    def intersect_hyperplane(self, normal: np.ndarray, offset: float) -> "Zonotope | None":
        """Zonotope containing ``{x in set : normal . x == offset}``; ``None`` when
        that intersection is certainly empty.

        A planar set is cut as a polygon (:meth:`_planar_cut`). Otherwise both
        half-spaces contract the coefficient ranges, then the generator with the
        largest component along ``normal`` is eliminated through the equality; the
        eliminated coefficient's own range is dropped, which only enlarges the
        result.
        """

        a = np.asarray(normal, dtype=float)
        if self.dimension == 2 and self.order:
            return self._planar_cut(((a, float(offset)), (-a, -float(offset))))
        below = self._contract(a, offset)
        if below is None:
            return None
        cut = below._contract(-a, -float(offset))
        if cut is None or not cut.order:
            return cut
        alpha, _beta_upper, slack = cut._constraint(a, offset)
        pivot = int(np.argmax(np.abs(alpha)))
        pivot_value = float(alpha[pivot])
        if abs(pivot_value) <= slack:
            return cut
        beta = float(offset) - float(a @ cut.center)
        ratio = beta / pivot_value
        direction = cut.generators[:, pivot]
        others = np.delete(np.arange(cut.order), pivot)
        factors = alpha[others] / pivot_value
        center = cut.center + direction * ratio
        generators = cut.generators[:, others] - np.outer(direction, factors)
        error = np.abs(direction) * (slack / abs(pivot_value))
        error = error + 4.0 * UNIT_ROUNDOFF * (np.abs(center) + np.abs(direction * ratio))
        error = error + 4.0 * UNIT_ROUNDOFF * (
            np.sum(np.abs(generators), axis=1) + np.abs(direction) * float(np.sum(np.abs(factors)))
        )
        return Zonotope(center, np.hstack([generators, _box_generators(round_up(error))]))

    # ------------------------------------------------------------------ containment

    def contains_zonotope(self, other: "Zonotope") -> bool:
        """True only when ``other`` is certainly a subset of this set.

        In two dimensions the test is complete up to rounding: a zonotope is the
        intersection of the strips normal to its generators, those normals are
        obtained from the generators without rounding, and the support values are
        compared with their rounding bounds on the safe side. A set without
        interior therefore never certifies containment. In other dimensions a
        sufficient certificate is used. ``False`` always means "not shown".
        """

        if other.dimension != self.dimension:
            raise ValueError("Zonotope dimensions differ")
        if self.dimension == 2:
            if not self.order:
                return False
            g = self.generators
            directions = np.hstack([np.vstack([-g[1], g[0]]), g])
            inner_mid, inner_spread, inner_error = other._support_table(directions)
            outer_mid, outer_spread, outer_error = self._support_table(directions)
            for sign in (1.0, -1.0):
                inner = np.nextafter(sign * inner_mid + inner_spread + inner_error, np.inf)
                outer = np.nextafter(sign * outer_mid + outer_spread - outer_error, -np.inf)
                if np.any(inner > outer):
                    return False
            return True
        return self._contains_by_certificate(other)

    def _support_table(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For every column ``d``: ``d . center``, ``sum |d . g_j|`` and a bound on the
        rounding error of their sum, as in :meth:`support`."""

        d = np.asarray(directions, dtype=float)
        middle = d.T @ self.center
        spread = np.sum(np.abs(d.T @ self.generators), axis=1)
        scale = np.abs(d).T @ (np.abs(self.center) + np.sum(np.abs(self.generators), axis=1))
        error = round_up(gamma(self.dimension + self.order + 2) * scale)
        return middle, spread, error

    def _contains_by_certificate(self, other: "Zonotope") -> bool:
        """Sufficient test in any dimension.

        Split this set's generators into axis-aligned ones (a box of radius ``d``)
        and the rest ``Gm``. If coefficients ``gam`` and ``b`` exist with
        ``|b| + |gam| 1 <= 1`` such that the mismatch
        ``|c_o - c_s - Gm b| + |G_o - Gm gam| 1`` fits in ``d``, every point of
        ``other`` is a point of this set. The candidate comes from least squares;
        the two inequalities are then checked with rounding bounds.
        """

        axis = np.count_nonzero(self.generators, axis=0) == 1
        box = np.sum(np.abs(self.generators[:, axis]), axis=1)
        rest = self.generators[:, ~axis]
        delta = other.center - self.center
        target = np.hstack([other.generators, delta[:, None]])
        if rest.shape[1]:
            coefficients = np.linalg.lstsq(rest, target, rcond=None)[0]
        else:
            coefficients = np.zeros((0, target.shape[1]))
        usage = np.sum(np.abs(coefficients), axis=1)
        if np.any(round_up(usage) > 1.0):
            coefficients = np.zeros_like(coefficients)
        residual = target - rest @ coefficients
        scale = np.abs(target) + np.abs(rest) @ np.abs(coefficients)
        bound = np.sum(np.abs(residual) + gamma(rest.shape[1] + 3) * scale, axis=1)
        box_lower = np.nextafter(box * (1.0 - gamma(self.order + 2)), -np.inf)
        return bool(np.all(round_up(bound) <= box_lower))

    def contains_point(self, point: np.ndarray, tolerance: float = 0.0) -> bool:
        """Point membership (a test and diagnostics helper, not used in proofs).

        Exact in two dimensions up to ``tolerance``; a linear programme otherwise.
        """

        x = np.asarray(point, dtype=float)
        if self.dimension == 2:
            delta = x - self.center
            if not self.order:
                return bool(np.all(np.abs(delta) <= tolerance))
            g = self.generators
            for direction in np.hstack([np.vstack([-g[1], g[0]]), g]).T:
                limit = float(np.sum(np.abs(direction @ g)))
                norm = float(np.linalg.norm(direction))
                if abs(float(direction @ delta)) > limit + tolerance * norm:
                    return False
            return True
        from scipy.optimize import linprog

        p = self.order
        if not p:
            return bool(np.all(np.abs(x - self.center) <= tolerance))
        # minimise t subject to |G xi - (x - c)| <= t, |xi| <= 1
        n = self.dimension
        cost = np.zeros(p + 1)
        cost[-1] = 1.0
        a_ub = np.vstack(
            [
                np.hstack([self.generators, -np.ones((n, 1))]),
                np.hstack([-self.generators, -np.ones((n, 1))]),
            ]
        )
        b_ub = np.concatenate([x - self.center, -(x - self.center)])
        bounds = [(-1.0, 1.0)] * p + [(0.0, None)]
        solution = linprog(cost, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        return bool(solution.status == 0 and solution.fun <= tolerance)

    # ------------------------------------------------------------------ drawing

    def vertices_2d(self) -> np.ndarray:
        """Vertices of a planar zonotope in counter-clockwise order (for plots)."""

        if self.dimension != 2:
            raise ValueError("vertices_2d needs a planar zonotope")
        g = self.generators.T.copy()
        if not len(g):
            return self.center[None, :].copy()
        flip = (g[:, 1] < 0.0) | ((g[:, 1] == 0.0) & (g[:, 0] < 0.0))
        g[flip] *= -1.0
        g = g[np.argsort(np.arctan2(g[:, 1], g[:, 0]))]
        start = self.center - np.sum(g, axis=0)
        upward = start + 2.0 * np.cumsum(g, axis=0)
        downward = upward[-1] - 2.0 * np.cumsum(g, axis=0)
        return np.vstack([start, upward, downward[:-1]])


@dataclass(frozen=True, eq=False)
class ParametricZonotope(Zonotope):
    """A set of states that depends on constant parameters ``delta`` in ``[-1, 1]^K``:

        for each ``delta``:  ``{free.center + free.generators @ xi + sens @ delta}``.

    As a :class:`Zonotope` it is the union over all ``delta`` (``sens`` appended to
    the generators), so every operation of the base class applies to it and
    returns a plain zonotope that contains the states of every ``delta``. That is
    always a valid enclosure; it only forgets which state belongs to which
    ``delta``. The dependence survives where a base-class operation returns the
    set unchanged, and in the operations of this class.

    One statement about the union does *not* carry over to the slices: if the
    union of ``B`` lies in the union of ``A``, a slice of ``B`` need not lie in the
    slice of ``A`` for the same ``delta``. Use :func:`contains_for_every_parameter`.
    """

    free: Zonotope | None = None
    sens: np.ndarray | None = None

    @staticmethod
    def of(free: Zonotope, sens: np.ndarray | None) -> Zonotope:
        """The parametric set, or ``free`` itself when nothing depends on ``delta``."""

        if isinstance(free, ParametricZonotope):
            raise ValueError("The free part of a parametric zonotope must be a plain zonotope")
        if sens is None or not np.any(sens):
            return free
        sens = np.array(sens, dtype=float)
        if sens.ndim != 2 or sens.shape[0] != free.dimension or not np.all(np.isfinite(sens)):
            raise ValueError("sens must be a finite matrix with one row per state")
        sens.setflags(write=False)
        return ParametricZonotope(free.center, np.hstack([free.generators, sens]), free, sens)

    def with_free(self, free: Zonotope) -> Zonotope:
        return ParametricZonotope.of(free, self.sens)


def parametric_parts(region: Zonotope, parameters: int) -> tuple[Zonotope, np.ndarray]:
    """``(free, sens)`` of a set, with ``sens`` zero for a plain zonotope."""

    if isinstance(region, ParametricZonotope):
        if region.sens.shape[1] != parameters:
            raise ValueError("The set depends on a different number of parameters")
        return region.free, region.sens
    return region, np.zeros((region.dimension, parameters))


def contains_for_every_parameter(outer: Zonotope, inner: Zonotope) -> bool:
    """True only when, for every ``delta``, the slice of ``inner`` is certainly a
    subset of the slice of ``outer``.

    With ``outer = c1 + G1 xi + H1 delta`` and ``inner = c2 + G2 xi + H2 delta`` this
    is ``c2 + G2 xi + (H2 - H1) delta  in  c1 + G1 xi'`` for all ``xi``, ``delta``: an
    ordinary containment of zonotopes. A plain zonotope is the case ``H = 0`` (it
    contains its states for every ``delta``).
    """

    if not isinstance(outer, ParametricZonotope):
        return outer.contains_zonotope(inner)
    count = outer.sens.shape[1]
    free, sens = parametric_parts(inner, count)
    difference = sens - outer.sens
    rounding = round_up(2.0 * UNIT_ROUNDOFF * np.sum(np.abs(difference), axis=1))
    candidate = Zonotope(free.center, np.hstack([free.generators, difference])).add_box(rounding)
    return outer.free.contains_zonotope(candidate)


__all__ = ["ParametricZonotope", "Zonotope", "contains_for_every_parameter", "parametric_parts"]
