# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""Soundness of the interval arithmetic and the zonotope operations.

Every set operation must CONTAIN the exact result. The tests check that against
exact rational arithmetic (intervals), closed forms (matrix exponential) and many
sampled points, vertices included (zonotopes). A mutation section at the end shows
that the checks notice an operation that returns too small a set.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import expm

from pear_sim.formal.intervals import Interval, IntervalMatrix, expm_enclosure, gamma
from pear_sim.formal.zonotope import Zonotope

TOL = 1e-11  # tolerance of the tests' own floating-point membership checks


def _points(zonotope: Zonotope, rng: np.random.Generator, count: int = 200) -> np.ndarray:
    """Vertices-heavy sample of a zonotope: corners of the coefficient cube and
    interior points."""

    p = zonotope.order
    if not p:
        return zonotope.center[None, :]
    corners = rng.choice([-1.0, 1.0], size=(count // 2, p))
    inner = rng.uniform(-1.0, 1.0, size=(count - count // 2, p))
    xi = np.vstack([corners, inner])
    return zonotope.center + xi @ zonotope.generators.T


def _random_zonotope(rng: np.random.Generator, n: int = 2, p: int = 4) -> Zonotope:
    return Zonotope(rng.normal(size=n) * 3.0, rng.normal(size=(n, p)))


# ---------------------------------------------------------------------- intervals


def _frac(interval: Interval) -> tuple[Fraction, Fraction]:
    return Fraction(interval.lo), Fraction(interval.hi)


@pytest.mark.parametrize("seed", range(5))
def test_interval_operations_enclose_exact_rational_results(seed: int) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(200):
        a_lo, b_lo = rng.normal(size=2) * 10.0
        a = Interval(a_lo, a_lo + abs(rng.normal()))
        b = Interval(b_lo, b_lo + abs(rng.normal()))
        xa = Fraction(a.lo) + (Fraction(a.hi) - Fraction(a.lo)) * Fraction(int(rng.integers(0, 8)), 7)
        xb = Fraction(b.lo) + (Fraction(b.hi) - Fraction(b.lo)) * Fraction(int(rng.integers(0, 8)), 7)
        for result, exact in ((a + b, xa + xb), (a - b, xa - xb), (a * b, xa * xb)):
            lo, hi = _frac(result)
            assert lo <= exact <= hi
        if not b.contains(0.0):
            lo, hi = _frac(a / b)
            assert lo <= xa / xb <= hi


def test_interval_division_by_an_interval_containing_zero_is_refused() -> None:
    with pytest.raises(ZeroDivisionError):
        Interval(1.0, 2.0) / Interval(-1.0, 1.0)


def test_interval_midpoint_radius_form_contains_the_interval() -> None:
    interval = Interval(0.1, 0.3)
    assert Fraction(interval.mid) - Fraction(interval.rad) <= Fraction(interval.lo)
    assert Fraction(interval.mid) + Fraction(interval.rad) >= Fraction(interval.hi)
    assert Interval(0.7, 0.7).rad == 0.0


@pytest.mark.parametrize("seed", range(5))
def test_interval_matrix_product_encloses_the_exact_product(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = IntervalMatrix(rng.normal(size=(3, 3)), np.abs(rng.normal(size=(3, 3))) * 1e-3)
    b = IntervalMatrix(rng.normal(size=(3, 3)), np.abs(rng.normal(size=(3, 3))) * 1e-3)
    product = a @ b
    for _ in range(20):
        sa = rng.choice([-1, 0, 1], size=(3, 3))
        sb = rng.choice([-1, 0, 1], size=(3, 3))
        for i, j in itertools.product(range(3), repeat=2):
            exact = sum(
                (Fraction(a.mid[i, k]) + int(sa[i, k]) * Fraction(a.rad[i, k]))
                * (Fraction(b.mid[k, j]) + int(sb[k, j]) * Fraction(b.rad[k, j]))
                for k in range(3)
            )
            assert Fraction(product.mid[i, j]) - Fraction(product.rad[i, j]) <= exact
            assert exact <= Fraction(product.mid[i, j]) + Fraction(product.rad[i, j])


def test_point_matrix_product_radius_is_rounding_only() -> None:
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
    product = IntervalMatrix(a) @ IntervalMatrix(b)
    assert np.all(product.rad <= 10.0 * gamma(6) * (np.abs(a) @ np.abs(b)) + 1e-300)
    for i, j in itertools.product(range(4), repeat=2):
        exact = sum(Fraction(a[i, k]) * Fraction(b[k, j]) for k in range(4))
        assert abs(Fraction(product.mid[i, j]) - exact) <= Fraction(product.rad[i, j])


def test_expm_enclosure_contains_closed_forms() -> None:
    # diagonal: exp(diag(a) h) = diag(exp(a h))
    enclosure = expm_enclosure(np.diag([-3.0, 0.5]), 0.7)
    for i, a in enumerate((-3.0, 0.5)):
        assert enclosure.lower()[i, i] <= math.exp(a * 0.7) <= enclosure.upper()[i, i]
    assert enclosure.lower()[0, 1] <= 0.0 <= enclosure.upper()[0, 1]
    # nilpotent: exp([[0, a], [0, 0]] h) = [[1, a h], [0, 1]] exactly
    enclosure = expm_enclosure(np.array([[0.0, 2.0], [0.0, 0.0]]), 3.0)
    assert enclosure.contains(np.array([[1.0, 6.0], [0.0, 1.0]]))
    # rotation generator: exp([[0, -w], [w, 0]] h) = rotation by w h
    w, h = 400.0, 2.5e-3
    enclosure = expm_enclosure(np.array([[0.0, -w], [w, 0.0]]), h)
    c, s = math.cos(w * h), math.sin(w * h)
    assert enclosure.contains(np.array([[c, -s], [s, c]]))


@pytest.mark.parametrize("seed", range(6))
def test_expm_enclosure_contains_scipy_and_is_tight(seed: int) -> None:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(3, 3)) * 10.0 ** rng.integers(0, 5)
    duration = 10.0 ** -rng.integers(1, 6)
    enclosure = expm_enclosure(matrix, duration)
    reference = expm(matrix * duration)
    # scipy is not exact: allow its own error, far below the tightness asserted next
    slack = 1e-12 * np.abs(reference).max()
    assert np.all(reference >= enclosure.lower() - slack)
    assert np.all(reference <= enclosure.upper() + slack)
    assert enclosure.rad.max() <= 1e-9 * max(1.0, np.abs(reference).max())


def test_expm_enclosure_squaring_branch_matches_the_semigroup_property() -> None:
    matrix = np.array([[-2.0e3, -3.7e2], [4.5e2, -45.0]])
    whole = expm_enclosure(matrix, 4.0e-3)  # norm about 9.5: several squarings
    half = expm_enclosure(matrix, 2.0e-3)
    squared = half @ half
    assert np.all(np.abs(whole.mid - squared.mid) <= whole.rad + squared.rad)


# ---------------------------------------------------------------------- zonotopes


def test_box_and_support_agree_with_vertex_enumeration() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        z = _random_zonotope(rng, n=2, p=5)
        corners = np.array(list(itertools.product([-1.0, 1.0], repeat=z.order)))
        vertices = z.center + corners @ z.generators.T
        lower, upper = z.box()
        assert np.all(lower <= vertices.min(axis=0)) and np.all(upper >= vertices.max(axis=0))
        assert np.allclose(lower, vertices.min(axis=0)) and np.allclose(upper, vertices.max(axis=0))
        direction = rng.normal(size=2)
        exact = float(np.max(vertices @ direction))
        assert z.support_lower(direction) <= exact <= z.support(direction)
        assert z.support(direction) - exact <= 1e-12 * (1.0 + abs(exact))


def test_from_box_contains_the_box_and_point_boxes_stay_points() -> None:
    z = Zonotope.from_box(np.array([0.1, -2.0]), np.array([0.3, -2.0]))
    lower, upper = z.box()
    assert lower[0] <= 0.1 and upper[0] >= 0.3
    assert lower[1] <= -2.0 <= upper[1] and z.order == 1


@pytest.mark.parametrize("seed", range(8))
def test_affine_map_contains_every_image_for_every_matrix_in_the_range(seed: int) -> None:
    rng = np.random.default_rng(seed)
    z = _random_zonotope(rng)
    matrix = rng.normal(size=(2, 2))
    matrix_radius = np.abs(rng.normal(size=(2, 2))) * 0.05
    offset = rng.normal(size=2)
    offset_radius = np.abs(rng.normal(size=2)) * 0.1
    image = z.affine(matrix, matrix_radius, offset, offset_radius)
    for x in _points(z, rng):
        m = matrix + matrix_radius * rng.choice([-1.0, 1.0], size=(2, 2))
        t = offset + offset_radius * rng.choice([-1.0, 1.0], size=2)
        assert image.contains_point(m @ x + t, TOL)


def test_exact_affine_map_adds_only_rounding() -> None:
    rng = np.random.default_rng(1)
    z = _random_zonotope(rng)
    matrix = rng.normal(size=(2, 2))
    image = z.affine(matrix)
    exact_radius = np.sum(np.abs(matrix @ z.generators), axis=1)
    assert np.all(image.radius() - exact_radius <= 1e-11 * (1.0 + exact_radius))


@pytest.mark.parametrize("seed", range(10))
def test_halfspace_intersection_keeps_every_point_that_satisfies_it(seed: int) -> None:
    rng = np.random.default_rng(seed)
    z = _random_zonotope(rng, p=int(rng.integers(1, 6)))
    normal = rng.normal(size=2)
    points = _points(z, rng, 400)
    values = points @ normal
    offset = float(np.quantile(values, rng.uniform(0.05, 0.95)))
    cut = z.intersect_halfspace(normal, offset)
    assert cut is not None
    for x in points[values <= offset]:
        assert cut.contains_point(x, TOL)
    # the cut is never larger than the set it came from, along the constraint
    assert cut.support(normal) <= z.support(normal) + 1e-9
    assert z.intersect_halfspace(normal, float(values.min()) - 1.0) is None


def test_halfspace_intersection_is_the_identity_when_the_set_already_satisfies_it() -> None:
    z = Zonotope(np.array([1.0, 1.0]), np.array([[0.5, 0.1], [0.0, 0.3]]))
    assert z.intersect_halfspace(np.array([1.0, 0.0]), 5.0) is z


def test_halfspace_intersection_tightens_a_box_exactly() -> None:
    box = Zonotope.from_box(np.array([-1.0, -2.0]), np.array([3.0, 2.0]))
    cut = box.intersect_halfspace(np.array([1.0, 0.0]), 0.0)
    assert cut is not None
    lower, upper = cut.box()
    # the documented head-room on every radius (2**-40 relative) is the only excess
    assert lower[0] == pytest.approx(-1.0, abs=1e-10) and upper[0] == pytest.approx(0.0, abs=1e-10)
    assert lower[1] == pytest.approx(-2.0, abs=1e-10) and upper[1] == pytest.approx(2.0, abs=1e-10)
    assert lower[0] <= -1.0 and upper[0] >= 0.0 and lower[1] <= -2.0 and upper[1] >= 2.0


@pytest.mark.parametrize("seed", range(10))
def test_hyperplane_intersection_keeps_every_point_on_the_plane(seed: int) -> None:
    rng = np.random.default_rng(seed)
    z = _random_zonotope(rng, p=int(rng.integers(2, 6)))
    normal = rng.normal(size=2)
    points = _points(z, rng, 400)
    values = points @ normal
    offset = float(np.quantile(values, rng.uniform(0.2, 0.8)))
    cut = z.intersect_hyperplane(normal, offset)
    assert cut is not None
    below, above = points[values < offset], points[values > offset]
    for _ in range(200):
        a, b = below[rng.integers(len(below))], above[rng.integers(len(above))]
        t = (offset - a @ normal) / (b @ normal - a @ normal)
        on_plane = a + t * (b - a)  # in the set by convexity, on the plane by construction
        assert cut.contains_point(on_plane, TOL)
    # the result lies on the plane up to rounding
    assert cut.support(normal) - offset <= 1e-9 and offset + cut.support(-normal) <= 1e-9
    assert z.intersect_hyperplane(normal, float(values.max()) + 1.0) is None


def _clip(polygon: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Reference clipping of a convex polygon by ``normal . x <= offset``."""

    out = []
    for k in range(len(polygon)):
        a, b = polygon[k], polygon[(k + 1) % len(polygon)]
        va, vb = a @ normal - offset, b @ normal - offset
        if va <= 0.0:
            out.append(a)
        if (va < 0.0) != (vb < 0.0) and va != vb:
            out.append(a + (b - a) * (va / (va - vb)))
    return np.array(out)


@pytest.mark.parametrize("seed", range(10))
def test_planar_cut_is_exact_along_and_across_the_constraint(seed: int) -> None:
    """The polygon-based cut returns a rectangle with one side on the constraint.
    It must hold every point of the cut set, must not reach beyond the
    constraint, and its extent in both directions of its own frame must be the
    extent of the exactly clipped polygon."""

    rng = np.random.default_rng(seed)
    z = _random_zonotope(rng, p=int(rng.integers(2, 9)))
    normal = rng.normal(size=2)
    points = _points(z, rng, 400)
    values = points @ normal
    offset = float(np.quantile(values, rng.uniform(0.1, 0.9)))
    cut = z._planar_cut(((normal, offset),))
    assert cut is not None
    for x in points[values <= offset]:
        assert cut.contains_point(x, TOL)
    scale = float(np.abs(z.center).max() + np.abs(z.generators).sum())
    assert cut.support(normal) <= offset + 1e-10 * scale * np.linalg.norm(normal)
    exact = _clip(z.vertices_2d(), normal, offset)
    tangent = np.array([-normal[1], normal[0]]) / np.linalg.norm(normal)
    for direction in (tangent, -tangent, -normal):
        assert cut.support(direction) == pytest.approx(
            float(np.max(exact @ direction)), abs=1e-10 * scale * max(1.0, np.linalg.norm(direction))
        )
    # the public operation returns this or something of smaller measure
    public = z.intersect_halfspace(normal, offset)
    assert public is not None and public.measure() <= cut.measure()


def test_measure_is_the_area_of_a_planar_set() -> None:
    rng = np.random.default_rng(5)
    for _ in range(5):
        z = _random_zonotope(rng, p=int(rng.integers(2, 7)))
        polygon = z.vertices_2d()
        x, y = polygon[:, 0], polygon[:, 1]
        shoelace = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
        assert z.measure() == pytest.approx(shoelace, rel=1e-12)
    assert Zonotope.point(np.array([1.0, 2.0])).measure() == 0.0
    segment = Zonotope(np.zeros(2), np.array([[1.0], [2.0]]))
    assert segment.measure() == 0.0
    box = Zonotope.from_box(np.array([0.0, 0.0, 0.0]), np.array([1.0, 2.0, 3.0]))
    assert box.measure() == pytest.approx(6.0, rel=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_cover_contains_every_piece_and_keeps_the_shape_of_the_largest(seed: int) -> None:
    rng = np.random.default_rng(seed)
    large = _random_zonotope(rng, p=5)
    pieces = [large] + [
        Zonotope(large.center + rng.normal(size=2) * 0.5, 0.2 * rng.normal(size=(2, 3)))
        for _ in range(3)
    ]
    order = rng.permutation(len(pieces))
    cover = Zonotope.cover([pieces[k] for k in order])
    for piece in pieces:
        assert cover.contains_zonotope(piece)
        for x in _points(piece, rng, 100):
            assert cover.contains_point(x, TOL)
    # the generators of the largest piece are kept; only an axis box is added
    assert cover.order == large.order + 2
    assert np.array_equal(cover.generators[:, : large.order], large.generators)
    # never more than the box that certainly suffices
    need = np.max(
        [np.abs(piece.center - large.center) + piece.radius() for piece in pieces[1:]], axis=0
    )
    assert np.all(cover.radius() <= large.radius() + need * (1.0 + 1e-9))


def test_cover_adds_next_to_nothing_for_pieces_already_inside() -> None:
    large = Zonotope(np.array([1.0, 2.0]), np.array([[2.0, 0.5, 0.1], [0.0, 1.5, 0.7]]))
    small = Zonotope(np.array([1.1, 2.1]), 0.05 * np.eye(2))
    cover = Zonotope.cover([small, large])
    assert cover.contains_zonotope(small) and cover.contains_zonotope(large)
    assert cover.measure() <= large.measure() * (1.0 + 1e-9)
    assert Zonotope.cover([large]) is large
    with pytest.raises(ValueError):
        Zonotope.cover([])


@pytest.mark.parametrize("seed", range(8))
def test_hull_contains_every_piece(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 2 if seed % 2 == 0 else 3
    pieces = [
        _random_zonotope(rng, n=n, p=int(rng.integers(0, 5))) for _ in range(int(rng.integers(2, 5)))
    ]
    hull = Zonotope.hull(pieces)
    assert hull.order <= 2 * n
    for piece in pieces:
        for x in _points(piece, rng, 100):
            assert hull.contains_point(x, TOL)
    # convexity: the segment between points of two pieces is inside as well
    for x in _points(pieces[0], rng, 50):
        for y in _points(pieces[1], rng, 5):
            assert hull.contains_point(0.5 * (x + y), TOL)


def test_hull_of_sets_on_one_line_stays_on_that_line() -> None:
    """Pieces of a crossing set lie on the switching surface; so must their hull."""

    direction = np.array([3.0, 4.0]) / 5.0
    normal = np.array([-4.0, 3.0]) / 5.0
    base = np.array([0.3, -0.2])
    pieces = [
        Zonotope(base + 1.0 * direction, 0.5 * direction[:, None]),
        Zonotope(base + 2.5 * direction, 0.25 * direction[:, None]),
        Zonotope(base - 0.5 * direction, 0.1 * direction[:, None]),
    ]
    hull = Zonotope.hull(pieces)
    width = hull.support(normal) + hull.support(-normal)
    assert 0.0 <= width <= 1e-10
    assert hull.support(direction) - base @ direction == pytest.approx(2.75, abs=1e-10)
    assert hull.support(-direction) + base @ direction == pytest.approx(0.6, abs=1e-10)
    assert hull.support(direction) - base @ direction >= 2.75
    assert hull.support(-direction) + base @ direction >= 0.6


def test_hull_edge_cases() -> None:
    z = _random_zonotope(np.random.default_rng(2))
    assert Zonotope.hull([z]) is z
    with pytest.raises(ValueError):
        Zonotope.hull([])
    with pytest.raises(ValueError):
        Zonotope.hull([z, Zonotope.point(np.zeros(3))])
    same = Zonotope.hull([Zonotope.point(np.array([1.0, 2.0])), Zonotope.point(np.array([1.0, 2.0]))])
    assert np.all(same.radius() <= 1e-15) and same.contains_point(np.array([1.0, 2.0]), TOL)
    # a parallelotope loses the shape of a many-sided set, but not more than its bounding box
    twice = Zonotope.hull([z, z])
    assert np.all(twice.radius() <= np.sqrt(2.0) * z.radius().max() * (1.0 + 1e-9) + 0.0 * z.radius())


@pytest.mark.parametrize("seed", range(6))
def test_order_reduction_contains_the_original(seed: int) -> None:
    rng = np.random.default_rng(seed)
    z = _random_zonotope(rng, p=20)
    reduced = z.reduce(8)
    assert reduced.order <= 8
    for x in _points(z, rng):
        assert reduced.contains_point(x, TOL)
    assert z.reduce(40) is z
    with pytest.raises(ValueError):
        z.reduce(2)


@pytest.mark.parametrize("seed", range(12))
def test_planar_containment_agrees_with_the_vertex_test(seed: int) -> None:
    rng = np.random.default_rng(seed)
    outer = _random_zonotope(rng, p=4)
    agreed = 0
    for scale in (0.2, 0.6, 0.9, 1.2, 2.0):
        inner = Zonotope(
            outer.center + rng.normal(size=2) * 0.2, rng.normal(size=(2, 3)) * scale
        )
        vertices = inner.vertices_2d()
        inside = [outer.contains_point(v, -1e-9) for v in vertices]
        outside = [not outer.contains_point(v, 1e-9) for v in vertices]
        if all(inside):
            assert outer.contains_zonotope(inner)
            agreed += 1
        elif any(outside):
            assert not outer.contains_zonotope(inner)
            agreed += 1
    assert agreed >= 3


def test_planar_containment_handles_degenerate_sets() -> None:
    segment = Zonotope(np.array([0.0, 0.0]), np.array([[1.0], [1.0]]))
    # A set without interior cannot certify containment: the rounding bound of the
    # support values is not zero, and the test only ever errs towards "not shown".
    assert not segment.contains_zonotope(Zonotope(np.array([0.25, 0.25]), np.array([[0.5], [0.5]])))
    thick = segment.add_box(np.array([1e-9, 1e-9]))
    assert thick.contains_zonotope(Zonotope(np.array([0.25, 0.25]), np.array([[0.5], [0.5]])))
    assert not thick.contains_zonotope(Zonotope(np.array([0.25, 0.3]), np.array([[0.5], [0.5]])))
    assert not thick.contains_zonotope(Zonotope(np.array([0.9, 0.9]), np.array([[0.5], [0.5]])))
    assert not segment.contains_zonotope(Zonotope(np.array([0.25, 0.3]), np.array([[0.5], [0.5]])))
    assert not segment.contains_zonotope(Zonotope(np.array([0.9, 0.9]), np.array([[0.5], [0.5]])))
    assert not Zonotope.point(np.array([0.0, 0.0])).contains_zonotope(segment)
    box = Zonotope.from_box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    assert box.contains_zonotope(Zonotope.point(np.array([0.5, -0.5])))
    assert not box.contains_zonotope(Zonotope.point(np.array([1.5, 0.0])))


def test_containment_certificate_in_three_dimensions() -> None:
    rng = np.random.default_rng(4)
    skew = rng.normal(size=(3, 2))
    outer = Zonotope(np.zeros(3), np.hstack([skew, np.diag([0.5, 0.5, 0.5])]))
    inside = Zonotope(0.3 * skew[:, 0], np.hstack([0.5 * skew, np.diag([0.1, 0.1, 0.1])]))
    assert outer.contains_zonotope(inside)
    for x in _points(inside, rng):
        assert outer.contains_point(x, 1e-9)
    assert not outer.contains_zonotope(Zonotope(np.array([5.0, 0.0, 0.0]), np.diag([0.1, 0.1, 0.1])))
    # a certificate is sufficient only: a failure never claims containment
    assert not outer.contains_zonotope(Zonotope(np.zeros(3), 3.0 * np.eye(3)))


def test_vertices_are_counter_clockwise_and_on_the_boundary() -> None:
    z = _random_zonotope(np.random.default_rng(5), p=5)
    vertices = z.vertices_2d()
    assert len(vertices) == 2 * z.order
    x, y = vertices[:, 0], vertices[:, 1]
    assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0.0
    for v in vertices:
        assert z.contains_point(v, 1e-9) and not z.contains_point(z.center + 1.001 * (v - z.center))


# ---------------------------------------------------------------------- mutations


def test_the_point_checks_detect_an_operation_that_returns_too_small_a_set() -> None:
    """The soundness tests above are only worth something if they can fail."""

    rng = np.random.default_rng(6)
    z = _random_zonotope(rng)
    matrix = rng.normal(size=(2, 2))
    matrix_radius = np.full((2, 2), 0.05)
    wrong = z.affine(matrix)  # forgets the matrix uncertainty
    escaped = 0
    for x in _points(z, rng):
        m = matrix + matrix_radius * rng.choice([-1.0, 1.0], size=(2, 2))
        escaped += not wrong.contains_point(m @ x, TOL)
    assert escaped > 0

    shrunk = Zonotope(z.center, 0.9 * z.generators)  # a "reduction" that drops volume
    assert any(not shrunk.contains_point(x, TOL) for x in _points(z, rng))
