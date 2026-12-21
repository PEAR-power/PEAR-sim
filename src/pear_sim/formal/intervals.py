# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Interval arithmetic that accounts for floating-point rounding.

Everything in :mod:`pear_sim.formal` that claims "the true value lies in this set"
rests on this file. Two representations are used:

* :class:`Interval` — a scalar ``[lo, hi]``. Each operation rounds the lower bound
  down and the upper bound up by one unit in the last place, which encloses the
  exact result of one correctly rounded IEEE-754 operation.
* :class:`IntervalMatrix` — a midpoint array and a non-negative radius array. Sums of
  products cannot be bounded by one unit in the last place, so every operation adds
  the standard a-priori bound ``gamma_k = k u / (1 - k u)`` (``u = 2**-53``) on the
  rounding error of a ``k``-term inner product. The bound holds for any summation
  order and with fused multiply-add, so it does not depend on the BLAS in use.

Assumptions, stated once: IEEE-754 binary64 with round-to-nearest, no overflow, and
decimal inputs are taken at their binary64 value (``2.65e-3`` means the double
nearest to it). Underflow is covered by an absolute term of the smallest normal
number. The arithmetic is argued on paper and tested against exact rational
arithmetic; it is not machine-checked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

UNIT_ROUNDOFF = 2.0**-53
_TINY = float(np.finfo(float).tiny)
#: Relative head-room applied to every computed radius. A radius is itself a short
#: floating-point sum of products; this factor exceeds the rounding
#: error of a sum of up to a few thousand terms (gamma(4096) is about 4.5e-13).
_RADIUS_HEADROOM = 1.0 + 2.0**-40


def gamma(terms: int) -> float:
    """Upper bound on the relative rounding error of a ``terms``-term inner product."""

    k = max(int(terms), 1) * UNIT_ROUNDOFF
    return k / (1.0 - k)


def round_up(values: np.ndarray | float) -> np.ndarray:
    """A non-negative quantity rounded up with head-room for its own rounding."""

    scaled = np.asarray(values, dtype=float) * _RADIUS_HEADROOM + _TINY
    return np.nextafter(scaled, np.inf)


def _down(value: float) -> float:
    return float(np.nextafter(value, -np.inf))


def _up(value: float) -> float:
    return float(np.nextafter(value, np.inf))


@dataclass(frozen=True)
class Interval:
    """Closed real interval ``[lo, hi]`` with outward-rounded arithmetic."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lo) and math.isfinite(self.hi)):
            raise ValueError("Interval bounds must be finite")
        if self.lo > self.hi:
            raise ValueError(f"Interval lower bound {self.lo} exceeds upper bound {self.hi}")

    @staticmethod
    def of(value: "Interval | float | Sequence[float]") -> "Interval":
        """Coerce a number (a point interval) or a ``(lo, hi)`` pair."""

        if isinstance(value, Interval):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return Interval(float(value), float(value))
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return Interval(float(value[0]), float(value[1]))
        raise TypeError(f"Cannot interpret {value!r} as an interval")

    @property
    def is_point(self) -> bool:
        return self.lo == self.hi

    @property
    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)

    @property
    def rad(self) -> float:
        """Radius such that ``[mid - rad, mid + rad]`` contains the interval."""

        if self.is_point:
            return 0.0
        mid = self.mid
        return _up(max(_up(self.hi - mid), _up(mid - self.lo)))

    def contains(self, value: float) -> bool:
        return self.lo <= value <= self.hi

    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __add__(self, other: "Interval | float") -> "Interval":
        o = Interval.of(other)
        return Interval(_down(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    def __sub__(self, other: "Interval | float") -> "Interval":
        o = Interval.of(other)
        return Interval(_down(self.lo - o.hi), _up(self.hi - o.lo))

    def __rsub__(self, other: "Interval | float") -> "Interval":
        return Interval.of(other) - self

    def __mul__(self, other: "Interval | float") -> "Interval":
        o = Interval.of(other)
        products = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Interval(_down(min(products)), _up(max(products)))

    __rmul__ = __mul__

    def __truediv__(self, other: "Interval | float") -> "Interval":
        o = Interval.of(other)
        if o.lo <= 0.0 <= o.hi:
            raise ZeroDivisionError("Interval divisor contains zero")
        quotients = (self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi)
        return Interval(_down(min(quotients)), _up(max(quotients)))

    def __rtruediv__(self, other: "Interval | float") -> "Interval":
        return Interval.of(other) / self


class IntervalMatrix:
    """Array of intervals stored as midpoint and radius: ``mid - rad <= X <= mid + rad``."""

    __slots__ = ("mid", "rad")

    def __init__(self, mid: np.ndarray, rad: np.ndarray | None = None):
        self.mid = np.array(mid, dtype=float)
        self.rad = np.zeros_like(self.mid) if rad is None else np.array(rad, dtype=float)
        if self.rad.shape != self.mid.shape:
            raise ValueError("Interval matrix midpoint and radius shapes differ")
        if not (np.all(np.isfinite(self.mid)) and np.all(np.isfinite(self.rad))):
            raise ValueError("Interval matrix entries must be finite")
        if np.any(self.rad < 0.0):
            raise ValueError("Interval matrix radii must be non-negative")

    @staticmethod
    def from_intervals(rows: Iterable[Iterable["Interval | float"]]) -> "IntervalMatrix":
        """Matrix whose entries are intervals; every interval is contained."""

        cells = [[Interval.of(cell) for cell in row] for row in rows]
        mid = np.array([[cell.mid for cell in row] for row in cells], dtype=float)
        rad = np.array([[cell.rad for cell in row] for row in cells], dtype=float)
        return IntervalMatrix(mid, rad)

    @staticmethod
    def vector(cells: Iterable["Interval | float"]) -> "IntervalMatrix":
        resolved = [Interval.of(cell) for cell in cells]
        return IntervalMatrix(
            np.array([cell.mid for cell in resolved], dtype=float),
            np.array([cell.rad for cell in resolved], dtype=float),
        )

    @property
    def shape(self) -> tuple[int, ...]:
        return self.mid.shape

    def upper(self) -> np.ndarray:
        return np.nextafter(self.mid + self.rad, np.inf)

    def lower(self) -> np.ndarray:
        return np.nextafter(self.mid - self.rad, -np.inf)

    def sup_abs(self) -> np.ndarray:
        """Entrywise upper bound of the absolute value."""

        return round_up(np.abs(self.mid) + self.rad)

    def norm_inf_upper(self) -> float:
        """Upper bound of the induced infinity norm of every matrix in the set."""

        if self.mid.ndim != 2:
            raise ValueError("norm_inf_upper needs a two-dimensional interval matrix")
        return float(np.max(round_up(np.sum(self.sup_abs(), axis=1))))

    def __add__(self, other: "IntervalMatrix") -> "IntervalMatrix":
        mid = self.mid + other.mid
        rad = self.rad + other.rad + 2.0 * UNIT_ROUNDOFF * np.abs(mid)
        return IntervalMatrix(mid, round_up(rad))

    def scaled(self, factor: float) -> "IntervalMatrix":
        """Product with one exact floating-point number."""

        mid = self.mid * factor
        rad = abs(factor) * self.rad + 2.0 * UNIT_ROUNDOFF * np.abs(mid)
        return IntervalMatrix(mid, round_up(rad))

    def divided(self, divisor: int) -> "IntervalMatrix":
        """Quotient by an exact non-zero integer."""

        if divisor == 0:
            raise ZeroDivisionError("Interval matrix divided by zero")
        mid = self.mid / divisor
        rad = self.rad / abs(divisor) + 2.0 * UNIT_ROUNDOFF * np.abs(mid)
        return IntervalMatrix(mid, round_up(rad))

    def __matmul__(self, other: "IntervalMatrix") -> "IntervalMatrix":
        mid = self.mid @ other.mid
        abs_self, abs_other = np.abs(self.mid), np.abs(other.mid)
        terms = self.mid.shape[-1] + 2
        rad = (
            abs_self @ other.rad
            + self.rad @ abs_other
            + self.rad @ other.rad
            + gamma(terms) * (abs_self @ abs_other)
        )
        return IntervalMatrix(mid, round_up(rad))

    def contains(self, values: np.ndarray) -> bool:
        """True when every entry of ``values`` lies in its interval."""

        values = np.asarray(values, dtype=float)
        return bool(np.all(values >= self.lower()) and np.all(values <= self.upper()))


_TAYLOR_DEGREE = 14
_SCALED_NORM = 0.25
_TAIL_TARGET = 1e-21


def _tail(r: float, degree: int) -> float:
    """Bound of ``sum_{k > degree} r**k / k!`` for ``0 <= r < 1``."""

    return r ** (degree + 1) / math.factorial(degree + 1) / (1.0 - r / (degree + 2))


def expm_enclosure(matrix: np.ndarray, duration: float) -> IntervalMatrix:
    """Interval matrix that contains ``exp(matrix * duration)``.

    ``matrix`` and ``duration`` are exact floating-point data. The product is scaled
    by a power of two until its norm bound is at most 0.25, a Taylor polynomial of
    degree at most 14 is evaluated in interval arithmetic (Horner form), the
    truncated tail is bounded by ``r**(m+1) / (m+1)! / (1 - r / (m+2))`` and added
    to every entry, and the result is squared back. Every step encloses the exact
    value, so the product of the enclosures encloses the exponential. The degree
    is the smallest one whose tail bound is below ``1e-21`` (14 if none is).
    """

    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("expm_enclosure needs a square matrix")
    if not (np.all(np.isfinite(a)) and math.isfinite(duration)):
        raise ValueError("expm_enclosure needs finite data")
    n = a.shape[0]
    x = IntervalMatrix(a).scaled(float(duration))
    norm = x.norm_inf_upper()
    squarings = 0
    if norm > _SCALED_NORM:
        squarings = int(math.ceil(math.log2(norm / _SCALED_NORM)))
        if squarings > 60:
            raise ValueError("expm_enclosure: the step is too long for this matrix")
        x = x.scaled(2.0**-squarings)
    r = x.norm_inf_upper()
    if not r < 1.0:
        raise ValueError("expm_enclosure: scaling failed")
    degree = next(
        (m for m in range(1, _TAYLOR_DEGREE) if _tail(r, m) <= _TAIL_TARGET), _TAYLOR_DEGREE
    )
    # Horner evaluation on raw midpoint and radius arrays; each line is the
    # corresponding IntervalMatrix operation (product, division by k, plus identity)
    identity = np.eye(n)
    x_mid, x_rad, x_abs = x.mid, x.rad, np.abs(x.mid)
    product_error = gamma(n + 2)
    mid, rad = identity.copy(), np.zeros((n, n))
    for k in range(degree, 0, -1):
        abs_mid = np.abs(mid)
        new_mid = x_mid @ mid
        new_rad = round_up(
            x_abs @ rad + x_rad @ abs_mid + x_rad @ rad + product_error * (x_abs @ abs_mid)
        )
        new_mid = new_mid / k
        new_rad = round_up(new_rad / k + 2.0 * UNIT_ROUNDOFF * np.abs(new_mid))
        mid = identity + new_mid
        rad = round_up(new_rad + 2.0 * UNIT_ROUNDOFF * np.abs(mid))
    tail = float(round_up(_tail(r, degree) * (1.0 + 1e-9)))
    result = IntervalMatrix(mid, round_up(rad + tail))
    for _ in range(squarings):
        result = result @ result
    return result


__all__ = [
    "Interval",
    "IntervalMatrix",
    "UNIT_ROUNDOFF",
    "expm_enclosure",
    "gamma",
    "round_up",
]
