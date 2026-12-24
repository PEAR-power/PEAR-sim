# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Affine forms: numbers that remember which constant parameters they depend on.

An :class:`AffineForm` stands for every value

    ``mid + sum_k coefficient_k * delta_k + rem * eps``

with ``delta_k`` in ``[-1, 1]`` the *symbols* of a :class:`Symbols` registry and
``|eps| <= 1``. A symbol is one unknown number: the same ``delta_k`` wherever it
appears, and constant in time. ``eps`` is not shared: each form has its own, and
it may vary with time. An interval is the special case without symbols.

This is what lets the reachability analysis treat a component tolerance as one
unknown constant instead of a disturbance that could change at every instant:
the matrix entries ``-1/L`` and ``-r/L`` computed here carry the same symbol for
``1/L``.

Products. The product of two forms contains ``delta_i * delta_j``. For two
different symbols that were created from parameters this product is itself an
unknown constant in ``[-1, 1]``, so it becomes a new symbol (found again when the
same pair is multiplied elsewhere); treating it as independent of ``delta_i`` and
``delta_j`` only enlarges the set of values covered. Every other second-order
term, and all floating-point rounding, goes into ``rem``.

The rounding model is that of :mod:`pear_sim.formal.intervals`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from pear_sim.formal.intervals import UNIT_ROUNDOFF, Interval, gamma, round_up


class Symbols:
    """Registry of the constant parameters of one model."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self._base: list[bool] = []
        self._products: dict[tuple[int, int], int] = {}
        self._ranges: dict[int, tuple[float, float]] = {}

    def __len__(self) -> int:
        return len(self.names)

    def _add(self, name: str, base: bool) -> int:
        if name in self.names:
            raise ValueError(f"Symbol {name!r} exists already")
        self.names.append(name)
        self._base.append(base)
        return len(self.names) - 1

    def symbol(self, name: str, interval: Interval) -> "AffineForm":
        """A new constant parameter with values in ``interval``."""

        middle = 0.5 * (interval.lo + interval.hi)
        radius = float(round_up(max(interval.hi - middle, middle - interval.lo)))
        index = self._add(name, True)
        self._ranges[index] = (middle, radius)
        return AffineForm(self, middle, {index: radius}, 0.0)

    def delta(self, values: Mapping[str, float]) -> np.ndarray:
        """The vector ``delta`` of given parameter values: ``(value - middle) /
        radius`` for a parameter, the product of the two for a product symbol.
        Every parameter must be given and lie in its interval (up to rounding)."""

        result = np.zeros(len(self.names))
        for index, (middle, radius) in self._ranges.items():
            name = self.names[index]
            if name not in values:
                raise ValueError(f"No value for the constant parameter {name!r}")
            entry = (float(values[name]) - middle) / radius
            if not abs(entry) <= 1.0 + 1e-9:
                raise ValueError(f"The value of {name!r} is outside its interval")
            result[index] = min(max(entry, -1.0), 1.0)
        for (first, second), index in self._products.items():
            result[index] = result[first] * result[second]
        return result

    def product(self, first: int, second: int) -> int | None:
        """Index of the symbol for ``delta_first * delta_second``, created on first
        use; ``None`` when the product is not given a symbol."""

        if first == second or not (self._base[first] and self._base[second]):
            return None
        key = (min(first, second), max(first, second))
        if key not in self._products:
            self._products[key] = self._add(f"{self.names[key[0]]}*{self.names[key[1]]}", False)
        return self._products[key]

    def constant(self, value: float) -> "AffineForm":
        return AffineForm(self, float(value), {}, 0.0)

    def varying(self, interval: Interval) -> "AffineForm":
        """A quantity that may take any value of ``interval`` at any time."""

        middle = 0.5 * (interval.lo + interval.hi)
        radius = float(round_up(max(interval.hi - middle, middle - interval.lo)))
        return AffineForm(self, middle, {}, radius if interval.lo != interval.hi else 0.0)


@dataclass(frozen=True, eq=False)
class AffineForm:
    symbols: Symbols
    mid: float
    terms: Mapping[int, float] = field(default_factory=dict)
    rem: float = 0.0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.mid) and np.isfinite(self.rem)) or self.rem < 0.0:
            raise ValueError("An affine form needs a finite midpoint and a non-negative remainder")
        object.__setattr__(self, "terms", {k: float(c) for k, c in self.terms.items() if c != 0.0})

    # ------------------------------------------------------------------ facts

    @property
    def is_zero(self) -> bool:
        return self.mid == 0.0 and not self.terms and self.rem == 0.0

    def spread(self) -> float:
        """Upper bound of the deviation from ``mid``."""

        return float(round_up(sum(abs(c) for c in self.terms.values()) + self.rem))

    def interval(self) -> Interval:
        spread = self.spread()
        return Interval(
            float(np.nextafter(self.mid - spread, -np.inf)),
            float(np.nextafter(self.mid + spread, np.inf)),
        )

    def value(self, delta: np.ndarray) -> float:
        """The form at one parameter vector with ``eps = 0`` (floating point; for
        tests and simulation, not for proofs)."""

        return self.mid + sum(c * float(delta[k]) for k, c in self.terms.items())

    def _weight(self) -> float:
        return abs(self.mid) + sum(abs(c) for c in self.terms.values())

    # ------------------------------------------------------------------ arithmetic

    def __neg__(self) -> "AffineForm":
        return AffineForm(self.symbols, -self.mid, {k: -c for k, c in self.terms.items()}, self.rem)

    def __add__(self, other: "AffineForm") -> "AffineForm":
        if other.symbols is not self.symbols:
            raise ValueError("Affine forms of different registries cannot be combined")
        if other.is_zero:
            return self
        if self.is_zero:
            return other
        mid = self.mid + other.mid
        terms = dict(self.terms)
        for k, c in other.terms.items():
            terms[k] = terms.get(k, 0.0) + c
        # each sum is one rounded operation: its error is at most u times the result
        rounding = 2.0 * UNIT_ROUNDOFF * (abs(mid) + sum(abs(c) for c in terms.values()))
        return AffineForm(self.symbols, mid, terms, float(round_up(self.rem + other.rem + rounding)))

    def __sub__(self, other: "AffineForm") -> "AffineForm":
        return self + (-other)

    def __mul__(self, other: "AffineForm") -> "AffineForm":
        if other.symbols is not self.symbols:
            raise ValueError("Affine forms of different registries cannot be combined")
        if self.is_zero or other.is_zero:
            return self.symbols.constant(0.0)
        mid = self.mid * other.mid
        terms: dict[int, float] = {}
        weight = abs(mid)  # sum of the magnitudes of everything that is rounded
        for k, c in other.terms.items():
            terms[k] = terms.get(k, 0.0) + self.mid * c
            weight += abs(self.mid * c)
        for k, c in self.terms.items():
            terms[k] = terms.get(k, 0.0) + other.mid * c
            weight += abs(other.mid * c)
        loose = 0.0  # second-order terms that get no symbol
        for i, ci in self.terms.items():
            for j, cj in other.terms.items():
                index = self.symbols.product(i, j)
                if index is None:
                    loose += abs(ci * cj)
                else:
                    terms[index] = terms.get(index, 0.0) + ci * cj
                weight += abs(ci * cj)
        spread_self = sum(abs(c) for c in self.terms.values())
        spread_other = sum(abs(c) for c in other.terms.values())
        rem = (
            loose
            + self.rem * (abs(other.mid) + spread_other + other.rem)
            + other.rem * (abs(self.mid) + spread_self)
        )
        # a coefficient is a sum of at most four rounded products; ``loose`` and
        # ``rem`` are short sums of products as well
        rounding = gamma(8) * (weight + rem)
        return AffineForm(self.symbols, mid, terms, float(round_up(rem + rounding)))


def as_arrays(
    forms: list[list[AffineForm]] | list[AffineForm], count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Midpoints, coefficients (first axis: symbol) and remainders of a matrix or a
    vector of forms, for ``count`` symbols."""

    grid = np.array(forms, dtype=object)
    mid = np.zeros(grid.shape)
    rem = np.zeros(grid.shape)
    par = np.zeros((count,) + grid.shape)
    for position in np.ndindex(grid.shape):
        form = grid[position]
        mid[position] = form.mid
        rem[position] = form.rem
        for k, c in form.terms.items():
            par[(k,) + position] = c
    return mid, par, rem


__all__ = ["AffineForm", "Symbols", "as_arrays"]
