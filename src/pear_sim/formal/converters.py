# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Hybrid automata of the canonical single-switch converters.

State vector ``(i_L, v_C)``. Each converter has three circuit configurations
("topologies" in the source paper): ``on`` (switch conducts), ``off`` (diode
conducts) and ``idle`` (neither: discontinuous conduction). The buck matrices are
equations (12)-(14) of Beg, Abbas, Johnson and Davoudi, "Model Validation and
Formal Verification of PWM DC-DC Converters", without the clock row, which the
automaton keeps as a separate clock. Boost and inverting buck-boost are written
with the same losses (inductor series resistance, switch on-resistance, ideal
diode).

These equations are entered by hand, independently of the PEARSim circuit
compiler; ``tests/test_formal_models.py`` compares them with the matrices the
compiler derives from an equivalent netlist.

A parameter is a number or a ``(low, high)`` range. Ranges become entrywise
interval matrices by outward-rounded interval evaluation, so the matrix of every
parameter combination in the ranges lies inside. Entries that share a parameter
(``-r/L`` and ``-1/L``) are treated as independent, as in the paper; that only
enlarges the set of systems covered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np

from pear_sim.formal.automaton import (
    Edge,
    FormalModelError,
    HybridAutomaton,
    Mode,
    state_at_least,
    state_at_most,
)
from pear_sim.formal.intervals import Interval, IntervalMatrix

TOPOLOGIES = ("buck", "boost", "buck_boost")
STATE_NAMES = ("i_L", "v_C")
_ZERO = Interval(0.0, 0.0)
_PARAMETER_FIELDS = ("vin", "inductance", "capacitance", "load", "r_inductor", "r_switch")


@dataclass(frozen=True)
class ConverterParameters:
    """Component values in SI units; each a number or a ``(low, high)`` range."""

    vin: "float | tuple[float, float]"
    inductance: "float | tuple[float, float]"
    capacitance: "float | tuple[float, float]"
    load: "float | tuple[float, float]"
    r_inductor: "float | tuple[float, float]" = 0.0
    r_switch: "float | tuple[float, float]" = 0.0

    def __post_init__(self) -> None:
        for name in _PARAMETER_FIELDS:
            interval = self.interval(name)
            positive = name not in {"r_inductor", "r_switch"}
            if (positive and interval.lo <= 0.0) or interval.lo < 0.0:
                raise FormalModelError(
                    f"{name} must be {'positive' if positive else 'non-negative'}, got "
                    f"[{interval.lo}, {interval.hi}]"
                )

    def interval(self, name: str) -> Interval:
        try:
            return Interval.of(getattr(self, name))
        except (TypeError, ValueError) as error:
            raise FormalModelError(f"{name}: {error}") from error

    @property
    def is_point(self) -> bool:
        return all(self.interval(name).is_point for name in _PARAMETER_FIELDS)

    def ranges(self) -> dict[str, tuple[float, float]]:
        """The parameters that are ranges, by name."""

        return {
            name: (self.interval(name).lo, self.interval(name).hi)
            for name in _PARAMETER_FIELDS
            if not self.interval(name).is_point
        }

    def nominal(self) -> "ConverterParameters":
        return replace(self, **{name: self.interval(name).mid for name in _PARAMETER_FIELDS})

    def sample(self, rng: np.random.Generator, corner_probability: float = 0.5) -> "ConverterParameters":
        """One parameter combination inside the ranges. Range ends are drawn with
        probability ``corner_probability`` because extremes are where a bound is
        most likely to be violated."""

        values = {}
        for name in _PARAMETER_FIELDS:
            interval = self.interval(name)
            if interval.is_point:
                values[name] = interval.lo
            elif rng.uniform() < corner_probability:
                values[name] = interval.lo if rng.uniform() < 0.5 else interval.hi
            else:
                values[name] = float(rng.uniform(interval.lo, interval.hi))
        return replace(self, **values)

    def split(self, pieces: Mapping[str, int]) -> list["ConverterParameters"]:
        """Cover the parameter box with sub-boxes: ``pieces[name]`` equal parts along
        each named range. Verifying every sub-box verifies the whole box for
        constant parameters and is less conservative than one run on the box."""

        boxes = [self]
        for name, count in pieces.items():
            if name not in _PARAMETER_FIELDS or count < 1:
                raise FormalModelError(f"Cannot split {name!r} into {count} pieces")
            refined = []
            for box in boxes:
                interval = box.interval(name)
                if interval.is_point or count == 1:
                    refined.append(box)
                    continue
                edges = [interval.lo + (interval.hi - interval.lo) * k / count for k in range(count)]
                edges.append(interval.hi)
                refined.extend(replace(box, **{name: (edges[k], edges[k + 1])}) for k in range(count))
            boxes = refined
        return boxes


def _ratio(numerator: Interval, denominator: Interval) -> Interval:
    if numerator.is_point and numerator.lo == 0.0:
        return _ZERO
    return numerator / denominator


def _sum(a: Interval, b: Interval) -> Interval:
    if b.is_point and b.lo == 0.0:
        return a
    if a.is_point and a.lo == 0.0:
        return b
    return a + b


def mode_coefficients(
    topology: str, parameters: ConverterParameters
) -> dict[str, tuple[IntervalMatrix, IntervalMatrix]]:
    """``{"on" | "off" | "idle": (A, b)}`` as interval matrices for ``dx/dt = A x + b``."""

    if topology not in TOPOLOGIES:
        raise FormalModelError(f"Unknown topology {topology!r}; expected one of {TOPOLOGIES}")
    vin = parameters.interval("vin")
    inductance = parameters.interval("inductance")
    capacitance = parameters.interval("capacitance")
    load = parameters.interval("load")
    r_l = parameters.interval("r_inductor")
    r_s = parameters.interval("r_switch")

    inv_l = 1.0 / inductance
    inv_c = 1.0 / capacitance
    leak = -(1.0 / (load * capacitance))
    damp_on = -_ratio(_sum(r_l, r_s), inductance)
    damp_off = -_ratio(r_l, inductance)
    drive = vin / inductance

    coupled = [[None, -inv_l], [inv_c, leak]]  # inductor and capacitor exchange energy
    separate = [[None, _ZERO], [_ZERO, leak]]  # inductor charges alone, capacitor feeds the load
    idle = ([[_ZERO, _ZERO], [_ZERO, leak]], [_ZERO, _ZERO])

    def with_damping(template, damping):
        rows = [list(row) for row in template]
        rows[0][0] = damping
        return rows

    if topology == "buck":
        on = (with_damping(coupled, damp_on), [drive, _ZERO])
        off = (with_damping(coupled, damp_off), [_ZERO, _ZERO])
    elif topology == "boost":
        on = (with_damping(separate, damp_on), [drive, _ZERO])
        off = (with_damping(coupled, damp_off), [drive, _ZERO])
    else:  # inverting buck-boost; v_C is the output magnitude, v(gnd) - v(out)
        on = (with_damping(separate, damp_on), [drive, _ZERO])
        off = (with_damping(coupled, damp_off), [_ZERO, _ZERO])
    return {
        name: (IntervalMatrix.from_intervals(a), IntervalMatrix.vector(b))
        for name, (a, b) in (("on", on), ("off", off), ("idle", idle))
    }


def _mode(name, coefficients, invariant=(), clock_limit=None) -> Mode:
    a, b = coefficients[name]
    return Mode(name, a.mid, a.rad, b.mid, b.rad, tuple(invariant), clock_limit)


_ZERO_CURRENT = np.diag([0.0, 1.0])  # i_L := 0 when the diode stops conducting


def _notes(topology: str, parameters: ConverterParameters) -> tuple[str, ...]:
    ranges = parameters.ranges()
    described = ", ".join(f"{k} in [{lo:g}, {hi:g}]" for k, (lo, hi) in ranges.items())
    return (
        f"topology: {topology}; states (i_L, v_C)",
        f"uncertain parameters: {described or 'none'}",
        "the diode is ideal; i_L is set to zero on the off -> idle edge, which is the "
        "identity on the switching surface i_L == 0",
    )


def pwm_automaton(
    topology: str, parameters: ConverterParameters, *, duty: float, period: float
) -> HybridAutomaton:
    """Open-loop fixed-frequency PWM with discontinuous conduction (the paper's Fig. 1).

    The clock runs from 0 to ``duty * period`` in ``on`` and from 0 to the rest of
    the period in ``off`` and ``idle``; ``duty`` and ``period`` are exact.
    """

    if not (0.0 < duty < 1.0) or not (math.isfinite(period) and period > 0.0):
        raise FormalModelError("PWM needs 0 < duty < 1 and a positive period")
    on_time = duty * period
    off_time = period - on_time
    coefficients = mode_coefficients(topology, parameters)
    modes = (
        _mode("on", coefficients, clock_limit=on_time),
        _mode("off", coefficients, [state_at_least(0, 2, 0.0)], clock_limit=off_time),
        _mode("idle", coefficients, clock_limit=off_time),
    )
    edges = (
        Edge("on", "off", on_clock=True, reset_clock=True),
        Edge("off", "on", on_clock=True, reset_clock=True),
        Edge("off", "idle", guard=(state_at_most(0, 2, 0.0),), reset_matrix=_ZERO_CURRENT),
        Edge("idle", "on", on_clock=True, reset_clock=True),
    )
    return HybridAutomaton(
        f"{topology}_pwm", STATE_NAMES, modes, edges, "on",
        _notes(topology, parameters) + (f"duty {duty:g}, period {period:g} s",),
    )


def hysteretic_buck_automaton(
    parameters: ConverterParameters, *, v_ref: float, band: float
) -> HybridAutomaton:
    """Hysteresis-controlled buck of the paper (Section II-B): the switch turns off
    at ``v_C >= v_ref + band`` and on at ``v_C <= v_ref - band``; no clock (the
    paper's time-independent model)."""

    if not (band > 0.0 and v_ref - band > 0.0):
        raise FormalModelError("Hysteresis needs band > 0 and v_ref - band > 0")
    high, low = v_ref + band, v_ref - band
    coefficients = mode_coefficients("buck", parameters)
    modes = (
        _mode("on", coefficients, [state_at_most(1, 2, high)]),
        _mode("off", coefficients, [state_at_least(1, 2, low), state_at_least(0, 2, 0.0)]),
        _mode("idle", coefficients, [state_at_least(1, 2, low)]),
    )
    edges = (
        Edge("on", "off", guard=(state_at_least(1, 2, high),)),
        Edge("off", "on", guard=(state_at_most(1, 2, low),)),
        Edge("off", "idle", guard=(state_at_most(0, 2, 0.0),), reset_matrix=_ZERO_CURRENT),
        Edge("idle", "on", guard=(state_at_most(1, 2, low),)),
    )
    return HybridAutomaton(
        "buck_hysteretic", STATE_NAMES, modes, edges, "on",
        _notes("buck", parameters) + (f"switching thresholds {low:g} V and {high:g} V",),
    )


def pulse_frequency_automaton(
    topology: str, parameters: ConverterParameters, *, v_low: float, i_peak: float
) -> HybridAutomaton:
    """Pulse-frequency control: each pulse charges the inductor to ``i_peak`` and
    discharges it to zero; a new pulse starts when ``v_C <= v_low``.

    This is the state-triggered controller used for boost and buck-boost, where a
    voltage band alone cannot work: closing the switch disconnects the source
    from the output, so the output keeps falling while the switch is on.
    """

    if not (v_low > 0.0 and i_peak > 0.0):
        raise FormalModelError("Pulse-frequency control needs v_low > 0 and i_peak > 0")
    coefficients = mode_coefficients(topology, parameters)
    modes = (
        _mode("on", coefficients, [state_at_most(0, 2, i_peak)]),
        _mode("off", coefficients, [state_at_least(0, 2, 0.0)]),
        _mode("idle", coefficients, [state_at_least(1, 2, v_low)]),
    )
    zero_current = state_at_most(0, 2, 0.0)
    edges = (
        Edge("on", "off", guard=(state_at_least(0, 2, i_peak),)),
        Edge("off", "idle", guard=(zero_current, state_at_least(1, 2, v_low)),
             reset_matrix=_ZERO_CURRENT),
        Edge("off", "on", guard=(zero_current, state_at_most(1, 2, v_low)),
             reset_matrix=_ZERO_CURRENT),
        Edge("idle", "on", guard=(state_at_most(1, 2, v_low),)),
    )
    return HybridAutomaton(
        f"{topology}_pulse_frequency", STATE_NAMES, modes, edges, "on",
        _notes(topology, parameters) + (f"v_low {v_low:g} V, i_peak {i_peak:g} A",),
    )


__all__ = [
    "ConverterParameters",
    "STATE_NAMES",
    "TOPOLOGIES",
    "hysteretic_buck_automaton",
    "mode_coefficients",
    "pulse_frequency_automaton",
    "pwm_automaton",
]
