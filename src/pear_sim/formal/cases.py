# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Ready-to-run checks.

:func:`open_loop_buck` and :func:`hysteretic_buck` are the two case studies of
Beg, Abbas, Johnson and Davoudi, "Model Validation and Formal Verification of PWM
DC-DC Converters" (Section VI). The paper states the filter values, the supply,
the switching frequency and the requirement, but not the parasitic resistances,
the duty cycle, the hysteresis width, the component tolerances or the initial
state. Each case lists what was taken from the paper (``stated``) and what was
chosen here (``assumed``); a result obtained with these cases is a statement about
this model, not a reproduction of the paper's measurements or of its timing table.

The other cases carry the same method to the boost and the buck-boost converter,
which the paper does not treat; everything in them is chosen here. Their default
tolerances are the widest round values for which the analysis reaches a fixed
point (see ``docs/formal-verification.md``, "Limits").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from pear_sim.formal.automaton import FormalModelError, HybridAutomaton
from pear_sim.formal.converters import (
    ConverterParameters,
    hysteretic_buck_automaton,
    pulse_frequency_automaton,
    pwm_automaton,
)
from pear_sim.formal.reach import ReachOptions
from pear_sim.formal.verify import BandRequirement, Verdict, verify_converter
from pear_sim.formal.zonotope import Zonotope

_FILTER = ("L = 2.65 mH", "C = 2.2 mF", "R = 10 ohm")


@dataclass(frozen=True, eq=False)
class CaseStudy:
    name: str
    parameters: ConverterParameters
    build: Callable[[ConverterParameters], HybridAutomaton]
    initial: Zonotope
    requirement: BandRequirement
    options: ReachOptions
    simulation_step: float
    stated: tuple[str, ...]
    assumed: tuple[str, ...]

    def verify(self, *, falsify_runs: int = 0, seed: int = 0) -> Verdict:
        return verify_converter(
            self.build, self.parameters, self.initial, self.requirement, self.options,
            falsify_runs=falsify_runs, falsify_step=self.simulation_step, seed=seed,
        )


def _toleranced(tolerance: float, **nominal: float) -> ConverterParameters:
    if not 0.0 <= tolerance < 1.0:
        raise FormalModelError("tolerance must be a fraction in [0, 1)")
    if tolerance == 0.0:
        return ConverterParameters(**nominal)
    return ConverterParameters(
        **{
            name: (value * (1.0 - tolerance), value * (1.0 + tolerance)) if value else value
            for name, value in nominal.items()
        }
    )


def _ranges(tolerance: float, constant: bool) -> str:
    how = "constant in time" if constant else "free to vary in time"
    return f"every parameter within +-{tolerance:.1%} of nominal, {how}"


def open_loop_buck(tolerance: float = 0.01, *, constant: bool = False) -> CaseStudy:
    """Open-loop PWM buck: ``v_C`` within 48 V +- 7 V from 25 ms on."""

    period = 1.0 / 60e3
    duty = 0.576
    parameters = _toleranced(
        tolerance, vin=100.0, inductance=2.65e-3, capacitance=2.2e-3, load=10.0,
        r_inductor=1.7, r_switch=0.3,
    )
    return CaseStudy(
        "open_loop_buck",
        parameters,
        lambda p: pwm_automaton("buck", p, duty=duty, period=period, constant=constant),
        Zonotope.point(np.array([0.0, 0.0])),
        BandRequirement(state_index=1, lower=41.0, upper=55.0, after=0.025),
        ReachOptions(step=period, t_end=0.1, subsume_after=0.025),
        period / 4.0,
        _FILTER + ("Vin = 100 V", "fs = 60 kHz", "Vref = 48 V", "gamma = 7 V", "ts = 25 ms"),
        (
            "r_L = 1.7 ohm and r_S = 0.3 ohm (the paper's start-up plot shows no overshoot, "
            "which needs about 2 ohm in series)",
            f"duty = {duty} (gives 48 V with these resistances)",
            _ranges(tolerance, constant),
            "start from i_L = 0, v_C = 0 at the beginning of an on-interval",
        ),
    )


def hysteretic_buck(tolerance: float = 0.03, *, constant: bool = False) -> CaseStudy:
    """Hysteresis-controlled buck: ``v_C`` within 12 V +- 3 V from 12 ms on."""

    band = 0.3
    parameters = _toleranced(
        tolerance, vin=24.0, inductance=2.65e-3, capacitance=2.2e-3, load=10.0, r_inductor=0.8,
    )
    return CaseStudy(
        "hysteretic_buck",
        parameters,
        lambda p: hysteretic_buck_automaton(p, v_ref=12.0, band=band, constant=constant),
        Zonotope.point(np.array([0.0, 0.0])),
        BandRequirement(state_index=1, lower=9.0, upper=15.0, after=0.012),
        ReachOptions(step=2e-5, t_end=0.1, subsume_after=0.012),
        1e-5,
        _FILTER + ("Vin = 24 V", "Vref = 12 V", "gamma = 3 V", "ts = 12 ms"),
        (
            "r_L = 0.8 ohm, r_S = 0 (matches the peak current of the paper's plot)",
            f"switching thresholds Vref +- {band} V",
            _ranges(tolerance, constant),
            "start from i_L = 0, v_C = 0 with the switch on",
        ),
    )


def pwm_boost(tolerance: float = 0.001, *, constant: bool = False) -> CaseStudy:
    """Open-loop PWM boost, 12 V to 20 V: ``v_C`` within 20 V +- 2 V from 10 ms on."""

    period = 1.0 / 50e3
    duty = 0.4
    parameters = _toleranced(
        tolerance, vin=12.0, inductance=100e-6, capacitance=47e-6, load=20.0,
        r_inductor=0.05, r_switch=0.02,
    )
    return CaseStudy(
        "pwm_boost",
        parameters,
        lambda p: pwm_automaton("boost", p, duty=duty, period=period, constant=constant),
        Zonotope.point(np.array([0.0, 12.0])),
        BandRequirement(state_index=1, lower=18.0, upper=22.0, after=0.01),
        ReachOptions(step=period / 2.0, t_end=0.05, subsume_after=0.01),
        period / 16.0,
        (),
        (
            "Vin = 12 V, L = 100 uH, C = 47 uF, R = 20 ohm, r_L = 50 mohm, r_S = 20 mohm",
            f"fs = 50 kHz, duty = {duty}",
            _ranges(tolerance, constant),
            "start from i_L = 0 with the capacitor charged to the supply",
        ),
    )


def pwm_buck_boost(tolerance: float = 0.002, *, constant: bool = False) -> CaseStudy:
    """Open-loop PWM buck-boost, 24 V in: ``v_C`` (output magnitude) within
    23.5 V +- 2.5 V from 20 ms on."""

    period = 1.0 / 20e3
    duty = 0.5
    parameters = _toleranced(
        tolerance, vin=24.0, inductance=500e-6, capacitance=100e-6, load=24.0,
        r_inductor=0.1, r_switch=0.05,
    )
    return CaseStudy(
        "pwm_buck_boost",
        parameters,
        lambda p: pwm_automaton("buck_boost", p, duty=duty, period=period, constant=constant),
        Zonotope.point(np.array([0.0, 0.0])),
        BandRequirement(state_index=1, lower=21.0, upper=26.0, after=0.02),
        ReachOptions(step=period / 4.0, t_end=0.1, subsume_after=0.02),
        period / 16.0,
        (),
        (
            "Vin = 24 V, L = 500 uH, C = 100 uF, R = 24 ohm, r_L = 100 mohm, r_S = 50 mohm",
            f"fs = 20 kHz, duty = {duty}",
            _ranges(tolerance, constant),
            "start from i_L = 0, v_C = 0 at the beginning of an on-interval",
        ),
    )


def _pulse_frequency(topology: str, v_low: float, tolerance: float, constant: bool) -> CaseStudy:
    parameters = _toleranced(
        tolerance, vin=12.0, inductance=100e-6, capacitance=220e-6, load=100.0, r_inductor=0.05,
    )
    i_peak = 2.0
    return CaseStudy(
        f"pulse_frequency_{topology}",
        parameters,
        lambda p: pulse_frequency_automaton(
            topology, p, v_low=v_low, i_peak=i_peak, constant=constant
        ),
        Zonotope.point(np.array([0.0, v_low])),
        BandRequirement(state_index=1, lower=v_low - 0.5, upper=v_low + 0.5, after=0.002),
        ReachOptions(step=2e-6, t_end=0.05, subsume_after=0.002),
        2e-6,
        (),
        (
            "Vin = 12 V, L = 100 uH, C = 220 uF, R = 100 ohm, r_L = 50 mohm",
            f"a pulse starts when v_C falls to {v_low:g} V and the switch opens at {i_peak:g} A",
            _ranges(tolerance, constant),
            f"start idle with the capacitor at {v_low:g} V",
        ),
    )


def pulse_frequency_boost(tolerance: float = 0.05, *, constant: bool = False) -> CaseStudy:
    """Boost with pulse-frequency control: ``v_C`` within 24 V +- 0.5 V from 2 ms on."""

    return _pulse_frequency("boost", 24.0, tolerance, constant)


def pulse_frequency_buck_boost(tolerance: float = 0.05, *, constant: bool = False) -> CaseStudy:
    """Buck-boost with pulse-frequency control: ``v_C`` (output magnitude) within
    15 V +- 0.5 V from 2 ms on."""

    return _pulse_frequency("buck_boost", 15.0, tolerance, constant)


CASES: dict[str, Callable[..., CaseStudy]] = {
    "open_loop_buck": open_loop_buck,
    "hysteretic_buck": hysteretic_buck,
    "pwm_boost": pwm_boost,
    "pwm_buck_boost": pwm_buck_boost,
    "pulse_frequency_boost": pulse_frequency_boost,
    "pulse_frequency_buck_boost": pulse_frequency_buck_boost,
}

__all__ = [
    "CASES",
    "CaseStudy",
    "hysteretic_buck",
    "open_loop_buck",
    "pulse_frequency_boost",
    "pulse_frequency_buck_boost",
    "pwm_boost",
    "pwm_buck_boost",
]
