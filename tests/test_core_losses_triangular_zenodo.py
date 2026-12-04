# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""VALIDATION of the iGSE producer against a second, independent measurement.

``tests/test_core_losses_magnet.py`` compares with Princeton MagNet. This file
compares with a different laboratory, apparatus and pair of materials: Dobak,
Onderko, Fuzer and Kollar, Zenodo doi:10.5281/zenodo.21626116 (CC BY 4.0) —
loss per cycle of a Mn-Zn ferrite (TDK N30) and a soft magnetic composite
(Magnetics XFlux Ultra) at a peak of 100 mT, under sinusoids from 100 Hz to
250 kHz and under triangles of duty 0.1-0.5 at 1, 10 and 100 kHz.

Design, chosen so the test is not circular:

* Everything fitted comes from the SINUSOIDAL points only. For each triangle
  frequency f, alpha is the least-squares slope of log(power) over log(frequency)
  on the sinusoids with f/2 <= f_sine <= 2f, and k is set so that the Steinmetz
  equation returns the measured sinusoidal loss at f itself.
* All points share one peak, so beta cannot be identified — and does not need
  to be: at a fixed peak the iGSE prediction for a triangle is the sinusoidal
  loss times a factor of alpha and duty alone. The test runs the production
  function at two different beta and asserts the answers agree, so the claim
  never rests on an invented exponent.
* The claim under test is what iGSE adds over Steinmetz: the dependence of the
  loss on the SHAPE (duty) of a waveform the fit never saw, through the
  production function ``igse_volumetric_loss``.

Measured on this data (relative error of the predicted power, 15 triangles per
material): N30 median 2.7 %, worst 7.1 %, RMS 3.8 %; XFlux Ultra median 4.3 %,
worst 24.9 %, RMS 8.2 %. The shape-blind answer — the sinusoidal loss at the
same frequency — gives N30 median 5.8 %, worst 40.3 %, RMS 13.1 %; XFlux Ultra
median 4.3 %, worst 29.0 %, RMS 13.1 %. The gate below (median 10 %, worst
30 %) was set from those numbers, not chosen to make a run pass.

What the gate does and does not show, stated because the two materials differ:

* N30: the gate discriminates. iGSE passes, the shape-blind answer fails, and
  the test asserts both.
* XFlux Ultra: the gate does NOT reject the shape-blind answer (its worst
  error, 29.0 %, is inside 30 %). iGSE's worst point is the 100 kHz, duty 0.1
  triangle, over-predicted by 24.9 % where the shape-blind answer is 22.8 % low:
  at that point iGSE is not better. What holds on this material is weaker and is
  what the test asserts: over all 15 triangles the RMS error of iGSE is below
  the shape-blind one, and at the symmetric triangles iGSE is closer.

Declared scope of the evidence: two materials, ONE flux density (100 mT), no DC
bias, temperature not stated by the source, 30 triangles in all. The source
reports magnetic polarization J; it is used as B, which neglects mu0*H — small
for the ferrite, a few percent for a composite of low permeability, and common
to the sinusoids and the triangles of the same material.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pear_sim.analysis.core_losses import igse_volumetric_loss

DATA = Path(__file__).with_name("data") / "zenodo_21626116_triangular_loss.csv"
PEAK_T = 0.1
MATERIALS = ("N30", "XFLUX_ULTRA")
TRIANGLE_FREQUENCIES_HZ = (1e3, 1e4, 1e5)
MEDIAN_LIMIT = 0.10
WORST_LIMIT = 0.30
# beta is not identifiable at one flux density; the prediction must not depend on it.
BETA = 2.5
BETA_OTHER = 2.0
BETA_INDEPENDENCE_RTOL = 1e-9


def _load() -> dict[str, dict[str, list[tuple[float, ...]]]]:
    lines = [line for line in DATA.read_text().splitlines() if not line.startswith("#")]
    header = lines[0].split(",")
    expected = ["material", "excitation", "frequency_hz", "duty", "energy_j_per_m3"]
    if header != expected:
        raise KeyError(f"{DATA.name} has header {header}; expected {expected}")
    table: dict[str, dict[str, list[tuple[float, ...]]]] = {}
    for line in lines[1:]:
        material, excitation, frequency, duty, energy = line.split(",")
        power = float(energy) * float(frequency)
        row = (float(frequency), power) if excitation == "sine" else (
            float(frequency), float(duty), power
        )
        table.setdefault(material, {"sine": [], "triangle": []})[excitation].append(row)
    return table


def _fit(sines: list[tuple[float, ...]], frequency: float, beta: float) -> tuple[float, float]:
    """alpha from the sinusoids within one octave of ``frequency``; k from the one AT it."""

    near = [(f, p) for f, p in sines if frequency / 2.0 <= f <= 2.0 * frequency]
    assert len(near) >= 3, f"too few sinusoidal points around {frequency} Hz"
    design = np.column_stack([np.ones(len(near)), np.log([f for f, _ in near])])
    coefficients, *_ = np.linalg.lstsq(design, np.log([p for _, p in near]), rcond=None)
    alpha = float(coefficients[1])
    at_frequency = [p for f, p in sines if f == frequency]
    assert len(at_frequency) == 1, f"no sinusoidal point at exactly {frequency} Hz"
    return at_frequency[0] / (frequency**alpha * PEAK_T**beta), alpha


def _predict(frequency: float, duty: float, k: float, alpha: float, beta: float) -> float:
    time = np.array([0.0, duty, 1.0]) / frequency
    flux = np.array([-PEAK_T, PEAK_T, -PEAK_T])
    return igse_volumetric_loss(time, flux, k=k, alpha=alpha, beta=beta)[
        "volumetric_loss_w_per_m3"
    ]


@pytest.fixture(scope="module")
def points():
    """Per material: (frequency, duty, igse error, shape-blind error), signed and relative."""

    table = _load()
    results: dict[str, list[tuple[float, float, float, float]]] = {}
    for material in MATERIALS:
        sines = table[material]["sine"]
        for frequency, duty, measured in table[material]["triangle"]:
            k, alpha = _fit(sines, frequency, BETA)
            predicted = _predict(frequency, duty, k, alpha, BETA)
            shape_blind = k * frequency**alpha * PEAK_T**BETA
            results.setdefault(material, []).append(
                (frequency, duty, (predicted - measured) / measured,
                 (shape_blind - measured) / measured)
            )
    return results


def test_the_subset_is_complete():
    table = _load()
    assert set(table) == set(MATERIALS)
    for material in MATERIALS:
        triangles = table[material]["triangle"]
        assert sorted({f for f, _, _ in triangles}) == list(TRIANGLE_FREQUENCIES_HZ)
        assert len(triangles) == 15, material
        for frequency in TRIANGLE_FREQUENCIES_HZ:
            duties = sorted(d for f, d, _ in triangles if f == frequency)
            assert duties == [0.1, 0.2, 0.3, 0.4, 0.5], (material, frequency)


@pytest.mark.parametrize("material", MATERIALS)
def test_prediction_does_not_depend_on_the_unidentifiable_beta(material):
    table = _load()
    sines = table[material]["sine"]
    for frequency, duty, _ in table[material]["triangle"]:
        first = _predict(frequency, duty, *_fit(sines, frequency, BETA), BETA)
        second = _predict(frequency, duty, *_fit(sines, frequency, BETA_OTHER), BETA_OTHER)
        assert first == pytest.approx(second, rel=BETA_INDEPENDENCE_RTOL)


@pytest.mark.parametrize("material", MATERIALS)
def test_igse_predicts_measured_triangular_loss(points, material):
    igse = np.abs([row[2] for row in points[material]])
    assert np.median(igse) <= MEDIAN_LIMIT, (material, np.median(igse))
    assert igse.max() <= WORST_LIMIT, (material, igse.max())


@pytest.mark.parametrize("material", MATERIALS)
def test_igse_has_lower_rms_error_than_shape_blind_steinmetz(points, material):
    igse = np.array([row[2] for row in points[material]])
    shape_blind = np.array([row[3] for row in points[material]])
    assert np.sqrt(np.mean(igse**2)) < np.sqrt(np.mean(shape_blind**2))


@pytest.mark.parametrize("material", MATERIALS)
def test_igse_is_closer_at_the_symmetric_triangle_where_shape_matters(points, material):
    """Duty 0.5 isolates the sine-to-triangle factor of ki from the duty dependence.

    At 1 kHz alpha is within 6 % of 1 and the shape hardly matters, so only the
    two higher frequencies are a test of anything.
    """

    rows = [row for row in points[material] if row[1] == 0.5 and row[0] >= 1e4]
    assert len(rows) == 2
    for frequency, _, igse, shape_blind in rows:
        assert abs(igse) < abs(shape_blind), (material, frequency, igse, shape_blind)


def test_gate_rejects_the_shape_blind_answer_on_the_ferrite(points):
    """The gate must be able to fail: on N30 the shape-blind answer does."""

    shape_blind = np.abs([row[3] for row in points["N30"]])
    assert np.median(shape_blind) > MEDIAN_LIMIT or shape_blind.max() > WORST_LIMIT


def test_recorded_limit_on_the_composite(points):
    """Keep the weak spot visible: the gate does not discriminate on XFlux Ultra.

    If this starts failing, the docstring's statement about the composite is out
    of date and must be rewritten from the new numbers, not deleted.
    """

    rows = points["XFLUX_ULTRA"]
    shape_blind = np.abs([row[3] for row in rows])
    assert np.median(shape_blind) <= MEDIAN_LIMIT and shape_blind.max() <= WORST_LIMIT
    worst = max(rows, key=lambda row: abs(row[2]))
    assert (worst[0], worst[1]) == (1e5, 0.1)
    assert worst[2] > 0.0 > worst[3]
    assert abs(worst[2]) >= abs(worst[3])
