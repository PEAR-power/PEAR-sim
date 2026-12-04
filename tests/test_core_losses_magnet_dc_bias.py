# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""NIGHTLY validation of the DC-bias loss factor on the MagNet steady-state table.

The producer multiplies the zero-bias iGSE loss by a factor read from the
card's ``dc_bias`` curves (``dc_bias_loss_factor``). This file asks whether such
a factor, built from one kind of measurement, predicts another kind — on the
Princeton MagNet steady-state table (CC BY 4.0), which is not in the repository
and is never fetched by a test (see ``tests/test_core_losses_magnet_full.py``
for how to acquire it; without it every test here is skipped, not-run).

Design, not circular: per material, temperature and frequency band (split at
150 kHz), the curve is fitted on the BIASED SINUSOIDS only — one point per
commanded bias level with at least 10 accepted sinusoids: field = their median
measured H_dc, factor = median of measured loss over the zero-bias Steinmetz
prediction. The curve is then applied, through the production function, to the
biased TRIANGLES AND TRAPEZOIDS, which no fit ever saw, at their own measured
H_dc. The gate is the zero-bias one, unchanged: median |error| 20 %, 95th
percentile 60 %.

Measured on revision b07e3558: 382,885 biased non-sinusoidal points of 13
materials, in 140 groups of (material, temperature, commanded level).

* 117 of the 140 groups are inside the gate. From 30 A/m up it is 72 of 92,
  where without the factor it is 5 of 92, and in every one of those 92 the
  factor lowers the median error.
* At 15 A/m the factor is small and so is its benefit: 45 of 48 groups are
  inside (33 without it), and in 7 groups the median error is slightly higher
  with the factor than without (by at most 0.03).
* 23 groups are OUTSIDE the gate and are asserted to be: all nine of 3C92 at
  25, 70 and 90 degC (the material that already fails at zero bias), six of
  ML95S, three of N49 at 90 degC, and 3C95 25 degC / 45 A/m, 78 25 degC /
  30 A/m, N27 90 degC / 60 A/m, N87 25 and 50 degC / 60 A/m.
* Interpolating in TEMPERATURE is weaker than interpolating in the field. With
  only the 25 and 90 degC curves, the 50 and 70 degC data (60 groups) are
  inside the gate in 47; for N49 the interpolated factor is WORSE than no
  factor at 15 and 30 A/m. A card should carry curves at temperatures close to
  the one it is evaluated at; a 65 K gap is not covered by this evidence.

What this does NOT validate, stated because the producer needs it: the
conversion of the simulated B_dc into a field, H_dc = |B_dc|/(mu0*mu_r). The
table gives the measured H_dc of an ungapped toroid and no B_dc, so the factor
is validated as a function of the FIELD only. Nor does it cover fields above
the levels measured (at most 30-75 A/m, depending on the material), nor 3E6
(no biased data) and 3F4 (no zero-bias fit).

The fitted curves and every number above are written, on every run, to
``magnet_dc_bias_validation_summary.json`` next to the artifact.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from pear_sim.analysis.core_losses import dc_bias_loss_factor
from pear_sim.spec.core_loss_cards import DcBias, DcBiasCurve
from tests.test_core_losses_magnet import BAND_SPLIT_HZ, MEDIAN_LIMIT, P95_LIMIT
from tests.test_core_losses_magnet_full import (
    ARTIFACT_ENV,
    MATERIALS,
    SOURCE_REVISION,
    SOURCE_SHA256,
    TEMPERATURES_C,
    _fit_bands,
    _load_table,
    _ShapeFactor,
)

SUMMARY_NAME = "magnet_dc_bias_validation_summary.json"
MIN_CURVE_POINTS = 10  # accepted biased sinusoids behind one point of a curve
MIN_GROUP_POINTS = 100
BANDS = ((0.0, BAND_SPLIT_HZ), (BAND_SPLIT_HZ, np.inf))


def _zero_bias_prediction(table, indices, fits, shape_factor):
    """iGSE with zero-bias coefficients per row (NaN where the band has no fit)."""

    predicted = np.full(indices.size, np.nan)
    for position, index in enumerate(indices):
        frequency = table["frequency_hz"][index]
        fit = fits[0] if frequency < BAND_SPLIT_HZ else fits[1]
        if fit is None:
            continue
        k, alpha, beta = fit
        shape = 1.0
        if table["excitation"][index] > 0:
            shape = shape_factor(
                round(float(table["duty_p"][index]), 6), round(float(table["duty_n"][index]), 6),
                alpha, beta,
            )
        predicted[position] = shape * k * frequency**alpha * table["b_peak_t"][index] ** beta
    return predicted


def _fit_curves(table, group, fits, shape_factor, temperature):
    """Per band: (curve, top commanded level) from the BIASED SINUSOIDS, or None.

    A point per commanded level, lowest first, while the level has at least
    MIN_CURVE_POINTS accepted sinusoids in the band: field = their median
    measured H_dc, factor = median of measured loss over the zero-bias Steinmetz
    prediction. The first level that is too thin ends the curve.
    """

    commanded = table["h_dc_command_a_per_m"]
    curves = []
    for band, (low, high) in enumerate(BANDS):
        in_band = (table["frequency_hz"] >= low) & (table["frequency_hz"] < high)
        field, factor, top = [0.0], [1.0], 0.0
        if fits[band] is not None:
            for level in np.unique(commanded[group & (commanded > 0.0)]):
                rows = np.nonzero(group & in_band & (table["excitation"] == 0) & (commanded == level))[0]
                if rows.size < MIN_CURVE_POINTS:
                    break
                base = _zero_bias_prediction(table, rows, fits, shape_factor)
                field.append(float(np.median(table["h_dc_a_per_m"][rows])))
                factor.append(float(np.median(table["loss_w_per_m3"][rows] / base)))
                top = float(level)
        curves.append(
            (DcBiasCurve(temperature, tuple(field), tuple(factor)), top) if len(field) > 1 else None
        )
    return curves


def _score(table, rows, base, bias_of_band, temperature):
    """Signed errors (with factor, without) of rows a curve covers."""

    with_factor, without = [], []
    for position, index in enumerate(rows):
        band = 0 if table["frequency_hz"][index] < BAND_SPLIT_HZ else 1
        entry = bias_of_band[band]
        if entry is None or not np.isfinite(base[position]):
            continue
        bias, top = entry
        if table["h_dc_command_a_per_m"][index] > top:
            continue
        factor = dc_bias_loss_factor(bias, float(table["h_dc_a_per_m"][index]), temperature)[
            "loss_factor"
        ]
        measured = table["loss_w_per_m3"][index]
        with_factor.append((base[position] * factor - measured) / measured)
        without.append((base[position] - measured) / measured)
    return np.asarray(with_factor), np.asarray(without)


def _stats(with_factor, without):
    return {
        "points": int(with_factor.size),
        "median_abs": float(np.median(np.abs(with_factor))),
        "p95_abs": float(np.quantile(np.abs(with_factor), 0.95)),
        "median_signed": float(np.median(with_factor)),
        "uncorrected_median_abs": float(np.median(np.abs(without))),
        "uncorrected_p95_abs": float(np.quantile(np.abs(without), 0.95)),
    }


@pytest.fixture(scope="module")
def evaluation():
    table = _load_table()
    shape_factor = _ShapeFactor()
    commanded = table["h_dc_command_a_per_m"]
    excitation = table["excitation"]
    curves: dict = {}
    own: dict = {}
    prepared: dict = {}
    for material in MATERIALS:
        of_material = table["material"] == material
        for temperature in TEMPERATURES_C:
            group = of_material & (table["temperature_c"] == temperature)
            fits = _fit_bands(table, group & (commanded == 0.0) & (excitation == 0))
            fitted = _fit_curves(table, group, fits, shape_factor, temperature)
            if all(item is None for item in fitted):
                continue
            key = (material, temperature)
            curves[key] = fitted
            bias_of_band = [
                None if item is None else (DcBias(1.0, (item[0],)), item[1]) for item in fitted
            ]
            for level in np.unique(commanded[group & (commanded > 0.0)]):
                rows = np.nonzero(group & (commanded == level) & (excitation > 0))[0]
                base = _zero_bias_prediction(table, rows, fits, shape_factor)
                prepared[(material, temperature, float(level))] = (rows, base)
                scored = _score(table, rows, base, bias_of_band, temperature)
                if scored[0].size >= MIN_GROUP_POINTS:
                    own[(material, temperature, float(level))] = _stats(*scored)
    # Temperature interpolation: 50 and 70 degC predicted from the 25 and 90 degC curves alone.
    interpolated: dict = {}
    for (material, temperature, level), (rows, base) in prepared.items():
        if temperature not in (50.0, 70.0):
            continue
        cold, hot = curves.get((material, 25.0)), curves.get((material, 90.0))
        if cold is None or hot is None:
            continue
        bias_of_band = [
            None if cold[band] is None or hot[band] is None
            else (DcBias(1.0, (cold[band][0], hot[band][0])), min(cold[band][1], hot[band][1]))
            for band in range(2)
        ]
        scored = _score(table, rows, base, bias_of_band, temperature)
        if scored[0].size >= MIN_GROUP_POINTS:
            interpolated[(material, temperature, level)] = _stats(*scored)
    summary = {
        "schema": "pear-sim/validation-summary/magnet-dc-bias/v1",
        "source_revision": SOURCE_REVISION,
        "source_sha256": SOURCE_SHA256,
        "gate": {"median_abs": MEDIAN_LIMIT, "p95_abs": P95_LIMIT},
        "curves_fitted_on_biased_sinusoids": {
            f"{material}@{temperature:g}C": [
                None if item is None
                else {**item[0].as_dict(), "band": "below 150 kHz" if band == 0 else "150 kHz up"}
                for band, item in enumerate(fitted)
            ]
            for (material, temperature), fitted in curves.items()
        },
        "own_temperature": {f"{m}@{t:g}C@{level:g}A/m": s for (m, t, level), s in own.items()},
        "interpolated_from_25_and_90_degC": {
            f"{m}@{t:g}C@{level:g}A/m": s for (m, t, level), s in interpolated.items()
        },
    }
    target = Path(os.environ[ARTIFACT_ENV]) / SUMMARY_NAME
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return {"curves": curves, "own": own, "interpolated": interpolated}


def _inside(stats) -> bool:
    return stats["median_abs"] <= MEDIAN_LIMIT and stats["p95_abs"] <= P95_LIMIT


BIAS_MATERIALS = {
    "3C90", "3C92", "3C94", "3C95", "77", "78", "79", "ML95S", "N27", "N30", "N49", "N87", "T37",
}
GROUPS = 140
INTERPOLATED_GROUPS = 60
FACTOR_MUST_HELP_FROM_A_PER_M = 30.0
SMALL_FIELD_TOLERANCE = 0.03
# (material, temperature, commanded level) measured outside the gate. Asserted, so
# the docstring stays true; if one starts passing, rewrite the docstring and move it.
OUTSIDE_GATE = {
    *((("3C92", t, level)) for t in (25.0, 70.0, 90.0) for level in (15.0, 30.0, 45.0)),
    ("3C95", 25.0, 45.0), ("78", 25.0, 30.0),
    ("ML95S", 25.0, 75.0), ("ML95S", 50.0, 30.0), ("ML95S", 50.0, 45.0), ("ML95S", 50.0, 75.0),
    ("ML95S", 70.0, 30.0), ("ML95S", 70.0, 45.0),
    ("N27", 90.0, 60.0),
    ("N49", 90.0, 30.0), ("N49", 90.0, 45.0), ("N49", 90.0, 60.0),
    ("N87", 25.0, 60.0), ("N87", 50.0, 60.0),
}
INTERPOLATED_OUTSIDE_GATE = {
    ("3C92", 70.0, 15.0), ("3C92", 70.0, 30.0), ("3C92", 70.0, 45.0), ("3C95", 70.0, 45.0),
    *((("N49", t, level)) for t in (50.0, 70.0) for level in (30.0, 45.0, 60.0, 75.0)),
    ("N87", 50.0, 60.0),
}
INTERPOLATION_WORSE_THAN_NO_FACTOR = {
    ("N49", 50.0, 15.0), ("N49", 50.0, 30.0), ("N49", 70.0, 15.0), ("N49", 70.0, 30.0),
}


def test_the_evaluated_set_is_the_recorded_one(evaluation):
    assert {key[0] for key in evaluation["own"]} == BIAS_MATERIALS
    assert len(evaluation["own"]) == GROUPS
    assert len(evaluation["interpolated"]) == INTERPOLATED_GROUPS


def test_factor_from_sinusoids_predicts_biased_triangles_and_trapezoids(evaluation):
    outside = {key for key, stats in evaluation["own"].items() if not _inside(stats)}
    assert outside == OUTSIDE_GATE


def test_factor_lowers_the_error_wherever_the_bias_matters(evaluation):
    for key, stats in evaluation["own"].items():
        if key[2] >= FACTOR_MUST_HELP_FROM_A_PER_M:
            assert stats["median_abs"] < stats["uncorrected_median_abs"], (key, stats)
        else:
            assert stats["median_abs"] < stats["uncorrected_median_abs"] + SMALL_FIELD_TOLERANCE, (
                key, stats,
            )


def test_without_the_factor_the_gate_fails_from_30_a_per_m(evaluation):
    """The comparison the factor is judged against must itself be able to fail."""

    relevant = [s for key, s in evaluation["own"].items() if key[2] >= FACTOR_MUST_HELP_FROM_A_PER_M]
    uncorrected_inside = sum(
        1 for s in relevant
        if s["uncorrected_median_abs"] <= MEDIAN_LIMIT and s["uncorrected_p95_abs"] <= P95_LIMIT
    )
    assert (len(relevant), uncorrected_inside, sum(1 for s in relevant if _inside(s))) == (92, 5, 72)


def test_recorded_limit_of_temperature_interpolation(evaluation):
    """A 65 K gap between curves: weaker, and for N49 worse than no factor."""

    interpolated = evaluation["interpolated"]
    outside = {key for key, stats in interpolated.items() if not _inside(stats)}
    assert outside == INTERPOLATED_OUTSIDE_GATE
    for key in INTERPOLATION_WORSE_THAN_NO_FACTOR:
        assert interpolated[key]["median_abs"] > interpolated[key]["uncorrected_median_abs"], key
