# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""NIGHTLY validation of the iGSE producer on the whole MagNet steady-state table.

``tests/test_core_losses_magnet.py`` runs in every pull request on a vendored
N87 subset. This file repeats that design on all 15 ferrites and four
temperatures of the Princeton MagNet steady-state release (724,913 accepted
measurements, CC BY 4.0), and then measures what the declared omission of DC
bias costs. The table is NOT in the repository and is never fetched by a test:

    uv run --with pyarrow python scripts/fetch_magnet_validation_data.py --out <dir>
    PEAR_SIM_VALIDATION_ARTIFACTS=<dir> uv run pytest tests/test_core_losses_magnet_full.py

Without the artifact every test here is skipped (not-run), which is never a pass.

Design, the same as in the pull-request test and not circular: per material and
temperature, Steinmetz k, alpha, beta are fitted by least squares in log space on
the ZERO-BIAS SINUSOIDS only, in two bands split at 150 kHz, a band needing at
least 30 points. Triangles and trapezoids, which the fit never saw, are then
predicted through the production function ``igse_volumetric_loss``. The gate is
the pull-request one, unchanged: median |error| 20 %, 95th percentile 60 %.

PART 1, zero bias — measured on revision b07e3558 (60 material-temperature groups):

* 45 groups pass on triangles and on trapezoids, and in each of them iGSE has a
  lower median and a lower 95th percentile than the shape-blind Steinmetz answer.
* 7 groups are OUTSIDE the gate and are asserted to be, so the statement cannot
  rot: 3C92 at 25, 70 and 90 degC (median 23-47 %, iGSE systematically low, and
  on triangles not better than the shape-blind answer — the measured triangles
  of this material lie well above its own sinusoids, cause not identified here);
  N49 at 50, 70 and 90 degC and ML95S at 70 degC (median 9-15 %, but the 95th
  percentile on triangles is 61-68 %).
* 8 groups are not-run: 3F4 at every temperature, 79 at 50, 70, 90 degC and
  ML95S at 90 degC have fewer than 30 accepted zero-bias sinusoids in either
  band. ML95S has no fit below 150 kHz at any temperature; its points there are
  not evaluated. Nothing here is evidence about 3F4.
* The gate is not equally sharp everywhere: on triangles it rejects the
  shape-blind answer in 48 of the 52 fitted groups; the four where it does not
  (79, ML95S and N49 at 25 degC, T37 at 90 degC) are asserted as such.

PART 2, DC bias — a CHARACTERIZATION of a declared omission, not a validation.
The coefficients stay the zero-bias ones and no ``dc_bias`` curves are used: this
is what a card WITHOUT curves gives (the factor that curves add is validated in
``tests/test_core_losses_magnet_dc_bias.py``).
Measured on 403,056 biased triangles and trapezoids of 13 materials (3E6 was
measured at zero bias only, 3F4 has no fit): the prediction falls below the
measurement as the bias field grows. Median signed error per material and
temperature, by commanded bias: 15 A/m -47 % to +3 % (33 of 48 groups still
inside the gate); 30 A/m -64 % to -14 % (5 of 43 inside); 45 A/m -71 % to
-23 %; 60 A/m -77 % to -40 %; 75 A/m -85 % to -52 %; 90 A/m -79 % (one group).
From 45 A/m up no group is inside the gate. The tests assert exactly that, so
nobody can read the zero-bias evidence as covering a biased inductor — which
is what the choke of a DC-DC converter is.

The numbers behind these statements are written, on every run, to
``magnet_igse_validation_summary.json`` next to the artifact.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from pear_sim.analysis.core_losses import igse_volumetric_loss
from tests.test_core_losses_magnet import (
    BAND_SPLIT_HZ,
    MEDIAN_LIMIT,
    P95_LIMIT,
    _corners,
)

ARTIFACT_ENV = "PEAR_SIM_VALIDATION_ARTIFACTS"
TABLE_NAME = "magnet_steady_state_scalar.npz"
RECORD_NAME = "magnet_steady_state_scalar.json"
SUMMARY_NAME = "magnet_igse_validation_summary.json"
SOURCE_REVISION = "b07e355860adaa8ed7ac91c39a5179817836e9e9"
SOURCE_SHA256 = "549d7d5010f86596327b209aebb6c33501384a4e40f69aac6ed11350e446a839"
ACCEPTED_ROWS = 724913
MIN_FIT_POINTS = 30
MIN_GROUP_POINTS = 300
MIN_BIAS_POINTS = 100
TEMPERATURES_C = (25.0, 50.0, 70.0, 90.0)
MATERIALS = (
    "3C90", "3C92", "3C94", "3C95", "3E6", "3F4", "77", "78", "79", "ML95S",
    "N27", "N30", "N49", "N87", "T37",
)
SHAPES = {"triangle": 1, "trapezoid": 2}
# Groups without enough accepted zero-bias sinusoids to fit any band.
NOT_FITTED = {
    ("3F4", 25.0), ("3F4", 50.0), ("3F4", 70.0), ("3F4", 90.0),
    ("79", 50.0), ("79", 70.0), ("79", 90.0),
    ("ML95S", 90.0),
}
# Groups measured outside the gate. Asserted, so the docstring stays true.
OUTSIDE_GATE = {
    ("3C92", 25.0), ("3C92", 70.0), ("3C92", 90.0),
    ("ML95S", 70.0),
    ("N49", 50.0), ("N49", 70.0), ("N49", 90.0),
}
# Fitted groups where the gate does NOT reject the shape-blind answer on triangles.
GATE_DOES_NOT_DISCRIMINATE = {("79", 25.0), ("ML95S", 25.0), ("N49", 25.0), ("T37", 90.0)}
# Set from the measurement (module docstring), with the margin the numbers leave.
BIAS_GATE_FAILS_FROM_A_PER_M = 45.0
BIAS_UNDER_PREDICTED_FROM_A_PER_M = 30.0
BIAS_UNDER_PREDICTION_AT_LEAST = 0.10
BIAS_MATERIALS = 13
HOMOGENEITY_RTOL = 1e-9


def _load_table():
    directory = os.environ.get(ARTIFACT_ENV)
    if not directory:
        pytest.skip(f"not-run: {ARTIFACT_ENV} is not set (see the module docstring)")
    table_path = Path(directory) / TABLE_NAME
    record_path = Path(directory) / RECORD_NAME
    if not table_path.is_file() or not record_path.is_file():
        pytest.skip(f"not-run: {TABLE_NAME} or {RECORD_NAME} is absent from {directory}")
    record = json.loads(record_path.read_text())
    # A table from another revision is a different measurement set: refuse, do not skip.
    assert record["source"]["revision"] == SOURCE_REVISION
    assert record["source"]["sha256"] == SOURCE_SHA256
    with np.load(table_path, allow_pickle=False) as archive:
        table = {name: archive[name] for name in archive.files}
    assert table["loss_w_per_m3"].size == ACCEPTED_ROWS == record["rows"]
    return table


class _ShapeFactor:
    """iGSE loss of the unit waveform (1 Hz, 1 T peak, k = 1) from the production function.

    iGSE is homogeneous: the loss of a waveform of frequency f and peak B is
    k * f**alpha * B**beta times the loss of the same shape at 1 Hz and 1 T.
    ``test_scaling_shortcut_equals_the_production_function`` checks that against
    direct calls, so the shortcut is a speed-up and not a second implementation.
    """

    def __init__(self):
        self._cache: dict[tuple[float, float, float, float], float] = {}

    def __call__(self, duty_p: float, duty_n: float, alpha: float, beta: float) -> float:
        key = (duty_p, duty_n, alpha, beta)
        if key not in self._cache:
            fractions, flux = _corners(duty_p, duty_n, 1.0)
            self._cache[key] = igse_volumetric_loss(
                np.asarray(fractions), np.asarray(flux), k=1.0, alpha=alpha, beta=beta
            )["volumetric_loss_w_per_m3"]
        return self._cache[key]


def _fit_bands(table, rows):
    """(k, alpha, beta) per band from the sinusoids in ``rows``; None where too few."""

    fits = []
    for low, high in ((0.0, BAND_SPLIT_HZ), (BAND_SPLIT_HZ, np.inf)):
        band = rows & (table["frequency_hz"] >= low) & (table["frequency_hz"] < high)
        if band.sum() < MIN_FIT_POINTS:
            fits.append(None)
            continue
        design = np.column_stack(
            [np.ones(band.sum()), np.log(table["frequency_hz"][band]),
             np.log(table["b_peak_t"][band])]
        )
        coefficients, *_ = np.linalg.lstsq(
            design, np.log(table["loss_w_per_m3"][band]), rcond=None
        )
        fits.append((float(np.exp(coefficients[0])), float(coefficients[1]),
                     float(coefficients[2])))
    return fits


def _signed_errors(table, indices, fits, factor):
    """Signed relative errors (iGSE, shape-blind) of the rows a fitted band covers."""

    igse, blind = [], []
    for index in indices:
        frequency = table["frequency_hz"][index]
        fit = fits[0] if frequency < BAND_SPLIT_HZ else fits[1]
        if fit is None:
            continue
        k, alpha, beta = fit
        steinmetz = k * frequency**alpha * table["b_peak_t"][index] ** beta
        duty_p = round(float(table["duty_p"][index]), 6)
        duty_n = round(float(table["duty_n"][index]), 6)
        measured = table["loss_w_per_m3"][index]
        igse.append((factor(duty_p, duty_n, alpha, beta) * steinmetz - measured) / measured)
        blind.append((steinmetz - measured) / measured)
    return np.asarray(igse), np.asarray(blind)


def _statistics(igse, blind):
    return {
        "points": int(igse.size),
        "igse_median_abs": float(np.median(np.abs(igse))),
        "igse_p95_abs": float(np.quantile(np.abs(igse), 0.95)),
        "igse_median_signed": float(np.median(igse)),
        "shape_blind_median_abs": float(np.median(np.abs(blind))),
        "shape_blind_p95_abs": float(np.quantile(np.abs(blind), 0.95)),
    }


@pytest.fixture(scope="module")
def table():
    return _load_table()


@pytest.fixture(scope="module")
def evaluation(table):
    """zero_bias[(material, temperature)][shape] and bias[(material, temperature)][level]."""

    factor = _ShapeFactor()
    excitation = table["excitation"]
    commanded = table["h_dc_command_a_per_m"]
    zero_bias: dict = {}
    bias: dict = {}
    for material in MATERIALS:
        of_material = table["material"] == material
        for temperature in TEMPERATURES_C:
            group = of_material & (table["temperature_c"] == temperature)
            fits = _fit_bands(table, group & (commanded == 0.0) & (excitation == 0))
            key = (material, temperature)
            if all(fit is None for fit in fits):
                zero_bias[key] = None
                continue
            zero_bias[key] = {}
            for shape, code in SHAPES.items():
                rows = np.nonzero(group & (commanded == 0.0) & (excitation == code))[0]
                zero_bias[key][shape] = _statistics(*_signed_errors(table, rows, fits, factor))
            for level in np.unique(commanded[group]):
                rows = np.nonzero(group & (commanded == level) & (excitation > 0))[0]
                igse, blind = _signed_errors(table, rows, fits, factor)
                if level > 0.0 and igse.size >= MIN_BIAS_POINTS:
                    bias.setdefault(key, {})[float(level)] = _statistics(igse, blind)
    summary = {
        "schema": "pear-sim/validation-summary/magnet-igse/v1",
        "source_revision": SOURCE_REVISION,
        "source_sha256": SOURCE_SHA256,
        "gate": {"median_abs": MEDIAN_LIMIT, "p95_abs": P95_LIMIT},
        "zero_bias": {
            f"{material}@{temperature:g}C": value
            for (material, temperature), value in zero_bias.items()
        },
        "dc_bias_with_zero_bias_coefficients": {
            f"{material}@{temperature:g}C": {f"{level:g}": stats for level, stats in levels.items()}
            for (material, temperature), levels in bias.items()
        },
    }
    target = Path(os.environ[ARTIFACT_ENV]) / SUMMARY_NAME
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return {"zero_bias": zero_bias, "bias": bias}


def _inside_gate(stats) -> bool:
    return stats["igse_median_abs"] <= MEDIAN_LIMIT and stats["igse_p95_abs"] <= P95_LIMIT


def test_scaling_shortcut_equals_the_production_function(table):
    """Direct calls with the real frequency and peak, on rows spread over the table."""

    factor = _ShapeFactor()
    candidates = np.nonzero(table["excitation"] > 0)[0]
    for index in candidates[:: candidates.size // 200]:
        frequency, peak = table["frequency_hz"][index], table["b_peak_t"][index]
        duty_p, duty_n = float(table["duty_p"][index]), float(table["duty_n"][index])
        k, alpha, beta = 2.0, 1.4, 2.6
        fractions, flux = _corners(duty_p, duty_n, peak)
        direct = igse_volumetric_loss(
            np.asarray(fractions) / frequency, np.asarray(flux), k=k, alpha=alpha, beta=beta
        )["volumetric_loss_w_per_m3"]
        scaled = factor(duty_p, duty_n, alpha, beta) * k * frequency**alpha * peak**beta
        assert scaled == pytest.approx(direct, rel=HOMOGENEITY_RTOL)


def test_every_group_is_classified(evaluation):
    zero_bias = evaluation["zero_bias"]
    assert set(zero_bias) == {(m, t) for m in MATERIALS for t in TEMPERATURES_C}
    assert {key for key, value in zero_bias.items() if value is None} == NOT_FITTED
    for key, value in zero_bias.items():
        if value is not None:
            for shape in SHAPES:
                assert value[shape]["points"] >= MIN_GROUP_POINTS, (key, shape)


def test_igse_predicts_measured_nonsinusoidal_loss_at_zero_bias(evaluation):
    failures = []
    for key, value in evaluation["zero_bias"].items():
        if value is None or key in OUTSIDE_GATE:
            continue
        for shape in SHAPES:
            if not _inside_gate(value[shape]):
                failures.append((key, shape, value[shape]))
    assert not failures, failures


def test_igse_beats_shape_blind_steinmetz_at_zero_bias(evaluation):
    failures = []
    for key, value in evaluation["zero_bias"].items():
        if value is None or key in OUTSIDE_GATE:
            continue
        for shape in SHAPES:
            stats = value[shape]
            if not (
                stats["igse_median_abs"] < stats["shape_blind_median_abs"]
                and stats["igse_p95_abs"] < stats["shape_blind_p95_abs"]
            ):
                failures.append((key, shape, stats))
    assert not failures, failures


def test_gate_rejects_the_shape_blind_answer_on_triangles(evaluation):
    """The gate must be able to fail: the shape-blind answer does, bar four recorded groups."""

    passes = set()
    for key, value in evaluation["zero_bias"].items():
        if value is None:
            continue
        stats = value["triangle"]
        if (
            stats["shape_blind_median_abs"] <= MEDIAN_LIMIT
            and stats["shape_blind_p95_abs"] <= P95_LIMIT
        ):
            passes.add(key)
    assert passes == GATE_DOES_NOT_DISCRIMINATE


def test_recorded_groups_outside_the_gate(evaluation):
    """Keep the failures visible. If one starts passing, rewrite the docstring from
    the new numbers and move the group; do not delete this test."""

    for key in OUTSIDE_GATE:
        value = evaluation["zero_bias"][key]
        assert not all(_inside_gate(value[shape]) for shape in SHAPES), key
    for temperature in (25.0, 70.0, 90.0):
        stats = evaluation["zero_bias"][("3C92", temperature)]["triangle"]
        assert stats["igse_median_signed"] < -MEDIAN_LIMIT
        assert stats["igse_median_abs"] > stats["shape_blind_median_abs"]


def test_dc_bias_is_under_predicted_and_fails_the_gate(evaluation):
    """The declared omission, measured: zero-bias coefficients under a bias field."""

    bias = evaluation["bias"]
    assert len({material for material, _ in bias}) == BIAS_MATERIALS
    under_predicted = gate_failed = 0
    for key, levels in bias.items():
        for level, stats in levels.items():
            if level >= BIAS_UNDER_PREDICTED_FROM_A_PER_M:
                under_predicted += 1
                assert stats["igse_median_signed"] < -BIAS_UNDER_PREDICTION_AT_LEAST, (
                    key, level, stats,
                )
            if level >= BIAS_GATE_FAILS_FROM_A_PER_M:
                gate_failed += 1
                assert not _inside_gate(stats), (key, level, stats)
    assert under_predicted >= 90 and gate_failed >= 50


def test_under_prediction_grows_with_the_bias_field(evaluation):
    """Lowest against highest commanded level of each group.

    Not level by level: the top level of a group holds few points, taken at low
    flux density only, and four groups are not monotonic there.
    """

    compared = 0
    for key, levels in evaluation["bias"].items():
        ordered = [levels[level]["igse_median_signed"] for level in sorted(levels)]
        if len(ordered) >= 2:
            compared += 1
            assert ordered[-1] < ordered[0], (key, ordered)
    assert compared >= 40
