# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""DC-bias factor of the core-loss estimate: card rules, interpolation, producer.

Verification only: these tests check that the producer does what the card says
(a hand calculation by another route). Whether a factor fitted on one kind of
measurement predicts another is the nightly
``tests/test_core_losses_magnet_dc_bias.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from pear_sim.analysis.core_losses import CoreLossError, dc_bias_loss_factor
from pear_sim.core.solver import HybridSimulator
from pear_sim.errors import ModelError
from pear_sim.run.io import write_result
from pear_sim.spec.core_loss_cards import DcBias, DcBiasCurve
from pear_sim.spec.model import load_model

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "buck_core_losses_n87_dc_bias.yaml"
PLAIN_EXAMPLE = ROOT / "examples" / "buck_core_losses_n87.yaml"
MU0 = 4.0e-7 * math.pi

COLD = DcBiasCurve(25.0, (0.0, 10.0, 30.0), (1.0, 1.2, 2.0))
HOT = DcBiasCurve(85.0, (0.0, 20.0), (1.0, 1.4))
BIAS = DcBias(2000.0, (COLD, HOT))


def test_factor_is_linear_in_the_field_along_a_curve():
    result = dc_bias_loss_factor(BIAS, 20.0, 25.0)
    assert result["loss_factor"] == pytest.approx(1.6)
    assert result["curve_temperatures_c"] == [25.0]
    assert not result["field_beyond_curve"] and not result["temperature_outside_curves"]
    assert dc_bias_loss_factor(BIAS, 0.0, 25.0)["loss_factor"] == 1.0


def test_factor_is_linear_in_temperature_between_two_curves():
    # At 10 A/m: 1.2 cold, 1.2 hot (half way to 1.4); at 55 degC half way between the curves.
    result = dc_bias_loss_factor(BIAS, 20.0, 55.0)
    assert result["loss_factor"] == pytest.approx(0.5 * 1.6 + 0.5 * 1.4)
    assert result["curve_temperatures_c"] == [25.0, 85.0]
    assert not result["temperature_outside_curves"]


def test_nothing_is_extrapolated_in_the_field():
    result = dc_bias_loss_factor(BIAS, 45.0, 25.0)
    assert result["loss_factor"] == pytest.approx(2.0)
    assert result["field_beyond_curve"]
    # Between curves, one of them being exhausted is enough to say so.
    assert dc_bias_loss_factor(BIAS, 25.0, 55.0)["field_beyond_curve"]


@pytest.mark.parametrize(("temperature", "curve", "factor"), [(0.0, 25.0, 1.2), (120.0, 85.0, 1.2)])
def test_outside_the_curve_temperatures_the_nearest_curve_is_used_and_reported(
    temperature, curve, factor
):
    result = dc_bias_loss_factor(BIAS, 10.0, temperature)
    assert result["loss_factor"] == pytest.approx(factor)
    assert result["curve_temperatures_c"] == [curve]
    assert result["temperature_outside_curves"]


def test_a_single_curve_is_only_exact_at_its_own_temperature():
    single = DcBias(2000.0, (COLD,))
    assert not dc_bias_loss_factor(single, 10.0, 25.0)["temperature_outside_curves"]
    assert dc_bias_loss_factor(single, 10.0, 40.0)["temperature_outside_curves"]


@pytest.mark.parametrize("field", [-1.0, math.nan, math.inf])
def test_a_field_that_is_not_a_field_is_refused(field):
    with pytest.raises(CoreLossError):
        dc_bias_loss_factor(BIAS, field, 25.0)


# ---------------------------------------------------------------- loader


def _document() -> dict:
    return yaml.safe_load(EXAMPLE.read_text())


def _load(tmp_path: Path, document: dict):
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return load_model(path)


def _bias(document: dict) -> dict:
    return document["core_losses"]["materials"]["n87"]["steinmetz_ranges"][0]["dc_bias"]


def test_example_loads_with_curves(tmp_path):
    model = _load(tmp_path, _document())
    bias = model.core_losses.materials["n87"].ranges[0].dc_bias
    assert bias.relative_permeability == 2200.0
    assert [curve.temperature_c for curve in bias.curves] == [25.0, 50.0, 70.0, 90.0]


# "dc_bias" as the message: the JSON Schema refuses these before the loader's own check.
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.pop("relative_permeability"), "relative_permeability"),
        (lambda b: b.update(relative_permeability=0.5), "dc_bias"),
        (lambda b: b.update(curves=[]), "dc_bias"),
        (lambda b: b.update(extra=1), "unknown"),
        (lambda b: b["curves"][0].update(h_dc_a_per_m=[1.0, 15.0, 30.0]), "start at"),
        (lambda b: b["curves"][0].update(loss_factor=[1.1, 1.3, 1.9]), "start at"),
        (lambda b: b["curves"][0].update(h_dc_a_per_m=[0, 30.0, 15.0]), "increase strictly"),
        (lambda b: b["curves"][0].update(loss_factor=[1.0, -1.0, 2.0]), "dc_bias"),
        (lambda b: b["curves"][0].update(loss_factor=[1.0, 1.3]), "differ in length"),
        (lambda b: b["curves"][0].update(loss_factor=[1.0, 1.3, float("nan")]), "finite"),
        (lambda b: b["curves"][1].update(temperature_c=25), "increasing temperature"),
        (lambda b: b["curves"][0].update(h_dc_a_per_m=[0]), "dc_bias"),
    ],
)
def test_loader_refuses_a_broken_curve(tmp_path, change, message):
    document = _document()
    change(_bias(document))
    with pytest.raises(ModelError, match=message):
        _load(tmp_path, document)


# ---------------------------------------------------------------- end to end


def _run(tmp_path: Path, document: dict) -> dict:
    out = tmp_path / "run"
    write_result(HybridSimulator(_load(tmp_path, document)).simulate(), out)
    return json.loads((out / "core-losses.json").read_text())


@pytest.fixture(scope="module")
def example_record(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("dc_bias"), _document())["inductors"][0]


def test_loss_is_the_zero_bias_loss_times_the_card_factor(example_record):
    """The factor recomputed by hand from the recorded B_dc and the card."""

    record = example_record
    bias = record["dc_bias"]
    assert bias["status"] == "applied"
    field = abs(record["flux_density"]["b_dc_t"]) / (MU0 * 2200.0)
    assert bias["h_dc_a_per_m"] == pytest.approx(field, rel=1e-12)
    curve = record["steinmetz_range"]["dc_bias"]["curves"][0]
    assert curve["temperature_c"] == 25.0
    factor = float(np.interp(field, curve["h_dc_a_per_m"], curve["loss_factor"]))
    assert 1.3 < factor < 1.95  # between the 15 and 30 A/m points of the card
    assert bias["loss_factor"] == pytest.approx(factor, rel=1e-12)
    assert record["volumetric_loss_w_per_m3"] == pytest.approx(
        bias["volumetric_loss_zero_bias_w_per_m3"] * factor, rel=1e-12
    )
    assert record["flags"] == []


def test_zero_bias_part_equals_the_run_without_curves(tmp_path, example_record):
    document = _document()
    for item in document["core_losses"]["materials"]["n87"]["steinmetz_ranges"]:
        del item["dc_bias"]
    record = _run(tmp_path, document)["inductors"][0]
    assert record["dc_bias"] == {"status": "not_modelled"}
    assert "dc_bias" not in record["steinmetz_range"]
    assert [flag["code"] for flag in record["flags"]] == ["DC_BIAS_NOT_MODELLED"]
    assert record["volumetric_loss_w_per_m3"] == pytest.approx(
        example_record["dc_bias"]["volumetric_loss_zero_bias_w_per_m3"], rel=1e-12
    )


def test_a_field_beyond_the_curve_is_held_and_flagged(tmp_path):
    document = _document()
    # A quarter of the core area: four times the flux density and the bias field.
    document["core_losses"]["inductors"]["l1"]["effective_area_m2"] = 6.25e-5
    artifact = _run(tmp_path, document)
    record = artifact["inductors"][0]
    assert record["dc_bias"]["h_dc_a_per_m"] > 80.0
    assert record["dc_bias"]["loss_factor"] == pytest.approx(1.949)
    assert [flag["code"] for flag in record["flags"]] == ["DC_BIAS_FIELD_BEYOND_CURVE"]
    assert "DC_BIAS_FIELD_BEYOND_CURVE" in [item["code"] for item in artifact["warnings"]]


def test_a_temperature_outside_the_curves_is_flagged(tmp_path):
    document = _document()
    _bias(document)["curves"] = _bias(document)["curves"][1:]  # 50, 70, 90 degC; run at 25
    record = _run(tmp_path, document)["inductors"][0]
    assert record["dc_bias"]["curve_temperatures_c"] == [50.0]
    assert [flag["code"] for flag in record["flags"]] == ["DC_BIAS_TEMPERATURE_OUTSIDE_CURVES"]


def test_an_unbiased_core_without_curves_raises_no_flag(tmp_path):
    """The flag is about DC in the core, not about the card lacking curves."""

    from pear_sim.analysis.core_losses import _estimate_inductor

    model = load_model(PLAIN_EXAMPLE)
    (binding,) = model.core_losses.bindings
    (card,) = model.core_losses.materials.values()
    time = np.linspace(0.0, 1e-5, 201)
    current = 1.0 * np.sin(2.0 * math.pi * 1e5 * time)
    record = _estimate_inductor(
        binding, card, 47e-6, time, current, period=1e-5, temperature_c=100.0
    )
    assert record["status"] == "estimated"
    assert record["flags"] == []
