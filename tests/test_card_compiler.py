# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""Device-card compiler: declared datasheet evidence -> ``device_cards`` entry.

Every numeric check compares against a closed form of the synthetic evidence
(a linear v_on(i), a known Foster network), never against another compiler run.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from pear_sim.analysis.losses_thermal import build_losses_thermal_observation
from pear_sim.api.cli import main
from pear_sim.core.solver import HybridSimulator
from pear_sim.devices import (
    CardEvidenceError,
    compile_device_card,
    fit_foster,
    write_card_bundle,
)
from pear_sim.run.contracts import canonical_json_bytes
from pear_sim.spec.model import load_model

ROOT = Path(__file__).parents[1]
LOSS_BUCK = ROOT / "examples" / "buck_with_loss_cards.yaml"
SRC = {"source": "Synthetic datasheet (closed-form test evidence)"}
FOSTER = [(0.05, 2e-5), (0.15, 5e-4), (0.2, 4e-3), (0.25, 3e-2)]


def _zth(t: np.ndarray, stages=FOSTER) -> np.ndarray:
    return sum(r * (1.0 - np.exp(-t / tau)) for r, tau in stages)


def _evidence() -> dict:
    i = np.linspace(0.0, 60.0, 121)
    t = np.logspace(-5.5, -0.5, 80)
    return {
        "schema": "pear-sim/device-evidence/v0.1",
        "card_id": "syn_switch",
        "kind": "switch",
        "provenance": SRC,
        "validity": {"tj_min_c": 25, "tj_max_c": 150, "current_max_a": 60},
        "conduction": {
            "current_axis_a": [0, 10, 20, 40, 60],
            "curves": [
                {"tj_c": 25, "origin": "vector_digitized", "provenance": {**SRC, "page": 3},
                 "points_v_a": [[0.04 * x, x] for x in i]},
                {"tj_c": 150, "origin": "vector_digitized", "provenance": {**SRC, "page": 3},
                 "points_v_a": [[0.07 * x, x] for x in i]},
            ],
        },
        "switching": {
            "test_voltage_v": 400,
            "test_temperature_c": 150,
            "current_axis_a": [0, 10, 20, 40],
            "curves": {
                "e_on": {"origin": "vector_digitized", "provenance": SRC,
                         "points_a_j": [[x, 1e-5 * x + 1e-7 * x * x] for x in i]},
                "e_off": {"origin": "vector_digitized", "provenance": SRC,
                          "points_a_j": [[x, 5e-6 * x] for x in i]},
            },
        },
        "thermal": {
            "stages": 4,
            "provenance": {**SRC, "figure": "Zth"},
            "zth_curve": {"origin": "vector_digitized",
                          "points_s_k_per_w": [[float(a), float(b)] for a, b in zip(t, _zth(t))]},
        },
        "checks": [
            {"id": "ron25", "quantity": "v_on", "tj_c": 25, "current_a": 20, "value": 0.8,
             "provenance": SRC},
            {"id": "eon", "quantity": "e_on", "tj_c": 150, "current_a": 20,
             "value": 1e-5 * 20 + 1e-7 * 400, "provenance": SRC},
            {"id": "rth", "quantity": "rth_jc", "value": 0.65, "tolerance": 0.02, "provenance": SRC},
            {"id": "foster", "quantity": "foster_reference", "tolerance": 0.02, "provenance": SRC,
             "foster_stages": [{"resistance_k_per_w": r, "time_constant_s": tau} for r, tau in FOSTER]},
        ],
    }


def test_compiles_closed_form_tables_and_passes_checks() -> None:
    result = compile_device_card(_evidence())
    card, build = result["card"], result["build"]
    cond = card["conduction"]
    assert cond["temperature_axis_c"] == [25.0, 150.0]
    for i, v25, v150 in zip(cond["current_axis_a"], *cond["voltage_table_v"]):
        assert v25 == pytest.approx(0.04 * i, abs=1e-9)
        assert v150 == pytest.approx(0.07 * i, abs=1e-9)
    sw = card["switching"]
    for i, e in zip(sw["current_axis_a"], sw["e_on_j"]):
        assert e == pytest.approx(1e-5 * i + 1e-7 * i * i, rel=1e-6, abs=1e-12)
    assert {c["id"]: c["status"] for c in build["checks"]} == {
        "ron25": "pass", "eon": "pass", "rth": "pass", "foster": "pass"}
    assert build["confidence"] == {"conduction": "high", "switching": "high",
                                   "thermal": "high", "overall": "high"}
    assert build["warnings"] == []


def test_foster_fit_recovers_a_known_network() -> None:
    t = np.logspace(-5.5, -0.5, 80)
    fit = fit_foster(t, _zth(t), 4, rth=0.65)
    assert fit["max_rel_error"] < 1e-3
    r = sum(s["resistance_k_per_w"] for s in fit["stages"])
    assert r == pytest.approx(0.65, rel=1e-3)
    taus = sorted(s["time_constant_s"] for s in fit["stages"])
    for got, want in zip(taus, sorted(tau for _, tau in FOSTER)):
        assert got == pytest.approx(want, rel=0.05)


def test_declared_foster_is_passed_through() -> None:
    ev = _evidence()
    ev["thermal"] = {"provenance": SRC, "foster_stages": [
        {"resistance_k_per_w": r, "time_constant_s": tau} for r, tau in FOSTER]}
    card = compile_device_card(ev)["card"]
    assert card["thermal"]["foster_stages"] == [
        {"resistance_k_per_w": r, "time_constant_s": tau} for r, tau in FOSTER]


def test_compilation_is_deterministic() -> None:
    a = compile_device_card(_evidence())
    b = compile_device_card(copy.deepcopy(_evidence()))
    assert canonical_json_bytes(a) == canonical_json_bytes(b)


def test_blend_is_explicit_and_lowers_confidence() -> None:
    ev = _evidence()
    ev["conduction"]["blends"] = [{"tj_c": 100, "between_c": [25, 150], "weight": 0.6,
                                   "basis": "RDS(on) table"}]
    result = compile_device_card(ev)
    cond = result["card"]["conduction"]
    assert cond["temperature_axis_c"] == [25.0, 100.0, 150.0]
    assert cond["voltage_table_v"][1][2] == pytest.approx(20 * (0.4 * 0.04 + 0.6 * 0.07))
    assert result["build"]["blocks"]["conduction"]["blends"][0]["weight"] == 0.6
    assert result["build"]["confidence"]["conduction"] == "medium"


def test_failing_check_is_reported_not_hidden() -> None:
    ev = _evidence()
    ev["checks"][0]["value"] = 0.6  # datasheet table disagrees with its own curve by +33 %
    build = compile_device_card(ev)["build"]
    check = next(c for c in build["checks"] if c["id"] == "ron25")
    assert check["status"] == "fail"
    assert check["rel_error"] == pytest.approx(0.8 / 0.6 - 1.0)
    assert build["confidence"]["conduction"] == "low"
    assert build["confidence"]["overall"] == "low"
    assert any("ron25" in w for w in build["warnings"])


def test_check_off_the_card_axis_is_not_evaluated() -> None:
    ev = _evidence()
    ev["checks"][0]["tj_c"] = 75
    check = compile_device_card(ev)["build"]["checks"][0]
    assert check["status"] == "not_evaluated"


def test_non_monotone_curve_is_repaired_and_counted() -> None:
    ev = _evidence()
    pts = ev["conduction"]["curves"][0]["points_v_a"]
    pts[50][0] = pts[49][0] - 0.05  # one digitizing glitch
    build = compile_device_card(ev)["build"]
    assert build["blocks"]["conduction"]["monotone_repairs"] == 1
    assert build["confidence"]["conduction"] == "medium"
    assert any("running maximum" in w for w in build["warnings"])


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda e: e.update(schema="pear-sim/device-evidence/v9"), "schema"),
        (lambda e: e.update(extra=1), "unknown field"),
        (lambda e: e["conduction"].update(current_axis_a=[0, 10, 80]), "outside the curve range"),
        (lambda e: e["switching"].update(current_axis_a=[0, 10, 61]), "outside the curve range"),
        (lambda e: e["thermal"].update(foster_stages=[]), "exactly one of"),
        (lambda e: e["conduction"].update(blends=[{"tj_c": 90, "between_c": [25, 150],
                                                   "weight": 1.2, "basis": "x"}]), "weight"),
        (lambda e: e["conduction"]["curves"][0].update(origin="guess"), "origin"),
        (lambda e: e["conduction"]["curves"][0].pop("provenance"), "provenance"),
        (lambda e: e["conduction"]["curves"][0]["points_v_a"].append([math.nan, 1.0]), "finite"),
        (lambda e: e["checks"][0].update(quantity="vth"), "quantity"),
        (lambda e: e.update(kind="diode"), "unknown field"),  # diode evidence cannot carry e_on
    ],
)
def test_invalid_evidence_fails_closed(mutate, match) -> None:
    ev = _evidence()
    mutate(ev)
    with pytest.raises(CardEvidenceError, match=match):
        compile_device_card(ev)


def test_compiled_card_runs_in_a_loss_analysis(tmp_path: Path) -> None:
    result = compile_device_card(_evidence())
    document = yaml.safe_load(LOSS_BUCK.read_text())
    document["device_cards"]["syn_switch"] = result["card"]
    document["loss_analysis"]["devices"]["q1"]["card"] = "syn_switch"
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    observation = build_losses_thermal_observation(HybridSimulator(load_model(path)).simulate())
    q1 = next(d for d in observation["devices"] if d["component_id"] == "q1")
    assert q1["conduction"]["extrapolated_lookups"] == 0
    assert q1["conduction"]["mean_power_w"] > 0.0


def test_cli_writes_bundle_and_refuses_to_overwrite(tmp_path: Path, capsys) -> None:
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps(_evidence()), encoding="utf-8")
    out = tmp_path / "card"
    assert main(["card", "build", str(evidence), "--out", str(out), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["confidence"]["overall"] == "high"
    written = yaml.safe_load((out / "card.yaml").read_text())
    assert list(written["device_cards"]) == ["syn_switch"]
    build = json.loads((out / "card-build.json").read_text())
    assert build["schema"] == "pear-sim/device-card-build/v0.1"
    assert main(["card", "build", str(evidence), "--out", str(out), "--json"]) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["code"] == "devices.card_evidence_invalid"


def test_json_evidence_rejects_duplicate_keys(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence.json"
    evidence.write_text('{"schema": "a", "schema": "b"}', encoding="utf-8")
    assert main(["card", "build", str(evidence), "--out", str(tmp_path / "o")]) == 2


def test_write_bundle_requires_empty_destination(tmp_path: Path) -> None:
    (tmp_path / "x").write_text("keep")
    with pytest.raises(CardEvidenceError, match="not empty"):
        write_card_bundle(compile_device_card(_evidence()), tmp_path)


def test_published_schema_accepts_the_test_evidence_and_rejects_unknown_fields() -> None:
    import jsonschema

    schema = json.loads((ROOT / "schema" / "device-evidence.schema.json").read_text())
    jsonschema.validate(_evidence(), schema)
    bad = _evidence()
    bad["extra"] = 1
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)


def test_shipped_example_compiles() -> None:
    from pear_sim.devices.card_compiler import load_evidence

    result = compile_device_card(load_evidence(ROOT / "examples" / "device_evidence" / "synthetic_switch.yaml"))
    assert result["card_id"] == "example_switch"
    assert all(c["status"] == "pass" for c in result["build"]["checks"])
