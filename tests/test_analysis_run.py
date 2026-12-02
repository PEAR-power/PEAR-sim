# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""``run.json`` of the retained analysis bundles.

The bundle must identify itself the way a transient run does, under the same
key names, without ever passing for one. Every check here has a case where it
is silent and a case where it fires.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from pear_sim.api.capabilities import get_capability
from pear_sim.api.cli import main
from pear_sim.evidence import analysis_run
from pear_sim.evidence.analysis_run import (
    ANALYSIS_RUN_SCHEMA,
    AnalysisRunError,
    analysis_run_sha256,
)
from pear_sim.evidence.evidence_io import evaluate_run
from pear_sim.evidence.stability import StabilityRequestError, run_stability_analysis

ROOT = Path(__file__).parents[1]
BUCK = ROOT / "examples" / "buck.yaml"
REQUEST = {
    "output": "v(out)",
    "sensor_gain": 0.025,
    "margins": {"min_phase_margin_deg": 10.0},
}
# Keys an analysis manifest shares with the transient one. Their names are
# read from a real transient bundle below, never restated from memory.
SHARED_WITH_TRANSIENT = (
    "pear_sim_version",
    "maturity",
    "backend",
    "model_schema",
    "model",
    "model_file",
    "source_sha256",
    "model_sha256",
    "request_sha256",
    "platform",
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _schema() -> Draft202012Validator:
    schema = _json(ROOT / "schema" / "analysis-run.schema.json")
    request = _json(ROOT / "schema" / "stability-request.schema.json")
    Draft202012Validator.check_schema(schema)
    # The stability request is referenced, not restated; resolve it offline.
    registry = Registry().with_resource(request["$id"], Resource.from_contents(request))
    return Draft202012Validator(schema, registry=registry)


def _recomputed(run: dict) -> str:
    return analysis_run_sha256(
        model_sha256=run["model_sha256"],
        request_sha256=run["request_sha256"],
        backend=run["backend"],
        pear_sim_version=run["pear_sim_version"],
        analysis_kind=run["analysis_kind"],
        analysis_request_sha256=run["analysis_request_sha256"],
    )


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("stability") / "pass"
    artifacts = run_stability_analysis(BUCK, out, request=REQUEST)
    assert artifacts.overall_status == "pass"
    return out


def test_stability_bundle_carries_a_schema_valid_run_manifest(bundle: Path) -> None:
    run = _json(bundle / "run.json")
    _schema().validate(run)
    assert run["schema"] == ANALYSIS_RUN_SCHEMA
    assert run["analysis_kind"] == "stability-analysis"
    assert run["analysis_request"] == _json(bundle / "stability-evidence.json")["request"]
    assert run["files"] == {
        "evidence": "stability-evidence.json",
        "steady_state": "steady-state.json",
        "loop_gain": "loop-gain.json",
    }
    # Schema fires: an analysis may not carry a status the catalogue cannot give.
    assert not _schema().is_valid({**run, "maturity": "validated"})
    assert not _schema().is_valid({**run, "schema": "pear-sim/run/v0.1"})
    # A manifest that lost its result reference or carries a request the
    # stability-request schema does not know is not a valid manifest.
    assert not _schema().is_valid({**run, "files": {"evidence": "stability-evidence.json"}})
    assert not _schema().is_valid({**run, "analysis_request": {"sweep": 1}})
    # An injection manifest must record the sweep and its result file.
    injection = {
        **run,
        "analysis_kind": "closed-loop-gain-injection",
        "analysis_request": {
            "frequencies_hz": [100.0, 130.0],
            "inject_at": None,
            "amplitude": None,
            "initial_state": None,
            "overrides": None,
        },
        "files": {"evidence": "loop-gain-evidence.json", "loop_gain": "loop_gain.json"},
    }
    assert _schema().is_valid(injection)
    assert not _schema().is_valid({**injection, "analysis_request": {}})
    assert not _schema().is_valid({**injection, "files": {"evidence": "loop-gain-evidence.json"}})


def test_shared_keys_are_the_transient_manifests_own(bundle: Path, tmp_path: Path) -> None:
    assert main(["simulate", str(BUCK), "--out", str(tmp_path / "run")]) == 0
    transient = _json(tmp_path / "run" / "run.json")
    analysis = _json(bundle / "run.json")
    for key in (*SHARED_WITH_TRANSIENT, "run_sha256", "files"):
        assert key in transient, f"the transient run.json no longer publishes {key!r}"
        assert key in analysis
    for key in SHARED_WITH_TRANSIENT:
        assert analysis[key] == transient[key], key
    # Same model, same version, same backend — and still not the same run.
    assert analysis["run_sha256"] != transient["run_sha256"]
    assert analysis["schema"] != transient["schema"]


def test_run_identity_recomputes_and_moves_with_the_analysis_request(
    bundle: Path, tmp_path: Path
) -> None:
    run = _json(bundle / "run.json")
    assert _recomputed(run) == run["run_sha256"]

    same = run_stability_analysis(BUCK, tmp_path / "same", request=REQUEST)
    assert _json(same.output_dir / "run.json")["run_sha256"] == run["run_sha256"]

    other = run_stability_analysis(
        BUCK, tmp_path / "other", request={**REQUEST, "sensor_gain": 0.05}
    )
    moved = _json(other.output_dir / "run.json")
    assert moved["model_sha256"] == run["model_sha256"]
    assert moved["run_sha256"] != run["run_sha256"]
    # An edited request no longer reproduces the recorded identity.
    assert _recomputed({**run, "analysis_request_sha256": "0" * 64}) != run["run_sha256"]


def test_manifest_binds_the_run_manifest_and_every_listed_file(bundle: Path) -> None:
    run = _json(bundle / "run.json")
    manifest = _json(bundle / "artifact-manifest.json")
    listed = {entry["path"] for entry in manifest["artifacts"]}
    assert {"run.json", *run["files"].values()} <= listed
    # The manifest's subject is unchanged (the evidence file); run.json names it.
    assert manifest["subject"]["kind"] == "stability-analysis"
    assert manifest["subject"]["sha256"] == run["evidence_sha256"]


def test_capability_status_comes_from_the_catalogue(bundle: Path, tmp_path: Path) -> None:
    run = _json(bundle / "run.json")
    assert [item["id"] for item in run["capabilities"]] == [
        "analysis.steady_state.shooting",
        "analysis.small_signal.loop_gain_declared_compensator",
    ]
    for item in run["capabilities"]:
        assert item["status"] == get_capability(item["id"])["status"]
    assert run["maturity"] == "experimental"
    assert any("not a closed-loop simulation" in line for line in run["not_claimed"])
    assert any("open loop" in line for line in run["not_claimed"])

    # No loop requested: the averaged-model capability is not claimed.
    steady = run_stability_analysis(BUCK, tmp_path / "steady")
    steady_run = _json(steady.output_dir / "run.json")
    _schema().validate(steady_run)
    assert [item["id"] for item in steady_run["capabilities"]] == [
        "analysis.steady_state.shooting"
    ]
    assert "loop_gain" not in steady_run["files"]
    assert not any("closed-loop" in line for line in steady_run["not_claimed"])


def test_a_failing_analysis_keeps_its_status_in_the_run_manifest(tmp_path: Path) -> None:
    failing = run_stability_analysis(
        BUCK,
        tmp_path / "fail",
        request={**REQUEST, "margins": {"min_phase_margin_deg": 179.0}},
    )
    assert failing.overall_status == "fail"
    run = _json(failing.output_dir / "run.json")
    _schema().validate(run)
    assert run["overall_status"] == "fail"

    # A cycle the averaged model refuses: evidence retained, no loop-gain file listed.
    dcm = run_stability_analysis(
        ROOT / "examples" / "buck_dcm.yaml", tmp_path / "dcm", request={"output": "v(out)"}
    )
    dcm_run = _json(dcm.output_dir / "run.json")
    assert dcm_run["overall_status"] == "fail"
    assert "loop_gain" not in dcm_run["files"]


def test_an_undeclared_capability_is_refused(bundle: Path, monkeypatch, tmp_path: Path) -> None:
    # Silent case: every other test in this module writes a bundle.
    original = analysis_run._capability_statuses
    monkeypatch.setattr(
        analysis_run,
        "_capability_statuses",
        lambda ids: original([*ids, "analysis.not_in_the_catalogue"]),
    )
    with pytest.raises(AnalysisRunError, match="not_in_the_catalogue"):
        run_stability_analysis(BUCK, tmp_path / "refused", request=REQUEST)
    assert not (tmp_path / "refused" / "run.json").exists()
    with pytest.raises(AnalysisRunError, match="must name the capability"):
        original([])


def test_transient_readers_refuse_an_analysis_bundle(bundle: Path, tmp_path: Path) -> None:
    expectations = ROOT / "examples" / "buck_expectations.json"
    with pytest.raises(ValueError, match="subject.kind must be 'run'"):
        evaluate_run(bundle, expectations, tmp_path / "evidence")
    # Silent on what it is for: a transient bundle of the same model.
    assert main(["simulate", str(BUCK), "--out", str(tmp_path / "run")]) == 0
    evaluate_run(tmp_path / "run", expectations, tmp_path / "ok")


BAD_REQUESTS = [
    {"output": "v(out)", "points": "200"},
    {"output": "v(out)", "points": 200.5},
    {"output": "v(out)", "points": 5},
    {"output": "v(out)", "sensor_gain": "0.025"},
    {"output": "v(out)", "sensor_gain": True},
    {"output": "v(out)", "f_min_hz": 0},
    {"output": "v(out)", "compensator": {"numerator": []}},
    {"output": "v(out)", "compensator": {"denominator": ["1"]}},
    {"output": "v(out)", "margins": {"min_phase_margin_deg": "45"}},
    {"output": "v(out)", "sampling": {"computation_delay_s": -1e-6}},
    {"output": ""},
]


@pytest.mark.parametrize("request_document", BAD_REQUESTS)
def test_a_request_the_published_schema_rejects_never_reaches_a_bundle(
    request_document: dict, tmp_path: Path
) -> None:
    """The analysis coerces "200" to 200 and would pass; the retained request
    would then make run.json invalid. Loader and schema must agree, and the
    refusal comes before the output directory exists."""

    schema = Draft202012Validator(_json(ROOT / "schema" / "stability-request.schema.json"))
    assert not schema.is_valid(request_document)
    with pytest.raises(StabilityRequestError):
        run_stability_analysis(BUCK, tmp_path / "out", request=request_document)
    assert not (tmp_path / "out").exists()


def test_requests_the_schema_accepts_still_run(bundle: Path, tmp_path: Path) -> None:
    schema = Draft202012Validator(_json(ROOT / "schema" / "stability-request.schema.json"))
    accepted = {
        "output": "v(out)",
        "sensor_gain": 1,
        "points": 10.0,
        "f_min_hz": 10,
        "f_max_hz": 1000.0,
        "compensator": {"numerator": [1], "denominator": [1.0]},
        "sampling": {"computation_delay_s": 0},
    }
    assert schema.is_valid(accepted)
    out = run_stability_analysis(BUCK, tmp_path / "ok", request=accepted).output_dir
    _schema().validate(_json(out / "run.json"))
    assert schema.is_valid(_json(bundle / "run.json")["analysis_request"])
