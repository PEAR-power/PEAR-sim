# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""``run.json`` for retained analysis bundles.

A transient run bundle identifies itself with ``run.json`` (``run/io.py``). The
analysis bundles (``analyze stability``, ``analyze loop-gain``) carried only an
evidence file, so a consumer could not bind a margin to the request that
produced it or learn its capability status without the producing machine's
catalogue. This module writes the same identity for an analysis.

The keys shared with the transient manifest keep its exact names
(``pear_sim_version``, ``maturity``, ``backend``, ``model_schema``, ``model``,
``model_file``, ``source_sha256``, ``model_sha256``, ``request_sha256``,
``run_sha256``, ``platform``, ``files``). The schema id is different on
purpose: an analysis bundle has no waveforms or metrics, and every reader of
``pear-sim/run/v0.1`` must keep refusing it.

``run_sha256`` here hashes the transient identity fields PLUS the analysis kind
and the hash of the analysis request, so two analyses of one model with
different compensators or sweeps never share an identity, and an analysis never
collides with a transient run of the same model.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy

from pear_sim import __version__
from pear_sim.evidence.benchmark_harness import write_json
from pear_sim.run.contracts import model_hashes, sha256_file, sha256_json
from pear_sim.spec.model import Model

__all__ = [
    "ANALYSIS_RUN_SCHEMA",
    "AnalysisRunError",
    "analysis_run_sha256",
    "write_analysis_run",
]

ANALYSIS_RUN_SCHEMA = "pear-sim/analysis-run/v0.1"
RUN_FILE = "run.json"
#: The analyses integrate on the reference solver only; same spelling as
#: ``SimulationResult.backend``.
REFERENCE_BACKEND = "reference-python"
# Weakest first: the bundle's maturity is the weakest status it relied on.
_EXECUTABLE_STATUSES = ("experimental", "supported")


class AnalysisRunError(ValueError):
    """The analysis bundle cannot be given a truthful identity."""

    code = "analysis.run_identity_invalid"


def analysis_run_sha256(
    *,
    model_sha256: str,
    request_sha256: str,
    backend: str,
    pear_sim_version: str,
    analysis_kind: str,
    analysis_request_sha256: str,
) -> str:
    """Identity of one analysis; a consumer recomputes it from ``run.json``."""

    return sha256_json(
        {
            "model_sha256": model_sha256,
            "request_sha256": request_sha256,
            "backend": backend,
            "pear_sim_version": pear_sim_version,
            "analysis_kind": analysis_kind,
            "analysis_request_sha256": analysis_request_sha256,
        }
    )


def _capability_statuses(capability_ids: Sequence[str]) -> list[dict[str, str]]:
    # Imported here: ``pear_sim.api`` imports the evidence layer at package load.
    from pear_sim.api.capabilities import get_capability

    if not capability_ids:
        raise AnalysisRunError("an analysis bundle must name the capability it used")
    records = []
    for capability_id in capability_ids:
        status = get_capability(capability_id)["status"]
        if status not in _EXECUTABLE_STATUSES:
            # The catalogue answers "unsupported" for every unknown id. Writing
            # that into a bundle next to a result would be a contradiction.
            raise AnalysisRunError(
                f"capability {capability_id!r} has status {status!r} in the catalogue; "
                "an analysis bundle is only written for a declared, executable capability"
            )
        records.append({"id": capability_id, "status": status})
    return records


def write_analysis_run(
    destination: Path,
    *,
    model: Model,
    evidence_path: Path,
    evidence: Mapping[str, Any],
    capability_ids: Sequence[str],
    analysis_request: Mapping[str, Any],
    not_claimed: Sequence[str],
    files: Mapping[str, str],
) -> Path:
    """Write ``run.json`` next to an already written evidence file.

    ``evidence`` is the document at ``evidence_path``; its ``kind``,
    ``overall_status`` and ``claim_boundary`` are repeated, never restated.
    Call before ``root_manifest`` so the manifest hashes this file too.
    """

    for name in files.values():
        if not (destination / name).is_file():
            raise AnalysisRunError(f"run.json would list {name!r}, which was not written")
    capabilities = _capability_statuses(capability_ids)
    hashes = model_hashes(model)
    kind = evidence["kind"]
    request = dict(analysis_request)
    request_hash = sha256_json(request)
    manifest: dict[str, Any] = {
        "schema": ANALYSIS_RUN_SCHEMA,
        "pear_sim_version": __version__,
        "maturity": min(
            (record["status"] for record in capabilities), key=_EXECUTABLE_STATUSES.index
        ),
        "analysis_kind": kind,
        "capabilities": capabilities,
        "backend": REFERENCE_BACKEND,
        "model_schema": model.schema,
        "model": model.name,
        "model_file": model.source_path.name,
        **hashes,
        "analysis_request": request,
        "analysis_request_sha256": request_hash,
        "run_sha256": analysis_run_sha256(
            model_sha256=hashes["model_sha256"],
            request_sha256=hashes["request_sha256"],
            backend=REFERENCE_BACKEND,
            pear_sim_version=__version__,
            analysis_kind=kind,
            analysis_request_sha256=request_hash,
        ),
        "overall_status": evidence["overall_status"],
        "claim_boundary": evidence["claim_boundary"],
        "not_claimed": list(not_claimed),
        # Equals ``subject.sha256`` of artifact-manifest.json, which binds this
        # file to the manifest without changing the manifest's subject.
        "evidence_sha256": sha256_file(evidence_path),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "files": dict(files),
    }
    path = destination / RUN_FILE
    write_json(path, manifest)
    return path
