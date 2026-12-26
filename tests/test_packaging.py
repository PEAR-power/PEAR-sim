# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""The launcher package must always install exactly this version of pear-sim."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def _project(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))["project"]


def test_launcher_version_and_pin_follow_the_core_package() -> None:
    core = _project(ROOT / "pyproject.toml")
    launcher = _project(ROOT / "packaging" / "pear-sim-mcp" / "pyproject.toml")
    assert launcher["version"] == core["version"]
    assert launcher["dependencies"] == [f"pear-sim[mcp]=={core['version']}"]
    module, _, function = launcher["scripts"]["pear-sim-mcp"].partition(":")
    assert module == "pear_sim.mcp.server" and function == "main"


def test_registry_entry_names_the_launcher_and_the_readme_claims_it() -> None:
    entry = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    package = entry["packages"][0]
    assert package["registryType"] == "pypi" and package["identifier"] == "pear-sim-mcp"
    readme = (ROOT / "packaging" / "pear-sim-mcp" / "README.md").read_text(encoding="utf-8")
    assert f"mcp-name: {entry['name']}" in readme


def test_registry_entry_fits_the_registry_limits() -> None:
    # The MCP registry rejects a description over 100 characters (HTTP 422 at
    # publish time, after PyPI is already out). Catch it here instead.
    entry = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    assert len(entry["description"]) <= 100
    assert entry["version"] == _project(ROOT / "pyproject.toml")["version"]


def _relative_targets(markdown: str) -> list[str]:
    targets = (
        re.findall(r"\]\(\s*<?([^)>\s]+)", markdown)
        + re.findall(r"^ {0,3}\[[^\]]+\]:\s*<?([^>\s]+)", markdown, re.MULTILINE)
        + re.findall(r"""(?:src|href)=["']([^"']+)""", markdown)
    )
    return [t for t in targets if not t.startswith(("https://", "http://", "mailto:", "#"))]


def test_published_readmes_have_no_relative_links() -> None:
    # PyPI renders these files outside the repository, where a relative link or
    # image is dead.
    for path in (ROOT / "README.md", ROOT / "packaging" / "pear-sim-mcp" / "README.md"):
        assert _relative_targets(path.read_text(encoding="utf-8")) == []


def test_relative_link_check_tells_relative_from_absolute() -> None:
    assert _relative_targets("[a](docs/a.md) <img src=\"docs/b.png\">") == [
        "docs/a.md",
        "docs/b.png",
    ]
    assert _relative_targets("[Guide][guide]\n\n[guide]: docs/api.md\n") == ["docs/api.md"]
    assert _relative_targets("[a](https://example.com/a.md) [b](#install)") == []
    assert _relative_targets("[a](<docs/a.md>)") == ["docs/a.md"]
    assert _relative_targets("[a](<https://example.com/a.md>)") == []
    assert _relative_targets("[a][g]\n\n[g]: https://example.com/a.md\n") == []


def test_wheel_carries_the_topology_library_and_the_models_it_names(tmp_path: Path) -> None:
    # Run from the built wheel: a source checkout has the files anyway and would hide a miss.
    if shutil.which("uv") is None:
        pytest.skip("uv is needed to build the wheel")
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path), str(ROOT)],
        check=True,
        capture_output=True,
    )
    site = tmp_path / "site"
    with zipfile.ZipFile(next(tmp_path.glob("pear_sim-*.whl"))) as wheel:
        wheel.extractall(site)
    env = {**os.environ, "PYTHONPATH": str(site)}
    script = (
        "import json, pear_sim.topology as t; root = t.packaged_root(); "
        "e = t.load_topology_library(root / 'library' / 'topologies'); "
        "print(json.dumps([str(root), [x.id for x in e], "
        "[s.source_model for x in e for s in x.mode_sequences "
        "if not (root / s.source_model).is_file()]]))"
    )
    run = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    root, ids, missing_models = json.loads(run.stdout)
    assert Path(root) == site / "pear_sim" / "_data"
    assert ids == sorted(p.stem for p in (ROOT / "library" / "topologies").glob("*.yaml"))
    assert missing_models == []
