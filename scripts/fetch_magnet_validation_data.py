# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""Acquire the Princeton MagNet steady-state table for the nightly core-loss validation.

The validation suite never fetches external material while tests run
(``validation/README.md``, data policy). This script is the separate, explicit
acquisition step: it downloads ONE file at a pinned revision, verifies the
SHA-256 that the publisher's own manifest states for it, and writes a compact
NumPy table that ``tests/test_core_losses_magnet_full.py`` reads without any
dependency beyond NumPy.

    uv run --with pyarrow python scripts/fetch_magnet_validation_data.py --out <artifact dir>
    PEAR_SIM_VALIDATION_ARTIFACTS=<artifact dir> uv run pytest tests/test_core_losses_magnet_full.py

Source: huggingface.co/datasets/minjiechen/MagNet (Princeton Power Electronics
Research Lab), release ``magnet-steady-state-training-ready``, CC BY 4.0; cite
Li et al., "How MagNet", IEEE Trans. Power Electron., 2023,
doi:10.1109/TPEL.2023.3309232. The data stay outside this repository.

What is kept: every measurement the publisher marks ``quality_accepted``. What
is used as the waveform description: the COMMANDED duty ratios (the nominal
piecewise-linear B(t), as in the packaged MagNet databases), with the MEASURED
frequency, flux density and DC bias. The measured duty ratios are not carried:
a "triangle" measured with a 0.1-4 % dwell would otherwise be a trapezoid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

REPOSITORY = "minjiechen/MagNet"
REVISION = "b07e355860adaa8ed7ac91c39a5179817836e9e9"
RELEASE = "releases/magnet-steady-state-training-ready"
SOURCE_PATH = f"{RELEASE}/data/scalar/full/part-00000.parquet"
SOURCE_SHA256 = "549d7d5010f86596327b209aebb6c33501384a4e40f69aac6ed11350e446a839"
SOURCE_BYTES = 43563455
SOURCE_ROWS = 775865
TABLE_NAME = "magnet_steady_state_scalar.npz"
RECORD_NAME = "magnet_steady_state_scalar.json"
TABLE_SCHEMA = "pear-sim/validation-artifact/magnet-steady-state/v1"
EXCITATIONS = ("sinusoidal", "triangular", "trapezoidal")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(target: Path) -> None:
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{SOURCE_PATH}"
    request = urllib.request.Request(url, headers={"User-Agent": "pear-sim-validation"})
    partial = target.with_suffix(".partial")
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
        for block in iter(lambda: response.read(1 << 20), b""):
            out.write(block)
    partial.replace(target)


def _convert(source: Path, out_dir: Path) -> dict:
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        raise SystemExit(
            "pyarrow is needed to read the source file; run this script with "
            "`uv run --with pyarrow python scripts/fetch_magnet_validation_data.py ...`"
        ) from None
    import numpy as np

    columns = [
        "material", "excitation_type", "frequency_hz", "flux_density_t", "temperature_c",
        "h_dc_a_per_m", "h_dc_command_a_per_m", "duty_positive_command",
        "duty_negative_command", "volumetric_loss_w_per_m3", "quality_accepted",
    ]
    table = parquet.read_table(source, columns=columns)
    if table.num_rows != SOURCE_ROWS:
        raise SystemExit(f"source has {table.num_rows} rows; the pinned release has {SOURCE_ROWS}")
    data = {name: table.column(name).to_numpy(zero_copy_only=False) for name in columns}
    keep = data["quality_accepted"].astype(bool)
    numeric = {
        "frequency_hz": "frequency_hz",
        "b_peak_t": "flux_density_t",
        "temperature_c": "temperature_c",
        "h_dc_a_per_m": "h_dc_a_per_m",
        "h_dc_command_a_per_m": "h_dc_command_a_per_m",
        "duty_p": "duty_positive_command",
        "duty_n": "duty_negative_command",
        "loss_w_per_m3": "volumetric_loss_w_per_m3",
    }
    arrays = {key: data[name][keep].astype(np.float64) for key, name in numeric.items()}
    excitation = data["excitation_type"][keep]
    unknown = sorted(set(excitation) - set(EXCITATIONS))
    if unknown:
        raise SystemExit(f"unknown excitation type(s) in the source: {unknown}")
    arrays["excitation"] = np.array([EXCITATIONS.index(item) for item in excitation], dtype=np.int8)
    arrays["material"] = np.array([str(item) for item in data["material"][keep]])
    for key in ("frequency_hz", "b_peak_t", "temperature_c", "h_dc_a_per_m", "loss_w_per_m3"):
        if not np.all(np.isfinite(arrays[key])):
            raise SystemExit(f"non-finite value in {key}; refusing to write a table")
    if not np.all(arrays["loss_w_per_m3"] > 0.0):
        raise SystemExit("non-positive measured loss among accepted rows")
    np.savez_compressed(out_dir / TABLE_NAME, **arrays)
    materials, counts = np.unique(arrays["material"], return_counts=True)
    return {
        "schema": TABLE_SCHEMA,
        "source": {
            "repository": f"huggingface.co/datasets/{REPOSITORY}",
            "revision": REVISION,
            "path": SOURCE_PATH,
            "sha256": SOURCE_SHA256,
            "bytes": SOURCE_BYTES,
            "rows": SOURCE_ROWS,
            "license": "CC-BY-4.0",
            "citation": "doi:10.1109/TPEL.2023.3309232",
        },
        "extraction": {
            "kept": "quality_accepted rows",
            "duty": "commanded duty ratios (nominal piecewise-linear B(t))",
            "excitation_codes": list(EXCITATIONS),
        },
        "rows": int(keep.sum()),
        "rows_per_material": {str(m): int(c) for m, c in zip(materials, counts, strict=True)},
        "table": TABLE_NAME,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=os.environ.get("PEAR_SIM_VALIDATION_ARTIFACTS"),
        help="artifact directory (default: $PEAR_SIM_VALIDATION_ARTIFACTS)",
    )
    parser.add_argument(
        "--source", type=Path, default=None,
        help="an already downloaded copy of the source file (no network access then)",
    )
    args = parser.parse_args(argv)
    if args.out is None:
        parser.error("give --out or set PEAR_SIM_VALIDATION_ARTIFACTS")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = args.source or out_dir / "magnet-steady-state-scalar.parquet"
    if not source.is_file():
        if args.source is not None:
            parser.error(f"{source} is not a file")
        print(f"downloading {SOURCE_PATH} at revision {REVISION[:12]} ...", file=sys.stderr)
        _download(source)
    found = _sha256(source)
    if found != SOURCE_SHA256 or source.stat().st_size != SOURCE_BYTES:
        print(
            f"{source}: sha256 {found}, {source.stat().st_size} bytes; expected "
            f"{SOURCE_SHA256}, {SOURCE_BYTES} bytes. Nothing was written.",
            file=sys.stderr,
        )
        return 1
    record = _convert(source, out_dir)
    (out_dir / RECORD_NAME).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"written": [TABLE_NAME, RECORD_NAME], "rows": record["rows"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
