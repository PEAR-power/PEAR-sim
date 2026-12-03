# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
# PEARSim provenance mark: fac45c9d-2490-41e0-8e53-bbd84e280889
"""Compile a ``device_cards`` entry from declared datasheet evidence.

Input is a ``pear-sim/device-evidence/v0.1`` document: curve points already
read from a datasheet (by a person, a vector-PDF reader or an image digitizer),
table values, and per-item provenance. This module does NOT read PDFs; how the
points were obtained is declared per curve (``origin``) and carried into the
build record.

What it does, deterministically:

* resamples each conduction curve v_on(i) onto one current axis per declared
  junction temperature (piecewise-linear, NO extrapolation: an axis point
  outside a curve's range is an error), plus explicitly declared linear blends
  between two measured temperatures;
* resamples switching-energy curves onto a current axis at the declared
  double-pulse-test conditions;
* fits an n-stage Foster network to a single-pulse Zth(t) curve, or passes a
  declared Foster table through;
* evaluates every declared datasheet check (table value vs the compiled card)
  and reports per-block confidence.

Nothing is regularized silently: a non-monotone digitized curve is repaired
only by a running maximum whose count is recorded, every warning is listed, and
the emitted card is re-validated by the same parser a model uses.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares, nnls

from pear_sim._jsonutil import write_json
from pear_sim.errors import ModelError
from pear_sim.run.contracts import canonical_json_bytes, sha256_json
from pear_sim.spec.device_cards import parse_device_card

__all__ = [
    "CARD_BUILD_SCHEMA",
    "DEVICE_EVIDENCE_SCHEMA",
    "CardEvidenceError",
    "compile_device_card",
    "fit_foster",
    "load_evidence",
    "write_card_bundle",
]

DEVICE_EVIDENCE_SCHEMA = "pear-sim/device-evidence/v0.1"
CARD_BUILD_SCHEMA = "pear-sim/device-card-build/v0.1"

ORIGINS = ("table", "vector_digitized", "raster_digitized", "manual_reading")
CHECK_QUANTITIES = ("v_on", "e_on", "e_off", "e_rec", "rth_jc", "foster_reference")
_MAX_AXIS_POINTS = 64
_MAX_CURVE_POINTS = 20000
_MAX_FOSTER_STAGES = 16
_DEFAULT_AXIS_POINTS = 13
_DEFAULT_TOLERANCE = 0.10
_ZTH_FIT_WARN = 0.05
_CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}


class CardEvidenceError(ModelError):
    """The device evidence cannot be compiled into a card."""

    code = "devices.card_evidence_invalid"


# --------------------------------------------------------------- strict input
def _reject_unknown(raw: dict[str, Any], allowed: set[str], *, name: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise CardEvidenceError(f"{name}: unknown field(s) {', '.join(unknown)}")


def _obj(raw: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise CardEvidenceError(f"{name} must be an object")
    return raw


def _num(raw: Any, *, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise CardEvidenceError(f"{name} must be a number")
    value = float(raw)
    if not math.isfinite(value):
        raise CardEvidenceError(f"{name} must be finite")
    return value


def _text(raw: Any, *, name: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise CardEvidenceError(f"{name} must be a non-empty string")
    return raw


def _axis(raw: Any, *, name: str) -> list[float]:
    if not isinstance(raw, list) or not 2 <= len(raw) <= _MAX_AXIS_POINTS:
        raise CardEvidenceError(f"{name} must list 2..{_MAX_AXIS_POINTS} numbers")
    values = [_num(v, name=f"{name}[{i}]") for i, v in enumerate(raw)]
    if any(b <= a for a, b in zip(values, values[1:])):
        raise CardEvidenceError(f"{name} must be strictly increasing")
    if values[0] < 0.0:
        raise CardEvidenceError(f"{name} must be non-negative")
    return values


def _points(raw: Any, *, name: str, positive_x: bool = False) -> np.ndarray:
    if not isinstance(raw, list) or not 2 <= len(raw) <= _MAX_CURVE_POINTS:
        raise CardEvidenceError(f"{name} must list 2..{_MAX_CURVE_POINTS} [x, y] pairs")
    out = []
    for i, pair in enumerate(raw):
        if not isinstance(pair, list) or len(pair) != 2:
            raise CardEvidenceError(f"{name}[{i}] must be a [x, y] pair")
        x = _num(pair[0], name=f"{name}[{i}][0]")
        y = _num(pair[1], name=f"{name}[{i}][1]")
        if positive_x and x <= 0.0:
            raise CardEvidenceError(f"{name}[{i}][0] must be positive")
        out.append((x, y))
    return np.array(out, dtype=float)


def _provenance(raw: Any, *, name: str) -> dict[str, Any]:
    prov = _obj(raw, name=f"{name}.provenance")
    _reject_unknown(prov, {"source", "page", "figure"}, name=f"{name}.provenance")
    result: dict[str, Any] = {"source": _text(prov.get("source"), name=f"{name}.provenance.source")}
    page = prov.get("page")
    if page is not None:
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise CardEvidenceError(f"{name}.provenance.page must be a positive integer")
        result["page"] = page
    if prov.get("figure") is not None:
        result["figure"] = _text(prov["figure"], name=f"{name}.provenance.figure")
    return result


def _origin(raw: Any, *, name: str) -> str:
    if raw not in ORIGINS:
        raise CardEvidenceError(f"{name}.origin must be one of {', '.join(ORIGINS)}")
    return str(raw)


# ------------------------------------------------------------- curve handling
def _monotone_function(points: np.ndarray, *, name: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Sort by x, average duplicate x, repair y with a running maximum.

    Returns (x, y, repairs) where repairs counts points the running maximum
    raised. The caller records that count; it is never applied silently.
    """

    order = np.argsort(points[:, 0], kind="stable")
    pts = points[order]
    xs, ys = [], []
    for x in np.unique(pts[:, 0]):
        xs.append(float(x))
        ys.append(float(pts[pts[:, 0] == x, 1].mean()))
    if len(xs) < 2:
        raise CardEvidenceError(f"{name} needs at least two distinct abscissae")
    y = np.array(ys)
    repaired = np.maximum.accumulate(y)
    repairs = int(np.count_nonzero(repaired > y + 1e-12 * max(1.0, float(np.abs(y).max()))))
    return np.array(xs), repaired, repairs


def _resample(x: np.ndarray, y: np.ndarray, axis: list[float], *, name: str,
              anchor_zero: bool) -> list[float]:
    """Piecewise-linear resampling, no extrapolation (fail closed)."""

    lo, hi = float(x[0]), float(x[-1])
    out = []
    for value in axis:
        if value == 0.0 and anchor_zero and lo > 0.0:
            out.append(0.0)
            continue
        if value < lo - 1e-12 or value > hi + 1e-12:
            raise CardEvidenceError(
                f"{name}: axis point {value:g} lies outside the curve range "
                f"[{lo:g}, {hi:g}]; shorten the axis (no extrapolation)"
            )
        if value == 0.0 and anchor_zero:
            out.append(0.0)
            continue
        out.append(float(np.interp(value, x, y)))
    if anchor_zero and lo > 0.0:
        # values between 0 and the first point: linear from (0, 0) to the first point
        for k, value in enumerate(axis):
            if 0.0 < value < lo:
                out[k] = float(y[0] * value / lo)
    return out


def _default_axis(max_current: float) -> list[float]:
    step = max_current / (_DEFAULT_AXIS_POINTS - 1)
    return [round(k * step, 9) for k in range(_DEFAULT_AXIS_POINTS)]


# ------------------------------------------------------------------- thermal
def _zth_foster(t: np.ndarray, r: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return (r[None, :] * (1.0 - np.exp(-t[:, None] / tau[None, :]))).sum(axis=1)


def fit_foster(t: Any, z: Any, stages: int, rth: float | None = None) -> dict[str, Any]:
    """Fit an n-stage Foster network to a single-pulse Zth(t) curve.

    1. Non-negative least squares on a dense log-spaced tau grid (no initial
       guess, relative weighting so every decade counts).
    2. The active grid weights are collapsed into ``stages`` groups (weighted
       log-mean tau) and all r_i, tau_i are refined in log(Z) space; with
       ``rth`` the plateau sum(r) = rth is a soft constraint.
    Deterministic: same input, same output.
    """

    t = np.asarray(t, dtype=float)
    z = np.asarray(z, dtype=float)
    mask = (t > 0.0) & (z > 0.0)
    t, z = t[mask], z[mask]
    if len(t) < 2 * stages:
        raise CardEvidenceError(
            f"Zth curve has {len(t)} usable points; {stages} stages need at least {2 * stages}"
        )
    grid = np.logspace(math.log10(t.min()) - 1.0, math.log10(t.max()) + 0.5, 60)
    basis = 1.0 - np.exp(-t[:, None] / grid[None, :])
    weights = 1.0 / z
    r_grid, _ = nnls(basis * weights[:, None], z * weights)
    active = np.nonzero(r_grid)[0]
    if len(active) == 0:
        raise CardEvidenceError("Zth curve: no positive Foster decomposition found")
    groups = np.array_split(active, min(stages, len(active)))
    r0 = [float(r_grid[g].sum()) for g in groups]
    tau0 = [float(np.exp((r_grid[g] * np.log(grid[g])).sum() / r_grid[g].sum())) for g in groups]
    while len(r0) < stages:
        r0.append(r0[-1] * 0.1)
        tau0.append(tau0[-1] * 3.0)

    def residual(p: np.ndarray) -> np.ndarray:
        r, log_tau = p[:stages], p[stages:]
        err = np.log(_zth_foster(t, r, 10.0 ** log_tau)) - np.log(z)
        if rth is not None:
            err = np.append(err, 3.0 * (r.sum() - rth) / rth)
        return err

    p0 = np.concatenate([np.maximum(r0, 1e-9), np.log10(tau0)])
    solution = least_squares(
        residual,
        p0,
        bounds=([1e-12] * stages + [-12.0] * stages, [np.inf] * stages + [4.0] * stages),
    )
    r = solution.x[:stages]
    tau = 10.0 ** solution.x[stages:]
    order = np.argsort(tau)
    r, tau = r[order], tau[order]
    rel = np.abs(_zth_foster(t, r, tau) / z - 1.0)
    return {
        "stages": [
            {"resistance_k_per_w": float(ri), "time_constant_s": float(ti)}
            for ri, ti in zip(r, tau)
        ],
        "max_rel_error": float(rel.max()),
        "rms_rel_error": float(np.sqrt((rel**2).mean())),
        "time_range_s": [float(t.min()), float(t.max())],
        "points_used": int(len(t)),
    }


# ----------------------------------------------------------------- compiler
def _lookup(axis: list[float], row: list[float], value: float) -> float | None:
    if value < axis[0] or value > axis[-1]:
        return None
    return float(np.interp(value, axis, row))


def compile_device_card(evidence: Any) -> dict[str, Any]:
    """Return ``{"card_id", "card", "build"}`` for one device-evidence document."""

    ev = _obj(evidence, name="evidence")
    _reject_unknown(
        ev,
        {"schema", "card_id", "kind", "provenance", "validity", "conduction",
         "switching", "thermal", "checks"},
        name="evidence",
    )
    if ev.get("schema") != DEVICE_EVIDENCE_SCHEMA:
        raise CardEvidenceError(f"evidence.schema must be {DEVICE_EVIDENCE_SCHEMA!r}")
    card_id = _text(ev.get("card_id"), name="evidence.card_id")
    kind = ev.get("kind")
    if kind not in ("switch", "diode"):
        raise CardEvidenceError("evidence.kind must be switch or diode")
    card_prov = _provenance(ev.get("provenance"), name="evidence")
    validity = _obj(ev.get("validity"), name="evidence.validity")
    warnings: list[str] = []
    blocks: dict[str, dict[str, Any]] = {}

    # ---- conduction
    cond = _obj(ev.get("conduction"), name="evidence.conduction")
    _reject_unknown(cond, {"curves", "current_axis_a", "blends"}, name="evidence.conduction")
    curves_raw = cond.get("curves")
    if not isinstance(curves_raw, list) or not curves_raw:
        raise CardEvidenceError("evidence.conduction.curves must list at least one curve")
    measured: dict[float, dict[str, Any]] = {}
    for k, raw in enumerate(curves_raw):
        name = f"evidence.conduction.curves[{k}]"
        c = _obj(raw, name=name)
        _reject_unknown(c, {"tj_c", "points_v_a", "origin", "provenance"}, name=name)
        tj = _num(c.get("tj_c"), name=f"{name}.tj_c")
        if tj in measured:
            raise CardEvidenceError(f"{name}: duplicate junction temperature {tj:g} °C")
        pts = _points(c.get("points_v_a"), name=f"{name}.points_v_a")
        if (pts < 0.0).any():
            raise CardEvidenceError(f"{name}.points_v_a must be non-negative (first quadrant)")
        # store as i -> v
        i_axis, v_of_i, repairs = _monotone_function(pts[:, ::-1].copy(), name=name)
        if repairs:
            warnings.append(f"{name}: {repairs} point(s) raised by a running maximum "
                            "(non-monotone digitized v_on)")
        measured[tj] = {"i": i_axis, "v": v_of_i, "origin": _origin(c.get("origin"), name=name),
                        "provenance": _provenance(c.get("provenance"), name=name),
                        "repairs": repairs}
    if cond.get("current_axis_a") is not None:
        current_axis = _axis(cond["current_axis_a"], name="evidence.conduction.current_axis_a")
    else:
        current_axis = _default_axis(min(float(m["i"][-1]) for m in measured.values()))
    rows: dict[float, list[float]] = {}
    for tj, m in measured.items():
        # v_on(0) = 0 for the ideal kernel convention; points below the first
        # digitized current are linear from the origin and are counted.
        rows[tj] = _resample(m["i"], m["v"], current_axis,
                             name=f"conduction curve at {tj:g} °C", anchor_zero=True)
        below = sum(1 for value in current_axis if 0.0 < value < float(m["i"][0]))
        if below:
            warnings.append(f"conduction curve at {tj:g} °C: {below} axis point(s) below the "
                            f"first digitized current {float(m['i'][0]):g} A are linear from the origin")
    blends = []
    for k, raw in enumerate(cond.get("blends") or []):
        name = f"evidence.conduction.blends[{k}]"
        b = _obj(raw, name=name)
        _reject_unknown(b, {"tj_c", "between_c", "weight", "basis"}, name=name)
        tj = _num(b.get("tj_c"), name=f"{name}.tj_c")
        between = b.get("between_c")
        if not isinstance(between, list) or len(between) != 2:
            raise CardEvidenceError(f"{name}.between_c must be [t_low, t_high]")
        ta, tb = (_num(v, name=f"{name}.between_c") for v in between)
        if ta not in rows or tb not in rows:
            raise CardEvidenceError(f"{name}: both temperatures must be measured curves")
        w = _num(b.get("weight"), name=f"{name}.weight")
        if not 0.0 < w < 1.0:
            raise CardEvidenceError(f"{name}.weight must lie strictly between 0 and 1")
        if tj in rows:
            raise CardEvidenceError(f"{name}: {tj:g} °C already has a measured curve")
        rows[tj] = [(1.0 - w) * va + w * vb for va, vb in zip(rows[ta], rows[tb])]
        blends.append({"tj_c": tj, "between_c": [ta, tb], "weight": w,
                       "basis": _text(b.get("basis"), name=f"{name}.basis")})
    temps = sorted(rows)
    conduction_card = {
        "current_axis_a": current_axis,
        "temperature_axis_c": temps,
        "voltage_table_v": [rows[t] for t in temps],
        "provenance": measured[min(measured)]["provenance"],
    }
    origins = sorted({m["origin"] for m in measured.values()})
    blocks["conduction"] = {"origins": origins, "blends": blends,
                            "monotone_repairs": sum(m["repairs"] for m in measured.values())}

    # ---- switching
    switching_card = None
    sw_raw = ev.get("switching")
    if sw_raw is not None:
        sw = _obj(sw_raw, name="evidence.switching")
        _reject_unknown(sw, {"test_voltage_v", "test_temperature_c", "current_axis_a",
                             "anchor_zero_current", "curves"}, name="evidence.switching")
        names = ("e_on", "e_off") if kind == "switch" else ("e_rec",)
        curves = _obj(sw.get("curves"), name="evidence.switching.curves")
        _reject_unknown(curves, set(names), name="evidence.switching.curves")
        anchor = sw.get("anchor_zero_current", False)
        if not isinstance(anchor, bool):
            raise CardEvidenceError("evidence.switching.anchor_zero_current must be a boolean")
        parsed = {}
        for key in names:
            name = f"evidence.switching.curves.{key}"
            c = _obj(curves.get(key), name=name)
            _reject_unknown(c, {"points_a_j", "origin", "provenance"}, name=name)
            pts = _points(c.get("points_a_j"), name=f"{name}.points_a_j")
            if (pts < 0.0).any():
                raise CardEvidenceError(f"{name}.points_a_j must be non-negative")
            i_axis, e_of_i, repairs = _monotone_function(pts, name=name)
            if repairs:
                warnings.append(f"{name}: {repairs} point(s) raised by a running maximum")
            parsed[key] = {"i": i_axis, "e": e_of_i, "origin": _origin(c.get("origin"), name=name),
                           "provenance": _provenance(c.get("provenance"), name=name)}
        if sw.get("current_axis_a") is not None:
            sw_axis = _axis(sw["current_axis_a"], name="evidence.switching.current_axis_a")
        else:
            sw_axis = _default_axis(min(float(p["i"][-1]) for p in parsed.values()))
        switching_card = {
            "test_voltage_v": _num(sw.get("test_voltage_v"), name="evidence.switching.test_voltage_v"),
            "test_temperature_c": _num(sw.get("test_temperature_c"),
                                       name="evidence.switching.test_temperature_c"),
            "current_axis_a": sw_axis,
        }
        for key, p in parsed.items():
            switching_card[f"{key}_j"] = _resample(p["i"], p["e"], sw_axis,
                                                   name=f"switching {key}", anchor_zero=anchor)
            if anchor and sw_axis[0] == 0.0 and float(p["i"][0]) > 0.0:
                warnings.append(f"switching {key}: E(0) anchored at 0 J below the first digitized "
                                f"current {float(p['i'][0]):g} A (declared anchor_zero_current)")
        switching_card["voltage_scaling"] = "linear"
        switching_card["provenance"] = parsed[names[0]]["provenance"]
        blocks["switching"] = {"origins": sorted({p["origin"] for p in parsed.values()}),
                               "test_voltage_v": switching_card["test_voltage_v"],
                               "test_temperature_c": switching_card["test_temperature_c"]}

    # ---- thermal
    th = _obj(ev.get("thermal"), name="evidence.thermal")
    _reject_unknown(th, {"zth_curve", "foster_stages", "stages", "provenance"}, name="evidence.thermal")
    th_prov = _provenance(th.get("provenance"), name="evidence.thermal")
    if (th.get("zth_curve") is None) == (th.get("foster_stages") is None):
        raise CardEvidenceError("evidence.thermal needs exactly one of zth_curve or foster_stages")
    if th.get("zth_curve") is not None:
        zc = _obj(th["zth_curve"], name="evidence.thermal.zth_curve")
        _reject_unknown(zc, {"points_s_k_per_w", "scale", "origin"}, name="evidence.thermal.zth_curve")
        pts = _points(zc.get("points_s_k_per_w"), name="evidence.thermal.zth_curve.points_s_k_per_w",
                      positive_x=True)
        scale = _num(zc.get("scale", 1.0), name="evidence.thermal.zth_curve.scale")
        if scale <= 0.0:
            raise CardEvidenceError("evidence.thermal.zth_curve.scale must be positive")
        stages = th.get("stages", 4)
        if isinstance(stages, bool) or not isinstance(stages, int) or not 1 <= stages <= _MAX_FOSTER_STAGES:
            raise CardEvidenceError(f"evidence.thermal.stages must be an integer 1..{_MAX_FOSTER_STAGES}")
        t_pts, z_pts, repairs = _monotone_function(pts, name="evidence.thermal.zth_curve")
        if repairs:
            warnings.append(f"Zth curve: {repairs} point(s) raised by a running maximum")
        z_pts = z_pts * scale
        tail = z_pts[t_pts >= t_pts[-1] / 3.0]
        plateau = float(np.median(tail))
        fit = fit_foster(t_pts, z_pts, stages, rth=plateau)
        foster = fit["stages"]
        if fit["max_rel_error"] > _ZTH_FIT_WARN:
            warnings.append(f"Foster fit deviates up to {fit['max_rel_error']:.1%} from the Zth curve")
        blocks["thermal"] = {"method": "foster_fit", "origin": _origin(zc.get("origin"),
                             name="evidence.thermal.zth_curve"), "scale": scale,
                             "plateau_k_per_w": plateau, "fit": {k: v for k, v in fit.items() if k != "stages"}}
    else:
        raw_stages = th["foster_stages"]
        if not isinstance(raw_stages, list) or not 1 <= len(raw_stages) <= _MAX_FOSTER_STAGES:
            raise CardEvidenceError(f"evidence.thermal.foster_stages must list 1..{_MAX_FOSTER_STAGES} stages")
        foster = []
        for k, st in enumerate(raw_stages):
            st = _obj(st, name=f"evidence.thermal.foster_stages[{k}]")
            _reject_unknown(st, {"resistance_k_per_w", "time_constant_s"},
                            name=f"evidence.thermal.foster_stages[{k}]")
            foster.append({"resistance_k_per_w": _num(st.get("resistance_k_per_w"),
                                                      name=f"evidence.thermal.foster_stages[{k}].resistance_k_per_w"),
                           "time_constant_s": _num(st.get("time_constant_s"),
                                                   name=f"evidence.thermal.foster_stages[{k}].time_constant_s")})
        blocks["thermal"] = {"method": "declared_foster", "origin": "table"}
    rth_model = float(sum(s["resistance_k_per_w"] for s in foster))
    blocks["thermal"]["rth_k_per_w"] = rth_model

    card: dict[str, Any] = {
        "kind": kind,
        "provenance": {"source": card_prov["source"]},
        "validity": validity,
        "conduction": conduction_card,
    }
    if switching_card is not None:
        card["switching"] = switching_card
    card["thermal"] = {"foster_stages": foster, "provenance": th_prov}
    try:
        parse_device_card(card_id, card)  # the same parser a model uses
    except ModelError as exc:
        raise CardEvidenceError(f"compiled card is not a valid device card: {exc}") from exc

    # ---- checks
    checks = []
    for k, raw in enumerate(ev.get("checks") or []):
        name = f"evidence.checks[{k}]"
        c = _obj(raw, name=name)
        _reject_unknown(c, {"id", "quantity", "tj_c", "current_a", "value", "tolerance",
                            "foster_stages", "provenance"}, name=name)
        cid = _text(c.get("id"), name=f"{name}.id")
        quantity = c.get("quantity")
        if quantity not in CHECK_QUANTITIES:
            raise CardEvidenceError(f"{name}.quantity must be one of {', '.join(CHECK_QUANTITIES)}")
        tol = _num(c.get("tolerance", _DEFAULT_TOLERANCE), name=f"{name}.tolerance")
        prov = _provenance(c.get("provenance"), name=name)
        record: dict[str, Any] = {"id": cid, "quantity": quantity, "tolerance": tol, "provenance": prov}
        model_value = None
        if quantity == "foster_reference":
            ref = c.get("foster_stages")
            if not isinstance(ref, list) or not ref:
                raise CardEvidenceError(f"{name}.foster_stages must list the reference stages")
            r_ref = np.array([_num(s.get("resistance_k_per_w"), name=f"{name}.foster_stages")
                              for s in ref])
            tau_ref = np.array([_num(s.get("time_constant_s"), name=f"{name}.foster_stages")
                                for s in ref])
            span = blocks["thermal"].get("fit", {}).get("time_range_s") or [
                float(tau_ref.min()) / 10.0, float(tau_ref.max()) * 10.0]
            tt = np.logspace(math.log10(span[0]), math.log10(span[1]), 200)
            zr = _zth_foster(tt, r_ref, tau_ref)
            zm = _zth_foster(tt, np.array([s["resistance_k_per_w"] for s in foster]),
                             np.array([s["time_constant_s"] for s in foster]))
            rel = float(np.max(np.abs(zm / zr - 1.0)))
            record.update(reference=None, model=None, rel_error=rel, metric="max |Zth/Zth_ref - 1| over the fitted time range")
        else:
            value = _num(c.get("value"), name=f"{name}.value")
            if value <= 0.0:
                raise CardEvidenceError(f"{name}.value must be positive")
            if quantity == "rth_jc":
                model_value = rth_model
            elif quantity == "v_on":
                tj = _num(c.get("tj_c"), name=f"{name}.tj_c")
                current = _num(c.get("current_a"), name=f"{name}.current_a")
                if tj not in rows:
                    record.update(status="not_evaluated", reason=f"no card row at {tj:g} °C")
                    checks.append(record)
                    continue
                model_value = _lookup(current_axis, rows[tj], current)
            else:
                current = _num(c.get("current_a"), name=f"{name}.current_a")
                if switching_card is None or f"{quantity}_j" not in switching_card:
                    record.update(status="not_evaluated", reason=f"card has no {quantity} table")
                    checks.append(record)
                    continue
                if c.get("tj_c") is not None and _num(c["tj_c"], name=f"{name}.tj_c") != switching_card["test_temperature_c"]:
                    record.update(status="not_evaluated",
                                  reason="check temperature differs from the card test temperature")
                    checks.append(record)
                    continue
                model_value = _lookup(switching_card["current_axis_a"], switching_card[f"{quantity}_j"], current)
            if model_value is None:
                record.update(status="not_evaluated", reason="check point outside the card axis")
                checks.append(record)
                continue
            rel = (model_value - value) / value
            record.update(reference=value, model=model_value, rel_error=rel)
        record["status"] = "pass" if abs(record["rel_error"]) <= tol else "fail"
        if record["status"] == "fail":
            warnings.append(f"check {cid} ({quantity}) fails: {record['rel_error']:+.1%} "
                            f"beyond ±{tol:.0%}")
        checks.append(record)

    confidence = _confidence(blocks, checks)
    build = {
        "schema": CARD_BUILD_SCHEMA,
        "card_id": card_id,
        "evidence_sha256": sha256_json(ev),
        "card_sha256": sha256_json({card_id: card}),
        "blocks": blocks,
        "checks": checks,
        "confidence": confidence,
        "warnings": warnings,
        "statement": (
            "A card compiled from declared datasheet evidence; not a vendor model. "
            "Table values outside the measured curves are never extrapolated; switching "
            "energies hold only at the declared test temperature; the thermal network is "
            "junction-to-case only. Confidence is a bookkeeping grade of evidence origin and "
            "check results, not a measurement uncertainty."
        ),
    }
    return {"card_id": card_id, "card": card, "build": build}


def _block_checks(checks: list[dict[str, Any]], quantities: set[str]) -> list[dict[str, Any]]:
    return [c for c in checks if c["quantity"] in quantities and c.get("status") in ("pass", "fail")]


def _confidence(blocks: dict[str, Any], checks: list[dict[str, Any]]) -> dict[str, str]:
    """Rules (documented in docs/device-card-compiler.md):

    high   - every source is a table or a vector-digitized curve, at least one
             check of the block was evaluated and all evaluated checks pass;
    medium - all checks pass but a source is raster/manual, a temperature row is
             a declared blend, or the block has no evaluated check;
    low    - any check of the block fails, or the Zth fit exceeds 5 %.
    """

    def grade(origins: list[str], qs: set[str], extra_medium: bool = False, extra_low: bool = False) -> str:
        cs = _block_checks(checks, qs)
        if extra_low or any(c["status"] == "fail" for c in cs):
            return "low"
        if not cs or extra_medium or any(o in ("raster_digitized", "manual_reading") for o in origins):
            return "medium"
        return "high"

    out = {"conduction": grade(blocks["conduction"]["origins"], {"v_on"},
                               extra_medium=bool(blocks["conduction"]["blends"])
                               or blocks["conduction"]["monotone_repairs"] > 0)}
    if "switching" in blocks:
        out["switching"] = grade(blocks["switching"]["origins"], {"e_on", "e_off", "e_rec"})
    thermal = blocks["thermal"]
    fit_bad = thermal.get("fit", {}).get("max_rel_error", 0.0) > _ZTH_FIT_WARN
    out["thermal"] = grade([thermal["origin"]], {"rth_jc", "foster_reference"}, extra_low=fit_bad)
    out["overall"] = min(out.values(), key=lambda v: _CONFIDENCE_ORDER[v])
    return out


def write_card_bundle(result: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Write ``card.yaml`` (a ``device_cards`` section) and ``card-build.json``.

    Refuses an existing non-empty destination (no silent overwrite).
    """

    import yaml

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise CardEvidenceError(f"output directory {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    card_path = out / "card.yaml"
    header = (
        f"# device card compiled by pear-sim card build ({CARD_BUILD_SCHEMA})\n"
        f"# evidence sha256 {result['build']['evidence_sha256']}\n"
        f"# confidence {result['build']['confidence']['overall']} - see card-build.json\n"
    )
    body = yaml.safe_dump({"device_cards": {result["card_id"]: result["card"]}},
                          sort_keys=False, default_flow_style=None, width=100)
    card_path.write_text(header + body, encoding="utf-8")
    build_path = out / "card-build.json"
    write_json(build_path, result["build"])
    return {"card": str(card_path), "build": str(build_path),
            "card_bytes_sha256": hashlib.sha256(canonical_json_bytes(result["card"])).hexdigest()}


def load_evidence(path: str | Path) -> Any:
    """Read an evidence document: strict JSON (no duplicate keys, no NaN) or YAML."""

    import json

    import yaml

    from pear_sim._jsonutil import reject_json_constant, unique_json_object

    text = Path(path).read_text(encoding="utf-8")
    if str(path).lower().endswith(".json"):
        return json.loads(text, object_pairs_hook=unique_json_object,
                          parse_constant=reject_json_constant)
    return yaml.safe_load(text)
