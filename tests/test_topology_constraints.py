# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PEAR Power and the PEARSim contributors.
"""Declared limits in a finalist's search, and the oracle's verdict on them."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jsonschema
import pytest

from pear_sim.analysis.gradient import DesignVector, MetricSpec, solve
from pear_sim.analysis.gradient.engine import GradientEngineError
from pear_sim.topology import comparison, load_topology_library
from pear_sim.topology.comparison import (
    ComparisonError,
    Constraint,
    Objective,
    optimize_finalist,
    run_comparison_request,
)
from pear_sim.topology.constrained import SEARCH_MARGIN, ConstraintError, judge_constraints

ROOT = Path(__file__).parents[1]
CURRENT_UP = Objective(metric="rms(i(l1))", sense="maximize")
OUTPUT_UP = Objective(metric="mean(v(out))", sense="maximize")
RIPPLE = "peak_to_peak(i(l1))"
# examples/buck.yaml: 100 V, 20 kHz, duty 0.4. An ideal buck's inductor ripple is
# V * D * (1 - D) / (L * f), so ripple * L is this constant.
RIPPLE_TIMES_L = 100.0 * 0.4 * 0.6 / 20e3


@pytest.fixture(scope="module")
def library():
    return load_topology_library(ROOT / "library" / "topologies")


@pytest.fixture(scope="module")
def entries(library):
    return {entry.id: entry for entry in library}


def buck(entries, objective=CURRENT_UP, constraints=(), bounds=(0.5e-3, 4e-3), **options):
    return optimize_finalist(
        entries["buck"],
        objective=objective,
        theta_names=("l",),
        bounds={"l": bounds},
        root=str(ROOT),
        constraints=constraints,
        **options,
    )


# --- the search ----------------------------------------------------------


def test_a_ripple_ceiling_binds_where_the_closed_form_puts_it(entries):
    result = buck(entries, constraints=(Constraint(RIPPLE, maximum=0.8),))
    assert result.status == "ok" and result.rankable
    # More RMS current means less inductance, until the ripple limit stops it.
    aimed = 0.8 * (1.0 - SEARCH_MARGIN)
    assert result.theta_final["l"] == pytest.approx(RIPPLE_TIMES_L / aimed, rel=2e-3)
    (active,) = result.search["active_set"]
    assert (active["metric"], active["side"]) == (RIPPLE, "max")
    assert result.search["active_bounds"] == []
    (verdict,) = result.constraints
    assert verdict["verdict"] == "pass" and verdict["oracle_value"] <= 0.8


def test_the_multiplier_is_the_measured_gain_of_relaxing_the_limit(entries):
    tight = buck(entries, constraints=(Constraint(RIPPLE, maximum=0.8),))
    loose = buck(entries, constraints=(Constraint(RIPPLE, maximum=0.82),))
    name = CURRENT_UP.metric
    measured = (loose.gradient_metrics[name] - tight.gradient_metrics[name]) / (
        0.02 * (1.0 - SEARCH_MARGIN)
    )
    multipliers = [r.search["active_set"][0]["multiplier"] for r in (tight, loose)]
    assert multipliers[0] < measured < multipliers[1]


def test_a_loose_ceiling_lands_where_the_unconstrained_run_lands(entries):
    down = Objective(metric="rms(i(l1))", sense="minimize")
    free = buck(entries, objective=down, max_iterations=30)
    held = buck(
        entries, objective=down, constraints=(Constraint(RIPPLE, maximum=5.0),), max_iterations=30
    )
    assert held.search["active_set"] == []
    assert held.search["active_bounds"] == [{"parameter": "l", "side": "max"}]
    assert held.theta_final["l"] == pytest.approx(free.theta_final["l"], rel=1e-6)


def test_two_limits_and_three_axes_name_the_one_that_binds(entries):
    result = optimize_finalist(
        entries["buck"],
        objective=OUTPUT_UP,
        theta_names=("l", "duty", "c"),
        bounds={"l": (0.5e-3, 4e-3), "duty": (0.2, 0.6), "c": (20e-6, 200e-6)},
        root=str(ROOT),
        constraints=(
            Constraint("peak_to_peak(v(out))", maximum=0.03),
            Constraint("max(i(l1))", maximum=4.2),
        ),
        max_iterations=40,
    )
    assert result.status == "ok"
    assert [item["metric"] for item in result.search["active_set"]] == ["max(i(l1))"]
    assert result.search["stationarity_residual"] < 1e-3


def test_a_minimum_is_a_limit_too(entries):
    result = buck(
        entries,
        objective=Objective(metric="rms(i(l1))", sense="minimize"),
        constraints=(Constraint(RIPPLE, minimum=0.6),),
    )
    assert result.status == "ok"
    assert result.search["active_set"][0]["side"] == "min"
    assert result.constraints[0]["oracle_value"] >= 0.6


def test_limits_no_design_can_meet_are_infeasible_not_ranked(entries):
    result = buck(entries, bounds=(0.5e-3, 1e-3), constraints=(Constraint(RIPPLE, maximum=0.1),))
    assert result.status == "infeasible" and not result.rankable
    assert "found no point inside the declared limits" in result.reason
    assert result.constraints[0]["verdict"] == "fail"


def test_the_same_request_gives_the_same_result(entries):
    limits = (Constraint(RIPPLE, maximum=0.8),)
    assert buck(entries, constraints=limits).as_dict() == buck(entries, constraints=limits).as_dict()


# --- the oracle's verdict ------------------------------------------------


def test_a_limit_the_oracle_sees_violated_is_reported_with_both_values(entries, monkeypatch):
    original = comparison._oracle_records

    def higher_peaks(vector):
        records = original(vector)
        for record in (records["i(l1)"], records["i(l1)"]["extrema_grid"]["event_edge"]):
            record["max"] *= 1.05
        records["i(l1)"]["peak_to_peak"] = records["i(l1)"]["max"] - records["i(l1)"]["min"]
        return records

    monkeypatch.setattr(comparison, "_oracle_records", higher_peaks)
    result = buck(entries, constraints=(Constraint(RIPPLE, maximum=0.8),))
    (verdict,) = result.constraints
    assert result.search["feasible_by_gradient_tier"] is True
    assert result.status == "infeasible" and not result.rankable
    assert verdict["gradient_value"] <= 0.8 < verdict["oracle_value"]
    assert "the oracle does not confirm it" in result.reason


def test_a_grid_too_coarse_for_the_peak_does_not_clear_a_limit():
    record = {
        "max": 3.4,
        "extrema_grid": {
            "switching_control_count": 1,
            "samples_per_shortest_switching_period": 4.0,
            "periodic_source_count": 0,
        },
    }
    (verdict,) = judge_constraints(
        (Constraint("max(i(l1))", maximum=4.1),), {"i(l1)": record}, {"max(i(l1))": 3.4}
    )
    assert verdict["verdict"] == "not_comparable" and "sample" in verdict["reason"]


# --- the engine's extremum rows ------------------------------------------


@pytest.mark.parametrize("entry_id, names", [("buck", ("l", "duty")), ("boost", ("duty",))])
def test_extrema_of_the_closed_form_cycle_match_the_oracle(entries, entry_id, names):
    entry = entries[entry_id]
    vector = DesignVector.from_model(ROOT / entry.template.model, names)
    specs = tuple(
        MetricSpec(output, statistic)
        for output in ("i(l1)", "v(out)")
        for statistic in ("min", "max", "peak_to_peak")
    )
    result = solve(vector, entry.mode_sequences[0].sequence, (), extrema=specs)
    records = comparison._oracle_records(vector)
    for spec in specs:
        oracle = records[spec.output][spec.statistic]
        # The oracle samples its waveform; a ripple is compared on its own size.
        assert result.metrics[spec.name] == pytest.approx(oracle, rel=2e-3), spec.name
    assert set(result.jacobian.metric_names) == {spec.name for spec in specs}


def test_the_ripple_derivative_is_the_closed_form_one(entries):
    entry = entries["buck"]
    vector = DesignVector.from_model(ROOT / entry.template.model, ("l",))
    spec = MetricSpec("i(l1)", "peak_to_peak")
    result = solve(vector, entry.mode_sequences[0].sequence, (), extrema=(spec,))
    inductance = vector.value("l")
    assert result.jacobian.values[0][0] == pytest.approx(
        -RIPPLE_TIMES_L / inductance**2, rel=2e-3
    )


def test_an_extremum_is_still_no_objective_and_an_integral_is_no_extremum(entries):
    entry = entries["buck"]
    vector = DesignVector.from_model(ROOT / entry.template.model, ("l",))
    sequence = entry.mode_sequences[0].sequence
    with pytest.raises(GradientEngineError, match="not an integral"):
        solve(vector, sequence, (MetricSpec("i(l1)", "peak_to_peak"),))
    with pytest.raises(GradientEngineError, match="extremum statistic"):
        solve(vector, sequence, (), extrema=(MetricSpec("i(l1)", "rms"),))


# --- the request ---------------------------------------------------------


def request(**changes):
    return {
        "schema": "pear-sim/comparison-request/v0.1",
        "root": str(ROOT),
        "objectives": [{"metric": "rms(i(l1))", "sense": "maximize"}],
        "finalists": [{"topology_id": "buck", "theta": {"l": [0.0005, 0.004]}}],
        "max_iterations": 12,
        **changes,
    }


def test_a_shared_limit_in_milliamperes_reaches_the_record_in_si(library):
    limit = {"metric": RIPPLE, "max": 800, "unit": "mA"}
    record = run_comparison_request(request(constraints=[limit]), library)
    (finalist,) = record["finalists"]
    assert finalist["constraints"][0]["max"] == pytest.approx(0.8)
    assert record["summary"]["ranked"] == 1


def test_an_infeasible_finalist_is_listed_with_its_reason(library):
    finalist = {
        "topology_id": "buck",
        "theta": {"l": [0.0005, 0.001]},
        "constraints": [{"metric": RIPPLE, "max": 0.1, "unit": "A"}],
    }
    record = run_comparison_request(request(finalists=[finalist]), library)
    (missing,) = record["not_ranked"]
    assert missing["status"] == "infeasible" and RIPPLE in missing["reason"]


def test_a_request_without_limits_keeps_the_record_it_had(library):
    record = run_comparison_request(request(max_iterations=2), library)
    assert not {"constraints", "search"} & set(record["finalists"][0])


@pytest.mark.parametrize(
    "limit, message",
    [
        ({"metric": RIPPLE, "unit": "A"}, "neither min nor max"),
        ({"metric": RIPPLE, "max": 1.0}, "unit is required"),
        ({"metric": RIPPLE, "max": 1.0, "unit": "V"}, "expected current"),
        ({"metric": RIPPLE, "max": 1.0, "unit": "A", "limit": 2}, "unknown field"),
        ({"metric": RIPPLE, "max": True, "unit": "A"}, "must be a number"),
        ({"metric": RIPPLE, "max": math.inf, "unit": "A"}, "must be finite"),
        ({"metric": RIPPLE, "min": 2.0, "max": 1.0, "unit": "A"}, "min must be below max"),
        ({"metric": "final(i(l1))", "max": 1.0, "unit": "A"}, "statistic must be one of"),
        ({"metric": "ripple", "max": 1.0, "unit": "A"}, "must read"),
        ({"metric": "mean(p(l1))", "max": 1.0, "unit": "W"}, "not a voltage"),
    ],
)
def test_a_malformed_limit_is_refused(library, limit, message):
    with pytest.raises(ConstraintError, match=message):
        run_comparison_request(request(constraints=[limit]), library)


def test_two_limits_on_one_metric_are_refused(library):
    limit = {"metric": RIPPLE, "max": 1.0, "unit": "A"}
    with pytest.raises(ComparisonError, match="constrained twice"):
        run_comparison_request(request(constraints=[limit, limit]), library)
    finalist = {"topology_id": "buck", "theta": {"l": [0.0005, 0.004]}, "constraints": [limit]}
    with pytest.raises(ComparisonError, match="repeats a shared constraint"):
        run_comparison_request(request(constraints=[limit], finalists=[finalist]), library)


def test_a_statistic_the_oracle_does_not_report_is_refused(library):
    limit = {"metric": "ripple(v(q1))", "max": 1.0, "unit": "V"}
    with pytest.raises(ComparisonError, match="does not report"):
        run_comparison_request(request(constraints=[limit]), library)


def test_the_schema_accepts_the_examples_and_refuses_what_the_loader_refuses():
    schema = json.loads((ROOT / "schema" / "comparison-request.schema.json").read_text("utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    examples = sorted((ROOT / "examples" / "comparison_requests").glob("*.json"))
    assert len(examples) >= 2
    for path in examples:
        validator.validate(json.loads(path.read_text("utf-8")))
    for limit in (
        {"metric": RIPPLE, "unit": "A"},
        {"metric": RIPPLE, "max": 1.0},
        {"metric": RIPPLE, "max": 1.0, "unit": "A", "limit": 2},
    ):
        assert not validator.is_valid(request(constraints=[limit]))
