"""No-fit tests for the Route A evaluator, summaries and report CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from apexpinn.eval import route_a_eval as route_a
from apexpinn.eval.strategy_eval import EventReference
from apexpinn.sim.simulator import summarize_simulation
from apexpinn.sim.tables import DegTables

M2_MEAN = "global_m2_emp_pava_mean"
M2_P90 = "global_m2_emp_pava_p90"
B0_MEAN = "global_b0_emp_pava_mean"
B0_P90 = "global_b0_emp_pava_p90"
M2_SEVERITY = "global_m2_h2_sev_emp_pava_mean"
B0_SEVERITY = "global_b0_h2_sev_emp_pava_mean"
LOCAL = "local_m2_emp_pava_mean"
H4_M2 = "global_pit_shift_m2_ens_mean"
H4_B0 = "global_pit_shift_b0_mean"


def _arm(first: int, n_stops: int = 1) -> dict[str, Any]:
    return {
        "first_stop_lap": first,
        "n_stops": n_stops,
        "compounds": [0, 2],
        "is_extreme_boundary": False,
        "is_min_stint_boundary": False,
    }


@pytest.fixture
def events() -> list[dict[str, Any]]:
    base = {"actual_first_stop_median": 20, "race_length": 60, "stratum": route_a.PRIMARY}
    return [
        {
            **base,
            "event_id": "2023_monza",
            "actual_stops": [20],
            "modal_clean_stops": 1,
            "arms": {
                M2_MEAN: _arm(19),
                M2_P90: _arm(18, 2),
                B0_MEAN: _arm(24, 2),
                B0_P90: _arm(25),
                LOCAL: _arm(10),
            },
            "h4": {H4_M2: 0.8, H4_B0: 0.7},
        },
        {
            **base,
            "event_id": "2024_monza",
            "actual_stops": [20, 40],
            "modal_clean_stops": 2,
            "arms": {
                M2_MEAN: _arm(22, 2),
                M2_P90: _arm(20, 2),
                B0_MEAN: _arm(16),
                B0_P90: _arm(17),
                M2_SEVERITY: _arm(21, 2),
                B0_SEVERITY: _arm(22, 2),
                LOCAL: _arm(20, 2),
            },
            "h4": {H4_M2: 0.9, H4_B0: 0.8},
        },
        {
            **base,
            "event_id": "2024_melbourne",
            "actual_stops": [20],
            "modal_clean_stops": 1,
            "arms": {
                M2_MEAN: _arm(30),
                M2_P90: _arm(32),
                B0_MEAN: None,
                B0_P90: None,
                M2_SEVERITY: _arm(23),
                B0_SEVERITY: None,
            },
            "h4": {H4_M2: 1.0, H4_B0: None},
        },
        {
            **base,
            "event_id": "2023_monaco",
            "stratum": route_a.SECONDARY,
            "actual_stops": [20],
            "modal_clean_stops": 1,
            "arms": {M2_MEAN: _arm(30), B0_MEAN: _arm(21)},
            "h4": {H4_M2: 0.3},
        },
    ]


def test_summary_uses_paired_and_matched_cohorts(events):
    summary = route_a.summarize_route_a_events(events, excluded_unsupported_events=1, wall_time_s=2.5)
    assert summary["primary_arms"][M2_MEAN]["n_events"] == 3
    assert summary["primary_b0_paired_arms"][M2_MEAN]["n_events"] == 2
    assert summary["primary_1stop_arms"][M2_MEAN]["gap_median_laps"] == 5.5
    assert summary["primary_2stop_arms"][M2_MEAN]["gap_median_laps"] == 2
    assert summary["secondary_arms"][M2_MEAN]["n_events"] == 1
    assert summary["primary_arms"][LOCAL]["window_boundary_rate"] == 0.5
    assert summary["secondary_arms"][M2_MEAN]["window_boundary_rate"] is None
    assert summary["secondary_arms"][LOCAL]["window_boundary_rate"] is None
    assert summary["h2_2024_matched_event_ids"] == ["2024_monza", "2024_melbourne"]
    matched = summary["h2_2024_matched_arms"]
    assert set(matched) == set(route_a.H2_ARMS)
    assert matched[M2_MEAN]["gap_median_laps"] == 6
    assert matched[M2_SEVERITY]["gap_median_laps"] == 2
    assert matched[B0_MEAN]["n_events"] == matched[B0_SEVERITY]["n_events"] == 1
    assert summary["h4_global_primary"][H4_B0]["n_events"] == 2
    assert summary["h4_global_secondary"][H4_M2]["mean_tau"] == pytest.approx(0.3)

    paired = summary["primary_b0_paired_bootstrap"]
    assert paired["mean"] == {
        "n_events": 2,
        "gap_diff_mean_laps": -2.5,
        "ci95_low": -3.0,
        "ci95_high": -2.0,
        "stop_match_diff_mean": 1.0,
        "stop_match_ci95_low": 1.0,
        "stop_match_ci95_high": 1.0,
    }
    assert paired["p90"]["gap_diff_mean_laps"] == -3.0
    assert paired["p90"]["stop_match_diff_mean"] == 0.0
    assert paired["p90"]["stop_match_ci95_low"] == -1.0
    assert paired["p90"]["stop_match_ci95_high"] == 1.0


def test_cli_report_only_round_trip(tmp_path, events):
    cal = {
        "emp_offsets": {
            "F1": {
                "offsets_hms_s": [0, -0.1, -0.3],
                "n_pairs_hm": 12,
                "n_pairs_mh": 15,
                "n_pairs_ms": 4,
                "n_pairs_sm": 30,
            }
        },
        "severity_2024": {
            "monza": {"source_seasons": [2023], "n_stints": 12, "raw_ratio": 1.2, "severity_scale": 1.2}
        },
    }
    payload = {
        "conditions": {"prospective_config_prepared": True},
        "summary": {"excluded_unsupported_events": 1, "wall_time_s": 2.5},
        "events": events,
    }
    cal_path = tmp_path / "route_a_calibration.json"
    cal_path.write_text(json.dumps(cal), encoding="utf-8")
    eval_path = tmp_path / "route_a_eval.json"
    eval_path.write_text(json.dumps(payload), encoding="utf-8")

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/run_route_a_eval.py"), "--report-only", "--out", str(tmp_path)],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=45,
        check=True,
    )
    assert "Route A report written" in result.stdout
    rebuilt = json.loads(eval_path.read_text(encoding="utf-8"))
    assert rebuilt["events"] == events
    assert json.loads(cal_path.read_text(encoding="utf-8")) == cal
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert route_a.render_route_a_report(cal, rebuilt, out_dir=tmp_path) == report
    assert route_a.rebuild_route_a_report(tmp_path) == rebuilt
    assert "\u2014" not in report
    assert "| Median abs(rec - act) (laps) |" in report
    assert "|rec - act|" not in report
    assert "## Global H4 Kendall tau" in report
    assert "m2_route_a_v1.yaml` status: prepared" in report


@pytest.mark.parametrize("invalid_split", ["holdout", None, pd.NA])
def test_rejects_non_development_rows(invalid_split):
    frame = pd.DataFrame({"dataset_split": pd.Series(["development", invalid_split], dtype="string")})
    with pytest.raises(ValueError, match="only development"):
        route_a._require_development(frame)


def test_event_arm_wiring_reuses_rollouts_and_preserves_h4_draws(monkeypatch):
    calls = []
    b0_builds = []
    predictor = SimpleNamespace(model_hash="saved_m2")
    key = object()
    empirical = (0.0, -0.1, -0.2)

    def tables(predictor, allocation, *, race_length, **kwargs):
        assert kwargs["q_value"] == 0.5
        assert kwargs["noise_mode"] == "calibrated_h5"
        return DegTables(
            np.zeros((5, 3, race_length)),
            np.arange(5, dtype=float),
            tuple(allocation.values()),
            empirical,
            predictor.model_hash,
            metadata=kwargs,
        )

    def unavailable_b0(*args, **kwargs):
        b0_builds.append(kwargs)
        return None

    def rollout(tables, batch, race, *, n_rollouts, key):
        calls.append((tables, batch, race, n_rollouts, key))
        values = np.full((len(batch.specs), n_rollouts), 10.0)
        values[0] = [1.0, 1.0, 1.0, 9.0]
        values[1] = 4.0
        return summarize_simulation(batch.strategy_ids, values)

    monkeypatch.setattr(route_a, "build_race_tables_from_m2", tables)
    monkeypatch.setattr(route_a, "build_race_tables_from_b0", unavailable_b0)
    monkeypatch.setattr(route_a, "simulate", rollout)
    ev = EventReference(
        event_id="2024_melbourne",
        fold="F3",
        circuit_id="melbourne",
        race_length=20,
        base_pace_s=90.0,
        n_finishers=10,
        n_clean_green_12_finishers=10,
        median_finisher_stops=1.0,
        modal_clean_stops=1,
        actual_first_stop_median=10,
        actual_stops=(10,),
        stratum=route_a.PRIMARY,
        pit_loss_status="supported",
        circuit_q_mean_scenario=0.7,
    )
    pit = SimpleNamespace(median_s=20.0, iqr_s=4.0, samples_s=(18.0, 22.0))
    boot_indices = np.array([[4, 4, 2, 1, 0]])
    row = route_a._evaluate_event(
        ev,
        pit,
        predictor,
        {},
        {"HARD": "C1", "MEDIUM": "C2", "SOFT": "C3"},
        phi=0.06,
        q_global=0.5,
        empirical_offsets=empirical,
        severity_scale=1.2,
        n_rollouts=4,
        key=key,
        boot_indices=boot_indices,
    )
    arms = row["arms"]
    assert len(arms) == 19
    assert arms[M2_MEAN]["strategy_id"] != arms[M2_P90]["strategy_id"]
    assert arms[B0_MEAN] is arms[B0_P90] is arms[B0_SEVERITY] is None
    assert "compounds" not in arms["global_naive_midpoint"]
    assert arms[M2_SEVERITY] is not None
    assert b0_builds[-1]["severity_scale"] == 1.2
    assert len(calls) == 11  # Six global scores, two local scores, two shifts and one member draw.
    assert {call[2].pit_loss_shift_s for call in calls} == {-2.0, 0.0, 2.0}
    assert all(call[3] == 4 and call[4] is key for call in calls)
    assert calls[2][0].metadata["compound_offsets_s"] == empirical
    assert calls[5][0].metadata["severity_scale"] == 1.2
    np.testing.assert_array_equal(calls[-1][0].member_noise_s, boot_indices[0])
    assert row["h4"][H4_B0] is None
