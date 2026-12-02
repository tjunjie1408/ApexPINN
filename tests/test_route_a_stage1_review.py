"""No-fit unit tests for the Branch 2 Stage 1 Go/No-Go gate evaluator."""

from __future__ import annotations

import numpy as np
import pytest

from apexpinn.eval.protocol import ForecastRecord
from apexpinn.eval.route_a_eval import B0_PAVA, M2_PAVA, PRIMARY
from apexpinn.eval.route_a_stage1_review import (
    M2_V1_GLOBAL_ARM,
    RAW_ROUTE_A_ARM,
    build_raw_route_a_race_tables,
    evaluate_forecast_parity,
    evaluate_physics_identifiability,
    evaluate_stage1_raw_strategy,
    render_stage1_report,
)
from apexpinn.models.ode_route_a import CircuitSeverityODEModel
from apexpinn.physics.monotone_residuals import MonotonePhysicsParams


def _synthetic_physics_payload(*, delta_b_step_fail: bool = False, min_margin: float = 0.005):
    circuits = ["bahrain", "barcelona"]
    members = []
    final_fits = []
    for m in range(5):
        delta_b = [0.05, 0.02, 0.0, -0.05, -0.04]
        if delta_b_step_fail and m == 2:
            delta_b = [0.05, 0.02, 0.0, 0.35, -0.04]
        adj = np.diff(delta_b).tolist()
        rho = [0.02, 0.03, 0.04, 0.05, 0.06]
        inc = np.diff(rho, prepend=0.0).tolist()
        sev = {"bahrain": 1.1, "barcelona": 1.0 / 1.1}
        members.append(
            {
                "k": [0.2] * 5,
                "rho": rho,
                "rho_increments": inc,
                "min_rho_margin_over_2x_floor": min_margin,
                "gamma": [1.5] * 5,
                "h_opt": [0.5] * 5,
                "kappa": 1.2,
                "compound_delta_b": delta_b,
                "adjacent_delta_b_steps": adj,
                "circuit_severity": sev,
                "log_severity_sum": 0.0,
                "collapsed": False,
                "severity_slope_pearson_r": 0.8,
            }
        )
        final_fits.append({"centered_stint_offset_means": {str(i): 0.0 for i in range(5)}})
    job = {"final_fits": final_fits}
    diag = {
        "collapsed_members": 0,
        "paired_circuits": circuits,
        "empirical_circuit_slopes": {
            "bahrain": {"median_s_per_lap": 0.12, "n_stints": 20},
            "barcelona": {"median_s_per_lap": 0.05, "n_stints": 20},
        },
        "ensemble_mean_severity": {"bahrain": 1.1, "barcelona": 1.0 / 1.1},
        "severity_slope_pearson_r": 1.0,
        "members": members,
        "support": {
            "compounds_connected_to_c3_by_circuit": ["C1", "C2", "C3", "C4", "C5"],
            "compounds_connected_to_c3_by_session_driver": ["C1", "C2", "C3", "C4", "C5"],
        },
    }
    return job, diag, circuits


def test_physics_gate_passes_and_catches_delta_b_violation() -> None:
    job, diag, circuits = _synthetic_physics_payload()
    res = evaluate_physics_identifiability(job, diag, train_circuit_ids=circuits)
    assert res["passed"] is True

    bad_job, bad_diag, _ = _synthetic_physics_payload(delta_b_step_fail=True)
    bad = evaluate_physics_identifiability(bad_job, bad_diag, train_circuit_ids=circuits)
    assert bad["passed"] is False
    assert bad["sub_gates"]["adjacent_compound_delta_b_bounds"]["passed"] is False


def test_raw_route_a_tables_apply_delta_b_once_after_anchoring() -> None:
    physics = MonotonePhysicsParams.from_constrained(
        k=0.3,
        rho=[0.02, 0.03, 0.04, 0.05, 0.06],
        gamma=1.0,
        h_opt=0.5,
        kappa=1.0,
        compound_delta_b=[-0.2, -0.1, 0.0, 0.08, 0.15],
    )
    model = CircuitSeverityODEModel.init(["bahrain", "barcelona"], physics=physics)
    allocation = {"HARD": "C2", "MEDIUM": "C3", "SOFT": "C4"}
    tables, audit = build_raw_route_a_race_tables(
        [model],
        allocation,
        circuit_id="budapest",
        race_length=10,
        q_value=0.5,
        model_hash="test_hash",
    )
    assert audit["severities_used"] == [pytest.approx(1.0)]
    assert audit["pava_applied"] is False
    assert tables.compound_names == ("C2", "C3", "C4")
    expected_stored = [float(np.asarray(model.physics.compound_delta_b)[i]) for i in (1, 2, 3)]
    assert tables.compound_offsets_s == pytest.approx(tuple(expected_stored), abs=1e-12)

    # Each compound curve minimum equals its learned delta_b (shape anchored to 0, offset added 1x).
    for j, expected_db in enumerate(expected_stored):
        assert float(np.min(tables.values_s[0, j])) == pytest.approx(expected_db, abs=1e-12)


def _rec(model: str, event: str, stint: str, t0: int, y_true: float, y_pred: float) -> ForecastRecord:
    return ForecastRecord(
        model=model,
        fold="F4",
        event_id=event,
        stint_id=stint,
        t0=t0,
        horizon=5,
        target_stint_lap=t0 + 5,
        phi=0.06,
        y_true=y_true,
        y_pred=y_pred,
        sigma_s=1.0,
        member_means_s=(y_pred,),
        member_sigma_s=(1.0,),
        quantity={"target": "lap", "unit": "s"},
        population={"fold": "F4", "event_id": event, "stint_id": stint, "t0_original_lap": t0},
        conditions={"phi": 0.06, "model": model, "validation_only": False},
        instrument={"gold_hash": "g", "normalization_hash": "n"},
    )


def test_forecast_parity_checks_2pct_threshold_and_key_mismatch() -> None:
    ra = [
        _rec("M2_route_a", "2023_spa", "s1", 5, 100.0, 101.0),
        _rec("M2_route_a", "2024_spa", "s2", 6, 100.0, 101.0),
    ]
    m2 = [
        _rec("M2", "2023_spa", "s1", 5, 100.0, 101.0),
        _rec("M2", "2024_spa", "s2", 6, 100.0, 101.0),
    ]
    b0 = [
        _rec("B0", "2023_spa", "s1", 5, 100.0, 102.0),
        _rec("B0", "2024_spa", "s2", 6, 100.0, 102.0),
    ]
    out = evaluate_forecast_parity(ra, m2, {"B0": b0}, bootstrap_draws=20, bootstrap_seed=0)
    assert out["passed"] is True
    assert out["primary_m2_v1_rmse_ratio_minus_one"] == pytest.approx(0.0)

    # Key mismatch must raise.
    with pytest.raises(ValueError, match="identical nonempty forecast keys"):
        evaluate_forecast_parity(ra, m2[:1], {"B0": b0}, bootstrap_draws=20)


def test_strategy_gate_and_report_rendering_have_no_em_dash() -> None:
    def _arm(lap: int, n_stops: int, compounds: list[int]):
        return {
            "strategy_id": "test",
            "first_stop_lap": lap,
            "n_stops": n_stops,
            "compounds": compounds,
            "is_extreme_boundary": False,
            "is_min_stint_boundary": False,
        }

    events = [
        {
            "event_id": "2023_spa",
            "fold": "F4",
            "circuit_id": "spa",
            "race_length": 44,
            "stratum": PRIMARY,
            "actual_first_stop_median": 15,
            "modal_clean_stops": 2,
            "actual_stops": [15, 30],
            "arms": {
                f"{RAW_ROUTE_A_ARM}_mean": _arm(15, 2, [0, 1, 1]),
                f"{RAW_ROUTE_A_ARM}_p90": _arm(15, 2, [0, 1, 1]),
                f"{M2_V1_GLOBAL_ARM}_mean": _arm(20, 1, [1, 2]),
                f"{M2_PAVA}_mean": _arm(16, 2, [0, 1, 2]),
                f"{B0_PAVA}_mean": _arm(21, 1, [0, 1]),
            },
            "h4": {
                "route_a_raw::global_boot_m2_ens5_mean": 0.96,
                "m2_v1_db_0.3::global_boot_m2_ens5_mean": 0.91,
                "route_a_raw::global_pit_shift_m2_ens_mean": 0.94,
                "m2_v1_db_0.3::global_pit_shift_m2_ens_mean": 0.90,
            },
        }
    ]
    gc = evaluate_stage1_raw_strategy(events)
    assert gc["passed"] is True

    job, diag, circuits = _synthetic_physics_payload()
    ga = evaluate_physics_identifiability(job, diag, train_circuit_ids=circuits)
    gb = {
        "passed": True,
        "primary_m2_v1_rmse_ratio_minus_one": -0.05,
        "primary_rmse_route_a_s": 0.76,
        "primary_rmse_m2_v1_s": 0.80,
        "primary_rmse_b0_s": 0.95,
        "horizons": {
            "5": {
                "n_forecasts": 10,
                "M2_route_a": {"rmse": 0.76, "crps": 0.42, "coverage_90": 0.95},
                "references": {
                    "M2_v1": {"rmse": 0.80, "rel_rmse_reduction": 0.05, "ci95_low": 0.01, "ci95_high": 0.09},
                    "B0": {"rmse": 0.95, "rel_rmse_reduction": 0.20, "ci95_low": 0.10, "ci95_high": 0.30},
                },
            }
        },
    }
    report = render_stage1_report(
        {
            "verdict": "PASS",
            "failed_gates": [],
            "wall_time_s": 1.2,
            "conditions": {
                "n_rollouts": 256,
                "seed": 0,
                "selection": {"trial": 0, "parameters": {"learning_rate": 1e-4}},
            },
            "gates": {"physics_identifiability": ga, "forecast_parity": gb, "raw_strategy_sanity": gc},
            "f4_events": events,
        }
    )
    assert "\u2014" not in report
    assert "Overall Stage 1 Verdict" in report
