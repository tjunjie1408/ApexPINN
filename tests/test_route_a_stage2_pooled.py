"""No-fit unit tests for the pooled 6-fold Stage 2 LOCO evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.eval.route_a_eval import PRIMARY
from apexpinn.eval.route_a_stage2_pooled import run_stage2_pooled_review


def _make_record(
    model: str,
    fold: str,
    event_id: str,
    stint_id: str,
    t0: int,
    horizon: int,
    y_true: float,
    y_pred: float,
) -> dict:
    return {
        "model": model,
        "fold": fold,
        "event_id": event_id,
        "stint_id": stint_id,
        "t0": t0,
        "horizon": horizon,
        "target_stint_lap": t0 + horizon,
        "phi": 0.06,
        "y_true": y_true,
        "y_pred": y_pred,
        "sigma_s": 0.5,
        "member_means_s": [y_pred, y_pred],
        "member_sigma_s": [0.5, 0.5],
        "quantity": {"target": "race-lap-trend-corrected lap time", "unit": "s"},
        "population": {
            "fold": fold,
            "event_id": event_id,
            "stint_id": stint_id,
            "t0_original_lap": t0,
            "horizon_actual_laps": horizon,
        },
        "conditions": {
            "model": model,
            "phi": 0.06,
            "k_min": 5,
            "validation_only": False,
            "config_status": "frozen",
            "evaluation_stage": "outer_test",
        },
        "instrument": {
            "method": "rolling original-lap protocol/v2",
            "gold_hash": "gold-hash",
            "model_hash": f"model-{model}",
            "normalization_hash": f"norm-{fold}",
            "evaluated_fold": fold,
        },
        "status": "Observed",
    }


def _make_event_row(event_id: str, fold: str) -> dict:
    def _arm(strategy_id: str, lap: int, n_stops: int, hard: bool, mean_s: float) -> dict:
        return {
            "strategy_id": strategy_id,
            "first_stop_lap": lap,
            "stop_laps": [lap] if n_stops == 1 else [lap, lap + 18],
            "n_stops": n_stops,
            "compounds": [0, 1] if hard else [2, 1],
            "mean_s": mean_s,
            "p90_s": mean_s + 2.0,
            "std_s": 1.0,
            "is_min_stint_boundary": False,
            "is_extreme_boundary": False,
        }

    return {
        "event_id": event_id,
        "fold": fold,
        "stratum": PRIMARY,
        "actual_first_stop_median": 20,
        "modal_clean_stops": 1,
        "arms": {
            "global_m2_route_a_raw_mean": _arm("1S_HM_L20", 20, 1, True, 5000.0),
            "global_m2_route_a_raw_p90": _arm("1S_HM_L20", 20, 1, True, 5002.0),
            "global_m2_v1_db_0.3_mean": _arm("1S_SM_L25", 25, 1, False, 5010.0),
            "global_m2_v1_db_0.3_p90": _arm("1S_SM_L25", 25, 1, False, 5012.0),
            "global_m2_emp_pava_mean": _arm("1S_HM_L22", 22, 1, True, 5005.0),
            "global_m2_emp_pava_p90": _arm("1S_HM_L22", 22, 1, True, 5007.0),
            "global_b0_emp_pava_mean": _arm("1S_SM_L24", 24, 1, False, 5008.0),
            "global_b0_emp_pava_p90": _arm("1S_SM_L24", 24, 1, False, 5010.0),
        },
        "h4": {
            "route_a_raw::global_boot_m2_ens5_mean": 0.96,
            "route_a_raw::global_pit_shift_m2_ens_mean": 0.99,
            "m2_v1_db_0.3::global_boot_m2_ens5_mean": 0.90,
            "m2_v1_db_0.3::global_pit_shift_m2_ens_mean": 0.98,
        },
    }


def _build_fixture(tmp_path: Path) -> tuple[dict[str, Path], Path, Path]:
    baseline_rows: list[dict] = []
    ra_eval_events: list[dict] = []
    review_paths: dict[str, Path] = {}

    for idx in range(1, 7):
        fold = f"F{idx}"
        is_high = idx in (5, 6)
        lr = 0.1 if is_high else 0.0001
        collapsed = 3 if is_high else 0
        min_rho = -0.00007 if is_high else 0.005

        ra_recs = []
        v1_recs = []
        for race_idx in range(2):
            eid = f"2023_track_{fold}_{race_idx}"
            sid = f"{eid}_car0"
            for h in (1, 3, 5, 10):
                ra_recs.append(_make_record("M2_route_a", fold, eid, sid, 10, h, 90.0, 90.2))
                v1_recs.append(_make_record("M2_v1", fold, eid, sid, 10, h, 90.0, 90.4))
                for model_name in ("B0", "B1", "B2", "B3"):
                    baseline_rows.append(_make_record(model_name, fold, eid, sid, 10, h, 90.0, 90.6))

        import_dir = tmp_path / f"imp_{fold}" / "verified"
        ra_job = import_dir / "run" / "jobs" / f"M2_route_a_{fold}_mid"
        ra_job.mkdir(parents=True, exist_ok=True)
        ra_path = ra_job / "forecasts.jsonl"
        ra_path.write_text("\n".join(json.dumps(r) for r in ra_recs) + "\n", encoding="utf-8")

        v1_job = tmp_path / f"v1_{fold}"
        v1_job.mkdir(parents=True, exist_ok=True)
        v1_path = v1_job / "forecasts.jsonl"
        v1_path.write_text("\n".join(json.dumps(r) for r in v1_recs) + "\n", encoding="utf-8")

        ev_rows = [_make_event_row(f"2023_track_{fold}_0", fold)]
        ra_eval_events.extend(ev_rows)
        ev_key = "f4_events" if fold == "F4" else "fold_events"

        rev = {
            "schema": "test",
            "evidence": "Observed",
            "fold": fold,
            "mode": "loco",
            "phi_label": "mid",
            "verdict": "HOLD_FOR_USER_REVIEW",
            "failed_gates": ["s5b_alignment_vs_m2_v1"],
            "conditions": {
                "selection": {
                    "trial": 7 if is_high else 0,
                    "parameters": {"learning_rate": lr},
                    "rmse_primary_s": 0.9,
                }
            },
            "sources": {
                "import_dir": str(import_dir),
                "ra_forecasts_sha256": digest(ra_path),
                "m2_v1_forecasts_sha256": digest(v1_path),
                "m2_v1_saved_meta": {"job_dir": str(v1_job), "learning_rate": lr},
                "baseline_mid_parquet_sha256": "",
            },
            "gates": {
                "physics_identifiability": {
                    "passed": not is_high,
                    "sub_gates": {
                        "zero_collapsed_members": {
                            "passed": not is_high,
                            "collapsed_members_count": collapsed,
                        },
                        "non_saturation_at_bounds": {
                            "passed": not is_high,
                            "within_s1_profile_box": {"k": not is_high},
                        },
                        "strict_wear_ordering_above_2x_floor": {
                            "passed": not is_high,
                            "min_rho_margin_over_2x_floor": min_rho,
                        },
                        "gauges_and_centered_stint_residuals": {
                            "passed": True,
                            "max_abs_log_severity_sum": 1e-16,
                            "max_abs_centered_stint_offset_mean": 1e-17,
                        },
                        "severity_slope_pearson_r_gt_0p5": {
                            "passed": True,
                            "n_paired_circuits": 19,
                            "ensemble_pearson_r": 0.90,
                        },
                        "adjacent_compound_delta_b_bounds": {
                            "passed": True,
                            "min_step_s": -0.2,
                            "max_step_s": 0.1,
                        },
                    },
                },
                "forecast_parity": {
                    "passed": True,
                    "primary_rmse_route_a_s": 0.2,
                    "primary_rmse_m2_v1_s": 0.4,
                    "primary_rmse_b0_s": 0.6,
                    "primary_vs_m2_v1_bootstrap": {
                        "rel_rmse_reduction": 0.5,
                        "ci95_low": 0.4,
                        "ci95_high": 0.6,
                    },
                    "primary_vs_b0_bootstrap": {
                        "rel_rmse_reduction": 0.66,
                        "ci95_low": 0.5,
                        "ci95_high": 0.7,
                    },
                    "horizons": {"5": {"n_forecasts": 2}},
                },
                "raw_strategy_sanity": {
                    "n_primary_events": 1,
                    "primary_arms": {
                        "global_m2_route_a_raw_mean": {
                            "hard_usage_rate": 1.0,
                            "gap_mean_laps": 0.0,
                            "modal_stop_agreement_rate": 1.0,
                        },
                        "global_m2_v1_db_0.3_mean": {
                            "hard_usage_rate": 0.0,
                            "gap_mean_laps": 5.0,
                            "modal_stop_agreement_rate": 1.0,
                        },
                    },
                    "sub_gates": {
                        "h4_tau_vs_m2_v1": {
                            "route_a_raw": {"global_boot_m2_ens5_mean": {"mean_tau": 0.96}},
                            "m2_v1_db_0.3": {"global_boot_m2_ens5_mean": {"mean_tau": 0.90}},
                        }
                    },
                },
            },
            "table_audits": [
                {"circuit_id": "t0", "members_with_end_of_race_shape_crossover": 5 if is_high else 0}
            ],
            ev_key: ev_rows,
        }
        rev_path = tmp_path / f"rev_{fold}" / "review.json"
        write_json(rev_path, rev)
        review_paths[fold] = rev_path

    b_parquet = tmp_path / "phi_mid.parquet"
    pd.DataFrame(baseline_rows).to_parquet(b_parquet, index=False)
    b_sha = digest(b_parquet)
    for rev_path in review_paths.values():
        data = json.loads(rev_path.read_text(encoding="utf-8"))
        data["sources"]["baseline_mid_parquet_sha256"] = b_sha
        write_json(rev_path, data)

    ra_eval_path = tmp_path / "route_a_eval.json"
    write_json(ra_eval_path, {"events": ra_eval_events})
    return review_paths, b_parquet, ra_eval_path


def test_pooled_review_handles_f4_schema_and_regimes(tmp_path: Path) -> None:
    review_paths, b_parquet, ra_eval_path = _build_fixture(tmp_path)
    out_dir = tmp_path / "pooled_out"
    result = run_stage2_pooled_review(
        repo_root=tmp_path,
        review_paths=review_paths,
        baseline_parquet_path=b_parquet,
        route_a_eval_path=ra_eval_path,
        out_dir=out_dir,
        bootstrap_draws=20,
        seed=0,
    )
    ga = result["gates"]["physics_identifiability"]
    assert ga["folds_all_6_passed"] == 4
    assert ga["low_lr_regime"]["folds"] == ["F1", "F2", "F3", "F4"]
    assert ga["high_lr_regime"]["folds"] == ["F5", "F6"]
    assert ga["collapsed_members_total"] == 6
    assert result["gates"]["forecast_parity"]["horizons"]["5"]["n_forecasts"] == 12
    assert result["gates"]["raw_strategy_sanity"]["n_primary_events"] == 6
    assert result["verdict"] == "HOLD_FOR_USER_REVIEW"
    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "\u2014" not in report_text
    verification = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
    assert "internal_recomputation_note" in verification

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_stage2_pooled_review(
            repo_root=tmp_path,
            review_paths=review_paths,
            baseline_parquet_path=b_parquet,
            route_a_eval_path=ra_eval_path,
            out_dir=out_dir,
            bootstrap_draws=10,
            seed=0,
        )

    rerun = run_stage2_pooled_review(
        repo_root=tmp_path,
        review_paths=review_paths,
        baseline_parquet_path=b_parquet,
        route_a_eval_path=ra_eval_path,
        out_dir=out_dir,
        bootstrap_draws=10,
        seed=0,
        overwrite=True,
    )
    assert rerun["verdict"] == "HOLD_FOR_USER_REVIEW"


def test_pooled_review_rejects_hash_tamper_and_protected_out_dir(tmp_path: Path) -> None:
    review_paths, b_parquet, ra_eval_path = _build_fixture(tmp_path)
    tampered = json.loads(review_paths["F1"].read_text(encoding="utf-8"))
    tampered["sources"]["ra_forecasts_sha256"] = "0" * 64
    write_json(review_paths["F1"], tampered)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_stage2_pooled_review(
            repo_root=tmp_path,
            review_paths=review_paths,
            baseline_parquet_path=b_parquet,
            route_a_eval_path=ra_eval_path,
            out_dir=tmp_path / "out",
            bootstrap_draws=10,
        )

    repo_root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="protected path"):
        run_stage2_pooled_review(
            repo_root=repo_root,
            out_dir=repo_root / "reports" / "bad_pooled_out",
        )
