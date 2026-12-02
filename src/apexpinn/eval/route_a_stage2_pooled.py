"""Zero-fit pooled 6-fold LOCO aggregation and gate audit across Branch 2 Stage 2 reviews (F1..F6)."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.eval.protocol import ForecastRecord, score_forecasts
from apexpinn.eval.route_a_eval import (
    B0_PAVA,
    EVENT_BOOTSTRAP_DRAWS,
    EVENT_BOOTSTRAP_SEED,
    M2_PAVA,
    PRIMARY,
    SECONDARY,
    _aggregate_global_h4,
    _aggregate_route_a_arm,
)
from apexpinn.eval.route_a_stage1_review import (
    FROZEN_BASELINE_MID_PARQUET,
    FROZEN_ROUTE_A_EVAL_JSON,
    M2_V1_GLOBAL_ARM,
    RAW_ROUTE_A_ARM,
    _fmt_pct,
    _fmt_signed_pct,
    evaluate_forecast_parity,
    load_baseline_parquet_records,
    load_forecast_jsonl,
)
from apexpinn.eval.route_a_stage2_review import STAGE2_FOLDS, _check_safe_stage2_out_dir

DEFAULT_POOLED_OUT_DIR = Path("data/reviews/route_a_stage2_pooled_6fold_20261202")
HIGH_LR_THRESHOLD = 0.01

DEFAULT_STAGE2_REVIEW_PATHS: dict[str, Path] = {
    "F1": Path("data/reviews/route_a_stage2_f1_review_20261127/review.json"),
    "F2": Path("data/reviews/route_a_stage2_f2_review_20261129/review.json"),
    "F3": Path("data/reviews/route_a_stage2_f3_review_20261130/review.json"),
    "F4": Path("data/reviews/route_a_stage1_f4_review_20261125/review.json"),
    "F5": Path("data/reviews/route_a_stage2_f5_review_20261201/review.json"),
    "F6": Path("data/reviews/route_a_stage2_f6_review_20261202/review.json"),
}

POOLED_STRATEGY_ARMS: tuple[str, ...] = (
    f"{RAW_ROUTE_A_ARM}_mean",
    f"{RAW_ROUTE_A_ARM}_p90",
    f"{M2_V1_GLOBAL_ARM}_mean",
    f"{M2_V1_GLOBAL_ARM}_p90",
    f"{M2_PAVA}_mean",
    f"{M2_PAVA}_p90",
    f"{B0_PAVA}_mean",
    f"{B0_PAVA}_p90",
)


def _check_safe_pooled_out_dir(out_dir: Path, repo_root: Path) -> None:
    _check_safe_stage2_out_dir(out_dir, repo_root)
    resolved = out_dir.resolve()
    protected_rels = (
        "reports",
        "paper",
        "src",
        "scripts",
        "tests",
        *(path.parent.as_posix() for path in DEFAULT_STAGE2_REVIEW_PATHS.values()),
    )
    for base in (repo_root.resolve(), Path.cwd().resolve()):
        for rel in protected_rels:
            target = (base / rel).resolve()
            if resolved == target or resolved.is_relative_to(target):
                raise ValueError(f"refusing to write pooled Stage 2 review into protected path {resolved}")


def _resolve_repo_path(raw: str | Path, repo_root: Path) -> Path:
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (repo_root / candidate).resolve()


def _resolve_ra_forecasts_path(fold: str, review: Mapping[str, Any], repo_root: Path) -> Path:
    sources = review["sources"]
    if sources.get("ra_forecasts_path"):
        return _resolve_repo_path(sources["ra_forecasts_path"], repo_root)
    import_dir = _resolve_repo_path(sources["import_dir"], repo_root)
    return import_dir / "run" / "jobs" / f"M2_route_a_{fold}_mid" / "forecasts.jsonl"


def _resolve_m2_v1_forecasts_path(review: Mapping[str, Any], repo_root: Path) -> Path:
    sources = review["sources"]
    if sources.get("m2_v1_frozen_ref") and sources["m2_v1_frozen_ref"].get("forecasts_path"):
        return _resolve_repo_path(sources["m2_v1_frozen_ref"]["forecasts_path"], repo_root)
    job_dir = sources["m2_v1_saved_meta"]["job_dir"]
    return _resolve_repo_path(job_dir, repo_root) / "forecasts.jsonl"


def _fold_events(review: Mapping[str, Any]) -> list[dict[str, Any]]:
    events = review.get("fold_events")
    if events is None:
        events = review.get("f4_events")
    if not isinstance(events, list) or not events:
        raise ValueError(f"fold {review.get('fold')} missing non-empty event results")
    return [dict(item) for item in events]


def _check_record_alignment(
    ra_records: Sequence[ForecastRecord],
    ref_records: Sequence[ForecastRecord],
    ref_name: str,
) -> None:
    if len(ra_records) != len(ref_records):
        raise ValueError(
            f"forecast count mismatch: Route A ({len(ra_records)}) vs {ref_name} ({len(ref_records)})"
        )
    ra_by_key = {rec.key: rec for rec in ra_records}
    if len(ra_by_key) != len(ra_records):
        raise ValueError("duplicate ForecastRecord keys in pooled Route A forecasts")
    ref_by_key = {rec.key: rec for rec in ref_records}
    if len(ref_by_key) != len(ref_records):
        raise ValueError(f"duplicate ForecastRecord keys in pooled {ref_name} forecasts")
    if ra_by_key.keys() != ref_by_key.keys():
        raise ValueError(f"pooled forecast key mismatch between Route A and {ref_name}")
    for key, left in ra_by_key.items():
        if left.y_true != ref_by_key[key].y_true:
            raise ValueError(f"y_true mismatch between Route A and {ref_name} for key {key}")


def _paired_arm_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    candidate_arm: str,
    reference_arm: str,
    *,
    n_draws: int,
    seed: int,
) -> dict[str, Any]:
    diffs: list[tuple[float, float, float]] = []
    for row in rows:
        cand = row["arms"].get(candidate_arm)
        ref = row["arms"].get(reference_arm)
        if cand is None or ref is None:
            continue
        actual = float(row["actual_first_stop_median"])
        modal = int(row["modal_clean_stops"])
        cand_hard = float(cand.get("hard_used", "HARD" in str(cand.get("compounds", ""))))
        ref_hard = float(ref.get("hard_used", "HARD" in str(ref.get("compounds", ""))))
        if "compounds" in cand and isinstance(cand["compounds"], Sequence):
            cand_hard = float(0 in cand["compounds"])
        if "compounds" in ref and isinstance(ref["compounds"], Sequence):
            ref_hard = float(0 in ref["compounds"])
        diffs.append(
            (
                abs(float(cand["first_stop_lap"]) - actual) - abs(float(ref["first_stop_lap"]) - actual),
                float(int(cand["n_stops"]) == modal) - float(int(ref["n_stops"]) == modal),
                cand_hard - ref_hard,
            )
        )
    if not diffs:
        return {
            "candidate_arm": candidate_arm,
            "reference_arm": reference_arm,
            "n_events": 0,
            "gap_diff_mean_laps": None,
            "gap_ci95_low": None,
            "gap_ci95_high": None,
            "stop_match_diff_mean": None,
            "stop_match_ci95_low": None,
            "stop_match_ci95_high": None,
            "hard_usage_diff_mean": None,
            "hard_usage_ci95_low": None,
            "hard_usage_ci95_high": None,
        }
    arr = np.asarray(diffs, dtype=np.float64)
    draws = np.random.default_rng(seed).integers(0, len(arr), size=(n_draws, len(arr)))
    means = arr.mean(axis=0)
    low, high = np.percentile(arr[draws].mean(axis=1), (2.5, 97.5), axis=0)
    return {
        "candidate_arm": candidate_arm,
        "reference_arm": reference_arm,
        "n_events": len(arr),
        "gap_diff_mean_laps": float(means[0]),
        "gap_ci95_low": float(low[0]),
        "gap_ci95_high": float(high[0]),
        "stop_match_diff_mean": float(means[1]),
        "stop_match_ci95_low": float(low[1]),
        "stop_match_ci95_high": float(high[1]),
        "hard_usage_diff_mean": float(means[2]),
        "hard_usage_ci95_low": float(low[2]),
        "hard_usage_ci95_high": float(high[2]),
    }


def _reconcile_fold_h5_rmse(
    fold: str,
    ra_records: Sequence[ForecastRecord],
    m2_v1_records: Sequence[ForecastRecord],
    review: Mapping[str, Any],
) -> float:
    gb = review["gates"]["forecast_parity"]
    ra_h5 = [r for r in ra_records if r.horizon == 5]
    v1_h5 = [r for r in m2_v1_records if r.horizon == 5]
    ra_rmse = float(np.sqrt(np.mean([(r.y_pred - r.y_true) ** 2 for r in ra_h5])))
    v1_rmse = float(np.sqrt(np.mean([(r.y_pred - r.y_true) ** 2 for r in v1_h5])))
    diff_ra = abs(ra_rmse - float(gb["primary_rmse_route_a_s"]))
    diff_v1 = abs(v1_rmse - float(gb["primary_rmse_m2_v1_s"]))
    max_diff = max(diff_ra, diff_v1)
    if max_diff > 1e-12:
        raise ValueError(f"{fold} h=5 RMSE reconciliation diff {max_diff} exceeds 1e-12")
    return float(max_diff)


def _summarize_group_a(per_fold_meta: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    folds_passed = [row["fold"] for row in per_fold_meta if row["group_a_passed"]]
    folds_zero_collapsed = [row["fold"] for row in per_fold_meta if row["collapsed_members_count"] == 0]
    low_lr_rows = [row for row in per_fold_meta if row["learning_rate"] < HIGH_LR_THRESHOLD]
    high_lr_rows = [row for row in per_fold_meta if row["learning_rate"] >= HIGH_LR_THRESHOLD]
    rs = [float(row["severity_slope_pearson_r"]) for row in per_fold_meta]
    return {
        "n_folds": len(per_fold_meta),
        "folds_all_6_passed": len(folds_passed),
        "passed_folds": folds_passed,
        "folds_zero_collapsed": len(folds_zero_collapsed),
        "collapsed_members_total": int(sum(row["collapsed_members_count"] for row in per_fold_meta)),
        "members_total": int(5 * len(per_fold_meta)),
        "gauges_all_folds_passed": all(bool(row["gauges_passed"]) for row in per_fold_meta),
        "severity_slope_pearson_r_min": float(min(rs)),
        "severity_slope_pearson_r_mean": float(np.mean(rs)),
        "severity_slope_pearson_r_median": float(np.median(rs)),
        "severity_slope_pearson_r_max": float(max(rs)),
        "low_lr_regime": {
            "threshold": f"learning_rate < {HIGH_LR_THRESHOLD}",
            "folds": [row["fold"] for row in low_lr_rows],
            "folds_group_a_passed": sum(1 for row in low_lr_rows if row["group_a_passed"]),
            "collapsed_members_total": sum(row["collapsed_members_count"] for row in low_lr_rows),
            "severity_slope_r_mean": float(np.mean([row["severity_slope_pearson_r"] for row in low_lr_rows]))
            if low_lr_rows
            else None,
        },
        "high_lr_regime": {
            "threshold": f"learning_rate >= {HIGH_LR_THRESHOLD}",
            "folds": [row["fold"] for row in high_lr_rows],
            "folds_group_a_passed": sum(1 for row in high_lr_rows if row["group_a_passed"]),
            "collapsed_members_total": sum(row["collapsed_members_count"] for row in high_lr_rows),
            "severity_slope_r_mean": float(np.mean([row["severity_slope_pearson_r"] for row in high_lr_rows]))
            if high_lr_rows
            else None,
        },
    }


def _evaluate_regime_forecasts(
    regime_folds: Sequence[str],
    records_by_fold: Mapping[str, Mapping[str, Any]],
    *,
    bootstrap_draws: int,
    seed: int,
) -> dict[str, Any] | None:
    if not regime_folds:
        return None
    ra = [rec for fold in regime_folds for rec in records_by_fold[fold]["ra"]]
    m2_v1 = [rec for fold in regime_folds for rec in records_by_fold[fold]["m2_v1"]]
    baselines = {
        model: [rec for fold in regime_folds for rec in records_by_fold[fold]["baselines"][model]]
        for model in ("B0", "B1", "B2", "B3")
    }
    scored = [asdict(m) for m in score_forecasts(ra)]
    parity = evaluate_forecast_parity(
        ra,
        m2_v1,
        baselines,
        job_metrics=scored,
        primary_horizon=5,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=seed,
    )
    return {
        "folds": list(regime_folds),
        "h5": parity["horizons"]["5"],
        "passed_2pct_vs_m2_v1": parity["passed"],
    }


def run_stage2_pooled_review(
    *,
    repo_root: Path = Path("."),
    review_paths: Mapping[str, Path] | None = None,
    baseline_parquet_path: Path | None = None,
    route_a_eval_path: Path | None = None,
    out_dir: Path = DEFAULT_POOLED_OUT_DIR,
    bootstrap_draws: int = EVENT_BOOTSTRAP_DRAWS,
    seed: int = EVENT_BOOTSTRAP_SEED,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run zero-fit pooled 6-fold Stage 2 gate evaluation across F1..F6."""
    started = time.perf_counter()
    resolved_repo = repo_root.resolve()
    resolved_out = _resolve_repo_path(out_dir, resolved_repo)
    _check_safe_pooled_out_dir(resolved_out, resolved_repo)
    existing = [
        name for name in ("review.json", "verification.json", "report.md") if (resolved_out / name).exists()
    ]
    if existing and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing pooled review files {existing} in {resolved_out}; "
            "pass a fresh --out directory or --overwrite explicitly."
        )

    paths_map = {str(k).upper(): v for k, v in (review_paths or DEFAULT_STAGE2_REVIEW_PATHS).items()}
    if tuple(sorted(paths_map)) != STAGE2_FOLDS:
        raise ValueError(
            f"Pooled Stage 2 review requires exact folds {STAGE2_FOLDS}, got {sorted(paths_map)}"
        )

    b_parquet = _resolve_repo_path(baseline_parquet_path or FROZEN_BASELINE_MID_PARQUET, resolved_repo)
    ra_eval_file = _resolve_repo_path(route_a_eval_path or FROZEN_ROUTE_A_EVAL_JSON, resolved_repo)
    b_parquet_sha = digest(b_parquet)
    ra_eval_sha = digest(ra_eval_file)
    ra_eval = json.loads(ra_eval_file.read_text(encoding="utf-8"))
    ra_eval_events = {str(item["event_id"]): dict(item) for item in ra_eval["events"]}

    review_sources: dict[str, dict[str, Any]] = {}
    per_fold_rows: list[dict[str, Any]] = []
    records_by_fold: dict[str, dict[str, Any]] = {}
    pooled_events: list[dict[str, Any]] = []
    pooled_table_audits: list[dict[str, Any]] = []
    max_h5_reconcile_diff = 0.0
    max_comparator_diff = 0.0

    for fold in STAGE2_FOLDS:
        rev_path = _resolve_repo_path(paths_map[fold], resolved_repo)
        if not rev_path.is_file():
            raise FileNotFoundError(f"Missing fold {fold} review.json: {rev_path}")
        rev = json.loads(rev_path.read_text(encoding="utf-8"))
        if (
            rev.get("fold") != fold
            or rev.get("mode") != "loco"
            or rev.get("phi_label") != "mid"
            or rev.get("evidence") != "Observed"
        ):
            raise ValueError(f"Fold {fold} review identity mismatch in {rev_path}")

        src = rev["sources"]
        if src.get("baseline_mid_parquet_sha256") != b_parquet_sha:
            raise ValueError(f"Fold {fold} baseline_mid_parquet_sha256 differs from {b_parquet}")

        ra_path = _resolve_ra_forecasts_path(fold, rev, resolved_repo)
        m2_v1_path = _resolve_m2_v1_forecasts_path(rev, resolved_repo)
        ra_sha = digest(ra_path)
        m2_v1_sha = digest(m2_v1_path)
        if ra_sha != src.get("ra_forecasts_sha256"):
            raise ValueError(f"Fold {fold} Route A forecasts SHA-256 mismatch at {ra_path}")
        if m2_v1_sha != src.get("m2_v1_forecasts_sha256"):
            raise ValueError(f"Fold {fold} M2_v1 forecasts SHA-256 mismatch at {m2_v1_path}")

        ra_records = load_forecast_jsonl(ra_path)
        m2_v1_records = load_forecast_jsonl(m2_v1_path)
        fold_baselines = load_baseline_parquet_records(b_parquet, fold=fold, models=("B0", "B1", "B2", "B3"))
        _check_record_alignment(ra_records, m2_v1_records, f"{fold}/M2_v1")
        for b_name, b_recs in fold_baselines.items():
            _check_record_alignment(ra_records, b_recs, f"{fold}/{b_name}")

        reconcile_diff = _reconcile_fold_h5_rmse(fold, ra_records, m2_v1_records, rev)
        max_h5_reconcile_diff = max(max_h5_reconcile_diff, reconcile_diff)

        ga = rev["gates"]["physics_identifiability"]
        sg_a = ga["sub_gates"]
        gb = rev["gates"]["forecast_parity"]
        gc = rev["gates"]["raw_strategy_sanity"]
        sel = rev["conditions"]["selection"]
        events = _fold_events(rev)
        for ev in events:
            eid = str(ev["event_id"])
            if eid in ra_eval_events:
                ref_arms = ra_eval_events[eid]["arms"]
                for arm_key, arm_val in ev["arms"].items():
                    if arm_key in ref_arms and arm_val is not None and ref_arms[arm_key] is not None:
                        diff = abs(float(arm_val["mean_s"]) - float(ref_arms[arm_key]["mean_s"]))
                        max_comparator_diff = max(max_comparator_diff, diff)
            pooled_events.append(ev)

        lr = float(sel["parameters"]["learning_rate"])
        for audit_row in rev.get("table_audits", []):
            pooled_table_audits.append({"fold": fold, "learning_rate": lr, **audit_row})

        p_raw = gc["primary_arms"][f"{RAW_ROUTE_A_ARM}_mean"]
        p_v1 = gc["primary_arms"][f"{M2_V1_GLOBAL_ARM}_mean"]
        h4_raw = gc["sub_gates"]["h4_tau_vs_m2_v1"]["route_a_raw"]
        h4_v1 = gc["sub_gates"]["h4_tau_vs_m2_v1"]["m2_v1_db_0.3"]

        n_sub_a_pass = sum(1 for item in sg_a.values() if item["passed"])
        per_fold_rows.append(
            {
                "fold": fold,
                "verdict": str(rev["verdict"]),
                "failed_gates": list(rev["failed_gates"]),
                "selected_trial": int(sel["trial"]),
                "learning_rate": lr,
                "inner_rmse_primary_s": float(sel["rmse_primary_s"]),
                "n_train_circuits": int(sg_a["severity_slope_pearson_r_gt_0p5"]["n_paired_circuits"]),
                "sub_gates_passed": n_sub_a_pass,
                "sub_gates_total": len(sg_a),
                "group_a_passed": bool(ga["passed"]),
                "collapsed_members_count": int(sg_a["zero_collapsed_members"]["collapsed_members_count"]),
                "min_rho_margin_over_2x_floor": float(
                    sg_a["strict_wear_ordering_above_2x_floor"]["min_rho_margin_over_2x_floor"]
                ),
                "severity_slope_pearson_r": float(
                    sg_a["severity_slope_pearson_r_gt_0p5"]["ensemble_pearson_r"]
                ),
                "adjacent_delta_b_min_s": float(sg_a["adjacent_compound_delta_b_bounds"]["min_step_s"]),
                "adjacent_delta_b_max_s": float(sg_a["adjacent_compound_delta_b_bounds"]["max_step_s"]),
                "gauges_passed": bool(sg_a["gauges_and_centered_stint_residuals"]["passed"]),
                "max_abs_log_severity_sum": float(
                    sg_a["gauges_and_centered_stint_residuals"]["max_abs_log_severity_sum"]
                ),
                "max_abs_centered_stint_offset_mean": float(
                    sg_a["gauges_and_centered_stint_residuals"]["max_abs_centered_stint_offset_mean"]
                ),
                "within_s1_profile_box": dict(sg_a["non_saturation_at_bounds"]["within_s1_profile_box"]),
                "h5_n": int(gb["horizons"]["5"]["n_forecasts"]),
                "h5_rmse_route_a_s": float(gb["primary_rmse_route_a_s"]),
                "h5_rmse_m2_v1_s": float(gb["primary_rmse_m2_v1_s"]),
                "h5_rmse_b0_s": float(gb["primary_rmse_b0_s"]),
                "h5_vs_m2_v1": dict(gb["primary_vs_m2_v1_bootstrap"]),
                "h5_vs_b0": dict(gb["primary_vs_b0_bootstrap"]),
                "h5_passed": bool(gb["passed"]),
                "primary_n_events": int(gc["n_primary_events"]),
                "raw_hard_pct": float(p_raw["hard_usage_rate"]),
                "m2_v1_hard_pct": float(p_v1["hard_usage_rate"]),
                "raw_gap_mean_laps": float(p_raw["gap_mean_laps"]),
                "m2_v1_gap_mean_laps": float(p_v1["gap_mean_laps"]),
                "raw_stop_match_pct": float(p_raw["modal_stop_agreement_rate"]),
                "m2_v1_stop_match_pct": float(p_v1["modal_stop_agreement_rate"]),
                "raw_boot_tau_mean": float(h4_raw["global_boot_m2_ens5_mean"]["mean_tau"]),
                "m2_v1_boot_tau_mean": float(h4_v1["global_boot_m2_ens5_mean"]["mean_tau"]),
            }
        )
        review_sources[fold] = {
            "review_path": paths_map[fold].as_posix(),
            "review_sha256": digest(rev_path),
            "ra_forecasts_sha256": ra_sha,
            "m2_v1_forecasts_sha256": m2_v1_sha,
            "m2_v1_learning_rate": float(src["m2_v1_saved_meta"]["learning_rate"]),
        }
        records_by_fold[fold] = {
            "ra": ra_records,
            "m2_v1": m2_v1_records,
            "baselines": fold_baselines,
        }

    pooled_event_ids = {str(ev["event_id"]) for ev in pooled_events}
    if len(pooled_event_ids) != len(pooled_events) or pooled_event_ids != set(ra_eval_events):
        raise ValueError(
            f"Pooled event set mismatch vs route_a_eval.json: "
            f"missing={sorted(set(ra_eval_events) - pooled_event_ids)}, "
            f"extra={sorted(pooled_event_ids - set(ra_eval_events))}"
        )
    if max_comparator_diff > 1e-12:
        raise ValueError(f"Comparator parity max_mean_s_diff={max_comparator_diff} exceeds 1e-12")

    group_a_summary = _summarize_group_a(per_fold_rows)

    pooled_ra = [rec for fold in STAGE2_FOLDS for rec in records_by_fold[fold]["ra"]]
    pooled_m2_v1 = [rec for fold in STAGE2_FOLDS for rec in records_by_fold[fold]["m2_v1"]]
    pooled_baselines = {
        model: [rec for fold in STAGE2_FOLDS for rec in records_by_fold[fold]["baselines"][model]]
        for model in ("B0", "B1", "B2", "B3")
    }
    _check_record_alignment(pooled_ra, pooled_m2_v1, "POOLED/M2_v1")
    for b_name, b_recs in pooled_baselines.items():
        _check_record_alignment(pooled_ra, b_recs, f"POOLED/{b_name}")

    pooled_scored = [asdict(m) for m in score_forecasts(pooled_ra)]
    group_b_pooled = evaluate_forecast_parity(
        pooled_ra,
        pooled_m2_v1,
        pooled_baselines,
        job_metrics=pooled_scored,
        primary_horizon=5,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=seed,
    )

    low_lr_folds = group_a_summary["low_lr_regime"]["folds"]
    high_lr_folds = group_a_summary["high_lr_regime"]["folds"]
    group_b_regimes = {
        "low_lr": _evaluate_regime_forecasts(
            low_lr_folds, records_by_fold, bootstrap_draws=bootstrap_draws, seed=seed
        ),
        "high_lr": _evaluate_regime_forecasts(
            high_lr_folds, records_by_fold, bootstrap_draws=bootstrap_draws, seed=seed
        ),
    }

    primary_rows = [row for row in pooled_events if row["stratum"] == PRIMARY]
    secondary_rows = [row for row in pooled_events if row["stratum"] == SECONDARY]
    primary_1stop = [row for row in primary_rows if int(row["modal_clean_stops"]) == 1]
    primary_2stop = [row for row in primary_rows if int(row["modal_clean_stops"]) >= 2]
    primary_b0_paired = [row for row in primary_rows if row["arms"].get(f"{B0_PAVA}_mean") is not None]

    cohorts_input = {
        "primary": primary_rows,
        "primary_actual_1stop": primary_1stop,
        "primary_actual_2stop": primary_2stop,
        "primary_b0_paired": primary_b0_paired,
        "secondary": secondary_rows,
        "all_included": pooled_events,
    }
    cohorts_summary = {
        name: {arm: _aggregate_route_a_arm(rows, arm) for arm in POOLED_STRATEGY_ARMS}
        for name, rows in cohorts_input.items()
    }
    paired_strategy = {
        "primary_raw_mean_vs_m2_v1_mean": _paired_arm_bootstrap(
            primary_rows,
            f"{RAW_ROUTE_A_ARM}_mean",
            f"{M2_V1_GLOBAL_ARM}_mean",
            n_draws=bootstrap_draws,
            seed=seed,
        ),
        "primary_raw_mean_vs_m2_pava_mean": _paired_arm_bootstrap(
            primary_rows, f"{RAW_ROUTE_A_ARM}_mean", f"{M2_PAVA}_mean", n_draws=bootstrap_draws, seed=seed
        ),
        "primary_raw_mean_vs_b0_pava_mean": _paired_arm_bootstrap(
            primary_b0_paired,
            f"{RAW_ROUTE_A_ARM}_mean",
            f"{B0_PAVA}_mean",
            n_draws=bootstrap_draws,
            seed=seed,
        ),
        "primary_raw_p90_vs_m2_v1_p90": _paired_arm_bootstrap(
            primary_rows,
            f"{RAW_ROUTE_A_ARM}_p90",
            f"{M2_V1_GLOBAL_ARM}_p90",
            n_draws=bootstrap_draws,
            seed=seed,
        ),
        "primary_raw_p90_vs_m2_pava_p90": _paired_arm_bootstrap(
            primary_rows, f"{RAW_ROUTE_A_ARM}_p90", f"{M2_PAVA}_p90", n_draws=bootstrap_draws, seed=seed
        ),
    }

    h4_primary = _aggregate_global_h4(primary_rows)
    h4_secondary = _aggregate_global_h4(secondary_rows)
    h4_all = _aggregate_global_h4(pooled_events)
    h4_grouped = {
        group_name: {
            "route_a_raw": {
                k.split("::", 1)[1]: v for k, v in h4_src.items() if k.startswith("route_a_raw::")
            },
            "m2_v1_db_0.3": {
                k.split("::", 1)[1]: v for k, v in h4_src.items() if k.startswith("m2_v1_db_0.3::")
            },
        }
        for group_name, h4_src in (
            ("primary", h4_primary),
            ("secondary", h4_secondary),
            ("all_included", h4_all),
        )
    }

    prim_raw = cohorts_summary["primary"][f"{RAW_ROUTE_A_ARM}_mean"]
    prim_v1 = cohorts_summary["primary"][f"{M2_V1_GLOBAL_ARM}_mean"]
    hard_pass = float(prim_raw["hard_usage_rate"]) >= 0.40
    s5b_pass = bool(
        prim_raw["gap_mean_laps"] <= prim_v1["gap_mean_laps"]
        and prim_raw["gap_median_laps"] <= prim_v1["gap_median_laps"]
        and prim_raw["modal_stop_agreement_rate"] >= prim_v1["modal_stop_agreement_rate"]
    )
    h4_boot_r = h4_grouped["primary"]["route_a_raw"]["global_boot_m2_ens5_mean"]
    h4_boot_v = h4_grouped["primary"]["m2_v1_db_0.3"]["global_boot_m2_ens5_mean"]
    h4_pit_r = h4_grouped["primary"]["route_a_raw"]["global_pit_shift_m2_ens_mean"]
    h4_pit_v = h4_grouped["primary"]["m2_v1_db_0.3"]["global_pit_shift_m2_ens_mean"]
    h4_pass = bool(
        h4_boot_r["mean_tau"] >= h4_boot_v["mean_tau"] and h4_pit_r["mean_tau"] >= h4_pit_v["mean_tau"]
    )

    group_a_all_pass = group_a_summary["folds_all_6_passed"] == len(STAGE2_FOLDS)
    group_b_pass = bool(group_b_pooled["passed"])
    group_c_pass = bool(hard_pass and s5b_pass and h4_pass)
    failed_gates: list[str] = []
    if not group_a_all_pass:
        failed_gates.append("group_a_all_6_folds_physically_identifiable")
    if not group_b_pass:
        failed_gates.append("pooled_h5_parity_vs_m2_v1_2pct")
    if not hard_pass:
        failed_gates.append("pooled_hard_usage_at_least_40pct")
    if not s5b_pass:
        failed_gates.append("pooled_s5b_alignment_vs_m2_v1")
    if not h4_pass:
        failed_gates.append("pooled_h4_tau_vs_m2_v1")
    verdict = "PASS" if not failed_gates else "HOLD_FOR_USER_REVIEW"

    def _crossover_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        return {
            "n_event_tables": len(rows),
            "events_with_any_crossover": sum(
                1 for r in rows if int(r["members_with_end_of_race_shape_crossover"]) > 0
            ),
            "events_with_all_5_crossover": sum(
                1 for r in rows if int(r["members_with_end_of_race_shape_crossover"]) == 5
            ),
            "total_crossover_member_events": sum(
                int(r["members_with_end_of_race_shape_crossover"]) for r in rows
            ),
        }

    crossover_summary = {
        "all_40_events": _crossover_stats(pooled_table_audits),
        "low_lr_folds": _crossover_stats(
            [r for r in pooled_table_audits if r["learning_rate"] < HIGH_LR_THRESHOLD]
        ),
        "high_lr_folds": _crossover_stats(
            [r for r in pooled_table_audits if r["learning_rate"] >= HIGH_LR_THRESHOLD]
        ),
    }

    wall_time_s = float(time.perf_counter() - started)
    review: dict[str, Any] = {
        "schema": "apexpinn.route_a_stage2_pooled_review/v1",
        "evidence": "Observed",
        "stage": "stage_2_loco_pooled",
        "mode": "loco",
        "phi_label": "mid",
        "folds": list(STAGE2_FOLDS),
        "verdict": verdict,
        "failed_gates": failed_gates,
        "wall_time_s": wall_time_s,
        "conditions": {
            "dataset_split": "development",
            "zero_fit": True,
            "bootstrap_draws": int(bootstrap_draws),
            "seed": int(seed),
            "high_lr_threshold": HIGH_LR_THRESHOLD,
        },
        "sources": {
            "fold_reviews": review_sources,
            "baseline_mid_parquet_path": FROZEN_BASELINE_MID_PARQUET.as_posix(),
            "baseline_mid_parquet_sha256": b_parquet_sha,
            "route_a_eval_path": FROZEN_ROUTE_A_EVAL_JSON.as_posix(),
            "route_a_eval_sha256": ra_eval_sha,
        },
        "per_fold": per_fold_rows,
        "gates": {
            "physics_identifiability": group_a_summary,
            "forecast_parity": {
                **group_b_pooled,
                "regimes": group_b_regimes,
            },
            "raw_strategy_sanity": {
                "passed": group_c_pass,
                "n_events_total": len(pooled_events),
                "n_primary_events": len(primary_rows),
                "n_primary_1stop": len(primary_1stop),
                "n_primary_2stop": len(primary_2stop),
                "n_primary_b0_paired": len(primary_b0_paired),
                "n_secondary_events": len(secondary_rows),
                "cohorts": cohorts_summary,
                "paired_bootstrap": paired_strategy,
                "h4": h4_grouped,
                "table_crossover_summary": crossover_summary,
                "sub_gates": {
                    "hard_usage_at_least_40pct": {
                        "passed": hard_pass,
                        "threshold": 0.40,
                        "route_a_raw_hard_pct": float(prim_raw["hard_usage_rate"]),
                        "m2_v1_hard_pct": float(prim_v1["hard_usage_rate"]),
                    },
                    "s5b_alignment_vs_m2_v1": {
                        "passed": s5b_pass,
                        "route_a_raw": prim_raw,
                        "m2_v1_db_0.3": prim_v1,
                    },
                    "h4_tau_vs_m2_v1": {
                        "passed": h4_pass,
                        "boot_ens5_mean_passed": h4_boot_r["mean_tau"] >= h4_boot_v["mean_tau"],
                        "pit_shift_ens_mean_passed": h4_pit_r["mean_tau"] >= h4_pit_v["mean_tau"],
                        "route_a_raw": h4_grouped["primary"]["route_a_raw"],
                        "m2_v1_db_0.3": h4_grouped["primary"]["m2_v1_db_0.3"],
                    },
                },
            },
        },
    }

    verification = {
        "schema": "apexpinn.route_a_stage2_pooled_verification/v1",
        "evidence": "Observed",
        "folds_verified": list(STAGE2_FOLDS),
        "verdict": verdict,
        "failed_gates": failed_gates,
        "max_fold_h5_reconcile_diff": max_h5_reconcile_diff,
        "pooled_job_metric_reconcile_max_diff": float(group_b_pooled["max_job_metric_reconcile_diff"]),
        "internal_recomputation_note": (
            "pooled_job_metric_reconcile_max_diff checks internal recomputation from the same "
            "pooled forecast rows; external reconciliation against saved fold reviews is "
            "max_fold_h5_reconcile_diff."
        ),
        "comparator_strategy_max_mean_s_diff": max_comparator_diff,
        "pooled_h5_forecasts": int(group_b_pooled["horizons"]["5"]["n_forecasts"]),
        "pooled_events_total": len(pooled_events),
        "pooled_primary_events": len(primary_rows),
        "pooled_secondary_events": len(secondary_rows),
        "wall_time_s": wall_time_s,
    }

    resolved_out.mkdir(parents=True, exist_ok=True)
    report_text = render_stage2_pooled_report(review)
    if "\u2014" in report_text:
        raise ValueError("Rendered pooled report contains forbidden Unicode em dash")
    write_json(resolved_out / "review.json", review)
    write_json(resolved_out / "verification.json", verification)
    (resolved_out / "report.md").write_text(report_text, encoding="utf-8")
    return review


def render_stage2_pooled_report(review: Mapping[str, Any]) -> str:
    """Render the pooled 6-fold Stage 2 gate report as plain GFM without em dashes."""
    ga = review["gates"]["physics_identifiability"]
    gb = review["gates"]["forecast_parity"]
    gc = review["gates"]["raw_strategy_sanity"]
    low_reg = gb["regimes"]["low_lr"]
    high_reg = gb["regimes"]["high_lr"]

    lines = [
        "# Branch 2 Stage 2 Pooled 6-Fold Review (`apexpinn.m2_route_a/v1`, `F1..F6` at `mid`)",
        "",
        f"- **Overall Pooled Verdict**: `{review['verdict']}`",
        f"- **Failed gates**: `{review['failed_gates'] or ['None']}`",
        f"- **Evaluation Mode**: `zero_fit = True`, `{review['conditions']['bootstrap_draws']}` paired "
        f"bootstrap draws, seed `{review['conditions']['seed']}`, wall time `{review['wall_time_s']:.2f} s`.",
        "",
        "## Group A: Pooled Physics Identifiability and LR Regime Split",
        "",
        f"- **Folds passing all 6 Group A checks**: `{ga['folds_all_6_passed']}/{ga['n_folds']}` "
        f"({ga['passed_folds']})",
        f"- **Collapsed members**: `{ga['collapsed_members_total']}/{ga['members_total']}` across 6 folds "
        f"(all `0/20` in low-LR folds `{ga['low_lr_regime']['folds']}`; "
        f"`{ga['high_lr_regime']['collapsed_members_total']}/10` in high-LR `lr=0.1` folds "
        f"`{ga['high_lr_regime']['folds']}`)",
        f"- **Gauges & centering across all 6 folds**: `{ga['gauges_all_folds_passed']}`",
        f"- **Circuit severity Pearson r**: min `{ga['severity_slope_pearson_r_min']:.4f}`, "
        f"mean `{ga['severity_slope_pearson_r_mean']:.4f}`, "
        f"median `{ga['severity_slope_pearson_r_median']:.4f}`, "
        f"max `{ga['severity_slope_pearson_r_max']:.4f}`",
        "",
        "| Fold | Trial / LR | Group A | Coll. | Sev. r | Min rho margin | h=5 Route A (s) | "
        "vs M2_v1 Red. | vs B0 Red. | Primary HARD |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for row in review["per_fold"]:
        m2r = row["h5_vs_m2_v1"]
        b0r = row["h5_vs_b0"]
        ga_str = f"{row['sub_gates_passed']}/{row['sub_gates_total']}"
        lines.append(
            f"| {row['fold']} | t{row['selected_trial']} / {row['learning_rate']:.4g} | {ga_str} | "
            f"{row['collapsed_members_count']}/5 | {row['severity_slope_pearson_r']:.4f} | "
            f"{row['min_rho_margin_over_2x_floor']:+.6f} | {row['h5_rmse_route_a_s']:.4f} | "
            f"{_fmt_signed_pct(m2r['rel_rmse_reduction'])} "
            f"[{_fmt_signed_pct(m2r['ci95_low'])}, {_fmt_signed_pct(m2r['ci95_high'])}] | "
            f"{_fmt_signed_pct(b0r['rel_rmse_reduction'])} "
            f"[{_fmt_signed_pct(b0r['ci95_low'])}, {_fmt_signed_pct(b0r['ci95_high'])}] | "
            f"{_fmt_pct(row['raw_hard_pct'])} / {_fmt_pct(row['m2_v1_hard_pct'])} |"
        )

    lines.extend(
        [
            "",
            "## Group B: Pooled 6-Fold Outer Forecasts (`F1..F6`, 40 Events)",
            "",
            f"Primary `h={gb['primary_horizon']}` gate (`<= +0.02` vs `M2_v1`): "
            f"**{'PASS' if gb['passed'] else 'FAIL'}** (`{gb['primary_m2_v1_rmse_ratio_minus_one']:+.6f}`, "
            f"Route A `{gb['primary_rmse_route_a_s']:.6f} s` vs `M2_v1` `{gb['primary_rmse_m2_v1_s']:.6f} s` "
            f"and `B0` `{gb['primary_rmse_b0_s']:.6f} s`).",
            "",
            "| Horizon | n | Route A RMSE (s) | CRPS (s) | Cov-90 | M2_v1 RMSE (s) | "
            "vs M2_v1 (95% CI) | B0 RMSE (s) | vs B0 (95% CI) | vs B3 (95% CI) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |",
        ]
    )
    for h_str, row in gb["horizons"].items():
        m = row["M2_route_a"]
        rm2 = row["references"]["M2_v1"]
        rb0 = row["references"]["B0"]
        rb3 = row["references"]["B3"]
        lines.append(
            f"| {h_str} | {row['n_forecasts']} | {m['rmse']:.4f} | {m['crps']:.4f} | "
            f"{_fmt_pct(m['coverage_90'], 2)} | {rm2['rmse']:.4f} | "
            f"{_fmt_signed_pct(rm2['rel_rmse_reduction'])} "
            f"[{_fmt_signed_pct(rm2['ci95_low'])}, {_fmt_signed_pct(rm2['ci95_high'])}] | "
            f"{rb0['rmse']:.4f} | "
            f"{_fmt_signed_pct(rb0['rel_rmse_reduction'])} "
            f"[{_fmt_signed_pct(rb0['ci95_low'])}, {_fmt_signed_pct(rb0['ci95_high'])}] | "
            f"{_fmt_signed_pct(rb3['rel_rmse_reduction'])} "
            f"[{_fmt_signed_pct(rb3['ci95_low'])}, {_fmt_signed_pct(rb3['ci95_high'])}] |"
        )

    if low_reg is not None and high_reg is not None:
        l_h5, h_h5 = low_reg["h5"], high_reg["h5"]
        lines.extend(
            [
                "",
                "### Stratified `h=5` Forecast Breakdown by Selected LR Regime (Descriptive)",
                "",
                f"- **Low-LR folds `{low_reg['folds']}`** (`n={l_h5['n_forecasts']}`): Route A "
                f"`{l_h5['M2_route_a']['rmse']:.4f} s` vs `M2_v1` "
                f"`{l_h5['references']['M2_v1']['rmse']:.4f} s` "
                f"(`{_fmt_signed_pct(l_h5['references']['M2_v1']['rel_rmse_reduction'])}`), "
                f"vs `B0` `{l_h5['references']['B0']['rmse']:.4f} s` "
                f"(`{_fmt_signed_pct(l_h5['references']['B0']['rel_rmse_reduction'])}`).",
                f"- **High-LR folds `{high_reg['folds']}`** (`lr=0.1`, `n={h_h5['n_forecasts']}`): "
                f"Route A `{h_h5['M2_route_a']['rmse']:.4f} s` vs `M2_v1` "
                f"`{h_h5['references']['M2_v1']['rmse']:.4f} s` "
                f"(`{_fmt_signed_pct(h_h5['references']['M2_v1']['rel_rmse_reduction'])}`), "
                f"vs `B0` `{h_h5['references']['B0']['rmse']:.4f} s` "
                f"(`{_fmt_signed_pct(h_h5['references']['B0']['rel_rmse_reduction'])}`).",
            ]
        )

    lines.extend(
        [
            "",
            "## Group C: Pooled Global Strategy Sanity (`N=29` Primary, `N=11` Secondary, `N=40` Total)",
            "",
            "| Cohort | Arm | N | HARD (%) | Med. Gap (laps) | Mean Gap (laps) "
            "| Stop Match (%) | Two-Stop (%) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cohort_name in (
        "primary",
        "primary_actual_1stop",
        "primary_actual_2stop",
        "secondary",
        "all_included",
    ):
        c_map = gc["cohorts"][cohort_name]
        for arm_name in POOLED_STRATEGY_ARMS:
            a = c_map[arm_name]
            if not a["n_events"]:
                continue
            lines.append(
                f"| {cohort_name} | `{arm_name}` | {a['n_events']} | {_fmt_pct(a['hard_usage_rate'])} | "
                f"{a['gap_median_laps']:.2f} | {a['gap_mean_laps']:.2f} | "
                f"{_fmt_pct(a['modal_stop_agreement_rate'])} | {_fmt_pct(a['two_stop_rate'])} |"
            )

    h4p = gc["h4"]["primary"]
    raw_boot = h4p["route_a_raw"]["global_boot_m2_ens5_mean"]
    v1_boot = h4p["m2_v1_db_0.3"]["global_boot_m2_ens5_mean"]
    raw_pit = h4p["route_a_raw"]["global_pit_shift_m2_ens_mean"]
    v1_pit = h4p["m2_v1_db_0.3"]["global_pit_shift_m2_ens_mean"]
    pb = gc["paired_bootstrap"]["primary_raw_mean_vs_m2_v1_mean"]
    pb_b0 = gc["paired_bootstrap"]["primary_raw_mean_vs_b0_pava_mean"]
    lines.extend(
        [
            "",
            "### Pooled Primary Paired Bootstrap & H4 Kendall Tau (`N=29` / `N=28` B0-paired)",
            "",
            f"- **Raw Route A vs `M2_v1 db=0.3` (mean, `N={pb['n_events']}`)**: gap diff "
            f"`{pb['gap_diff_mean_laps']:+.2f}` laps "
            f"(`[{pb['gap_ci95_low']:+.2f}, {pb['gap_ci95_high']:+.2f}]`), stop-match diff "
            f"`{pb['stop_match_diff_mean'] * 100.0:+.1f} pp`, HARD usage diff "
            f"`{pb['hard_usage_diff_mean'] * 100.0:+.1f} pp`.",
            f"- **Raw Route A vs `B0 emp+PAVA` (mean, `N={pb_b0['n_events']}`)**: gap diff "
            f"`{pb_b0['gap_diff_mean_laps']:+.2f}` laps "
            f"(`[{pb_b0['gap_ci95_low']:+.2f}, {pb_b0['gap_ci95_high']:+.2f}]`), stop-match diff "
            f"`{pb_b0['stop_match_diff_mean'] * 100.0:+.1f} pp`, HARD usage diff "
            f"`{pb_b0['hard_usage_diff_mean'] * 100.0:+.1f} pp`.",
            "- **H4 Member-Bootstrap `global_boot_m2_ens5_mean`**: "
            f"Route A `{raw_boot['mean_tau']:.4f}` (min `{raw_boot['min_tau']:.4f}`) "
            f"vs `M2_v1` `{v1_boot['mean_tau']:.4f}` (min `{v1_boot['min_tau']:.4f}`).",
            "- **H4 Pit-Shift `global_pit_shift_m2_ens_mean`**: "
            f"Route A `{raw_pit['mean_tau']:.4f}` (min `{raw_pit['min_tau']:.4f}`) "
            f"vs `M2_v1` `{v1_pit['mean_tau']:.4f}` (min `{v1_pit['min_tau']:.4f}`).",
            "",
        ]
    )
    return "\n".join(lines)
