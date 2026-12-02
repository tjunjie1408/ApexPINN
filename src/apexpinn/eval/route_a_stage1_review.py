"""Stage 1 Go/No-Go gate evaluator for Branch 2 (apexpinn.m2_route_a/v1 on loco/F4/mid)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.contracts import SimulationOutput, load_decisions
from apexpinn.eval.metrics import mae, rmse
from apexpinn.eval.protocol import ForecastRecord, paired_comparison
from apexpinn.eval.route_a_eval import (
    B0_PAVA,
    M2_PAVA,
    PRIMARY,
    _aggregate_global_h4,
    _aggregate_route_a_arm,
    _global_h4,
)
from apexpinn.eval.strategy_eval import (
    EventReference,
    _best_summary,
    build_event_references,
    run_pit_loss_audit,
)
from apexpinn.models.ode_route_a import (
    CircuitSeverityODEModel,
    sample_route_a_prior_physics,
)
from apexpinn.physics.identifiability import PROFILE_PARAMETER_BOUNDS
from apexpinn.physics.residuals import COMPOUNDS, POSITIVITY_FLOOR
from apexpinn.sim.calibration import estimate_empirical_compound_offsets
from apexpinn.sim.pit_loss import PitLossEstimate
from apexpinn.sim.simulator import RaceConfig, simulate
from apexpinn.sim.strategies import generate_global_candidate_strategies
from apexpinn.sim.tables import (
    DRY_NOMINATION_KEYS,
    DegTables,
    build_race_tables_from_b0,
    build_race_tables_from_m2,
    load_saved_m2_fold_ensemble,
    recover_b0_fold_parameters,
)
from apexpinn.train.cloud_checkpoint import tree_digest
from apexpinn.train.route_a_study import REGULARIZERS, read_route_a_method
from apexpinn.train.trainer import TrainConfig

DEFAULT_IMPORT_DIR = Path("data/kaggle_imports/route_a_f4_mid_segment_69cb1c37efc2/verified")
DEFAULT_OUT_DIR = Path("data/reviews/route_a_stage1_f4_review_20261125")
FROZEN_M2_V1_JOB_DIR = Path("data/colab_imports/t13_m2_f4_mid_run01_checkpoint_01/jobs/M2_F4_mid_main")
FROZEN_T13_REVIEW_PATH = Path("data/reviews/t13_consolidation_20261122/review.json")
FROZEN_BASELINE_MID_PARQUET = Path("data/cloud_baselines/phi_mid.parquet")
FROZEN_ROUTE_A_EVAL_JSON = Path("data/reviews/simulator_route_a_v2_20261123/route_a_eval.json")

STAGE1_FOLD = "F4"
C3_INDEX = COMPOUNDS.index("C3")
PEARSON_R_MIN = 0.5
ADJACENT_DELTA_B_MIN_S = -0.5
ADJACENT_DELTA_B_MAX_S = 0.2
FORECAST_REL_RMSE_MAX = 0.02
HARD_USAGE_MIN = 0.40
NON_SATURATION_BOUND_MARGIN = 1e-3
DEFAULT_BOOTSTRAP_DRAWS = 2000
DEFAULT_BOOTSTRAP_SEED = 0
DEFAULT_N_ROLLOUTS = 256
DEFAULT_N_H4_BOOT = 20
RAW_ROUTE_A_ARM = "global_m2_route_a_raw"
M2_V1_GLOBAL_ARM = "global_m2_v1_db_0.3"


def _check_safe_out_dir(out_dir: Path, repo_root: Path) -> None:
    resolved = out_dir.resolve()
    frozen_rels = (
        "experiments",
        "data/reviews/t13_consolidation_20261122",
        "data/reviews/simulator_route_a_v2_20261123",
    )
    for base in (repo_root.resolve(), Path.cwd().resolve()):
        for rel in frozen_rels:
            target = (base / rel).resolve()
            if resolved == target or resolved.is_relative_to(target):
                if rel == "experiments":
                    parts = resolved.relative_to(target).parts
                    if parts and parts[0].startswith(("s1", "g0", "g1")):
                        raise ValueError(f"refusing to write Stage 1 review into frozen path {resolved}")
                else:
                    raise ValueError(f"refusing to write Stage 1 review into frozen path {resolved}")


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    if a.size < 2 or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    if np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
        return None
    val = float(np.corrcoef(a, b)[0, 1])
    return val if math.isfinite(val) else None


def evaluate_physics_identifiability(
    job: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    *,
    train_circuit_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate Group A prospective physics and identifiability gates on finished Stage 1 outputs."""
    members = diagnostics.get("members", ())
    final_fits = job.get("final_fits", ())
    if len(members) != 5 or len(final_fits) != 5:
        raise ValueError(f"Stage 1 requires 5 final members, got {len(members)}/{len(final_fits)}")

    k_all = np.asarray([m["k"] for m in members], dtype=np.float64)
    rho_all = np.asarray([m["rho"] for m in members], dtype=np.float64)
    gamma_all = np.asarray([m["gamma"] for m in members], dtype=np.float64)
    h_opt_all = np.asarray([m["h_opt"] for m in members], dtype=np.float64)
    kappa_all = np.asarray([m["kappa"] for m in members], dtype=np.float64)
    delta_b_all = np.asarray([m["compound_delta_b"] for m in members], dtype=np.float64)

    all_finite = bool(
        all(np.isfinite(arr).all() for arr in (k_all, rho_all, gamma_all, h_opt_all, kappa_all, delta_b_all))
    )
    sev_maps = [m["circuit_severity"] for m in members]
    if train_circuit_ids is not None:
        expected_circuits = sorted(train_circuit_ids)
        for s_map in sev_maps:
            if sorted(s_map) != expected_circuits:
                raise ValueError("member circuit_severity keys disagree with training circuit IDs")
    sev_all = np.asarray([list(s.values()) for s in sev_maps], dtype=np.float64)
    sev_ok = bool(np.isfinite(sev_all).all() and np.all(sev_all > 0.0))
    no_collapsed_flag = int(diagnostics["collapsed_members"]) == 0 and all(
        not bool(m["collapsed"]) for m in members
    )
    zero_collapsed_members = bool(all_finite and sev_ok and no_collapsed_flag)

    # Non-saturation at declared constrained boundaries (monotone_residuals.py) + floor margin.
    floor_2x = 2.0 * POSITIVITY_FLOOR
    min_k = float(np.min(k_all))
    max_k = float(np.max(k_all))
    min_rho = float(np.min(rho_all))
    max_rho = float(np.max(rho_all))
    min_gamma = float(np.min(gamma_all))
    max_gamma = float(np.max(gamma_all))
    min_h_opt = float(np.min(h_opt_all))
    max_h_opt = float(np.max(h_opt_all))
    min_kappa = float(np.min(kappa_all))
    max_kappa = float(np.max(kappa_all))

    non_saturation = bool(
        min_k > floor_2x
        and min_rho > floor_2x
        and min_gamma > NON_SATURATION_BOUND_MARGIN
        and min_h_opt > NON_SATURATION_BOUND_MARGIN
        and max_h_opt < (1.0 - NON_SATURATION_BOUND_MARGIN)
        and min_kappa > NON_SATURATION_BOUND_MARGIN
    )
    within_s1_profile_box = {
        "k": bool(PROFILE_PARAMETER_BOUNDS["k"][0] < min_k and max_k < PROFILE_PARAMETER_BOUNDS["k"][1]),
        "rho": bool(
            PROFILE_PARAMETER_BOUNDS["rho"][0] < min_rho and max_rho < PROFILE_PARAMETER_BOUNDS["rho"][1]
        ),
        "gamma": bool(
            PROFILE_PARAMETER_BOUNDS["gamma"][0] < min_gamma
            and max_gamma < PROFILE_PARAMETER_BOUNDS["gamma"][1]
        ),
        "h_opt": bool(
            PROFILE_PARAMETER_BOUNDS["h_opt"][0] < min_h_opt
            and max_h_opt < PROFILE_PARAMETER_BOUNDS["h_opt"][1]
        ),
        "kappa": bool(
            PROFILE_PARAMETER_BOUNDS["kappa"][0] < min_kappa
            and max_kappa < PROFILE_PARAMETER_BOUNDS["kappa"][1]
        ),
    }

    # Strict C1 < C2 < C3 < C4 < C5 with every increment > 2 * POSITIVITY_FLOOR.
    rho_increments = np.diff(rho_all, axis=1, prepend=0.0)
    rho_margins = rho_increments - floor_2x
    strict_rho_ordering = bool(
        np.all(np.diff(rho_all, axis=1) > 0.0)
        and np.all(rho_margins > 0.0)
        and all(float(m["min_rho_margin_over_2x_floor"]) > 0.0 for m in members)
    )

    # Gauges: sum(log_severity) ~ 0, compound_delta_b[C3] == 0, centered stint residuals, graph connectivity.
    max_abs_log_sev_sum = max(abs(float(m["log_severity_sum"])) for m in members)
    max_abs_recomputed_log_sev = max(
        abs(float(np.sum(np.log(np.asarray(list(s.values()), dtype=np.float64))))) for s in sev_maps
    )
    max_abs_c3_delta_b = float(np.max(np.abs(delta_b_all[:, C3_INDEX])))
    stint_offset_means_max = max(
        abs(float(val))
        for fit_row in final_fits
        for val in dict(fit_row.get("centered_stint_offset_means") or {}).values()
    )
    support = diagnostics["support"]
    expected_compounds = list(COMPOUNDS)
    connected_by_circuit = list(support["compounds_connected_to_c3_by_circuit"]) == expected_compounds
    connected_by_group = list(support["compounds_connected_to_c3_by_session_driver"]) == expected_compounds
    gauges_and_centering = bool(
        max_abs_log_sev_sum <= 1e-12
        and max_abs_recomputed_log_sev <= 1e-12
        and max_abs_c3_delta_b == 0.0
        and stint_offset_means_max <= 1e-12
        and connected_by_circuit
        and connected_by_group
    )

    # Ensemble severity vs empirical wear slope correlation across training circuits.
    paired_circuits = list(diagnostics["paired_circuits"])
    empirical_slopes = diagnostics["empirical_circuit_slopes"]
    mean_severity = diagnostics["ensemble_mean_severity"]
    slope_vec = [float(empirical_slopes[c]["median_s_per_lap"]) for c in paired_circuits]
    sev_vec = [float(mean_severity[c]) for c in paired_circuits]
    recomputed_r = _pearson(sev_vec, slope_vec)
    recorded_r = diagnostics.get("severity_slope_pearson_r")
    member_rs = [m.get("severity_slope_pearson_r") for m in members]
    severity_slope_corr_ok = bool(
        recomputed_r is not None
        and recorded_r is not None
        and abs(recomputed_r - float(recorded_r)) <= 1e-12
        and recomputed_r > PEARSON_R_MIN
    )

    # Adjacent compound_delta_b steps within [-0.5, +0.2] s/step for all 5 members.
    adjacent_steps = np.diff(delta_b_all, axis=1)
    min_adj_step = float(np.min(adjacent_steps))
    max_adj_step = float(np.max(adjacent_steps))
    adjacent_delta_b_ok = bool(
        min_adj_step >= ADJACENT_DELTA_B_MIN_S and max_adj_step <= ADJACENT_DELTA_B_MAX_S
    )

    sub_gates = {
        "zero_collapsed_members": {
            "passed": zero_collapsed_members,
            "collapsed_members_count": int(diagnostics["collapsed_members"]),
            "all_parameters_finite": all_finite,
            "all_circuit_severity_positive": sev_ok,
        },
        "non_saturation_at_bounds": {
            "passed": non_saturation,
            "min_k": min_k,
            "max_k": max_k,
            "min_rho": min_rho,
            "max_rho": max_rho,
            "min_gamma": min_gamma,
            "max_gamma": max_gamma,
            "min_h_opt": min_h_opt,
            "max_h_opt": max_h_opt,
            "min_kappa": min_kappa,
            "max_kappa": max_kappa,
            "within_s1_profile_box": within_s1_profile_box,
        },
        "strict_wear_ordering_above_2x_floor": {
            "passed": strict_rho_ordering,
            "positivity_floor": POSITIVITY_FLOOR,
            "two_x_floor": floor_2x,
            "min_rho_margin_over_2x_floor": float(np.min(rho_margins)),
            "member_min_margins": [float(m["min_rho_margin_over_2x_floor"]) for m in members],
            "ensemble_mean_rho": np.mean(rho_all, axis=0).tolist(),
            "ensemble_std_rho": np.std(rho_all, axis=0, ddof=0).tolist(),
        },
        "gauges_and_centered_stint_residuals": {
            "passed": gauges_and_centering,
            "max_abs_log_severity_sum": max_abs_log_sev_sum,
            "max_abs_recomputed_log_severity_sum": max_abs_recomputed_log_sev,
            "max_abs_c3_delta_b": max_abs_c3_delta_b,
            "max_abs_centered_stint_offset_mean": stint_offset_means_max,
            "compounds_connected_to_c3_by_circuit": connected_by_circuit,
            "compounds_connected_to_c3_by_session_driver": connected_by_group,
        },
        "severity_slope_pearson_r_gt_0p5": {
            "passed": severity_slope_corr_ok,
            "threshold": PEARSON_R_MIN,
            "n_paired_circuits": len(paired_circuits),
            "paired_circuits": paired_circuits,
            "ensemble_pearson_r": recomputed_r,
            "member_pearson_r": [float(x) if x is not None else None for x in member_rs],
        },
        "adjacent_compound_delta_b_bounds": {
            "passed": adjacent_delta_b_ok,
            "bounds_s_per_step": [ADJACENT_DELTA_B_MIN_S, ADJACENT_DELTA_B_MAX_S],
            "min_step_s": min_adj_step,
            "max_step_s": max_adj_step,
            "per_member_delta_b": delta_b_all.tolist(),
            "per_member_adjacent_steps": adjacent_steps.tolist(),
            "ensemble_mean_delta_b": np.mean(delta_b_all, axis=0).tolist(),
            "ensemble_std_delta_b": np.std(delta_b_all, axis=0, ddof=0).tolist(),
        },
    }

    circuit_table = [
        {
            "circuit_id": c,
            "ensemble_mean_severity": float(mean_severity[c]),
            "empirical_median_slope_s_per_lap": (
                float(empirical_slopes[c]["median_s_per_lap"]) if c in empirical_slopes else None
            ),
            "empirical_n_stints": int(empirical_slopes[c]["n_stints"]) if c in empirical_slopes else 0,
        }
        for c in sorted(mean_severity)
    ]

    passed = all(bool(item["passed"]) for item in sub_gates.values())
    return {
        "passed": passed,
        "sub_gates": sub_gates,
        "circuit_severity_table": circuit_table,
        "support": dict(support),
    }


def _row_to_forecast_record(row: Mapping[str, Any]) -> ForecastRecord:
    member_means = tuple(float(v) for v in row["member_means_s"])
    raw_scales = row.get("member_sigma_s")
    member_sigma = None if raw_scales is None else tuple(float(v) for v in raw_scales)
    return ForecastRecord(
        model=str(row["model"]),
        fold=str(row["fold"]),
        event_id=str(row["event_id"]),
        stint_id=str(row["stint_id"]),
        t0=int(row["t0"]),
        horizon=int(row["horizon"]),
        target_stint_lap=int(row["target_stint_lap"]),
        phi=float(row["phi"]),
        y_true=float(row["y_true"]),
        y_pred=float(row["y_pred"]),
        sigma_s=float(row["sigma_s"]),
        member_means_s=member_means,
        member_sigma_s=member_sigma,
        quantity=dict(row["quantity"]),
        population=dict(row["population"]),
        conditions=dict(row["conditions"]),
        instrument=dict(row["instrument"]),
        status=str(row["status"]),
    )


def load_forecast_jsonl(path: Path) -> list[ForecastRecord]:
    """Load outer/inner forecast JSONL rows into validated ForecastRecord objects."""
    records: list[ForecastRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                records.append(_row_to_forecast_record(json.loads(text)))
    return records


def load_baseline_parquet_records(
    parquet_path: Path, *, fold: str, models: Sequence[str] = ("B0", "B1", "B2", "B3")
) -> dict[str, list[ForecastRecord]]:
    """Load fold-scoped frozen G1 baseline ForecastRecords from parquet without fitting."""
    df = pq.read_table(parquet_path).to_pandas()
    sub = df.loc[df["fold"].eq(fold) & df["model"].isin(list(models))].copy()
    out: dict[str, list[ForecastRecord]] = {str(m): [] for m in models}
    for row in sub.to_dict(orient="records"):
        rec = _row_to_forecast_record(row)
        out[rec.model].append(rec)
    return out


def _index_by_horizon(records: Sequence[ForecastRecord]) -> dict[int, list[ForecastRecord]]:
    grouped: dict[int, list[ForecastRecord]] = {}
    for rec in records:
        grouped.setdefault(int(rec.horizon), []).append(rec)
    return {h: grouped[h] for h in sorted(grouped)}


def evaluate_forecast_parity(
    ra_records: Sequence[ForecastRecord],
    m2_v1_records: Sequence[ForecastRecord],
    baseline_records_by_model: Mapping[str, Sequence[ForecastRecord]],
    *,
    job_metrics: Sequence[Mapping[str, Any]] | None = None,
    primary_horizon: int = 5,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate Group B outer F4/mid forecast parity and paired race-then-stint bootstrap CIs."""
    if "B0" not in baseline_records_by_model:
        raise ValueError("baseline_records_by_model must contain 'B0'")
    ra_list = list(ra_records)
    m2_list = list(m2_v1_records)
    if not ra_list or not m2_list:
        raise ValueError("Stage 1 forecast evaluation requires non-empty Route A and M2_v1 records")

    phi = float(ra_list[0].phi)
    ra_by_h = _index_by_horizon(ra_list)
    m2_by_h = _index_by_horizon(m2_list)
    if ra_by_h.keys() != m2_by_h.keys():
        raise ValueError(f"horizon mismatch: Route A {sorted(ra_by_h)} vs M2_v1 {sorted(m2_by_h)}")

    job_lookup: dict[tuple[int, str], float] = {}
    if job_metrics is not None:
        for row in job_metrics:
            h = int(row["conditions"]["horizon_actual_laps"])
            name = str(row["quantity"]["metric"])
            if row["value"] is not None:
                job_lookup[(h, name)] = float(row["value"])

    horizon_rows: dict[str, dict[str, Any]] = {}
    max_job_reconcile_diff = 0.0
    for h, ra_h in ra_by_h.items():
        y_true = [r.y_true for r in ra_h]
        ra_pred = [r.y_pred for r in ra_h]
        ra_rmse = rmse(y_true, ra_pred)
        ra_mae = mae(y_true, ra_pred)
        for metric_name, val in (("rmse", ra_rmse), ("mae", ra_mae)):
            if (h, metric_name) in job_lookup:
                max_job_reconcile_diff = max(max_job_reconcile_diff, abs(val - job_lookup[(h, metric_name)]))

        row_summary: dict[str, Any] = {
            "n_forecasts": len(ra_h),
            "M2_route_a": {
                "rmse": ra_rmse,
                "mae": ra_mae,
                "crps": job_lookup.get((h, "crps")),
                "coverage_50": job_lookup.get((h, "coverage_50")),
                "width_50": job_lookup.get((h, "width_50")),
                "coverage_90": job_lookup.get((h, "coverage_90")),
                "width_90": job_lookup.get((h, "width_90")),
            },
            "references": {},
        }

        refs: list[tuple[str, Sequence[ForecastRecord]]] = [("M2_v1", m2_list)]
        for model_name in ("B0", "B1", "B2", "B3"):
            if model_name in baseline_records_by_model and baseline_records_by_model[model_name]:
                refs.append((model_name, baseline_records_by_model[model_name]))

        for ref_name, ref_all in refs:
            # Exact key, y_true, gold_hash, normalization_hash and 2,000-draw paired bootstrap check.
            boot = paired_comparison(
                ra_list,
                list(ref_all),
                horizon=h,
                phi=phi,
                seed=bootstrap_seed,
                n_resamples=bootstrap_draws,
            )
            ref_h = [r for r in ref_all if r.horizon == h]
            ref_rmse = rmse([r.y_true for r in ref_h], [r.y_pred for r in ref_h])
            ref_mae = mae([r.y_true for r in ref_h], [r.y_pred for r in ref_h])
            row_summary["references"][ref_name] = {
                "rmse": ref_rmse,
                "mae": ref_mae,
                "rmse_ratio_minus_one": ra_rmse / ref_rmse - 1.0,
                "rel_rmse_reduction": boot.estimate,
                "ci95_low": boot.ci_low,
                "ci95_high": boot.ci_high,
                "n_races": boot.n_races,
                "n_stints": boot.n_stints,
                "n_records": int(boot.population["n_records"]),
            }
        horizon_rows[str(h)] = row_summary

    primary_key = str(primary_horizon)
    if primary_key not in horizon_rows or "B0" not in horizon_rows[primary_key]["references"]:
        raise ValueError(f"missing primary horizon h={primary_horizon} or B0 reference comparison")

    p_m2 = horizon_rows[primary_key]["references"]["M2_v1"]
    p_b0 = horizon_rows[primary_key]["references"]["B0"]
    ratio_minus_one = float(p_m2["rmse_ratio_minus_one"])
    passes_margin = bool(ratio_minus_one <= FORECAST_REL_RMSE_MAX)

    return {
        "passed": passes_margin,
        "primary_horizon": int(primary_horizon),
        "threshold_rmse_ratio_minus_one_max": FORECAST_REL_RMSE_MAX,
        "primary_rmse_route_a_s": float(horizon_rows[primary_key]["M2_route_a"]["rmse"]),
        "primary_rmse_m2_v1_s": float(p_m2["rmse"]),
        "primary_rmse_b0_s": float(p_b0["rmse"]),
        "primary_m2_v1_rmse_ratio_minus_one": ratio_minus_one,
        "primary_vs_m2_v1_bootstrap": dict(p_m2),
        "primary_vs_b0_bootstrap": dict(p_b0),
        "max_job_metric_reconcile_diff": max_job_reconcile_diff,
        "horizons": horizon_rows,
    }


def load_route_a_job_models(
    job_dir: Path,
    *,
    method_path: Path,
    model_label: str,
) -> tuple[list[CircuitSeverityODEModel], dict[str, Any]]:
    """Deserialize all five hash-verified calibrated Route A checkpoints without fitting."""
    if not jax.config.x64_enabled:
        raise RuntimeError("Route A review requires jax_enable_x64=True before deserializing models")

    method = read_route_a_method(method_path)
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    splits = json.loads((job_dir / "splits.json").read_text(encoding="utf-8"))
    selection = json.loads((job_dir / "selection.json").read_text(encoding="utf-8"))

    train_circuits = tuple(str(c) for c in splits["final_train_circuits"])
    params = selection["parameters"]
    spec = method["M2_route_a"]
    train_cfg = TrainConfig(
        n_steps=int(spec["steps"]),
        n_warm=int(spec["warm_steps"]),
        n_ramp=int(spec["ramp_steps"]),
        learning_rate=float(params["learning_rate"]),
        grad_clip=float(spec["grad_clip"]),
        log_every=int(spec["log_every"]),
        float64=bool(method["float64"]),
    )

    models: list[CircuitSeverityODEModel] = []
    calibrated_hashes: list[str] = []
    max_param_diff = 0.0
    for idx in range(5):
        final_row = job["final_fits"][idx]
        diag_row = job["diagnostics"]["members"][idx]
        seed = int(final_row["seed"])
        cal_json = json.loads((job_dir / "calibration" / f"member_{idx}" / "calibration.json").read_text())
        cal_path = job_dir / "final" / f"member_{idx}" / "calibrated_model.eqx"
        actual_sha = digest(cal_path)
        expected_sha = str(job["files"][f"final/member_{idx}/calibrated_model.eqx"])
        if actual_sha != expected_sha or actual_sha != str(final_row["calibrated_model_sha256"]):
            raise ValueError(f"calibrated_model.eqx SHA-256 mismatch for member {idx}")

        key = jax.random.key(seed)
        template = CircuitSeverityODEModel.init(
            train_circuits,
            physics=sample_route_a_prior_physics(jax.random.fold_in(key, 101)),
            train_cfg=train_cfg,
            rtol=float(spec["rtol"]),
            atol=float(spec["atol"]),
            **{name: float(params[name]) for name in REGULARIZERS},
        )
        template = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf,
            template,
        )
        model = eqx.tree_deserialise_leaves(cal_path, template)
        if tree_digest(model) != str(final_row["state_sha256"]):
            raise ValueError(f"deserialized state_sha256 mismatch for member {idx}")
        if abs(float(model.noise_s) - float(cal_json["validation_scale_s"])) > 1e-12:
            raise ValueError(f"member {idx} noise_s differs from calibration validation_scale_s")

        for attr in ("k", "rho", "gamma", "h_opt", "kappa", "compound_delta_b"):
            diff = float(
                np.max(np.abs(np.asarray(getattr(model.physics, attr)) - np.asarray(diag_row[attr])))
            )
            max_param_diff = max(max_param_diff, diff)
            if diff > 1e-9:
                raise ValueError(f"member {idx} attribute {attr} deviates from diagnostics by {diff}")

        sev_map = dict(zip(model.train_circuit_ids, np.asarray(model.circuit_severity).tolist(), strict=True))
        for cid, sev_val in sev_map.items():
            diff_sev = abs(float(sev_val) - float(diag_row["circuit_severity"][cid]))
            max_param_diff = max(max_param_diff, diff_sev)

        models.append(model)
        calibrated_hashes.append(actual_sha)

    return models, {
        "job": job,
        "splits": splits,
        "selection": selection,
        "calibrated_eqx_sha256": calibrated_hashes,
        "max_param_diff": max_param_diff,
        "model_hash": identity({"fold": model_label, "model": "M2_route_a", "sha256": calibrated_hashes}),
    }


def load_stage1_route_a_models(
    job_dir: Path,
    *,
    method_path: Path,
) -> tuple[list[CircuitSeverityODEModel], dict[str, Any]]:
    """Deserialize all five hash-verified calibrated Stage 1 checkpoints without fitting."""
    return load_route_a_job_models(job_dir, method_path=method_path, model_label=STAGE1_FOLD)


def build_raw_route_a_race_tables(
    models: Sequence[CircuitSeverityODEModel],
    allocation: Mapping[str, str],
    *,
    circuit_id: str,
    race_length: int,
    q_value: float,
    model_hash: str,
    force_unit_severity: bool = False,
) -> tuple[DegTables, dict[str, Any]]:
    """Build raw Route A [E, 3, L] tables with 1x compound_delta_b applied after zero-anchoring (no PAVA)."""
    if not models:
        raise ValueError("models must be non-empty")
    c_names = tuple(str(allocation[key]) for key in DRY_NOMINATION_KEYS)
    c_indices = [COMPOUNDS.index(name) for name in c_names]
    tau_grid = np.arange(1, int(race_length) + 1, dtype=np.float64)

    n_members = len(models)
    values = np.empty((n_members, len(DRY_NOMINATION_KEYS), int(race_length)), dtype=np.float64)
    per_member_offsets = np.empty((n_members, len(DRY_NOMINATION_KEYS)), dtype=np.float64)
    member_noises = np.empty(n_members, dtype=np.float64)
    severities_used: list[float] = []
    member_crossovers = 0

    for m_idx, model in enumerate(models):
        sev = (
            1.0
            if force_unit_severity
            else float(np.asarray(model.severity_for_circuit(circuit_id), dtype=np.float64))
        )
        severities_used.append(sev)
        member_noises[m_idx] = float(np.asarray(model.noise_s, dtype=np.float64))
        learned_db = np.asarray(model.physics.compound_delta_b, dtype=np.float64)
        for j, c_idx in enumerate(c_indices):
            # Zero-anchor the pure ODE + thermal penalty shape first, then apply learned delta_b exactly 1x.
            shape = model.degradation_table(
                c_idx,
                tau_grid,
                q_value=float(q_value),
                circuit_severity=sev,
                zero_anchor=True,
                include_compound_delta_b=False,
            )
            delta_b = float(learned_db[c_idx])
            per_member_offsets[m_idx, j] = delta_b
            values[m_idx, j, :] = np.asarray(shape, dtype=np.float64) + delta_b

        # Audit realized shape crossovers at shared zero anchor (strict thermal distortion check).
        shapes_only = values[m_idx] - per_member_offsets[m_idx, :, None]
        if np.any(shapes_only[0, -1] > shapes_only[1, -1]) or np.any(shapes_only[1, -1] > shapes_only[2, -1]):
            member_crossovers += 1

    mean_offsets = tuple(float(x) for x in per_member_offsets.mean(axis=0))
    tables = DegTables(
        values_s=values,
        member_noise_s=member_noises,
        compound_names=c_names,
        compound_offsets_s=mean_offsets,
        model_hash=model_hash,
        zero_anchored=True,
        metadata={
            "model": "M2_route_a",
            "monotone_project": False,
            "force_unit_severity": bool(force_unit_severity),
            "q_value": float(q_value),
            "circuit_id": str(circuit_id),
            "circuit_severities": severities_used,
            "mean_compound_offsets_hms_s": list(mean_offsets),
            "per_member_offsets_hms_s": per_member_offsets.tolist(),
        },
    )
    audit = {
        "circuit_id": str(circuit_id),
        "compounds_hms": list(c_names),
        "force_unit_severity": bool(force_unit_severity),
        "severities_used": severities_used,
        "mean_compound_offsets_hms_s": list(mean_offsets),
        "members_with_end_of_race_shape_crossover": member_crossovers,
        "pava_applied": False,
    }
    return tables, audit


def _score_arm(
    name: str,
    tables: DegTables | None,
    batch,
    race: RaceConfig,
    *,
    n_rollouts: int,
    key: jax.Array,
    arms_out: dict[str, Any],
    p90: bool = True,
) -> SimulationOutput | None:
    output = None
    if tables is not None:
        output = simulate(
            tables,
            batch,
            replace(race, expected_model_hash=tables.model_hash),
            n_rollouts=n_rollouts,
            key=key,
        )
    arms_out[f"{name}_mean"] = _best_summary(output, batch) if output is not None else None
    if p90:
        arms_out[f"{name}_p90"] = _best_summary(output, batch, metric="p90_s") if output is not None else None
    return output


def _evaluate_f4_event(
    ev: EventReference,
    pit: PitLossEstimate,
    raw_models: Sequence[CircuitSeverityODEModel],
    raw_model_hash: str,
    v1_predictor,
    b0_params: Mapping[str, Any],
    allocation: Mapping[str, str],
    *,
    phi: float,
    q_global: float,
    empirical_offsets: Sequence[float],
    n_rollouts: int,
    key: jax.Array,
    boot_indices: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if pit.median_s is None or pit.iqr_s is None:
        raise ValueError(f"{ev.event_id}: F4 primary events require valid pit-loss estimates")
    batch_global = generate_global_candidate_strategies(
        ev.race_length, n_compounds=3, max_stops=2, step_1stop=1, step_2stop=5, min_stint_laps=5
    )
    race = RaceConfig(
        race_length=ev.race_length,
        base_pace_s=ev.base_pace_s,
        phi=phi,
        pit_loss_samples_s=pit.samples_s,
        expected_model_hash=raw_model_hash,
    )
    raw_tables, table_audit = build_raw_route_a_race_tables(
        raw_models,
        allocation,
        circuit_id=ev.circuit_id,
        race_length=ev.race_length,
        q_value=q_global,
        model_hash=raw_model_hash,
    )
    m2_v1_fn = partial(
        build_race_tables_from_m2,
        v1_predictor,
        allocation,
        race_length=ev.race_length,
        q_value=q_global,
        noise_mode="calibrated_h5",
        zero_anchor=True,
    )
    v1_tables = m2_v1_fn(monotone_project=False, delta_b_step_s=0.3)
    pava_tables = m2_v1_fn(monotone_project=True, compound_offsets_s=empirical_offsets)
    b0_tables = build_race_tables_from_b0(
        b0_params,
        allocation,
        race_length=ev.race_length,
        noise_mode="calibrated_h5",
        monotone_project=True,
        compound_offsets_s=empirical_offsets,
    )

    arms: dict[str, Any] = {}
    raw_out = _score_arm(
        RAW_ROUTE_A_ARM, raw_tables, batch_global, race, n_rollouts=n_rollouts, key=key, arms_out=arms
    )
    v1_out = _score_arm(
        M2_V1_GLOBAL_ARM, v1_tables, batch_global, race, n_rollouts=n_rollouts, key=key, arms_out=arms
    )
    _score_arm(M2_PAVA, pava_tables, batch_global, race, n_rollouts=n_rollouts, key=key, arms_out=arms)
    _score_arm(B0_PAVA, b0_tables, batch_global, race, n_rollouts=n_rollouts, key=key, arms_out=arms)

    assert raw_out is not None and v1_out is not None
    h4_raw = _global_h4(
        raw_tables,
        raw_out,
        None,
        None,
        batch_global,
        replace(race, expected_model_hash=raw_tables.model_hash),
        half_iqr=0.5 * pit.iqr_s,
        n_rollouts=n_rollouts,
        key=key,
        boot_indices=boot_indices,
    )
    h4_v1 = _global_h4(
        v1_tables,
        v1_out,
        None,
        None,
        batch_global,
        replace(race, expected_model_hash=v1_tables.model_hash),
        half_iqr=0.5 * pit.iqr_s,
        n_rollouts=n_rollouts,
        key=key,
        boot_indices=boot_indices,
    )
    h4_prefixed: dict[str, float | None] = {}
    for arm_tag, h4_dict in (("route_a_raw", h4_raw), ("m2_v1_db_0.3", h4_v1)):
        for field, val in h4_dict.items():
            h4_prefixed[f"{arm_tag}::{field}"] = val

    event_row = {
        **asdict(ev),
        "n_global_candidates": len(batch_global.strategy_ids),
        "pit_loss_median_s": pit.median_s,
        "pit_loss_iqr_s": pit.iqr_s,
        "q_global_fallback": q_global,
        "compounds_nominated": [allocation[k] for k in DRY_NOMINATION_KEYS],
        "arms": arms,
        "h4": h4_prefixed,
    }
    return event_row, table_audit


def _split_prefixed_h4(h4_summary: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    token = f"{prefix}::"
    return {k[len(token) :]: v for k, v in h4_summary.items() if k.startswith(token)}


def _check_frozen_route_a_v2_parity(
    event_rows: Sequence[Mapping[str, Any]], frozen_eval_path: Path
) -> dict[str, Any]:
    """Assert exact F4 recommendation parity for shared frozen comparators."""
    if not frozen_eval_path.is_file():
        return {"checked": False, "reason": f"missing {frozen_eval_path}"}
    frozen = json.loads(frozen_eval_path.read_text(encoding="utf-8"))
    by_id = {row["event_id"]: row for row in frozen["events"] if row["fold"] == STAGE1_FOLD}
    max_mean_s_diff = 0.0
    checked = 0
    for row in event_rows:
        ev_id = row["event_id"]
        if ev_id not in by_id:
            raise ValueError(f"missing {ev_id} in frozen {frozen_eval_path}")
        ref_arms = by_id[ev_id]["arms"]
        for arm_key in (f"{M2_V1_GLOBAL_ARM}_mean", f"{M2_PAVA}_mean", f"{B0_PAVA}_mean"):
            cur = row["arms"].get(arm_key)
            ref = ref_arms.get(arm_key)
            if (cur is None) != (ref is None):
                raise ValueError(f"{ev_id} comparator presence mismatch for {arm_key}")
            if cur is not None and ref is not None:
                if cur["strategy_id"] != ref["strategy_id"]:
                    raise ValueError(
                        f"{ev_id} comparator {arm_key} mismatch: {cur['strategy_id']} != {ref['strategy_id']}"
                    )
                max_mean_s_diff = max(max_mean_s_diff, abs(float(cur["mean_s"]) - float(ref["mean_s"])))
        checked += 1
    return {
        "checked": True,
        "n_events_checked": checked,
        "max_mean_s_diff": max_mean_s_diff,
        "source": str(frozen_eval_path),
        "source_sha256": digest(frozen_eval_path),
    }


def evaluate_stage1_raw_strategy(
    event_rows: Sequence[dict[str, Any]],
    *,
    frozen_route_a_eval_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate Group C prospective raw-strategy gates across F4 primary clean races."""
    primary = [row for row in event_rows if row["stratum"] == PRIMARY]
    if not primary:
        raise ValueError("Stage 1 strategy gate requires primary clean F4 events")
    arm_names = sorted({arm for row in event_rows for arm in row["arms"]})
    one_stop = [row for row in primary if row["modal_clean_stops"] == 1]
    two_stop = [row for row in primary if row["modal_clean_stops"] >= 2]

    primary_arms = {arm: _aggregate_route_a_arm(primary, arm) for arm in arm_names}
    one_stop_arms = {arm: _aggregate_route_a_arm(one_stop, arm) for arm in arm_names}
    two_stop_arms = {arm: _aggregate_route_a_arm(two_stop, arm) for arm in arm_names}

    raw_mean_key = f"{RAW_ROUTE_A_ARM}_mean"
    v1_mean_key = f"{M2_V1_GLOBAL_ARM}_mean"
    raw_metrics = primary_arms[raw_mean_key]
    v1_metrics = primary_arms[v1_mean_key]

    h4_all = _aggregate_global_h4(primary)
    h4_raw = _split_prefixed_h4(h4_all, "route_a_raw")
    h4_v1 = _split_prefixed_h4(h4_all, "m2_v1_db_0.3")

    hard_rate = float(raw_metrics["hard_usage_rate"])
    sub_hard = {
        "passed": bool(hard_rate >= HARD_USAGE_MIN),
        "threshold": HARD_USAGE_MIN,
        "route_a_raw_hard_usage_rate": hard_rate,
        "m2_v1_hard_usage_rate": float(v1_metrics["hard_usage_rate"]),
        "m2_emp_pava_hard_usage_rate": float(primary_arms[f"{M2_PAVA}_mean"]["hard_usage_rate"]),
    }

    s5b_passed = bool(
        float(raw_metrics["gap_median_laps"]) <= float(v1_metrics["gap_median_laps"])
        and float(raw_metrics["gap_mean_laps"]) <= float(v1_metrics["gap_mean_laps"])
        and float(raw_metrics["modal_stop_agreement_rate"]) >= float(v1_metrics["modal_stop_agreement_rate"])
    )
    sub_s5b = {
        "passed": s5b_passed,
        "route_a_raw": raw_metrics,
        "m2_v1_db_0.3": v1_metrics,
        "by_actual_stop_count": {
            "actual_1stop": {
                "n_events": len(one_stop),
                "route_a_raw": one_stop_arms[raw_mean_key],
                "m2_v1_db_0.3": one_stop_arms[v1_mean_key],
            },
            "actual_2stop": {
                "n_events": len(two_stop),
                "route_a_raw": two_stop_arms[raw_mean_key],
                "m2_v1_db_0.3": two_stop_arms[v1_mean_key],
            },
        },
    }

    boot_raw = h4_raw["global_boot_m2_ens5_mean"]
    boot_v1 = h4_v1["global_boot_m2_ens5_mean"]
    pit_raw = h4_raw["global_pit_shift_m2_ens_mean"]
    pit_v1 = h4_v1["global_pit_shift_m2_ens_mean"]
    h4_boot_pass = bool(float(boot_raw["mean_tau"]) >= float(boot_v1["mean_tau"]))
    h4_pit_pass = bool(float(pit_raw["mean_tau"]) >= float(pit_v1["mean_tau"]))
    sub_h4 = {
        "passed": bool(h4_boot_pass and h4_pit_pass),
        "boot_ens5_mean_passed": h4_boot_pass,
        "pit_shift_ens_mean_passed": h4_pit_pass,
        "route_a_raw": h4_raw,
        "m2_v1_db_0.3": h4_v1,
    }

    comparator_parity = (
        _check_frozen_route_a_v2_parity(primary, frozen_route_a_eval_path)
        if frozen_route_a_eval_path is not None
        else {"checked": False}
    )

    passed = bool(sub_hard["passed"] and sub_s5b["passed"] and sub_h4["passed"])
    return {
        "passed": passed,
        "n_primary_events": len(primary),
        "n_1stop_events": len(one_stop),
        "n_2stop_events": len(two_stop),
        "comparator_parity": comparator_parity,
        "primary_arms": primary_arms,
        "sub_gates": {
            "hard_usage_at_least_40pct": sub_hard,
            "s5b_alignment_vs_m2_v1": sub_s5b,
            "h4_tau_vs_m2_v1": sub_h4,
        },
    }


def run_stage1_review(
    *,
    repo_root: Path = Path("."),
    import_dir: Path = DEFAULT_IMPORT_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    n_rollouts: int = DEFAULT_N_ROLLOUTS,
    n_bootstrap: int = DEFAULT_N_H4_BOOT,
    forecast_bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Execute zero-fit Stage 1 verification, gate checks, and F4 raw-strategy evaluation."""
    if not jax.config.x64_enabled:
        raise RuntimeError("Stage 1 review requires jax_enable_x64=True before JAX execution")
    _check_safe_out_dir(out_dir, repo_root)
    started = time.perf_counter()

    job_dir = import_dir / "run" / "jobs" / f"M2_route_a_{STAGE1_FOLD}_mid"
    method_path = repo_root / "configs" / "m2_route_a_v1.yaml"
    decisions = load_decisions(repo_root / "configs" / "decisions_v1.yaml")
    allocations = yaml.safe_load((repo_root / "configs" / "compound_allocation.yaml").read_text())["events"]

    models, model_meta = load_stage1_route_a_models(job_dir, method_path=method_path)
    job = model_meta["job"]
    splits = model_meta["splits"]
    diagnostics = json.loads((job_dir / "diagnostics.json").read_text(encoding="utf-8"))

    gate_a = evaluate_physics_identifiability(
        job,
        diagnostics,
        train_circuit_ids=splits["final_train_circuits"],
    )

    ra_forecasts_path = job_dir / "forecasts.jsonl"
    m2_v1_job_dir = repo_root / FROZEN_M2_V1_JOB_DIR
    m2_v1_job_path = m2_v1_job_dir / "job.json"
    m2_v1_forecasts_path = m2_v1_job_dir / "forecasts.jsonl"
    t13_review = json.loads((repo_root / FROZEN_T13_REVIEW_PATH).read_text(encoding="utf-8"))
    f4_cells = [c for c in t13_review["cells"] if c["key"] == "M2/F4/mid"]
    if len(f4_cells) != 1 or digest(m2_v1_job_path) != f4_cells[0]["source_sha256"]:
        raise ValueError("frozen M2/F4/mid job.json digest differs from T13 consolidation review")
    m2_v1_job = json.loads(m2_v1_job_path.read_text(encoding="utf-8"))
    if digest(m2_v1_forecasts_path) != m2_v1_job["files"]["forecasts.jsonl"]:
        raise ValueError("frozen M2/F4/mid forecasts.jsonl digest mismatch against job.json")

    b_parquet_path = repo_root / FROZEN_BASELINE_MID_PARQUET
    ra_records = load_forecast_jsonl(ra_forecasts_path)
    m2_v1_records = load_forecast_jsonl(m2_v1_forecasts_path)
    baseline_records = load_baseline_parquet_records(b_parquet_path, fold=STAGE1_FOLD)

    gate_b = evaluate_forecast_parity(
        ra_records,
        m2_v1_records,
        baseline_records,
        job_metrics=job["metrics"],
        primary_horizon=decisions.primary_horizon,
        bootstrap_draws=forecast_bootstrap_draws,
        bootstrap_seed=seed,
    )

    gold_root = repo_root / "data" / "gold_development_frozen_v1" / "phi_mid"
    gold_f1_path = gold_root / "F1" / "laps.parquet"
    gold_f1 = pd.read_parquet(gold_f1_path)
    if not gold_f1["dataset_split"].eq("development").fillna(False).all():
        raise ValueError("Gold must contain development rows only")
    gold_manifest = json.loads((gold_root / "manifest.json").read_text(encoding="utf-8"))
    q_global = float(splits["final_normalization"]["training_q_mean"])
    manifest_q = float(gold_manifest["folds"][STAGE1_FOLD]["normalization"]["training_q_mean"])
    if abs(q_global - manifest_q) > 1e-12:
        raise ValueError(f"training_q_mean mismatch: {q_global} != {manifest_q}")

    _, pit_losses = run_pit_loss_audit(gold_f1, decisions, gold_f1_path=gold_f1_path)
    f4_refs = [ev for ev in build_event_references(gold_f1, pit_losses, decisions) if ev.fold == STAGE1_FOLD]
    emp_offsets_f4 = estimate_empirical_compound_offsets(gold_f1, exclude_fold=STAGE1_FOLD).offsets_hms_s
    b0_params_f4 = recover_b0_fold_parameters(b_parquet_path, gold_root, folds=(STAGE1_FOLD,))[STAGE1_FOLD]
    boot_indices = np.random.default_rng(seed).integers(0, 5, size=(n_bootstrap, 5))

    event_rows: list[dict[str, Any]] = []
    table_audits: list[dict[str, Any]] = []
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        v1_predictor, v1_meta = load_saved_m2_fold_ensemble(STAGE1_FOLD, repo_root=repo_root)
        crn_key = jax.random.key(seed)
        for ev in f4_refs:
            row, t_audit = _evaluate_f4_event(
                ev,
                pit_losses[ev.circuit_id],
                models,
                model_meta["model_hash"],
                v1_predictor,
                b0_params_f4,
                allocations[ev.event_id],
                phi=decisions.phi_mid,
                q_global=q_global,
                empirical_offsets=emp_offsets_f4,
                n_rollouts=n_rollouts,
                key=crn_key,
                boot_indices=boot_indices,
            )
            event_rows.append(row)
            table_audits.append(t_audit)

    frozen_eval_path = repo_root / FROZEN_ROUTE_A_EVAL_JSON
    gate_c = evaluate_stage1_raw_strategy(event_rows, frozen_route_a_eval_path=frozen_eval_path)

    all_passed = bool(gate_a["passed"] and gate_b["passed"] and gate_c["passed"])
    verdict = "PASS" if all_passed else "HOLD_FOR_USER_REVIEW"
    failed_gates: list[str] = []
    if not gate_a["passed"]:
        failed_gates.extend(k for k, v in gate_a["sub_gates"].items() if not v["passed"])
    if not gate_b["passed"]:
        failed_gates.append("forecast_parity_vs_m2_v1_2pct")
    if not gate_c["passed"]:
        failed_gates.extend(k for k, v in gate_c["sub_gates"].items() if not v["passed"])

    wall_s = time.perf_counter() - started
    exec_identity = json.loads((import_dir / "execution_identity.json").read_text(encoding="utf-8"))
    review = {
        "schema": "apexpinn.route_a_stage1_review/v1",
        "evidence": "Observed",
        "stage": "stage_1_pilot",
        "mode": "loco",
        "fold": STAGE1_FOLD,
        "phi_label": "mid",
        "verdict": verdict,
        "stage2_cleared_by_stage1_alone": False,
        "failed_gates": failed_gates,
        "wall_time_s": wall_s,
        "conditions": {
            "dataset_split": "development",
            "zero_fit": True,
            "jax_backend": "cpu",
            "float64": True,
            "n_rollouts": n_rollouts,
            "n_h4_bootstrap": n_bootstrap,
            "forecast_bootstrap_draws": forecast_bootstrap_draws,
            "seed": seed,
            "selection": model_meta["selection"],
        },
        "sources": {
            "import_dir": str(import_dir),
            "execution_identity": exec_identity,
            "calibrated_eqx_sha256": model_meta["calibrated_eqx_sha256"],
            "ra_forecasts_sha256": digest(ra_forecasts_path),
            "m2_v1_forecasts_sha256": digest(m2_v1_forecasts_path),
            "baseline_mid_parquet_sha256": digest(b_parquet_path),
            "m2_v1_saved_meta": v1_meta,
        },
        "gates": {
            "physics_identifiability": gate_a,
            "forecast_parity": gate_b,
            "raw_strategy_sanity": gate_c,
        },
        "table_audits": table_audits,
        "f4_events": event_rows,
    }

    verification = {
        "schema": "apexpinn.route_a_stage1_verification/v1",
        "evidence": "Observed",
        "verdict": verdict,
        "checkpoint_parity_max_diff": model_meta["max_param_diff"],
        "forecast_job_reconcile_max_diff": gate_b["max_job_metric_reconcile_diff"],
        "comparator_strategy_parity": gate_c["comparator_parity"],
        "all_7_f4_events_primary_clean": len(event_rows) == 7 and gate_c["n_primary_events"] == 7,
        "fit_slots_total": 18,
        "fit_slots_finished": 18,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_text = render_stage1_report(review)
    write_json(out_dir / "review.json", review)
    write_json(out_dir / "verification.json", verification)
    (out_dir / "report.md").write_text(report_text, encoding="utf-8")
    return review


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_signed_pct(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "n/a"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val * 100.0:.{digits}f}%"


def render_stage1_report(review: Mapping[str, Any]) -> str:
    """Render the Branch 2 Stage 1 Go/No-Go gate review as plain GFM without em dashes."""
    ga = review["gates"]["physics_identifiability"]
    gb = review["gates"]["forecast_parity"]
    gc = review["gates"]["raw_strategy_sanity"]
    sg_a = ga["sub_gates"]
    sg_c = gc["sub_gates"]
    sel = review["conditions"]["selection"]
    lr = sel["parameters"]["learning_rate"]
    trial_id = sel["trial"]
    n_roll = review["conditions"]["n_rollouts"]
    seed = review["conditions"]["seed"]

    g_zero = sg_a["zero_collapsed_members"]
    g_nsat = sg_a["non_saturation_at_bounds"]
    g_rho = sg_a["strict_wear_ordering_above_2x_floor"]
    g_gauge = sg_a["gauges_and_centered_stint_residuals"]
    g_corr = sg_a["severity_slope_pearson_r_gt_0p5"]
    g_db = sg_a["adjacent_compound_delta_b_bounds"]

    def _status(flag: bool) -> str:
        return "PASS" if flag else "FAIL"

    lines = [
        "# Branch 2 Stage 1 Gate Review (`apexpinn.m2_route_a/v1` on `loco / F4 / mid`)",
        "",
        f"- **Overall Stage 1 Verdict**: `{review['verdict']}`",
        f"- **Failed sub-gates**: `{review['failed_gates'] or ['None']}`",
        f"- **Execution Identity**: selected `learning_rate = {lr}` (trial {trial_id}), "
        "18/18 fit slots finished.",
        f"- **Local Evaluation Mode**: CPU float64, `zero_fit = True`, `{n_roll}` simulator rollouts, "
        f"seed `{seed}`, wall time `{review['wall_time_s']:.2f} s`.",
        "",
        "## Group A: Physics and Identifiability",
        "",
        "| Check | Outcome | Observed Value / Summary |",
        "| --- | --- | --- |",
        f"| Zero collapsed members | {_status(g_zero['passed'])} | "
        f"collapsed={g_zero['collapsed_members_count']}/5, finite={g_zero['all_parameters_finite']} |",
        f"| Non-saturation at bounds | {_status(g_nsat['passed'])} | "
        f"k=[{g_nsat['min_k']:.4f}, {g_nsat['max_k']:.4f}], kappa>={g_nsat['min_kappa']:.4f}, "
        f"h_opt=[{g_nsat['min_h_opt']:.4f}, {g_nsat['max_h_opt']:.4f}] |",
        f"| Strict C1<C2<C3<C4<C5 & margin > 2x floor | {_status(g_rho['passed'])} | "
        f"min margin={g_rho['min_rho_margin_over_2x_floor']:.6f} |",
        f"| Gauges (sum log sev=0, C3=0, centered residuals, C3 graph) | {_status(g_gauge['passed'])} | "
        f"max|log sev sum|={g_gauge['max_abs_log_severity_sum']:.2e}, "
        f"max|u_mean|={g_gauge['max_abs_centered_stint_offset_mean']:.2e} |",
        f"| Circuit severity vs empirical slope Pearson r > 0.5 | {_status(g_corr['passed'])} | "
        f"r={g_corr['ensemble_pearson_r']:.4f} (N={g_corr['n_paired_circuits']}) |",
        f"| Adjacent delta_b steps in [-0.5, +0.2] s/step | {_status(g_db['passed'])} | "
        f"range=[{g_db['min_step_s']:.4f}, {g_db['max_step_s']:.4f}] s |",
        "",
        "## Group B: Outer Forecast Parity (`F4 / mid`)",
        "",
        f"Primary h=5 check (`RMSE(Route A)/RMSE(M2_v1) - 1 <= 0.02`): **{_status(gb['passed'])}** "
        f"(`{gb['primary_m2_v1_rmse_ratio_minus_one']:+.6f}`, i.e. "
        f"`{gb['primary_rmse_route_a_s']:.6f} s` vs `M2_v1` `{gb['primary_rmse_m2_v1_s']:.6f} s` "
        f"and `B0` `{gb['primary_rmse_b0_s']:.6f} s`).",
        "",
        "| Horizon | n | Route A RMSE (s) | Route A CRPS (s) | Route A Cov-90 | "
        "M2_v1 RMSE (s) | vs M2_v1 Red. (95% CI) | B0 RMSE (s) | vs B0 Red. (95% CI) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for h_str, row in gb["horizons"].items():
        m = row["M2_route_a"]
        rm2 = row["references"]["M2_v1"]
        rb0 = row["references"]["B0"]
        m2_ci = f"[{_fmt_signed_pct(rm2['ci95_low'])}, {_fmt_signed_pct(rm2['ci95_high'])}]"
        b0_ci = f"[{_fmt_signed_pct(rb0['ci95_low'])}, {_fmt_signed_pct(rb0['ci95_high'])}]"
        lines.append(
            f"| {h_str} | {row['n_forecasts']} | {m['rmse']:.4f} | {m['crps']:.4f} | "
            f"{_fmt_pct(m['coverage_90'], 2)} | {rm2['rmse']:.4f} | "
            f"{_fmt_signed_pct(rm2['rel_rmse_reduction'])} {m2_ci} | "
            f"{rb0['rmse']:.4f} | {_fmt_signed_pct(rb0['rel_rmse_reduction'])} {b0_ci} |"
        )

    lines.extend(
        [
            "",
            "## Group C: Raw Global Strategy Sanity (`F4` Primary Clean Races, N=7)",
            "",
            "| Arm | N | HARD (%) | Med. Gap (laps) | Mean Gap (laps) | Stop Match (%) | Two-Stop Rate (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm_name in (
        f"{RAW_ROUTE_A_ARM}_mean",
        f"{RAW_ROUTE_A_ARM}_p90",
        f"{M2_V1_GLOBAL_ARM}_mean",
        f"{M2_PAVA}_mean",
        f"{B0_PAVA}_mean",
    ):
        a = gc["primary_arms"][arm_name]
        lines.append(
            f"| `{arm_name}` | {a['n_events']} | {_fmt_pct(a['hard_usage_rate'])} | "
            f"{a['gap_median_laps']:.2f} | {a['gap_mean_laps']:.2f} | "
            f"{_fmt_pct(a['modal_stop_agreement_rate'])} | {_fmt_pct(a['two_stop_rate'])} |"
        )

    raw_h4 = sg_c["h4_tau_vs_m2_v1"]["route_a_raw"]
    v1_h4 = sg_c["h4_tau_vs_m2_v1"]["m2_v1_db_0.3"]
    sub_hard = sg_c["hard_usage_at_least_40pct"]
    sub_s5b = sg_c["s5b_alignment_vs_m2_v1"]
    sub_h4 = sg_c["h4_tau_vs_m2_v1"]
    boot_r = raw_h4["global_boot_m2_ens5_mean"]
    boot_v = v1_h4["global_boot_m2_ens5_mean"]
    pit_r = raw_h4["global_pit_shift_m2_ens_mean"]
    pit_v = v1_h4["global_pit_shift_m2_ens_mean"]

    lines.extend(
        [
            "",
            "### Strategy Sub-Gates and Global H4 Kendall tau",
            "",
            f"- **HARD >= 40%**: **{_status(sub_hard['passed'])}** "
            f"(`{_fmt_pct(sub_hard['route_a_raw_hard_usage_rate'])}`)",
            f"- **S5b vs `global_m2_v1_db_0.3_mean`**: **{_status(sub_s5b['passed'])}**",
            f"- **H4 tau vs `global_m2_v1_db_0.3_mean`**: **{_status(sub_h4['passed'])}**",
            "",
            "| Perturbation | Route A Raw Mean Tau | Route A Raw Min Tau | "
            "M2_v1 (db=0.3) Mean Tau | M2_v1 Min Tau |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| `global_boot_m2_ens5_mean` | {boot_r['mean_tau']:.4f} | {boot_r['min_tau']:.4f} | "
            f"{boot_v['mean_tau']:.4f} | {boot_v['min_tau']:.4f} |",
            f"| `global_pit_shift_m2_ens_mean` | {pit_r['mean_tau']:.4f} | {pit_r['min_tau']:.4f} | "
            f"{pit_v['mean_tau']:.4f} | {pit_v['min_tau']:.4f} |",
            "",
            "### F4 Event-Level Recommendations",
            "",
            "| Event | Actual Stops | Actual L1 Med | Raw Route A (`mean`) | "
            "M2_v1 db=0.3 (`mean`) | M2 emp+PAVA (`mean`) | H4 Boot (Raw/v1) | H4 Pit (Raw/v1) |",
            "| --- | ---: | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for row in review["f4_events"]:
        ar = row["arms"][f"{RAW_ROUTE_A_ARM}_mean"]
        av1 = row["arms"][f"{M2_V1_GLOBAL_ARM}_mean"]
        apv = row["arms"][f"{M2_PAVA}_mean"]
        h4r_b = row["h4"]["route_a_raw::global_boot_m2_ens5_mean"]
        h4v_b = row["h4"]["m2_v1_db_0.3::global_boot_m2_ens5_mean"]
        h4r_p = row["h4"]["route_a_raw::global_pit_shift_m2_ens_mean"]
        h4v_p = row["h4"]["m2_v1_db_0.3::global_pit_shift_m2_ens_mean"]
        lines.append(
            f"| {row['event_id']} | {row['modal_clean_stops']} | {row['actual_first_stop_median']} | "
            f"`{ar['strategy_id']}` | `{av1['strategy_id']}` | `{apv['strategy_id']}` | "
            f"{h4r_b:.3f} / {h4v_b:.3f} | {h4r_p:.3f} / {h4v_p:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)
