"""Pure exporters and release allowlist validators for the ApexPINN NeurIPS manuscript."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from apexpinn.cloud.artifacts import digest, write_json

DEFAULT_MANIFEST_PATH = Path("configs/release_manifest_v1.yaml")
INPUT_RELATIVE_PATHS = {
    "derived_numbers": Path("reports/figures/derived_numbers.json"),
    "g0_acceptance": Path("experiments/g0_development_20261103/acceptance.json"),
    "g1_review": Path("experiments/g1_real_20261103/review.json"),
    "route_a_eval": Path("data/reviews/simulator_route_a_v2_20261123/route_a_eval.json"),
    "route_a_stage1_review": Path("data/reviews/route_a_stage1_f4_review_20261125/review.json"),
    "route_a_stage1b_review": Path("data/reviews/route_a_stage1b_h2_review_20261127/review.json"),
    "route_a_stage2_pooled": Path("data/reviews/route_a_stage2_pooled_6fold_20261202/review.json"),
    "t16_benchmark": Path("data/reviews/benchmark_t16_20261202/benchmark.json"),
    "t16_benchmark_wsl_gpu": Path("data/reviews/benchmark_t16_wsl_gpu_20261203/benchmark.json"),
    "holdout_2025_review": Path("data/reviews/holdout_2025_r2_20261202/review.json"),
    "release_manifest": DEFAULT_MANIFEST_PATH,
}


def load_release_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load and sanity-check the declarative release allowlist and license policy."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or raw.get("schema") != "apexpinn.release_manifest/v1":
        raise ValueError(f"unexpected release manifest schema in {path}")
    return dict(raw)


def _normalize_rel_path(item: str | Path) -> str:
    text = str(item).replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text.lstrip("/")


def validate_release_candidate_paths(
    paths: Sequence[str | Path],
    manifest: Mapping[str, Any],
    *,
    target: str = "all",
) -> list[str]:
    """Reject raw F1 timing data, private planning docs, secrets, or resume checkpoints."""
    hf_data = manifest.get("huggingface_dataset", {})
    hf_models = manifest.get("huggingface_models", {})
    gh_code = manifest.get("github_code", {})

    forbidden_prefixes = tuple(_normalize_rel_path(p) for p in hf_data.get("forbidden_prefixes_anywhere", ()))
    forbidden_private = tuple(_normalize_rel_path(p) for p in gh_code.get("forbidden_paths", ()))
    exclude_opt = bool(hf_models.get("exclude_optimizer_resume_state", True))
    allow_raw_anywhere = bool(hf_data.get("allow_raw_f1_data_anywhere", False))

    violations: list[str] = []
    for raw_item in paths:
        norm = _normalize_rel_path(raw_item)
        if not norm:
            continue
        posix = PurePosixPath(norm)
        parts_lower = [part.casefold() for part in posix.parts]
        name_lower = posix.name.casefold()

        if ".." in posix.parts:
            violations.append(f"path traversal not allowed: {norm}")
            continue
        if any(name_lower.endswith(suf) for suf in (".pem", ".env", ".key")) or ".aws" in parts_lower:
            violations.append(f"secret/credential artifact forbidden: {norm}")
            continue
        if not allow_raw_anywhere and any(
            norm.casefold().startswith(prefix.casefold()) for prefix in forbidden_prefixes
        ):
            violations.append(f"raw F1 timing/telemetry path forbidden in {target} releases: {norm}")
            continue
        if name_lower == "laps.parquet" or (
            name_lower.endswith(".parquet") and any(tok in name_lower for tok in ("bronze", "silver", "gold"))
        ):
            violations.append(f"row-level F1 lap parquet forbidden in {target} releases: {norm}")
            continue
        if any(
            norm.casefold() == f.casefold() or norm.casefold().startswith(f.casefold().rstrip("/") + "/")
            for f in forbidden_private
        ):
            violations.append(f"local private/excluded path forbidden: {norm}")
            continue
        if exclude_opt and (
            "opt_state" in name_lower or name_lower.endswith(".resume.txt") or "cloud_handoffs" in parts_lower
        ):
            violations.append(f"optimizer resume/handoff state forbidden in public bundle: {norm}")
    return violations


def _read_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _find_g1_score(scores: Sequence[Mapping[str, Any]], model: str, horizon: int) -> Mapping[str, Any]:
    for row in scores:
        if row["model"] == model and int(row["horizon"]) == horizon:
            return row
    raise KeyError(f"missing G1 score for model={model}, horizon={horizon}")


def _find_g1_paired(
    rows: Sequence[Mapping[str, Any]],
    model: str,
    reference: str,
    horizon: int,
) -> Mapping[str, Any]:
    for row in rows:
        if row["model"] == model and row["reference"] == reference and int(row["horizon"]) == horizon:
            return row
    raise KeyError(f"missing G1 paired row for {model} vs {reference} h={horizon}")


def _extract_t16_metrics(payload: Mapping[str, Any]) -> dict[str, Any]:
    rows = {str(r["workload"]["name"]): r for r in payload["rows"]}

    def _row_fields(r: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "n_strategies": int(r["workload"]["n_strategies"]),
            "n_rollouts": int(r["workload"]["n_rollouts"]),
            "race_length": int(r["workload"]["race_length"]),
            "n_members": int(r["workload"]["n_members"]),
            "warm_runs": int(r["warm_runs"]),
            "compile_s": float(r["compile_s"]),
            "warm_median_s": float(r["warm_median_s"]),
            "transfer_s": float(r["transfer_s"]),
            "end_to_end_jax_median_s": float(r["end_to_end_jax_median_s"]),
            "numpy_reference_s": float(r["numpy_reference_s"]),
            "speedup_warm_vs_numpy": float(r["speedup_warm_vs_numpy"]),
            "speedup_end_to_end_vs_numpy": float(r["speedup_end_to_end_vs_numpy"]),
            "parity_max_abs_diff_s": float(r["parity_max_abs_diff_s"]),
        }

    return {
        "device_string": str(payload["versions"]["device_string"]),
        "versions": dict(payload["versions"]),
        "global": _row_fields(rows["canonical_route_a_global"]),
        "local": _row_fields(rows["local_o8_window"]),
    }


def _compute_stage2_ex_f4(per_fold: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute origin-weighted h=5 RMSE sensitivity across the five non-F4 Stage 2 folds."""
    non_f4 = [row for row in per_fold if str(row["fold"]) != "F4"]
    n_total = sum(int(row["h5_n"]) for row in non_f4)
    if n_total <= 0:
        raise ValueError("Stage 2 ex-F4 sensitivity requires positive h=5 origin count")
    ra_rmse = math.sqrt(
        sum(int(row["h5_n"]) * float(row["h5_rmse_route_a_s"]) ** 2 for row in non_f4) / n_total
    )
    v1_rmse = math.sqrt(
        sum(int(row["h5_n"]) * float(row["h5_rmse_m2_v1_s"]) ** 2 for row in non_f4) / n_total
    )
    b0_rmse = math.sqrt(sum(int(row["h5_n"]) * float(row["h5_rmse_b0_s"]) ** 2 for row in non_f4) / n_total)
    return {
        "n_forecasts": n_total,
        "ra_rmse": ra_rmse,
        "v1_rmse": v1_rmse,
        "b0_rmse": b0_rmse,
        "vs_m2_v1_rel_red": (v1_rmse - ra_rmse) / v1_rmse,
        "vs_b0_rel_red": (b0_rmse - ra_rmse) / b0_rmse,
    }


def _compute_route_a_twostop_counts(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count actual 2-stop matches on primary development vs 2024 matched H2 cohorts."""
    primary_2s = [
        e
        for e in events
        if e.get("stratum") == "primary_clean_green_1_or_2_stop" and int(e["modal_clean_stops"]) == 2
    ]
    h2_2s = [
        e
        for e in events
        if str(e.get("event_id", "")).startswith("2024_")
        and e.get("severity_scale") is not None
        and int(e["modal_clean_stops"]) == 2
    ]
    prim_base = sum(
        1 for e in primary_2s if (e["arms"].get("global_m2_emp_pava_mean") or {}).get("n_stops") == 2
    )
    h2_base = sum(1 for e in h2_2s if (e["arms"].get("global_m2_emp_pava_mean") or {}).get("n_stops") == 2)
    h2_sev = sum(
        1 for e in h2_2s if (e["arms"].get("global_m2_h2_sev_emp_pava_mean") or {}).get("n_stops") == 2
    )
    return {
        "primary_2stop_n": len(primary_2s),
        "primary_base_2stop_matches": prim_base,
        "primary_base_2stop_rate": prim_base / len(primary_2s) if primary_2s else 0.0,
        "h2_2024_2stop_n": len(h2_2s),
        "h2_2024_base_2stop_matches": h2_base,
        "h2_2024_base_2stop_rate": h2_base / len(h2_2s) if h2_2s else 0.0,
        "h2_2024_sev_2stop_matches": h2_sev,
        "h2_2024_sev_2stop_rate": h2_sev / len(h2_2s) if h2_2s else 0.0,
    }


def _compute_holdout_diagnostics(h25: Mapping[str, Any]) -> dict[str, Any]:
    """Derive cohort audit, LOO sensitivity, equal-weight H2, and mean-vs-p90 objective switches."""
    by_h: dict[str, dict[str, int]] = {}
    for row in h25["origin_audit_summary"]["primary_c1_c5"]:
        h_key = str(int(row["conditions"]["horizon_actual_laps"]))
        metric = str(row["quantity"]["metric"])
        if metric.endswith("_origins"):
            bucket = by_h.setdefault(h_key, {})
            bucket[metric] = bucket.get(metric, 0) + int(round(float(row["value"])))

    per_ev = [
        row
        for row in h25["forecasts"]["per_event_h5"]
        if bool(row.get("eligible")) and int(row.get("primary_h5_n", 0)) > 0
    ]
    c6_set = set(h25["eligibility_summary"]["eligible_c6_events"])
    c6_event_origins = {
        str(row["event_id"]): int(row["primary_h5_n"]) for row in per_ev if str(row["event_id"]) in c6_set
    }

    loo_rows: list[tuple[float, str]] = []
    for drop in per_ev:
        sub = [r for r in per_ev if r["event_id"] != drop["event_id"]]
        n_tot = sum(int(r["primary_h5_n"]) for r in sub)
        r2_rmse = math.sqrt(
            sum(int(r["primary_h5_n"]) * float(r["primary_h5_r2_unit_rmse"]) ** 2 for r in sub) / n_tot
        )
        b0_rmse = math.sqrt(
            sum(int(r["primary_h5_n"]) * float(r["primary_h5_b0_unit_rmse"]) ** 2 for r in sub) / n_tot
        )
        loo_rows.append(((b0_rmse - r2_rmse) / b0_rmse, str(drop["event_id"])))
    loo_rows.sort()

    eq_r2u = math.sqrt(sum(float(r["primary_h5_r2_unit_rmse"]) ** 2 for r in per_ev) / len(per_ev))
    eq_r2h = math.sqrt(sum(float(r["primary_h5_r2_h2_rmse"]) ** 2 for r in per_ev) / len(per_ev))

    sp_events = h25["strategy"]["primary_c1_c5"]["events"]
    diff_winner = sum(
        1
        for e in sp_events
        if e["arms"]["r2_h2_mean"]["strategy_id"] != e["arms"]["r2_h2_p90"]["strategy_id"]
    )
    diff_stops = sum(
        1 for e in sp_events if e["arms"]["r2_h2_mean"]["n_stops"] != e["arms"]["r2_h2_p90"]["n_stops"]
    )

    return {
        "origins_by_horizon": by_h,
        "c6_events_c1_c5_h5_origins": sum(c6_event_origins.values()),
        "c6_event_h5_origins_by_event": c6_event_origins,
        "loo_min_rel_red": loo_rows[0][0],
        "loo_min_event": loo_rows[0][1],
        "loo_max_rel_red": loo_rows[-1][0],
        "loo_max_event": loo_rows[-1][1],
        "equal_race_weight_h2_vs_unit_rel_red": (eq_r2u - eq_r2h) / eq_r2u,
        "r2_h2_mean_vs_p90_diff_winner": diff_winner,
        "r2_h2_mean_vs_p90_diff_stops": diff_stops,
        "r2_h2_mean_vs_p90_total": len(sp_events),
    }


def collect_paper_metrics(repo_root: Path) -> dict[str, Any]:
    """Extract verified manuscript metrics and input SHA-256 provenance from repo records."""
    resolved = {key: repo_root / rel for key, rel in INPUT_RELATIVE_PATHS.items()}
    for key, path in resolved.items():
        if not path.is_file():
            raise FileNotFoundError(f"required paper input missing ({key}): {path}")

    manifest = load_release_manifest(resolved["release_manifest"])
    dn = _read_json(resolved["derived_numbers"])
    g0 = _read_json(resolved["g0_acceptance"])
    g1 = _read_json(resolved["g1_review"])
    ra = _read_json(resolved["route_a_eval"])
    s1_rev = _read_json(resolved["route_a_stage1_review"])
    s1b_rev = _read_json(resolved["route_a_stage1b_review"])
    s2_rev = _read_json(resolved["route_a_stage2_pooled"])
    t16 = _read_json(resolved["t16_benchmark"])
    t16_gpu = _read_json(resolved["t16_benchmark_wsl_gpu"])
    h25 = _read_json(resolved["holdout_2025_review"])

    g0_pop = g0["population"]
    s1_m1 = dn["main_fits"]["M1"]
    s1_m2 = dn["main_fits"]["M2"]
    s1_prof = dn["profile"]

    g1_mid = g1["studies"]["mid"]
    g1_scores = {
        model: {str(h): dict(_find_g1_score(g1_mid["scores"], model, h)) for h in (1, 3, 5, 10)}
        for model in ("B0", "B1", "B2", "B3")
    }
    inner_ref = str(g1_mid.get("inner_reference", "B3"))
    b0_vs_ref_h5 = dict(_find_g1_paired(g1_mid["paired_comparisons"], "B0", inner_ref, 5))
    b1_vs_ref_h5 = dict(_find_g1_paired(g1_mid["paired_comparisons"], "B1", inner_ref, 5))

    ra_sum = ra["summary"]
    primary_arms = ra_sum["primary_arms"]
    h2_arms = ra_sum["h2_2024_matched_arms"]
    h4 = ra_sum["h4_global_primary"]
    paired_boot = ra_sum["primary_b0_paired_bootstrap"]

    s1_ga = s1_rev["gates"]["physics_identifiability"]["sub_gates"]
    s1_gb = s1_rev["gates"]["forecast_parity"]
    s1_gc = s1_rev["gates"]["raw_strategy_sanity"]
    s1_arms = s1_gc["primary_arms"]
    s1_h4 = s1_gc["sub_gates"]["h4_tau_vs_m2_v1"]

    s1b_ga = s1b_rev["gates"]["physics_identifiability"]["sub_gates"]
    s1b_gb = s1b_rev["gates"]["forecast_transfer"]
    s1b_gc = s1b_rev["gates"]["strategy_transfer"]
    s1b_h4 = s1b_gc["h4_descriptive_primary"]
    s1b_cohorts = s1b_gc["cohorts"]

    s2_ga = s2_rev["gates"]["physics_identifiability"]
    s2_gb = s2_rev["gates"]["forecast_parity"]
    s2_gc = s2_rev["gates"]["raw_strategy_sanity"]
    s2_prim = s2_gc["cohorts"]["primary"]
    s2_sec = s2_gc["cohorts"]["secondary"]
    s2_h4 = s2_gc["h4"]["primary"]

    sources = {
        key: {"path": rel.as_posix(), "sha256": digest(resolved[key])}
        for key, rel in INPUT_RELATIVE_PATHS.items()
    }

    return {
        "schema": "apexpinn.paper_metrics/v1",
        "license": manifest["license"],
        "sources": sources,
        "g0": {
            "configured_events": int(g0_pop["configured_events"]),
            "eligible_events": int(g0_pop["eligible_events"]),
            "eligible_circuits": int(g0_pop["eligible_circuits"]),
            "stints": int(g0_pop["stints"]),
            "usable_laps": int(g0_pop["usable_laps"]),
            "lap_rows": int(g0_pop["lap_rows"]),
        },
        "s1": {
            "m1_seed0_res_ratio": float(s1_m1["residual_ratio"]),
            "m2_seed0_res_ratio": float(s1_m2["residual_ratio"]),
            "m1_seed0_rho_c3_abs_pct": abs(float(s1_m1["rel_error"]["rho_c[C3]"])) * 100.0,
            "m2_seed0_rho_c3_abs_pct": abs(float(s1_m2["rel_error"]["rho_c[C3]"])) * 100.0,
            "m1_seed0_rel_error": {k: float(v) for k, v in s1_m1["rel_error"].items()},
            "m2_seed0_rel_error": {k: float(v) for k, v in s1_m2["rel_error"].items()},
            "profile_n_obs": int(s1_prof["n_obs"]),
            "profile_n_params": int(s1_prof["n_params"]),
        },
        "g1_mid": {
            "inner_reference": inner_ref,
            "scores": g1_scores,
            "origins_by_horizon": {
                str(h): {k: int(v) for k, v in g1_mid["origins_by_horizon"][str(h)].items()}
                for h in (1, 3, 5, 10)
            },
            "b0_vs_b3_h5": {
                "estimate_pct": float(b0_vs_ref_h5["estimate"]) * 100.0,
                "ci_low_pct": float(b0_vs_ref_h5["ci_low"]) * 100.0,
                "ci_high_pct": float(b0_vs_ref_h5["ci_high"]) * 100.0,
                "n_races": int(b0_vs_ref_h5["n_races"]),
                "n_stints": int(b0_vs_ref_h5["n_stints"]),
            },
            "b1_vs_b3_h5": {
                "estimate_pct": float(b1_vs_ref_h5["estimate"]) * 100.0,
                "ci_low_pct": float(b1_vs_ref_h5["ci_low"]) * 100.0,
                "ci_high_pct": float(b1_vs_ref_h5["ci_high"]) * 100.0,
            },
        },
        "route_a": {
            "wall_time_s": float(ra_sum["wall_time_s"]),
            "primary_events": int(ra_sum["primary_clean_events"]),
            "primary_b0_paired_events": int(ra_sum["primary_b0_paired_events"]),
            "secondary_events": int(ra_sum["secondary_events"]),
            "arms": {
                name: dict(primary_arms[name])
                for name in (
                    "global_m2_v1_db_0.3_mean",
                    "global_m2_pava_db_0.30_mean",
                    "global_m2_emp_unproj_mean",
                    "global_m2_emp_pava_mean",
                    "global_m2_emp_pava_p90",
                    "global_b0_emp_pava_mean",
                    "global_naive_midpoint",
                )
            },
            "twostop_counts": _compute_route_a_twostop_counts(ra["events"]),
            "paired_boot_mean": dict(paired_boot["mean"]),
            "paired_boot_pninety": dict(paired_boot["p90"]),
            "h2_2024": {
                name: dict(h2_arms[name])
                for name in (
                    "global_m2_emp_pava_mean",
                    "global_m2_h2_sev_emp_pava_mean",
                    "global_b0_emp_pava_mean",
                    "global_b0_h2_sev_emp_pava_mean",
                )
            },
            "h4": {
                name: dict(h4[name])
                for name in (
                    "global_boot_m2_ens5_mean",
                    "global_boot_m2_ens5_p90",
                    "global_boot_m2_single1_point",
                    "global_pit_shift_m2_ens_mean",
                )
            },
        },
        "stage1_f4": {
            "verdict": str(s1_rev["verdict"]),
            "failed_gates": list(s1_rev["failed_gates"]),
            "n_paired_circuits": int(s1_ga["severity_slope_pearson_r_gt_0p5"]["n_paired_circuits"]),
            "sev_slope_r": float(s1_ga["severity_slope_pearson_r_gt_0p5"]["ensemble_pearson_r"]),
            "horizons": {str(h): dict(s1_gb["horizons"][str(h)]) for h in (1, 3, 5, 10)},
            "raw_mean": dict(s1_arms["global_m2_route_a_raw_mean"]),
            "raw_p90": dict(s1_arms["global_m2_route_a_raw_p90"]),
            "v1_mean": dict(s1_arms["global_m2_v1_db_0.3_mean"]),
            "pava_mean": dict(s1_arms["global_m2_emp_pava_mean"]),
            "h4_raw": dict(s1_h4["route_a_raw"]),
            "h4_v1": dict(s1_h4["m2_v1_db_0.3"]),
        },
        "stage1b_h2": {
            "verdict": str(s1b_rev["verdict"]),
            "failed_gates": list(s1b_rev["failed_gates"]),
            "n_paired_circuits": int(s1b_ga["severity_slope_pearson_r_gt_0p5"]["n_paired_circuits"]),
            "sev_slope_r": float(s1b_ga["severity_slope_pearson_r_gt_0p5"]["ensemble_pearson_r"]),
            "min_rho_margin": float(
                s1b_ga["strict_wear_ordering_above_2x_floor"]["min_rho_margin_over_2x_floor"]
            ),
            "horizons": {str(h): dict(s1b_gb["horizons"][str(h)]) for h in (1, 3, 5, 10)},
            "n_events_total": int(s1b_gc["n_events_total"]),
            "n_primary_events": int(s1b_gc["n_primary_events"]),
            "n_primary_twostop": int(s1b_gc["n_primary_2stop_events"]),
            "n_primary_onestop": int(s1b_gc["n_primary_1stop_events"]),
            "n_secondary_events": int(s1b_gc["n_secondary_events"]),
            "primary_twostop_learned_mean": dict(
                s1b_cohorts["primary_actual_2stop"]["global_m2_route_a_h2_learned_mean"]
            ),
            "primary_twostop_unit_mean": dict(
                s1b_cohorts["primary_actual_2stop"]["global_m2_route_a_h2_unit_mean"]
            ),
            "primary_onestop_learned_mean": dict(
                s1b_cohorts["primary_actual_1stop"]["global_m2_route_a_h2_learned_mean"]
            ),
            "primary_onestop_unit_mean": dict(
                s1b_cohorts["primary_actual_1stop"]["global_m2_route_a_h2_unit_mean"]
            ),
            "primary_all_learned_mean": dict(s1b_cohorts["primary_all"]["global_m2_route_a_h2_learned_mean"]),
            "primary_all_unit_mean": dict(s1b_cohorts["primary_all"]["global_m2_route_a_h2_unit_mean"]),
            "secondary_learned_mean": dict(s1b_cohorts["secondary"]["global_m2_route_a_h2_learned_mean"]),
            "secondary_unit_mean": dict(s1b_cohorts["secondary"]["global_m2_route_a_h2_unit_mean"]),
            "h4_learned": dict(s1b_h4["learned"]),
            "h4_unit": dict(s1b_h4["unit"]),
        },
        "stage2_pooled": {
            "verdict": str(s2_rev["verdict"]),
            "failed_gates": list(s2_rev["failed_gates"]),
            "per_fold": list(s2_rev["per_fold"]),
            "physics": dict(s2_ga),
            "horizons": {str(h): dict(s2_gb["horizons"][str(h)]) for h in (1, 3, 5, 10)},
            "regimes": dict(s2_gb["regimes"]),
            "n_events_total": int(s2_gc["n_events_total"]),
            "n_primary_events": int(s2_gc["n_primary_events"]),
            "n_primary_onestop": int(s2_gc["n_primary_1stop"]),
            "n_primary_twostop": int(s2_gc["n_primary_2stop"]),
            "n_secondary_events": int(s2_gc["n_secondary_events"]),
            "raw_mean": dict(s2_prim["global_m2_route_a_raw_mean"]),
            "raw_p90": dict(s2_prim["global_m2_route_a_raw_p90"]),
            "v1_mean": dict(s2_prim["global_m2_v1_db_0.3_mean"]),
            "pava_mean": dict(s2_prim["global_m2_emp_pava_mean"]),
            "b0_mean": dict(s2_prim["global_b0_emp_pava_mean"]),
            "secondary_raw_mean": dict(s2_sec["global_m2_route_a_raw_mean"]),
            "secondary_v1_mean": dict(s2_sec["global_m2_v1_db_0.3_mean"]),
            "paired_vs_v1": dict(s2_gc["paired_bootstrap"]["primary_raw_mean_vs_m2_v1_mean"]),
            "paired_vs_b0": dict(s2_gc["paired_bootstrap"]["primary_raw_mean_vs_b0_pava_mean"]),
            "h4_raw": dict(s2_h4["route_a_raw"]),
            "h4_v1": dict(s2_h4["m2_v1_db_0.3"]),
            "table_crossover_summary": dict(s2_gc["table_crossover_summary"]),
            "ex_f4_h5": _compute_stage2_ex_f4(s2_rev["per_fold"]),
        },
        "t16_benchmark": _extract_t16_metrics(t16),
        "t16_benchmark_wsl_gpu": _extract_t16_metrics(t16_gpu),
        "holdout_2025": {
            "pre_holdout_git_commit": str(h25["provenance"]["pre_holdout_git_commit"]),
            "eligibility_summary": dict(h25["eligibility_summary"]),
            "diagnostics": _compute_holdout_diagnostics(h25),
            "forecasts_primary": dict(h25["forecasts"]["primary_c1_c5"]["summary"]),
            "forecasts_non_c6_events": dict(h25["forecasts"]["primary_non_c6_events_only"]["summary"]),
            "forecasts_nonconsecutive": dict(h25["forecasts"]["primary_nonconsecutive_subset"]["summary"]),
            "forecasts_c6_only": dict(h25["forecasts"]["sensitivity_c6_only"]["summary"]),
            "forecasts_all_with_c6_as_c5": dict(h25["forecasts"]["sensitivity_all_with_c6_as_c5"]["summary"]),
            "strategy_primary": dict(h25["strategy"]["primary_c1_c5"]["summary"]),
            "strategy_c6": dict(h25["strategy"]["sensitivity_c6_to_c5"]["summary"]),
            "strategy_excluded": list(h25["strategy"]["excluded_unsupported_events"]),
        },
    }


def _fmt_num(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        raise ValueError(f"non-finite metric value: {value}")
    return f"{value:.{digits}f}"


def _fmt_pct(fraction: float, digits: int = 1) -> str:
    return f"{fraction * 100.0:.{digits}f}\\%"


def _fmt_signed_pct(fraction: float, digits: int = 2) -> str:
    sign = "+" if fraction >= 0 else ""
    return f"{sign}{fraction * 100.0:.{digits}f}\\%"


def render_metrics_macros_tex(metrics: Mapping[str, Any]) -> str:
    """Render alphabetic-only LaTeX macros from collected metrics."""
    g0 = metrics["g0"]
    s1 = metrics["s1"]
    g1_scores = metrics["g1_mid"]["scores"]
    g1_orig = metrics["g1_mid"]["origins_by_horizon"]
    b0_vs_b3 = metrics["g1_mid"]["b0_vs_b3_h5"]
    ra = metrics["route_a"]
    arms = ra["arms"]
    ra_2s = ra["twostop_counts"]
    h2 = ra["h2_2024"]
    h4 = ra["h4"]
    pb_mean = ra["paired_boot_mean"]
    pb_p90 = ra["paired_boot_pninety"]
    st1 = metrics["stage1_f4"]
    st1_h5 = st1["horizons"]["5"]
    st1_h1 = st1["horizons"]["1"]
    st1_h3 = st1["horizons"]["3"]
    st1_h10 = st1["horizons"]["10"]
    st1_m2ref = st1_h5["references"]["M2_v1"]
    st1_b0ref = st1_h5["references"]["B0"]
    st1_b3ref = st1_h5["references"]["B3"]
    st1_raw = st1["raw_mean"]
    st1_p90 = st1["raw_p90"]
    st1_v1 = st1["v1_mean"]
    st1_h4r = st1["h4_raw"]
    st1_h4v = st1["h4_v1"]
    st1_src = "route_a_stage1_f4_review_20261125/review.json"

    st1b = metrics["stage1b_h2"]
    st1b_h5 = st1b["horizons"]["5"]
    st1b_h5_l = st1b_h5["learned"]
    st1b_h5_u = st1b_h5["unit"]
    st1b_h5_p = st1b_h5["paired"]
    st1b_2l = st1b["primary_twostop_learned_mean"]
    st1b_2u = st1b["primary_twostop_unit_mean"]
    st1b_1l = st1b["primary_onestop_learned_mean"]
    st1b_1u = st1b["primary_onestop_unit_mean"]
    st1b_pl = st1b["primary_all_learned_mean"]
    st1b_pu = st1b["primary_all_unit_mean"]
    st1b_sl = st1b["secondary_learned_mean"]
    st1b_su = st1b["secondary_unit_mean"]
    st1b_h4l = st1b["h4_learned"]
    st1b_h4u = st1b["h4_unit"]
    st1b_src = "route_a_stage1b_h2_review_20261127/review.json"

    st2 = metrics["stage2_pooled"]
    st2_pa = st2["physics"]
    st2_h1 = st2["horizons"]["1"]
    st2_h3 = st2["horizons"]["3"]
    st2_h5 = st2["horizons"]["5"]
    st2_h10 = st2["horizons"]["10"]
    st2_m2ref = st2_h5["references"]["M2_v1"]
    st2_b0ref = st2_h5["references"]["B0"]
    st2_b3ref = st2_h5["references"]["B3"]
    st2_h10_b3 = st2_h10["references"]["B3"]
    st2_low = st2["regimes"]["low_lr"]["h5"]
    st2_high = st2["regimes"]["high_lr"]["h5"]
    st2_raw = st2["raw_mean"]
    st2_p90 = st2["raw_p90"]
    st2_v1 = st2["v1_mean"]
    st2_pava = st2["pava_mean"]
    st2_pb_v1 = st2["paired_vs_v1"]
    st2_pb_b0 = st2["paired_vs_b0"]
    st2_h4r = st2["h4_raw"]
    st2_h4v = st2["h4_v1"]
    st2_exf4 = st2["ex_f4_h5"]
    st2_src = "route_a_stage2_pooled_6fold_20261202/review.json"
    t16 = metrics["t16_benchmark"]
    t16g = t16["global"]
    t16l = t16["local"]
    t16_src = "benchmark_t16_20261202/benchmark.json"
    t16gpu = metrics["t16_benchmark_wsl_gpu"]
    t16gg = t16gpu["global"]
    t16gl = t16gpu["local"]
    t16gpu_src = "benchmark_t16_wsl_gpu_20261203/benchmark.json"
    h25 = metrics["holdout_2025"]
    h25_elig = h25["eligibility_summary"]
    h25_diag = h25["diagnostics"]
    h25_fc = h25["forecasts_primary"]
    h25_nonc6 = h25["forecasts_non_c6_events"]
    h25_nc = h25["forecasts_nonconsecutive"]
    h25_h5 = h25_fc["horizons"]["5"]
    h25_p5 = h25_fc["paired"]["5"]
    h25_c6_h1 = h25["forecasts_c6_only"]["horizons"]["1"]
    h25_c6_h3 = h25["forecasts_c6_only"]["horizons"]["3"]
    h25_sp = h25["strategy_primary"]
    h25_sp_arms = h25_sp["all_arms"]
    h25_sp_pair_all = h25_sp["paired_all"]["r2_unit_vs_b0_unit"]
    h25_sp_pair_clean = h25_sp["paired_primary_clean"]["r2_unit_vs_b0_unit"]
    h25_sp_h4 = h25_sp["h4_all"]
    h25_sc6 = h25["strategy_c6"]
    h25_src = "holdout_2025_r2_20261202/review.json"

    macros: list[tuple[str, str, str]] = [
        ("ApexLicenseName", str(metrics["license"]), "configs/release_manifest_v1.yaml"),
        ("ApexGZeroConfiguredEvents", f"{g0['configured_events']}", "G0 acceptance.json"),
        ("ApexGZeroEligibleEvents", f"{g0['eligible_events']}", "G0 acceptance.json"),
        ("ApexGZeroEligibleCircuits", f"{g0['eligible_circuits']}", "G0 acceptance.json"),
        ("ApexGZeroStints", f"{g0['stints']:,}", "G0 acceptance.json"),
        ("ApexGZeroUsableLaps", f"{g0['usable_laps']:,}", "G0 acceptance.json"),
        ("ApexGZeroTotalRows", f"{g0['lap_rows']:,}", "G0 acceptance.json"),
        ("ApexSOneProfileObs", f"{s1['profile_n_obs']:,}", "derived_numbers.json"),
        ("ApexSOneProfileParams", f"{s1['profile_n_params']}", "derived_numbers.json"),
        ("ApexSOneMOneResRatio", _fmt_num(s1["m1_seed0_res_ratio"], 2), "derived_numbers.json"),
        ("ApexSOneMTwoResRatio", _fmt_num(s1["m2_seed0_res_ratio"], 3), "derived_numbers.json"),
        ("ApexSOneMOneRhoCThreePct", _fmt_num(s1["m1_seed0_rho_c3_abs_pct"], 1), "derived_numbers.json"),
        ("ApexSOneMTwoRhoCThreePct", _fmt_num(s1["m2_seed0_rho_c3_abs_pct"], 2), "derived_numbers.json"),
        ("ApexGOneBZeroMidHFiveRMSE", _fmt_num(g1_scores["B0"]["5"]["rmse"], 3), "G1 review.json"),
        ("ApexGOneBOneMidHFiveRMSE", _fmt_num(g1_scores["B1"]["5"]["rmse"], 3), "G1 review.json"),
        ("ApexGOneBTwoMidHFiveRMSE", _fmt_num(g1_scores["B2"]["5"]["rmse"], 3), "G1 review.json"),
        ("ApexGOneBThreeMidHFiveRMSE", _fmt_num(g1_scores["B3"]["5"]["rmse"], 3), "G1 review.json"),
        ("ApexGOneBZeroVsBThreePct", f"+{_fmt_num(b0_vs_b3['estimate_pct'], 2)}\\%", "G1 review.json"),
        (
            "ApexGOneBZeroVsBThreeCI",
            f"[{_fmt_num(b0_vs_b3['ci_low_pct'], 2)}\\%, +{_fmt_num(b0_vs_b3['ci_high_pct'], 2)}\\%]",
            "G1 review.json",
        ),
        ("ApexGOnePairedRaces", f"{b0_vs_b3['n_races']}", "G1 review.json"),
        ("ApexGOnePairedStints", f"{b0_vs_b3['n_stints']:,}", "G1 review.json"),
        ("ApexRouteAWallTimeS", _fmt_num(ra["wall_time_s"], 2), "route_a_eval.json"),
        ("ApexRouteAPrimaryN", f"{ra['primary_events']}", "route_a_eval.json"),
        ("ApexRouteABZeroPairedN", f"{ra['primary_b0_paired_events']}", "route_a_eval.json"),
        ("ApexRouteASecondaryN", f"{ra['secondary_events']}", "route_a_eval.json"),
        (
            "ApexRouteAVOneHardPct",
            _fmt_pct(arms["global_m2_v1_db_0.3_mean"]["hard_usage_rate"]),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAEmpPavaHardPct",
            _fmt_pct(arms["global_m2_emp_pava_mean"]["hard_usage_rate"]),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAEmpPavaPNinetyHardPct",
            _fmt_pct(arms["global_m2_emp_pava_p90"]["hard_usage_rate"]),
            "route_a_eval.json",
        ),
        (
            "ApexRouteABZeroHardPct",
            _fmt_pct(arms["global_b0_emp_pava_mean"]["hard_usage_rate"]),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAMTwoGapMean",
            _fmt_num(arms["global_m2_emp_pava_mean"]["gap_mean_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAMTwoGapMedian",
            _fmt_num(arms["global_m2_emp_pava_mean"]["gap_median_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAMTwoStopMatchPct",
            _fmt_pct(arms["global_m2_emp_pava_mean"]["modal_stop_agreement_rate"]),
            "route_a_eval.json",
        ),
        (
            "ApexRouteABZeroGapMean",
            _fmt_num(arms["global_b0_emp_pava_mean"]["gap_mean_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexRouteANaiveGapMean",
            _fmt_num(arms["global_naive_midpoint"]["gap_mean_laps"], 2),
            "route_a_eval.json",
        ),
        ("ApexRouteABootMeanDiff", _fmt_num(pb_mean["gap_diff_mean_laps"], 2), "route_a_eval.json"),
        (
            "ApexRouteABootMeanCI",
            f"[{_fmt_num(pb_mean['ci95_low'], 2)}, +{_fmt_num(pb_mean['ci95_high'], 2)}]",
            "route_a_eval.json",
        ),
        ("ApexRouteABootPNinetyDiff", _fmt_num(pb_p90["gap_diff_mean_laps"], 2), "route_a_eval.json"),
        (
            "ApexRouteABootPNinetyCI",
            f"[{_fmt_num(pb_p90['ci95_low'], 2)}, {_fmt_num(pb_p90['ci95_high'], 2)}]",
            "route_a_eval.json",
        ),
        (
            "ApexHTwoMTwoMatchedN",
            f"{h2['global_m2_emp_pava_mean']['n_events']}",
            "route_a_eval.json",
        ),
        (
            "ApexHTwoMTwoBaseGapMean",
            _fmt_num(h2["global_m2_emp_pava_mean"]["gap_mean_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexHTwoMTwoSevGapMean",
            _fmt_num(h2["global_m2_h2_sev_emp_pava_mean"]["gap_mean_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexHTwoBZeroBaseGapMean",
            _fmt_num(h2["global_b0_emp_pava_mean"]["gap_mean_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexHTwoBZeroSevGapMean",
            _fmt_num(h2["global_b0_h2_sev_emp_pava_mean"]["gap_mean_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexHFourEnsMeanTau",
            _fmt_num(h4["global_boot_m2_ens5_mean"]["mean_tau"], 4),
            "route_a_eval.json",
        ),
        (
            "ApexHFourEnsMinTau",
            _fmt_num(h4["global_boot_m2_ens5_mean"]["min_tau"], 4),
            "route_a_eval.json",
        ),
        (
            "ApexHFourSingleTau",
            _fmt_num(h4["global_boot_m2_single1_point"]["mean_tau"], 4),
            "route_a_eval.json",
        ),
        (
            "ApexHFourSingleMinTau",
            _fmt_num(h4["global_boot_m2_single1_point"]["min_tau"], 4),
            "route_a_eval.json",
        ),
        (
            "ApexHFourPitShiftMTwoTau",
            _fmt_num(h4["global_pit_shift_m2_ens_mean"]["mean_tau"], 4),
            "route_a_eval.json",
        ),
        ("ApexStageOneCircuitsN", f"{st1['n_paired_circuits']}", st1_src),
        ("ApexStageOneSevR", _fmt_num(st1["sev_slope_r"], 3), st1_src),
        ("ApexStageOnePairedRaces", f"{st1_m2ref['n_races']}", st1_src),
        ("ApexStageOnePairedStints", f"{st1_m2ref['n_stints']}", st1_src),
        ("ApexStageOneHFiveN", f"{st1_h5['n_forecasts']:,}", st1_src),
        ("ApexStageOneHOneRMSE", _fmt_num(st1_h1["M2_route_a"]["rmse"], 3), st1_src),
        (
            "ApexStageOneHOneVsMTwoVOnePct",
            _fmt_signed_pct(st1_h1["references"]["M2_v1"]["rel_rmse_reduction"], 2),
            st1_src,
        ),
        ("ApexStageOneHThreeRMSE", _fmt_num(st1_h3["M2_route_a"]["rmse"], 3), st1_src),
        (
            "ApexStageOneHThreeVsMTwoVOnePct",
            _fmt_signed_pct(st1_h3["references"]["M2_v1"]["rel_rmse_reduction"], 2),
            st1_src,
        ),
        ("ApexStageOneHFiveRMSE", _fmt_num(st1_h5["M2_route_a"]["rmse"], 3), st1_src),
        ("ApexStageOneHFiveCRPS", _fmt_num(st1_h5["M2_route_a"]["crps"], 3), st1_src),
        ("ApexStageOneHFiveCovNinetyPct", _fmt_pct(st1_h5["M2_route_a"]["coverage_90"], 2), st1_src),
        ("ApexStageOneMTwoVOneHFiveRMSE", _fmt_num(st1_m2ref["rmse"], 3), st1_src),
        ("ApexStageOneBZeroHFiveRMSE", _fmt_num(st1_b0ref["rmse"], 3), st1_src),
        ("ApexStageOneBThreeHFiveRMSE", _fmt_num(st1_b3ref["rmse"], 3), st1_src),
        ("ApexStageOneVsMTwoVOnePct", _fmt_signed_pct(st1_m2ref["rel_rmse_reduction"], 2), st1_src),
        (
            "ApexStageOneVsMTwoVOneCI",
            f"[{_fmt_signed_pct(st1_m2ref['ci95_low'], 2)}, {_fmt_signed_pct(st1_m2ref['ci95_high'], 2)}]",
            st1_src,
        ),
        ("ApexStageOneVsBZeroPct", _fmt_signed_pct(st1_b0ref["rel_rmse_reduction"], 2), st1_src),
        (
            "ApexStageOneVsBZeroCI",
            f"[{_fmt_signed_pct(st1_b0ref['ci95_low'], 2)}, {_fmt_signed_pct(st1_b0ref['ci95_high'], 2)}]",
            st1_src,
        ),
        ("ApexStageOneVsBThreePct", _fmt_signed_pct(st1_b3ref["rel_rmse_reduction"], 2), st1_src),
        (
            "ApexStageOneVsBThreeCI",
            f"[{_fmt_signed_pct(st1_b3ref['ci95_low'], 2)}, {_fmt_signed_pct(st1_b3ref['ci95_high'], 2)}]",
            st1_src,
        ),
        ("ApexStageOneHTenRMSE", _fmt_num(st1_h10["M2_route_a"]["rmse"], 3), st1_src),
        (
            "ApexStageOneHTenVsMTwoVOnePct",
            _fmt_signed_pct(st1_h10["references"]["M2_v1"]["rel_rmse_reduction"], 2),
            st1_src,
        ),
        ("ApexStageOneRawHardPct", _fmt_pct(st1_raw["hard_usage_rate"], 1), st1_src),
        ("ApexStageOneRawGapMedian", _fmt_num(st1_raw["gap_median_laps"], 2), st1_src),
        ("ApexStageOneRawGapMean", _fmt_num(st1_raw["gap_mean_laps"], 2), st1_src),
        ("ApexStageOneRawPNinetyGapMean", _fmt_num(st1_p90["gap_mean_laps"], 2), st1_src),
        ("ApexStageOneRawStopMatchPct", _fmt_pct(st1_raw["modal_stop_agreement_rate"], 1), st1_src),
        ("ApexStageOneVOneHardPct", _fmt_pct(st1_v1["hard_usage_rate"], 1), st1_src),
        ("ApexStageOneVOneGapMedian", _fmt_num(st1_v1["gap_median_laps"], 2), st1_src),
        ("ApexStageOneVOneGapMean", _fmt_num(st1_v1["gap_mean_laps"], 2), st1_src),
        (
            "ApexStageOneHFourBootMeanTau",
            _fmt_num(st1_h4r["global_boot_m2_ens5_mean"]["mean_tau"], 4),
            st1_src,
        ),
        (
            "ApexStageOneHFourBootMinTau",
            _fmt_num(st1_h4r["global_boot_m2_ens5_mean"]["min_tau"], 4),
            st1_src,
        ),
        (
            "ApexStageOneHFourPitMeanTau",
            _fmt_num(st1_h4r["global_pit_shift_m2_ens_mean"]["mean_tau"], 4),
            st1_src,
        ),
        (
            "ApexStageOneVOneHFourBootMeanTau",
            _fmt_num(st1_h4v["global_boot_m2_ens5_mean"]["mean_tau"], 4),
            st1_src,
        ),
        (
            "ApexStageOneVOneHFourPitMeanTau",
            _fmt_num(st1_h4v["global_pit_shift_m2_ens_mean"]["mean_tau"], 4),
            st1_src,
        ),
        ("ApexStageOneBCircuitsN", f"{st1b['n_paired_circuits']}", st1b_src),
        ("ApexStageOneBKnownEventsN", f"{st1b['n_events_total']}", st1b_src),
        ("ApexStageOneBSevR", _fmt_num(st1b["sev_slope_r"], 3), st1b_src),
        ("ApexStageOneBHFiveN", f"{st1b_h5['n_forecasts']:,}", st1b_src),
        ("ApexStageOneBHFiveStints", f"{st1b_h5_p['n_stints']:,}", st1b_src),
        ("ApexStageOneBHFiveLearnedRMSE", _fmt_num(st1b_h5_l["rmse"], 3), st1b_src),
        ("ApexStageOneBHFiveUnitRMSE", _fmt_num(st1b_h5_u["rmse"], 3), st1b_src),
        ("ApexStageOneBHFiveLearnedCRPS", _fmt_num(st1b_h5_l["crps"], 3), st1b_src),
        ("ApexStageOneBHFiveUnitCRPS", _fmt_num(st1b_h5_u["crps"], 3), st1b_src),
        ("ApexStageOneBHFiveRedPct", _fmt_signed_pct(st1b_h5_p["rel_rmse_reduction"], 2), st1b_src),
        (
            "ApexStageOneBHFiveCI",
            f"[{_fmt_signed_pct(st1b_h5_p['ci95_low'], 2)}, {_fmt_signed_pct(st1b_h5_p['ci95_high'], 2)}]",
            st1b_src,
        ),
        ("ApexStageOneBTwoStopN", f"{st1b['n_primary_twostop']}", st1b_src),
        (
            "ApexStageOneBTwoStopLearnedMatchPct",
            _fmt_pct(st1b_2l["modal_stop_agreement_rate"], 1),
            st1b_src,
        ),
        (
            "ApexStageOneBTwoStopUnitMatchPct",
            _fmt_pct(st1b_2u["modal_stop_agreement_rate"], 1),
            st1b_src,
        ),
        ("ApexStageOneBTwoStopLearnedGapMean", _fmt_num(st1b_2l["gap_mean_laps"], 2), st1b_src),
        ("ApexStageOneBTwoStopUnitGapMean", _fmt_num(st1b_2u["gap_mean_laps"], 2), st1b_src),
        ("ApexStageOneBTwoStopLearnedGapMed", _fmt_num(st1b_2l["gap_median_laps"], 2), st1b_src),
        ("ApexStageOneBTwoStopUnitGapMed", _fmt_num(st1b_2u["gap_median_laps"], 2), st1b_src),
        (
            "ApexStageOneBOneStopLearnedMatchPct",
            _fmt_pct(st1b_1l["modal_stop_agreement_rate"], 1),
            st1b_src,
        ),
        (
            "ApexStageOneBOneStopUnitMatchPct",
            _fmt_pct(st1b_1u["modal_stop_agreement_rate"], 1),
            st1b_src,
        ),
        ("ApexStageOneBPrimaryN", f"{st1b['n_primary_events']}", st1b_src),
        (
            "ApexStageOneBPrimaryLearnedMatchPct",
            _fmt_pct(st1b_pl["modal_stop_agreement_rate"], 1),
            st1b_src,
        ),
        (
            "ApexStageOneBPrimaryUnitMatchPct",
            _fmt_pct(st1b_pu["modal_stop_agreement_rate"], 1),
            st1b_src,
        ),
        ("ApexStageOneBPrimaryLearnedGapMean", _fmt_num(st1b_pl["gap_mean_laps"], 2), st1b_src),
        ("ApexStageOneBPrimaryUnitGapMean", _fmt_num(st1b_pu["gap_mean_laps"], 2), st1b_src),
        ("ApexStageOneBPrimaryLearnedGapMed", _fmt_num(st1b_pl["gap_median_laps"], 2), st1b_src),
        ("ApexStageOneBPrimaryUnitGapMed", _fmt_num(st1b_pu["gap_median_laps"], 2), st1b_src),
        ("ApexStageOneBPrimaryLearnedHardPct", _fmt_pct(st1b_pl["hard_usage_rate"], 1), st1b_src),
        ("ApexStageOneBPrimaryUnitHardPct", _fmt_pct(st1b_pu["hard_usage_rate"], 1), st1b_src),
        ("ApexStageOneBSecondaryLearnedGapMean", _fmt_num(st1b_sl["gap_mean_laps"], 2), st1b_src),
        ("ApexStageOneBSecondaryUnitGapMean", _fmt_num(st1b_su["gap_mean_laps"], 2), st1b_src),
        (
            "ApexStageOneBHFourLearnedBootTau",
            _fmt_num(st1b_h4l["global_boot_m2_ens5_mean"]["mean_tau"], 4),
            st1b_src,
        ),
        (
            "ApexStageOneBHFourLearnedBootMinTau",
            _fmt_num(st1b_h4l["global_boot_m2_ens5_mean"]["min_tau"], 4),
            st1b_src,
        ),
        (
            "ApexStageOneBHFourUnitBootTau",
            _fmt_num(st1b_h4u["global_boot_m2_ens5_mean"]["mean_tau"], 4),
            st1b_src,
        ),
        (
            "ApexStageOneBHFourPitTau",
            _fmt_num(st1b_h4l["global_pit_shift_m2_ens_mean"]["mean_tau"], 4),
            st1b_src,
        ),
        ("ApexStageTwoFoldsN", f"{st2_pa['n_folds']}", st2_src),
        ("ApexStageTwoTotalEventsN", f"{st2['n_events_total']}", st2_src),
        ("ApexStageTwoPrimaryN", f"{st2['n_primary_events']}", st2_src),
        ("ApexStageTwoSecondaryN", f"{st2['n_secondary_events']}", st2_src),
        ("ApexStageTwoGroupAPassFolds", f"{st2_pa['folds_all_6_passed']}", st2_src),
        ("ApexStageTwoCollapsedMembers", f"{st2_pa['collapsed_members_total']}", st2_src),
        ("ApexStageTwoTotalMembers", f"{st2_pa['members_total']}", st2_src),
        ("ApexStageTwoSevRMin", _fmt_num(st2_pa["severity_slope_pearson_r_min"], 3), st2_src),
        ("ApexStageTwoSevRMean", _fmt_num(st2_pa["severity_slope_pearson_r_mean"], 3), st2_src),
        ("ApexStageTwoSevRMax", _fmt_num(st2_pa["severity_slope_pearson_r_max"], 3), st2_src),
        ("ApexStageTwoHOneN", f"{st2_h1['n_forecasts']:,}", st2_src),
        ("ApexStageTwoHOneRMSE", _fmt_num(st2_h1["M2_route_a"]["rmse"], 3), st2_src),
        (
            "ApexStageTwoHOneVsMTwoVOnePct",
            _fmt_signed_pct(st2_h1["references"]["M2_v1"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        (
            "ApexStageTwoHOneVsBZeroPct",
            _fmt_signed_pct(st2_h1["references"]["B0"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        ("ApexStageTwoHThreeN", f"{st2_h3['n_forecasts']:,}", st2_src),
        ("ApexStageTwoHThreeRMSE", _fmt_num(st2_h3["M2_route_a"]["rmse"], 3), st2_src),
        (
            "ApexStageTwoHThreeVsMTwoVOnePct",
            _fmt_signed_pct(st2_h3["references"]["M2_v1"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        ("ApexStageTwoHFiveN", f"{st2_h5['n_forecasts']:,}", st2_src),
        ("ApexStageTwoHFiveStints", f"{st2_m2ref['n_stints']:,}", st2_src),
        ("ApexStageTwoHFiveRMSE", _fmt_num(st2_h5["M2_route_a"]["rmse"], 3), st2_src),
        ("ApexStageTwoHFiveCRPS", _fmt_num(st2_h5["M2_route_a"]["crps"], 3), st2_src),
        ("ApexStageTwoHFiveCovNinetyPct", _fmt_pct(st2_h5["M2_route_a"]["coverage_90"], 2), st2_src),
        ("ApexStageTwoMTwoVOneHFiveRMSE", _fmt_num(st2_m2ref["rmse"], 3), st2_src),
        ("ApexStageTwoBZeroHFiveRMSE", _fmt_num(st2_b0ref["rmse"], 3), st2_src),
        ("ApexStageTwoBThreeHFiveRMSE", _fmt_num(st2_b3ref["rmse"], 3), st2_src),
        ("ApexStageTwoVsMTwoVOnePct", _fmt_signed_pct(st2_m2ref["rel_rmse_reduction"], 2), st2_src),
        (
            "ApexStageTwoVsMTwoVOneCI",
            f"[{_fmt_signed_pct(st2_m2ref['ci95_low'], 2)}, {_fmt_signed_pct(st2_m2ref['ci95_high'], 2)}]",
            st2_src,
        ),
        ("ApexStageTwoVsBZeroPct", _fmt_signed_pct(st2_b0ref["rel_rmse_reduction"], 2), st2_src),
        (
            "ApexStageTwoVsBZeroCI",
            f"[{_fmt_signed_pct(st2_b0ref['ci95_low'], 2)}, {_fmt_signed_pct(st2_b0ref['ci95_high'], 2)}]",
            st2_src,
        ),
        ("ApexStageTwoVsBThreePct", _fmt_signed_pct(st2_b3ref["rel_rmse_reduction"], 2), st2_src),
        (
            "ApexStageTwoVsBThreeCI",
            f"[{_fmt_signed_pct(st2_b3ref['ci95_low'], 2)}, {_fmt_signed_pct(st2_b3ref['ci95_high'], 2)}]",
            st2_src,
        ),
        ("ApexStageTwoHTenN", f"{st2_h10['n_forecasts']:,}", st2_src),
        ("ApexStageTwoHTenRMSE", _fmt_num(st2_h10["M2_route_a"]["rmse"], 3), st2_src),
        (
            "ApexStageTwoHTenVsMTwoVOnePct",
            _fmt_signed_pct(st2_h10["references"]["M2_v1"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        (
            "ApexStageTwoHTenVsBZeroPct",
            _fmt_signed_pct(st2_h10["references"]["B0"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        ("ApexStageTwoHTenVsBThreePct", _fmt_signed_pct(st2_h10_b3["rel_rmse_reduction"], 2), st2_src),
        (
            "ApexStageTwoHTenVsBThreeCI",
            f"[{_fmt_signed_pct(st2_h10_b3['ci95_low'], 2)}, {_fmt_signed_pct(st2_h10_b3['ci95_high'], 2)}]",
            st2_src,
        ),
        ("ApexStageTwoLowLRN", f"{st2_low['n_forecasts']:,}", st2_src),
        ("ApexStageTwoLowLRRMSE", _fmt_num(st2_low["M2_route_a"]["rmse"], 3), st2_src),
        (
            "ApexStageTwoLowLRVsMTwoVOnePct",
            _fmt_signed_pct(st2_low["references"]["M2_v1"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        (
            "ApexStageTwoLowLRVsBZeroPct",
            _fmt_signed_pct(st2_low["references"]["B0"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        ("ApexStageTwoHighLRN", f"{st2_high['n_forecasts']:,}", st2_src),
        ("ApexStageTwoHighLRRMSE", _fmt_num(st2_high["M2_route_a"]["rmse"], 3), st2_src),
        (
            "ApexStageTwoHighLRVsMTwoVOnePct",
            _fmt_signed_pct(st2_high["references"]["M2_v1"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        (
            "ApexStageTwoHighLRVsBZeroPct",
            _fmt_signed_pct(st2_high["references"]["B0"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        ("ApexStageTwoRawHardPct", _fmt_pct(st2_raw["hard_usage_rate"], 1), st2_src),
        ("ApexStageTwoVOneHardPct", _fmt_pct(st2_v1["hard_usage_rate"], 1), st2_src),
        ("ApexStageTwoPavaHardPct", _fmt_pct(st2_pava["hard_usage_rate"], 1), st2_src),
        ("ApexStageTwoRawGapMedian", _fmt_num(st2_raw["gap_median_laps"], 2), st2_src),
        ("ApexStageTwoRawGapMean", _fmt_num(st2_raw["gap_mean_laps"], 2), st2_src),
        ("ApexStageTwoRawPNinetyGapMean", _fmt_num(st2_p90["gap_mean_laps"], 2), st2_src),
        ("ApexStageTwoRawStopMatchPct", _fmt_pct(st2_raw["modal_stop_agreement_rate"], 1), st2_src),
        ("ApexStageTwoVOneGapMedian", _fmt_num(st2_v1["gap_median_laps"], 2), st2_src),
        ("ApexStageTwoVOneGapMean", _fmt_num(st2_v1["gap_mean_laps"], 2), st2_src),
        ("ApexStageTwoVOneStopMatchPct", _fmt_pct(st2_v1["modal_stop_agreement_rate"], 1), st2_src),
        ("ApexStageTwoRawVsMTwoVOneGapDiff", f"+{_fmt_num(st2_pb_v1['gap_diff_mean_laps'], 2)}", st2_src),
        (
            "ApexStageTwoRawVsBZeroGapDiff",
            f"{st2_pb_b0['gap_diff_mean_laps']:+.2f}",
            st2_src,
        ),
        (
            "ApexStageTwoRawVsBZeroStopDiffPP",
            f"{st2_pb_b0['stop_match_diff_mean'] * 100.0:+.1f}",
            st2_src,
        ),
        (
            "ApexStageTwoRawVsBZeroHardDiffPP",
            f"{st2_pb_b0['hard_usage_diff_mean'] * 100.0:+.1f}",
            st2_src,
        ),
        (
            "ApexStageTwoHFourBootMeanTau",
            _fmt_num(st2_h4r["global_boot_m2_ens5_mean"]["mean_tau"], 4),
            st2_src,
        ),
        (
            "ApexStageTwoHFourBootMinTau",
            _fmt_num(st2_h4r["global_boot_m2_ens5_mean"]["min_tau"], 4),
            st2_src,
        ),
        (
            "ApexStageTwoHFourPitMeanTau",
            _fmt_num(st2_h4r["global_pit_shift_m2_ens_mean"]["mean_tau"], 4),
            st2_src,
        ),
        (
            "ApexStageTwoHFourPitMinTau",
            _fmt_num(st2_h4r["global_pit_shift_m2_ens_mean"]["min_tau"], 4),
            st2_src,
        ),
        (
            "ApexStageTwoVOneHFourBootMeanTau",
            _fmt_num(st2_h4v["global_boot_m2_ens5_mean"]["mean_tau"], 4),
            st2_src,
        ),
        (
            "ApexStageTwoVOneHFourBootMinTau",
            _fmt_num(st2_h4v["global_boot_m2_ens5_mean"]["min_tau"], 4),
            st2_src,
        ),
        (
            "ApexStageTwoVOneHFourPitMeanTau",
            _fmt_num(st2_h4v["global_pit_shift_m2_ens_mean"]["mean_tau"], 4),
            st2_src,
        ),
        ("ApexTSixteenWarmRunsN", f"{t16g['warm_runs']}", t16_src),
        ("ApexTSixteenRolloutsN", f"{t16g['n_rollouts']}", t16_src),
        ("ApexTSixteenRaceLapsN", f"{t16g['race_length']}", t16_src),
        ("ApexTSixteenMembersN", f"{t16g['n_members']}", t16_src),
        ("ApexTSixteenGlobalStratN", f"{t16g['n_strategies']:,}", t16_src),
        ("ApexTSixteenGlobalCompileS", _fmt_num(t16g["compile_s"], 3), t16_src),
        ("ApexTSixteenGlobalWarmMs", _fmt_num(t16g["warm_median_s"] * 1000.0, 2), t16_src),
        ("ApexTSixteenGlobalTransferMs", _fmt_num(t16g["transfer_s"] * 1000.0, 3), t16_src),
        ("ApexTSixteenGlobalEtoEMs", _fmt_num(t16g["end_to_end_jax_median_s"] * 1000.0, 2), t16_src),
        ("ApexTSixteenGlobalNumpyS", _fmt_num(t16g["numpy_reference_s"], 3), t16_src),
        ("ApexTSixteenGlobalSpeedupWarm", f"{t16g['speedup_warm_vs_numpy']:.1f}x", t16_src),
        ("ApexTSixteenGlobalSpeedupEtoE", f"{t16g['speedup_end_to_end_vs_numpy']:.1f}x", t16_src),
        ("ApexTSixteenLocalStratN", f"{t16l['n_strategies']:,}", t16_src),
        ("ApexTSixteenLocalCompileS", _fmt_num(t16l["compile_s"], 3), t16_src),
        ("ApexTSixteenLocalWarmMs", _fmt_num(t16l["warm_median_s"] * 1000.0, 2), t16_src),
        ("ApexTSixteenLocalTransferMs", _fmt_num(t16l["transfer_s"] * 1000.0, 3), t16_src),
        ("ApexTSixteenLocalEtoEMs", _fmt_num(t16l["end_to_end_jax_median_s"] * 1000.0, 2), t16_src),
        ("ApexTSixteenLocalNumpyS", _fmt_num(t16l["numpy_reference_s"], 3), t16_src),
        ("ApexTSixteenLocalSpeedupWarm", f"{t16l['speedup_warm_vs_numpy']:.1f}x", t16_src),
        ("ApexTSixteenLocalSpeedupEtoE", f"{t16l['speedup_end_to_end_vs_numpy']:.1f}x", t16_src),
        ("ApexTSixteenGpuGlobalCompileS", _fmt_num(t16gg["compile_s"], 3), t16gpu_src),
        ("ApexTSixteenGpuGlobalWarmMs", _fmt_num(t16gg["warm_median_s"] * 1000.0, 3), t16gpu_src),
        ("ApexTSixteenGpuGlobalTransferMs", _fmt_num(t16gg["transfer_s"] * 1000.0, 3), t16gpu_src),
        ("ApexTSixteenGpuGlobalEtoEMs", _fmt_num(t16gg["end_to_end_jax_median_s"] * 1000.0, 2), t16gpu_src),
        ("ApexTSixteenGpuGlobalNumpyS", _fmt_num(t16gg["numpy_reference_s"], 3), t16gpu_src),
        ("ApexTSixteenGpuGlobalSpeedupWarm", f"{t16gg['speedup_warm_vs_numpy']:.1f}x", t16gpu_src),
        ("ApexTSixteenGpuGlobalSpeedupEtoE", f"{t16gg['speedup_end_to_end_vs_numpy']:.1f}x", t16gpu_src),
        ("ApexTSixteenGpuLocalCompileS", _fmt_num(t16gl["compile_s"], 3), t16gpu_src),
        ("ApexTSixteenGpuLocalWarmMs", _fmt_num(t16gl["warm_median_s"] * 1000.0, 3), t16gpu_src),
        ("ApexTSixteenGpuLocalTransferMs", _fmt_num(t16gl["transfer_s"] * 1000.0, 3), t16gpu_src),
        ("ApexTSixteenGpuLocalEtoEMs", _fmt_num(t16gl["end_to_end_jax_median_s"] * 1000.0, 2), t16gpu_src),
        ("ApexTSixteenGpuLocalNumpyS", _fmt_num(t16gl["numpy_reference_s"], 3), t16gpu_src),
        ("ApexTSixteenGpuLocalSpeedupWarm", f"{t16gl['speedup_warm_vs_numpy']:.1f}x", t16gpu_src),
        ("ApexTSixteenGpuLocalSpeedupEtoE", f"{t16gl['speedup_end_to_end_vs_numpy']:.1f}x", t16gpu_src),
        ("ApexHoldoutPreCommitShort", h25["pre_holdout_git_commit"][:8], h25_src),
        ("ApexHoldoutConfiguredN", f"{h25_elig['n_configured']}", h25_src),
        ("ApexHoldoutEligibleDryN", f"{h25_elig['n_eligible_dry']}", h25_src),
        ("ApexHoldoutExcludedN", f"{len(h25_elig['excluded_events'])}", h25_src),
        ("ApexHoldoutPrimaryEventsN", f"{len(h25_elig['eligible_primary_events'])}", h25_src),
        ("ApexHoldoutCsixEventsN", f"{len(h25_elig['eligible_c6_events'])}", h25_src),
        ("ApexHoldoutPrimaryHfiveN", f"{h25_h5['R2_unit']['n_forecasts']:,}", h25_src),
        ("ApexHoldoutPrimaryHfiveStintsN", f"{h25_h5['R2_unit']['n_stints']:,}", h25_src),
        ("ApexHoldoutPrimaryHfiveRtwoUnitRMSE", _fmt_num(h25_h5["R2_unit"]["rmse"], 3), h25_src),
        ("ApexHoldoutPrimaryHfiveRtwoUnitCRPS", _fmt_num(h25_h5["R2_unit"]["crps"], 3), h25_src),
        ("ApexHoldoutPrimaryHfiveRtwoHtwoRMSE", _fmt_num(h25_h5["R2_h2"]["rmse"], 3), h25_src),
        ("ApexHoldoutPrimaryHfiveRtwoHtwoCRPS", _fmt_num(h25_h5["R2_h2"]["crps"], 3), h25_src),
        ("ApexHoldoutPrimaryHfiveBzeroUnitRMSE", _fmt_num(h25_h5["B0_unit"]["rmse"], 3), h25_src),
        ("ApexHoldoutPrimaryHfiveBzeroUnitCRPS", _fmt_num(h25_h5["B0_unit"]["crps"], 3), h25_src),
        (
            "ApexHoldoutPrimaryHfiveVsBzeroPct",
            _fmt_signed_pct(h25_p5["R2_unit_vs_B0_unit"]["rel_rmse_reduction"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveVsBzeroCI",
            (
                f"[{_fmt_signed_pct(h25_p5['R2_unit_vs_B0_unit']['ci95_low'], 2)}, "
                f"{_fmt_signed_pct(h25_p5['R2_unit_vs_B0_unit']['ci95_high'], 2)}]"
            ),
            h25_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveHtwoVsUnitPct",
            _fmt_signed_pct(h25_p5["R2_h2_vs_R2_unit"]["rel_rmse_reduction"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveHtwoVsUnitCI",
            (
                f"[{_fmt_signed_pct(h25_p5['R2_h2_vs_R2_unit']['ci95_low'], 2)}, "
                f"{_fmt_signed_pct(h25_p5['R2_h2_vs_R2_unit']['ci95_high'], 2)}]"
            ),
            h25_src,
        ),
        ("ApexHoldoutCsixHoneN", f"{h25_c6_h1['R2_unit']['n_forecasts']}", h25_src),
        ("ApexHoldoutCsixHoneRtwoUnitRMSE", _fmt_num(h25_c6_h1["R2_unit"]["rmse"], 3), h25_src),
        ("ApexHoldoutCsixHoneBzeroUnitRMSE", _fmt_num(h25_c6_h1["B0_unit"]["rmse"], 3), h25_src),
        ("ApexHoldoutStratPrimaryN", f"{h25_sp['n_total']}", h25_src),
        ("ApexHoldoutStratPrimaryCleanN", f"{h25_sp['n_primary_clean']}", h25_src),
        ("ApexHoldoutStratCsixN", f"{h25_sc6['n_total']}", h25_src),
        (
            "ApexHoldoutStratRtwoUnitHardPct",
            _fmt_pct(h25_sp_arms["r2_unit_mean"]["hard_usage_rate"], 1),
            h25_src,
        ),
        (
            "ApexHoldoutStratRtwoUnitStopMatchPct",
            _fmt_pct(h25_sp_arms["r2_unit_mean"]["modal_stop_agreement_rate"], 1),
            h25_src,
        ),
        (
            "ApexHoldoutStratRtwoUnitGapMed",
            _fmt_num(h25_sp_arms["r2_unit_mean"]["gap_median_laps"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutStratRtwoUnitGapMean",
            _fmt_num(h25_sp_arms["r2_unit_mean"]["gap_mean_laps"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutStratRtwoHtwoHardPct",
            _fmt_pct(h25_sp_arms["r2_h2_mean"]["hard_usage_rate"], 1),
            h25_src,
        ),
        (
            "ApexHoldoutStratRtwoHtwoStopMatchPct",
            _fmt_pct(h25_sp_arms["r2_h2_mean"]["modal_stop_agreement_rate"], 1),
            h25_src,
        ),
        (
            "ApexHoldoutStratRtwoHtwoGapMed",
            _fmt_num(h25_sp_arms["r2_h2_mean"]["gap_median_laps"], 2),
            h25_src,
        ),
        ("ApexHoldoutStratRtwoHtwoGapMean", _fmt_num(h25_sp_arms["r2_h2_mean"]["gap_mean_laps"], 2), h25_src),
        (
            "ApexHoldoutStratBzeroUnitHardPct",
            _fmt_pct(h25_sp_arms["b0_unit_mean"]["hard_usage_rate"], 1),
            h25_src,
        ),
        (
            "ApexHoldoutStratBzeroUnitStopMatchPct",
            _fmt_pct(h25_sp_arms["b0_unit_mean"]["modal_stop_agreement_rate"], 1),
            h25_src,
        ),
        (
            "ApexHoldoutStratBzeroUnitGapMean",
            _fmt_num(h25_sp_arms["b0_unit_mean"]["gap_mean_laps"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutStratHfourEnsTau",
            _fmt_num(h25_sp_h4["global_boot_r2_ens30_mean"]["mean_tau"], 4),
            h25_src,
        ),
        (
            "ApexHoldoutStratHfourSingleTau",
            _fmt_num(h25_sp_h4["global_boot_r2_single1_point"]["mean_tau"], 4),
            h25_src,
        ),
        (
            "ApexHoldoutStratHfourPitTau",
            _fmt_num(h25_sp_h4["global_pit_shift_r2_h2_mean"]["mean_tau"], 4),
            h25_src,
        ),
        # G1 origin-audit denominators by horizon
        ("ApexGOneCandHOneN", f"{g1_orig['1']['candidate_origins']:,}", "G1 review.json"),
        ("ApexGOneEligHOneN", f"{g1_orig['1']['eligible_origins']:,}", "G1 review.json"),
        ("ApexGOneCandHThreeN", f"{g1_orig['3']['candidate_origins']:,}", "G1 review.json"),
        ("ApexGOneEligHThreeN", f"{g1_orig['3']['eligible_origins']:,}", "G1 review.json"),
        ("ApexGOneCandHFiveN", f"{g1_orig['5']['candidate_origins']:,}", "G1 review.json"),
        ("ApexGOneEligHFiveN", f"{g1_orig['5']['eligible_origins']:,}", "G1 review.json"),
        ("ApexGOneCandHTenN", f"{g1_orig['10']['candidate_origins']:,}", "G1 review.json"),
        ("ApexGOneEligHTenN", f"{g1_orig['10']['eligible_origins']:,}", "G1 review.json"),
        # Route A 2x2 factorial arms (assumed/empirical x raw/PAVA) and 2024 H2 2-stop denominators
        (
            "ApexRouteAAssumedPavaHardPct",
            _fmt_pct(arms["global_m2_pava_db_0.30_mean"]["hard_usage_rate"]),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAAssumedPavaGapMean",
            _fmt_num(arms["global_m2_pava_db_0.30_mean"]["gap_mean_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAAssumedPavaGapMedian",
            _fmt_num(arms["global_m2_pava_db_0.30_mean"]["gap_median_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAEmpRawHardPct",
            _fmt_pct(arms["global_m2_emp_unproj_mean"]["hard_usage_rate"]),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAEmpRawGapMean",
            _fmt_num(arms["global_m2_emp_unproj_mean"]["gap_mean_laps"], 2),
            "route_a_eval.json",
        ),
        (
            "ApexRouteAEmpRawGapMedian",
            _fmt_num(arms["global_m2_emp_unproj_mean"]["gap_median_laps"], 2),
            "route_a_eval.json",
        ),
        ("ApexRouteAPrimaryTwoStopN", f"{ra_2s['primary_2stop_n']}", "route_a_eval.json"),
        ("ApexRouteAPrimaryTwoStopMatches", f"{ra_2s['primary_base_2stop_matches']}", "route_a_eval.json"),
        ("ApexRouteAPrimaryTwoStopPct", _fmt_pct(ra_2s["primary_base_2stop_rate"]), "route_a_eval.json"),
        ("ApexHTwoMatchedTwoStopN", f"{ra_2s['h2_2024_2stop_n']}", "route_a_eval.json"),
        ("ApexHTwoBaseTwoStopMatches", f"{ra_2s['h2_2024_base_2stop_matches']}", "route_a_eval.json"),
        ("ApexHTwoBaseTwoStopPct", _fmt_pct(ra_2s["h2_2024_base_2stop_rate"]), "route_a_eval.json"),
        ("ApexHTwoSevTwoStopMatches", f"{ra_2s['h2_2024_sev_2stop_matches']}", "route_a_eval.json"),
        ("ApexHTwoSevTwoStopPct", _fmt_pct(ra_2s["h2_2024_sev_2stop_rate"]), "route_a_eval.json"),
        # Stage 2 ex-F4 sensitivity (inferred from per-fold MSE across F1, F2, F3, F5, F6)
        ("ApexStageTwoExFFourN", f"{st2_exf4['n_forecasts']:,}", st2_src),
        ("ApexStageTwoExFFourVsMTwoVOnePct", _fmt_signed_pct(st2_exf4["vs_m2_v1_rel_red"], 2), st2_src),
        ("ApexStageTwoExFFourVsBZeroPct", _fmt_signed_pct(st2_exf4["vs_b0_rel_red"], 2), st2_src),
        # T16 cross-host CPU/WSL2 ratios (confounded by OS/host)
        (
            "ApexTSixteenCpuVsGpuWarmRatio",
            f"{t16g['warm_median_s'] / t16gg['warm_median_s']:.2f}x",
            "t16 CPU + WSL2 GPU benchmark.json",
        ),
        (
            "ApexTSixteenCpuVsGpuEtoERatio",
            f"{t16g['end_to_end_jax_median_s'] / t16gg['end_to_end_jax_median_s']:.2f}x",
            "t16 CPU + WSL2 GPU benchmark.json",
        ),
        # T18 2025 holdout audit, calibration, LOO, paired strategy CIs, and objective switches
        (
            "ApexHoldoutCandHFiveN",
            f"{h25_diag['origins_by_horizon']['5']['candidate_origins']:,}",
            h25_src,
        ),
        (
            "ApexHoldoutCsixEventsOriginHFiveN",
            f"{h25_diag['c6_events_c1_c5_h5_origins']:,}",
            h25_src,
        ),
        (
            "ApexHoldoutNonCsixEventsHFiveN",
            f"{h25_nonc6['horizons']['5']['R2_unit']['n_forecasts']:,}",
            h25_src,
        ),
        (
            "ApexHoldoutNonCsixEventsHFiveStintsN",
            f"{h25_nonc6['horizons']['5']['R2_unit']['n_stints']:,}",
            h25_src,
        ),
        (
            "ApexHoldoutNonCsixEventsRtwoUnitRMSE",
            _fmt_num(h25_nonc6["horizons"]["5"]["R2_unit"]["rmse"], 3),
            h25_src,
        ),
        (
            "ApexHoldoutNonCsixEventsBzeroUnitRMSE",
            _fmt_num(h25_nonc6["horizons"]["5"]["B0_unit"]["rmse"], 3),
            h25_src,
        ),
        (
            "ApexHoldoutNonCsixEventsVsBzeroPct",
            _fmt_signed_pct(h25_nonc6["paired"]["5"]["R2_unit_vs_B0_unit"]["rel_rmse_reduction"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutNonCsixEventsVsBzeroCI",
            (
                f"[{_fmt_signed_pct(h25_nonc6['paired']['5']['R2_unit_vs_B0_unit']['ci95_low'], 2)}, "
                f"{_fmt_signed_pct(h25_nonc6['paired']['5']['R2_unit_vs_B0_unit']['ci95_high'], 2)}]"
            ),
            h25_src,
        ),
        (
            "ApexHoldoutNonconsecHFiveN",
            f"{h25_nc['horizons']['5']['R2_unit']['n_forecasts']:,}",
            h25_src,
        ),
        (
            "ApexHoldoutNonconsecRtwoUnitRMSE",
            _fmt_num(h25_nc["horizons"]["5"]["R2_unit"]["rmse"], 3),
            h25_src,
        ),
        (
            "ApexHoldoutNonconsecRtwoHtwoRMSE",
            _fmt_num(h25_nc["horizons"]["5"]["R2_h2"]["rmse"], 3),
            h25_src,
        ),
        (
            "ApexHoldoutNonconsecBzeroUnitRMSE",
            _fmt_num(h25_nc["horizons"]["5"]["B0_unit"]["rmse"], 3),
            h25_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitCovNinetyPct",
            _fmt_pct(h25_h5["R2_unit"]["coverage_90"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveBzeroUnitCovNinetyPct",
            _fmt_pct(h25_h5["B0_unit"]["coverage_90"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitWidthNinety",
            _fmt_num(h25_h5["R2_unit"]["width_90"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveBzeroUnitWidthNinety",
            _fmt_num(h25_h5["B0_unit"]["width_90"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutLooMinPct",
            _fmt_signed_pct(h25_diag["loo_min_rel_red"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutLooMaxPct",
            _fmt_signed_pct(h25_diag["loo_max_rel_red"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutEqualWeightHtwoVsUnitPct",
            _fmt_signed_pct(h25_diag["equal_race_weight_h2_vs_unit_rel_red"], 2),
            h25_src,
        ),
        ("ApexHoldoutCsixHthreeRtwoUnitRMSE", _fmt_num(h25_c6_h3["R2_unit"]["rmse"], 3), h25_src),
        ("ApexHoldoutCsixHthreeBzeroUnitRMSE", _fmt_num(h25_c6_h3["B0_unit"]["rmse"], 3), h25_src),
        (
            "ApexHoldoutStratAllGapDiff",
            f"{h25_sp_pair_all['gap_diff_mean_laps']:+.2f}",
            h25_src,
        ),
        (
            "ApexHoldoutStratAllGapDiffCI",
            f"[{h25_sp_pair_all['gap_diff_ci95_low']:+.2f}, {h25_sp_pair_all['gap_diff_ci95_high']:+.3f}]",
            h25_src,
        ),
        (
            "ApexHoldoutStratAllStopDiffPP",
            f"{h25_sp_pair_all['stop_match_diff_mean'] * 100.0:+.1f}",
            h25_src,
        ),
        (
            "ApexHoldoutStratAllStopDiffPPCI",
            (
                f"[{h25_sp_pair_all['stop_match_ci95_low'] * 100.0:+.1f}, "
                f"{h25_sp_pair_all['stop_match_ci95_high'] * 100.0:+.1f}]"
            ),
            h25_src,
        ),
        (
            "ApexHoldoutStratCleanGapDiff",
            f"{h25_sp_pair_clean['gap_diff_mean_laps']:+.2f}",
            h25_src,
        ),
        (
            "ApexHoldoutStratCleanGapDiffCI",
            (
                f"[{h25_sp_pair_clean['gap_diff_ci95_low']:+.2f}, "
                f"{h25_sp_pair_clean['gap_diff_ci95_high']:+.2f}]"
            ),
            h25_src,
        ),
        (
            "ApexHoldoutStratObjDiffWinnerN",
            f"{h25_diag['r2_h2_mean_vs_p90_diff_winner']}",
            h25_src,
        ),
        (
            "ApexHoldoutStratObjDiffStopsN",
            f"{h25_diag['r2_h2_mean_vs_p90_diff_stops']}",
            h25_src,
        ),
    ]

    lines = [
        "% Auto-generated by scripts/export_paper_artifacts.py. Do not edit by hand.",
        "",
    ]
    for name, val, src in macros:
        if not name.isalpha():
            raise ValueError(f"LaTeX macro name must be alphabetic: {name}")
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}} % {src}")
    return "\n".join(lines) + "\n"


def render_summary_tables_tex(metrics: Mapping[str, Any]) -> str:
    """Render NeurIPS booktabs tables directly from verified metric dictionaries."""
    scores = metrics["g1_mid"]["scores"]
    ra = metrics["route_a"]
    arms = ra["arms"]
    h2 = ra["h2_2024"]

    g1_rows: list[str] = []
    for model in ("B0", "B1", "B2", "B3"):
        for idx, horizon in enumerate((1, 3, 5, 10)):
            r = scores[model][str(horizon)]
            label = model if idx == 0 else ""
            g1_rows.append(
                f"    {label} & {horizon} & {r['rmse']:.3f} & {r['mae']:.3f} & "
                f"{r['crps']:.3f} & {r['coverage_50']:.3f} & {r['coverage_90']:.3f} \\\\"
            )
        if model != "B3":
            g1_rows.append("    \\midrule")

    arm_specs = [
        ("Global M2 (assumed $\\Delta b = 0.3\\,\\mathrm{s}$, raw)", arms["global_m2_v1_db_0.3_mean"]),
        ("Global M2 (assumed $\\Delta b = 0.3\\,\\mathrm{s}$ + PAVA)", arms["global_m2_pava_db_0.30_mean"]),
        ("Global M2 (emp. offsets, raw)", arms["global_m2_emp_unproj_mean"]),
        ("Global M2 (emp. offsets + PAVA, mean)", arms["global_m2_emp_pava_mean"]),
        ("Global M2 (emp. offsets + PAVA, p90)", arms["global_m2_emp_pava_p90"]),
        ("Global B0 (emp. offsets + PAVA, mean)", arms["global_b0_emp_pava_mean"]),
        ("Global naive midpoint heuristic", arms["global_naive_midpoint"]),
        ("2024 matched M2 (no severity, $N=17$)", h2["global_m2_emp_pava_mean"]),
        ("2024 matched M2 (2023 severity, $N=17$)", h2["global_m2_h2_sev_emp_pava_mean"]),
    ]
    ra_rows: list[str] = []
    for title, row in arm_specs:
        hard_str = "--" if row["hard_usage_rate"] is None else f"{row['hard_usage_rate'] * 100.0:.1f}"
        ra_rows.append(
            f"    {title} & {row['n_events']} & {hard_str} & {row['gap_median_laps']:.2f} & "
            f"{row['gap_mean_laps']:.2f} & {row['modal_stop_agreement_rate'] * 100.0:.1f} \\\\"
        )

    parts = [
        "% Auto-generated by scripts/export_paper_artifacts.py. Do not edit by hand.",
        "",
        "\\newcommand{\\ApexTableGOneMid}{%",
        "\\begin{table}[t]",
        "  \\centering",
        (
            "  \\caption{Real-data G1 baseline benchmark across six circuit-grouped cross-validation folds "
            "($\\phi_{\\mathrm{mid}} = 0.06$, 40 dry events, 2023--2024). All metrics derive "
            "verbatim from \\texttt{experiments/g1\\_real\\_20261103/review.json}.}"
        ),
        "  \\label{tab:g1_mid}",
        "  \\small",
        "  \\begin{tabular}{lrrrrrr}",
        "    \\toprule",
        "    Model & $h$ & RMSE (s) & MAE (s) & CRPS (s) & Cov-50 & Cov-90 \\\\",
        "    \\midrule",
        *g1_rows,
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}%",
        "}",
        "",
        "\\newcommand{\\ApexTableRouteAStrategy}{%",
        "\\begin{table}[t]",
        "  \\centering",
        (
            "  \\caption{Zero-training global strategy evaluation (256 rollouts, seed 0) on clean primary "
            "dry development races and causal 2023$\\rightarrow$2024 matched known-circuit transfer "
            "(\\texttt{route\\_a\\_eval.json}).}"
        ),
        "  \\label{tab:route_a_strategy}",
        "  \\small",
        "  \\setlength{\\tabcolsep}{4.5pt}",
        "  \\begin{tabular}{lrrrrr}",
        "    \\toprule",
        "    Arm & $N$ & HARD (\\%) & Med. gap & Mean gap & Stop match (\\%) \\\\",
        "    \\midrule",
        *ra_rows,
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}%",
        "}",
        "",
    ]

    st1 = metrics["stage1_f4"]
    st1_rows: list[str] = []
    for h_str in ("1", "3", "5", "10"):
        row = st1["horizons"][h_str]
        m = row["M2_route_a"]
        rm2 = row["references"]["M2_v1"]
        rb0 = row["references"]["B0"]
        st1_rows.append(
            f"    {h_str} & {row['n_forecasts']:,} & {m['rmse']:.3f} & {m['crps']:.3f} & "
            f"{rm2['rmse']:.3f} & {_fmt_signed_pct(rm2['rel_rmse_reduction'], 2)} "
            f"[{_fmt_signed_pct(rm2['ci95_low'], 2)}, {_fmt_signed_pct(rm2['ci95_high'], 2)}] & "
            f"{rb0['rmse']:.3f} & {_fmt_signed_pct(rb0['rel_rmse_reduction'], 2)} \\\\"
        )
    parts.extend(
        [
            "\\newcommand{\\ApexTableStageOnePilot}{%",
            "\\begin{table}[t]",
            "  \\centering",
            (
                "  \\caption{Branch 2 Stage 1 pilot (\\texttt{apexpinn.m2\\_route\\_a/v1} on outer fold "
                "\\texttt{F4}, $\\phi_{\\mathrm{mid}}=0.06$, 7 races, 262 stints) vs.\\ frozen "
                "\\texttt{M2\\_v1} and \\texttt{B0} (2,000 paired race-then-stint draws).}"
            ),
            "  \\label{tab:stage1_f4}",
            "  \\small",
            "  \\setlength{\\tabcolsep}{4.0pt}",
            "  \\begin{tabular}{rrrrrlrr}",
            "    \\toprule",
            "    $h$ & $n$ & Route A & CRPS & M2\\_v1 & vs.\\ M2\\_v1 Red.\\ (95\\% CI) & B0 & vs.\\ B0 \\\\",
            "    \\midrule",
            *st1_rows,
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}%",
            "}",
            "",
        ]
    )

    st1b = metrics["stage1b_h2"]
    st1b_rows: list[str] = []
    for h_str in ("1", "3", "5", "10"):
        row = st1b["horizons"][h_str]
        lrn = row["learned"]
        unt = row["unit"]
        pr = row["paired"]
        st1b_rows.append(
            f"    {h_str} & {row['n_forecasts']:,} & {lrn['rmse']:.3f} & {unt['rmse']:.3f} & "
            f"{lrn['crps']:.3f} & {unt['crps']:.3f} & "
            f"{_fmt_signed_pct(pr['rel_rmse_reduction'], 2)} "
            f"[{_fmt_signed_pct(pr['ci95_low'], 2)}, {_fmt_signed_pct(pr['ci95_high'], 2)}] \\\\"
        )
    parts.extend(
        [
            "\\newcommand{\\ApexTableStageOneBTransfer}{%",
            "\\begin{table}[t]",
            "  \\centering",
            (
                "  \\caption{Branch 2 Stage 1B causal temporal transfer (trained purely on 2023, "
                "evaluated on 17 matched 2024 known circuits at $\\phi_{\\mathrm{mid}}=0.06$): "
                "learned 2023 circuit severity vs.\\ forced unit $s=1.0$ "
                "(\\texttt{route\\_a\\_stage1b\\_h2\\_review\\_20261127/review.json}).}"
            ),
            "  \\label{tab:stage1b_h2}",
            "  \\small",
            "  \\setlength{\\tabcolsep}{4.0pt}",
            "  \\begin{tabular}{rrrrrrl}",
            "    \\toprule",
            "    $h$ & $n$ & Learned & Unit $s=1$ & L-CRPS & U-CRPS & Paired Red.\\ (95\\% CI) \\\\",
            "    \\midrule",
            *st1b_rows,
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}%",
            "}",
            "",
        ]
    )

    st2 = metrics["stage2_pooled"]
    st2_rows: list[str] = []
    for h_str in ("1", "3", "5", "10"):
        row = st2["horizons"][h_str]
        m = row["M2_route_a"]
        rm2 = row["references"]["M2_v1"]
        rb0 = row["references"]["B0"]
        st2_rows.append(
            f"    {h_str} & {row['n_forecasts']:,} & {m['rmse']:.3f} & {m['crps']:.3f} & "
            f"{rm2['rmse']:.3f} & {_fmt_signed_pct(rm2['rel_rmse_reduction'], 2)} "
            f"[{_fmt_signed_pct(rm2['ci95_low'], 2)}, {_fmt_signed_pct(rm2['ci95_high'], 2)}] & "
            f"{rb0['rmse']:.3f} & {_fmt_signed_pct(rb0['rel_rmse_reduction'], 2)} \\\\"
        )

    fold_rows: list[str] = []
    for row in st2["per_fold"]:
        lr_str = (
            "1e-4"
            if abs(row["learning_rate"] - 1e-4) < 1e-9
            else ("0.1" if abs(row["learning_rate"] - 0.1) < 1e-9 else f"{row['learning_rate']:.2e}")
        )
        m2r = row["h5_vs_m2_v1"]
        b0r = row["h5_vs_b0"]
        ga_str = f"{row['sub_gates_passed']}/{row['sub_gates_total']}"
        coll_str = f"{row['collapsed_members_count']}/5"
        fold_rows.append(
            f"    {row['fold']} & {lr_str} & {ga_str} & {coll_str} & "
            f"{row['severity_slope_pearson_r']:.3f} & {row['h5_rmse_route_a_s']:.3f} & "
            f"{_fmt_signed_pct(m2r['rel_rmse_reduction'], 2)} & "
            f"{_fmt_signed_pct(b0r['rel_rmse_reduction'], 2)} & "
            f"{row['raw_hard_pct'] * 100.0:.0f}\\% & {row['raw_boot_tau_mean']:.3f} \\\\"
        )

    parts.extend(
        [
            "\\newcommand{\\ApexTableStageTwoPooledForecasts}{%",
            "\\begin{table}[t]",
            "  \\centering",
            (
                "  \\caption{Stage 2 pooled six-fold circuit-grouped cross-validation forecast evaluation "
                "(\\texttt{F1}--\\texttt{F6}, reusing Stage 1 \\texttt{F4}, $\\phi_{\\mathrm{mid}}=0.06$, "
                "40 dry events) vs.\\ frozen \\texttt{M2\\_v1} and \\texttt{B0} "
                "(2,000 paired race-then-stint draws).}"
            ),
            "  \\label{tab:stage2_pooled_forecasts}",
            "  \\small",
            "  \\setlength{\\tabcolsep}{4.0pt}",
            "  \\begin{tabular}{rrrrrlrr}",
            "    \\toprule",
            "    $h$ & $n$ & Route A & CRPS & M2\\_v1 & vs.\\ M2\\_v1 Red.\\ (95\\% CI) & B0 & vs.\\ B0 \\\\",
            "    \\midrule",
            *st2_rows,
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}%",
            "}",
            "",
            "\\newcommand{\\ApexTableStageTwoFoldAudit}{%",
            "\\begin{table}[t]",
            "  \\centering",
            (
                "  \\caption{Per-fold Stage 2 circuit-grouped cross-validation gate audit across "
                "\\texttt{F1}--\\texttt{F6} "
                "(\\texttt{route\\_a\\_stage2\\_pooled\\_6fold\\_20261202/review.json}). "
                "Folds selecting high learning rate ($0.1$) pass $h=5$ parity and \\texttt{HARD} usage "
                "yet fail three Group A identifiability checks.}"
            ),
            "  \\label{tab:stage2_folds}",
            "  \\footnotesize",
            "  \\setlength{\\tabcolsep}{3.5pt}",
            "  \\begin{tabular}{llrrrrrrrr}",
            "    \\toprule",
            (
                "    Fold & LR & Grp A & Coll. & Sev.\\ $r$ & $h=5$ (s) & vs.\\ M2\\_v1 & vs.\\ B0 & "
                "HARD & H4 $\\tau$ \\\\"
            ),
            "    \\midrule",
            *fold_rows,
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}%",
            "}",
            "",
        ]
    )

    t16 = metrics["t16_benchmark"]
    t16g = t16["global"]
    t16l = t16["local"]
    t16_ver = t16["versions"]
    t16gpu = metrics["t16_benchmark_wsl_gpu"]
    t16gg = t16gpu["global"]
    t16gl = t16gpu["local"]

    def _t16_tex_row(label: str, r: Mapping[str, Any], warm_digits: int) -> str:
        return (
            f"    {label} & {r['n_strategies']:,} & {r['compile_s']:.3f} & "
            f"{r['warm_median_s'] * 1000.0:.{warm_digits}f} & {r['transfer_s'] * 1000.0:.3f} & "
            f"{r['end_to_end_jax_median_s'] * 1000.0:.2f} & {r['numpy_reference_s']:.3f} & "
            f"{r['speedup_warm_vs_numpy']:.1f}x & {r['speedup_end_to_end_vs_numpy']:.1f}x \\\\"
        )

    h25 = metrics["holdout_2025"]
    h25_fc = h25["forecasts_primary"]
    h25_nonc6 = h25["forecasts_non_c6_events"]
    h25_nc = h25["forecasts_nonconsecutive"]
    h25_c6 = h25["forecasts_c6_only"]

    def _fmt_paired_ci(paired_dict: Mapping[str, Any]) -> str:
        red = _fmt_signed_pct(paired_dict["rel_rmse_reduction"], 2)
        if paired_dict.get("ci_status") == "bootstrap_95":
            lo = _fmt_signed_pct(paired_dict["ci95_low"], 2)
            hi = _fmt_signed_pct(paired_dict["ci95_high"], 2)
            return f"{red} [{lo}, {hi}]"
        return f"{red} [n/a, $<$2 races]"

    h25_fc_rows: list[str] = []
    for h_str in ("1", "3", "5", "10"):
        hd = h25_fc["horizons"][h_str]
        pr = h25_fc["paired"][h_str]["R2_unit_vs_B0_unit"]
        lbl = "Primary C1--C5 (20 ev.)" if h_str == "1" else ""
        h25_fc_rows.append(
            f"    {lbl} & {h_str} & {hd['R2_unit']['n_forecasts']:,} & "
            f"{hd['R2_unit']['rmse']:.3f} & {hd['R2_h2']['rmse']:.3f} & "
            f"{hd['B0_unit']['rmse']:.3f} & {_fmt_paired_ci(pr)} \\\\"
        )
    h25_fc_rows.append("    \\midrule")
    nonc6_h5 = h25_nonc6["horizons"]["5"]
    nonc6_pr5 = h25_nonc6["paired"]["5"]["R2_unit_vs_B0_unit"]
    h25_fc_rows.append(
        f"    Non-C6 events (16 ev.) & 5 & {nonc6_h5['R2_unit']['n_forecasts']:,} & "
        f"{nonc6_h5['R2_unit']['rmse']:.3f} & {nonc6_h5['R2_h2']['rmse']:.3f} & "
        f"{nonc6_h5['B0_unit']['rmse']:.3f} & {_fmt_paired_ci(nonc6_pr5)} \\\\"
    )
    nc_h5 = h25_nc["horizons"]["5"]
    nc_pr5 = h25_nc["paired"]["5"]["R2_unit_vs_B0_unit"]
    h25_fc_rows.append(
        f"    Nonconsec.\\ C1--C5 & 5 & {nc_h5['R2_unit']['n_forecasts']:,} & "
        f"{nc_h5['R2_unit']['rmse']:.3f} & {nc_h5['R2_h2']['rmse']:.3f} & "
        f"{nc_h5['B0_unit']['rmse']:.3f} & {_fmt_paired_ci(nc_pr5)} \\\\"
    )
    for h_str in ("1", "3"):
        c6h = h25_c6["horizons"][h_str]
        c6p = h25_c6["paired"][h_str]["R2_unit_vs_B0_unit"]
        lbl = "C6$\\rightarrow$C5 sens.\\ (Monaco)" if h_str == "1" else ""
        h25_fc_rows.append(
            f"    {lbl} & {h_str} & {c6h['R2_unit']['n_forecasts']:,} & "
            f"{c6h['R2_unit']['rmse']:.3f} & {c6h['R2_h2']['rmse']:.3f} & "
            f"{c6h['B0_unit']['rmse']:.3f} & {_fmt_paired_ci(c6p)} \\\\"
        )

    h25_st_rows: list[str] = []
    strat_groups = [
        ("Primary ($N=16$)", h25["strategy_primary"]["all_arms"]),
        ("Clean 1/2-stop ($N=13$)", h25["strategy_primary"]["primary_clean_arms"]),
        ("C6$\\rightarrow$C5 sens.\\ ($N=3$)", h25["strategy_c6"]["all_arms"]),
    ]
    arm_labels = (
        ("r2_unit_mean", "\\texttt{r2\\_unit\\_mean}"),
        ("r2_h2_mean", "\\texttt{r2\\_h2\\_mean}"),
        ("b0_unit_mean", "\\texttt{b0\\_unit\\_mean}"),
    )
    for g_idx, (cohort_label, arm_map) in enumerate(strat_groups):
        for a_idx, (arm_key, arm_label) in enumerate(arm_labels):
            row = arm_map[arm_key]
            lbl = cohort_label if a_idx == 0 else ""
            hard_s = "--" if row["hard_usage_rate"] is None else f"{row['hard_usage_rate'] * 100.0:.1f}"
            h25_st_rows.append(
                f"    {lbl} & {arm_label} & {hard_s} & {row['gap_median_laps']:.2f} & "
                f"{row['gap_mean_laps']:.2f} & {row['modal_stop_agreement_rate'] * 100.0:.1f} \\\\"
            )
        if g_idx + 1 < len(strat_groups):
            h25_st_rows.append("    \\midrule")

    parts.extend(
        [
            "\\newcommand{\\ApexTableBenchmarkTSixteen}{%",
            "\\begin{table}[t]",
            "  \\centering",
            (
                "  \\caption{Hardware simulator throughput (\\texttt{T16}, Windows \\texttt{cpu:0} vs.\\ "
                f"WSL2 \\texttt{{cuda:0}} RTX 5060 float64, JAX \\texttt{{{t16_ver['jax']}}} vs.\\ "
                f"NumPy \\texttt{{{t16_ver['numpy']}}}) on 30-member frozen \\texttt{{R2}} tables "
                f"(\\texttt{{2024\\_bahrain}}, $L={t16g['race_length']}$, {t16g['n_rollouts']} CRN rollouts, "
                f"{t16g['warm_runs']} warm runs synced via \\texttt{{jax.block\\_until\\_ready}}; max "
                "JAX--NumPy discrepancy $0.00\\,\\mathrm{s}$). Warm/E2E speedups compare against NumPy on "
                "each host; Trans.(ms) is unvalidated due to host-buffer reuse in the D2H loop (E2E is "
                "timed independently via \\texttt{simulate()}). Remote datacenter GPUs remain "
                "\\texttt{NOT RUN}.}"
            ),
            "  \\label{tab:t16_benchmark}",
            "  \\footnotesize",
            "  \\setlength{\\tabcolsep}{2.2pt}",
            "  \\begin{tabular}{lrrrrrrrr}",
            "    \\toprule",
            (
                "    Workload & Strat. & Comp.(s) & Warm(ms) & Trans.(ms) & "
                "E2E(ms) & NumPy(s) & Warm Sp. & E2E Sp. \\\\"
            ),
            "    \\midrule",
            _t16_tex_row("Global (CPU)", t16g, 2),
            _t16_tex_row("Local O8 (CPU)", t16l, 2),
            "    \\midrule",
            _t16_tex_row("Global (RTX 5060)", t16gg, 3),
            _t16_tex_row("Local O8 (RTX 5060)", t16gl, 3),
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}%",
            "}",
            "",
            "\\newcommand{\\ApexTableHoldoutTwentyFive}{%",
            "\\begin{table}[t]",
            "  \\centering",
            (
                "  \\caption{One-shot 2025 temporal holdout (\\texttt{T18}, pre-holdout commit "
                f"\\texttt{{{h25['pre_holdout_git_commit'][:8]}}}, 20 eligible dry events of 24). "
                "Top: conditional rolling forecasts (RMSE in s); primary C1--C5 excludes C6 stints "
                "across all 20 dry events, while non-C6 events exclude the 4 C6-nominated races. "
                "Bottom: retrospective single-car strategy evaluation (256 rollouts); primary strategy "
                "excludes the 4 C6-nominated events ($N=16$), and C6$\\rightarrow$C5 strategy excludes "
                "\\texttt{2025\\_montreal} for unsupported 2023--2024 pit loss ($N=3$).}"
            ),
            "  \\label{tab:holdout_2025}",
            "  \\footnotesize",
            "  \\setlength{\\tabcolsep}{2.8pt}",
            "  \\begin{tabular}{lrrrrrl}",
            "    \\toprule",
            (
                "    Stratum & $h$ & $n$ & R2\\_unit & R2\\_h2 & B0\\_unit & "
                "R2\\_unit vs.\\ B0\\_unit (95\\% CI) \\\\"
            ),
            "    \\midrule",
            *h25_fc_rows,
            "    \\bottomrule",
            "  \\end{tabular}",
            "  \\par\\vspace{4pt}",
            "  \\setlength{\\tabcolsep}{3.5pt}",
            "  \\begin{tabular}{llrrrr}",
            "    \\toprule",
            "    Strategy cohort ($N$) & Arm & HARD (\\%) & Med.\\ gap & Mean gap & Match (\\%) \\\\",
            "    \\midrule",
            *h25_st_rows,
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}%",
            "}",
            "",
        ]
    )
    return "\n".join(parts)


def export_paper_artifacts(repo_root: Path, out_dir: Path | None = None) -> dict[str, Any]:
    """Export LaTeX metric macros, tables, and cryptographic input provenance."""
    target_dir = out_dir if out_dir is not None else repo_root / "paper" / "generated"
    target_dir.mkdir(parents=True, exist_ok=True)

    metrics = collect_paper_metrics(repo_root)
    macros_tex = render_metrics_macros_tex(metrics)
    tables_tex = render_summary_tables_tex(metrics)

    macros_path = target_dir / "metrics_macros.tex"
    tables_path = target_dir / "tables.tex"
    macros_path.write_text(macros_tex, encoding="utf-8")
    tables_path.write_text(tables_tex, encoding="utf-8")

    def _portable_path(p: Path) -> str:
        try:
            return p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()

    provenance = {
        "schema": "apexpinn.paper_provenance/v1",
        "sources": metrics["sources"],
        "outputs": {
            "metrics_macros_tex": {"path": _portable_path(macros_path), "sha256": digest(macros_path)},
            "tables_tex": {"path": _portable_path(tables_path), "sha256": digest(tables_path)},
        },
        "metrics": metrics,
    }
    write_json(target_dir / "provenance.json", provenance)
    return provenance
