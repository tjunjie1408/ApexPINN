"""Pure exporters and release allowlist validators for the ApexPINN NeurIPS manuscript."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from apexpinn.cloud.artifacts import digest_text_lf, write_json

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
    "posthoc_diagnostics": Path("data/reviews/paper_posthoc_diagnostics_20261204/diagnostics.json"),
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


def _matches_allowlist_rule(norm: str, rule: str) -> bool:
    norm_cf = norm.casefold()
    rule_cf = _normalize_rel_path(rule).casefold()
    if not rule_cf:
        return False
    if rule_cf.endswith("/"):
        return norm_cf.startswith(rule_cf)
    return norm_cf == rule_cf


def validate_release_candidate_paths(
    paths: Sequence[str | Path],
    manifest: Mapping[str, Any],
    *,
    target: str = "all",
) -> list[str]:
    """Reject forbidden/raw/secret paths and enforce declared target release allowlists."""
    if target not in ("all", "github_code", "huggingface_dataset"):
        raise ValueError(
            f"target must be one of ('all', 'github_code', 'huggingface_dataset'), got {target!r}"
        )
    hf_data = manifest.get("huggingface_dataset", {})
    hf_models = manifest.get("huggingface_models", {})
    gh_code = manifest.get("github_code", {})

    forbidden_prefixes = tuple(_normalize_rel_path(p) for p in hf_data.get("forbidden_prefixes_anywhere", ()))
    forbidden_private = tuple(_normalize_rel_path(p) for p in gh_code.get("forbidden_paths", ()))
    gh_allowed = tuple(_normalize_rel_path(p) for p in gh_code.get("allowed_paths", ()))
    hf_allowed = tuple(_normalize_rel_path(p) for p in hf_data.get("allowed_artifact_prefixes", ()))
    if target == "github_code":
        allowed_rules = gh_allowed
    elif target == "huggingface_dataset":
        allowed_rules = hf_allowed
    else:
        allowed_rules = gh_allowed + hf_allowed
    exclude_opt = bool(hf_models.get("exclude_optimizer_resume_state", True))
    allow_raw_anywhere = bool(hf_data.get("allow_raw_f1_data_anywhere", False))
    forbidden_dir_names = {
        _normalize_rel_path(f).rstrip("/").casefold()
        for f in forbidden_private
        if _normalize_rel_path(f).endswith("/")
    }
    forbidden_file_names = {
        _normalize_rel_path(f).casefold()
        for f in forbidden_private
        if not _normalize_rel_path(f).endswith("/")
    }
    paper_ephemera_suffixes = (
        ".aux",
        ".blg",
        ".bbl",
        ".fls",
        ".fdb_latexmk",
        ".synctex.gz",
        ".synctex(busy)",
    )
    tabular_cache_suffixes = (
        ".csv",
        ".csv.gz",
        ".tsv",
        ".tsv.gz",
        ".npz",
        ".npy",
        ".feather",
        ".arrow",
        ".pkl",
        ".pickle",
        ".h5",
        ".hdf5",
    )
    binary_checkpoint_archive_suffixes = (
        ".eqx",
        ".ckpt",
        ".pt",
        ".pth",
        ".safetensors",
        ".zip",
        ".tar",
        ".tar.gz",
        ".tgz",
        ".7z",
        ".rar",
    )
    credential_filenames = {
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "credentials.json",
        "token.json",
        "netrc",
        ".netrc",
        ".envrc",
    }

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
        if (
            ".aws" in parts_lower
            or ".ssh" in parts_lower
            or name_lower == ".env"
            or name_lower.startswith((".env.", "client_secret"))
            or name_lower.endswith(".env")
            or ".env." in name_lower
            or name_lower in credential_filenames
            or any(name_lower.endswith(suf) for suf in (".pem", ".key", ".p12", ".pfx", ".tfvars"))
            or name_lower == "terraform.tfstate"
            or name_lower.endswith(".tfstate")
            or ".tfstate." in name_lower
        ):
            violations.append(f"secret/credential artifact forbidden: {norm}")
            continue
        if ".ipynb_checkpoints" in parts_lower:
            violations.append(f"notebook checkpoint artifact forbidden in {target} releases: {norm}")
            continue
        if not allow_raw_anywhere and any(
            norm.casefold().startswith(prefix.casefold()) for prefix in forbidden_prefixes
        ):
            violations.append(f"raw F1 timing/telemetry path forbidden in {target} releases: {norm}")
            continue
        if name_lower.endswith(".parquet") or ".parquet." in name_lower:
            violations.append(f"row-level or tabular parquet artifact forbidden in {target} releases: {norm}")
            continue
        if name_lower.endswith((".jsonl", ".jsonl.gz", ".ndjson", ".ndjson.gz")):
            violations.append(f"row-level JSONL export forbidden in {target} releases: {norm}")
            continue
        if name_lower == "study.json":
            violations.append(f"row-level baseline forecast dump forbidden in {target} releases: {norm}")
            continue
        if name_lower.endswith(tabular_cache_suffixes):
            violations.append(f"tabular/array/checkpoint data export forbidden in {target} releases: {norm}")
            continue
        if name_lower.endswith(binary_checkpoint_archive_suffixes):
            violations.append(
                f"binary model/checkpoint or archive artifact forbidden in {target} releases: {norm}"
            )
            continue
        if any(part.startswith(("colab_", "mcp_")) for part in parts_lower[:-1]):
            violations.append(
                f"workstation Colab/MCP receipt directory forbidden in {target} releases: {norm}"
            )
            continue
        is_paper = bool(parts_lower) and parts_lower[0] == "paper"
        is_paper_figure_pdf = (
            len(parts_lower) >= 3 and parts_lower[:2] == ["paper", "figures"] and name_lower.endswith(".pdf")
        )
        if name_lower == "build_receipt.json" or (
            is_paper and name_lower.endswith(".pdf") and not is_paper_figure_pdf
        ):
            violations.append(f"local build artifact forbidden in {target} releases: {norm}")
            continue
        if name_lower.endswith(paper_ephemera_suffixes) or (
            "paper" in parts_lower
            and name_lower.endswith((".log", ".out", ".toc", ".lof", ".lot", ".nav", ".snm", ".vrb"))
        ):
            violations.append(f"LaTeX build ephemera forbidden in {target} releases: {norm}")
            continue
        if (
            any(_matches_allowlist_rule(norm, f) for f in forbidden_private)
            or name_lower in forbidden_file_names
            or any(part in forbidden_dir_names for part in parts_lower[:-1])
        ):
            violations.append(f"local private/excluded path forbidden: {norm}")
            continue
        if target == "github_code" and is_paper:
            violations.append(f"local excluded paper path forbidden in github_code release: {norm}")
            continue
        if exclude_opt and (
            any("opt_state" in part for part in parts_lower)
            or name_lower.endswith(".resume.txt")
            or "cloud_handoffs" in parts_lower
        ):
            violations.append(f"optimizer resume/handoff state forbidden in public bundle: {norm}")
            continue
        if not any(_matches_allowlist_rule(norm, rule) for rule in allowed_rules):
            violations.append(f"path outside declared release allowlist for {target}: {norm}")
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
    b0_h2_twostop_matches = sum(
        1
        for e in sp_events
        if int(e["modal_clean_stops"]) == 2 and int(e["arms"]["b0_h2_mean"]["n_stops"]) == 2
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
        "b0_h2_two_stop_matches": b0_h2_twostop_matches,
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
    posthoc = _read_json(resolved["posthoc_diagnostics"])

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
        key: {
            "path": rel.as_posix(),
            "sha256": digest_text_lf(resolved[key]),
            "line_ending_normalization": "lf",
        }
        for key, rel in INPUT_RELATIVE_PATHS.items()
    }

    return {
        "schema": "apexpinn.paper_metrics/v1",
        "license": manifest["license"],
        "source_hash_normalization": "lf",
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
            "n_rollouts": int(ra["conditions"]["n_rollouts"]),
            "seed": int(ra["conditions"]["seed"]),
            "event_bootstrap_draws": int(ra["conditions"]["event_bootstrap_draws"]),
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
            "min_rho_margin": float(
                s1_ga["strict_wear_ordering_above_2x_floor"]["min_rho_margin_over_2x_floor"]
            ),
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
        "posthoc_diagnostics": posthoc,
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


def _tex_minus(text: str) -> str:
    """Replace a leading ASCII hyphen with a LaTeX math minus sign."""
    if text.startswith("-"):
        return f"\\ensuremath{{-}}{text[1:]}"
    return text


def _fmt_num(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        raise ValueError(f"non-finite metric value: {value}")
    return _tex_minus(f"{value:.{digits}f}")


def _fmt_pct(fraction: float, digits: int = 1) -> str:
    return f"{fraction * 100.0:.{digits}f}\\%"


def _fmt_signed_pct(fraction: float, digits: int = 2) -> str:
    pct = fraction * 100.0
    if not math.isfinite(pct):
        raise ValueError(f"non-finite percentage value: {fraction}")
    if pct < 0:
        return f"\\ensuremath{{-}}{abs(pct):.{digits}f}\\%"
    return f"+{pct:.{digits}f}\\%"


def _fmt_signed_num(value: float, digits: int = 2) -> str:
    if not math.isfinite(value):
        raise ValueError(f"non-finite signed metric value: {value}")
    if value < 0:
        return f"\\ensuremath{{-}}{abs(value):.{digits}f}"
    return f"+{value:.{digits}f}"


def _fmt_speedup(value: float, digits: int = 1) -> str:
    if not math.isfinite(value):
        raise ValueError(f"non-finite speedup value: {value}")
    return f"{value:,.{digits}f}\\ensuremath{{\\times}}"


def _fmt_sci_tex(value: float, sig_digits: int = 2) -> str:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"scientific notation expects positive finite float, got {value}")
    mantissa_str, exp_str = f"{value:.{sig_digits - 1}e}".split("e")
    return f"${mantissa_str}\\times 10^{{{int(exp_str)}}}$"


def _fmt_signed_sci_tex(value: float, digits: int = 1) -> str:
    if not math.isfinite(value):
        raise ValueError(f"non-finite scientific value: {value}")
    if value == 0.0:
        return "$0$"
    exp = int(math.floor(math.log10(abs(value))))
    mant = abs(value) / (10.0**exp)
    if round(mant, digits) >= 10.0:
        mant /= 10.0
        exp += 1
    sign = "-" if value < 0 else ""
    return f"${sign}{mant:.{digits}f}\\times 10^{{{exp}}}$"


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

    diag = metrics["posthoc_diagnostics"]
    s2c = diag["stage2_circuit_bootstrap"]
    s2c_ex = s2c["ex_f4"]
    s2c_pool = s2c["pooled_6fold"]
    dev_u = diag["dev_m2_v1_h5_uncertainty"]
    dev_m2 = dev_u["models"]["M2_v1"]
    dev_b0 = dev_u["models"]["B0"]
    dev_noise = dev_u["frozen_r2_member_noise_s"]
    h25u_all = diag["holdout_2025_uncertainty"]
    h25u = h25u_all["models"]
    h25u_pair = h25u_all["paired_probabilistic_ci"]
    h25u_swap = h25u_all["swapped_scale_sensitivity"]
    h25u_r2u = h25u["R2_unit"]
    h25u_r2h = h25u["R2_h2"]
    h25u_b0u = h25u["B0_unit"]
    pava_aud = diag["pava_alteration_audit"]
    pava_roles = pava_aud["by_role"]
    oh = diag["observed_hard_usage"]
    oh_dev = oh["dev_primary_29"]
    oh_25 = oh["holdout_2025_primary_16"]
    sa = diag["strategy_audits"]
    sa_dev29 = sa["dev_primary_29"]
    sa_dev28 = sa["dev_matched_28"]
    sa_25 = sa["holdout_2025_primary_16"]
    sa_25_ex = sa["holdout_2025_primary_ex_lusail_15"]
    sa_25_clean = sa["holdout_2025_clean_13"]
    sa_25_gaps = sa["holdout_2025_r2_h2_mean_vs_p90_gaps"]
    sa_25_perm = sa["holdout_2025_gap_exact_sign_flip"]
    sa_cal = sa["frozen_calibration_details"]
    sa_cross = sa["stage2_high_lr_crossovers"]
    sa_25h4 = sa["holdout_2025_h4_extra"]
    s2_folds_map = {str(row["fold"]): row for row in st2["per_fold"]}
    diag_src = "paper_posthoc_diagnostics_20261204/diagnostics.json"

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
        ("ApexGOneBZeroVsBThreePct", f"{_fmt_signed_num(b0_vs_b3['estimate_pct'], 2)}\\%", "G1 review.json"),
        (
            "ApexGOneBZeroVsBThreeCI",
            (
                f"[{_fmt_signed_num(b0_vs_b3['ci_low_pct'], 2)}\\%, "
                f"{_fmt_signed_num(b0_vs_b3['ci_high_pct'], 2)}\\%]"
            ),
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
        ("ApexRouteABootMeanDiff", _fmt_signed_num(pb_mean["gap_diff_mean_laps"], 2), "route_a_eval.json"),
        (
            "ApexRouteABootMeanCI",
            f"[{_fmt_signed_num(pb_mean['ci95_low'], 2)}, {_fmt_signed_num(pb_mean['ci95_high'], 2)}]",
            "route_a_eval.json",
        ),
        ("ApexRouteABootPNinetyDiff", _fmt_signed_num(pb_p90["gap_diff_mean_laps"], 2), "route_a_eval.json"),
        (
            "ApexRouteABootPNinetyCI",
            f"[{_fmt_signed_num(pb_p90['ci95_low'], 2)}, {_fmt_signed_num(pb_p90['ci95_high'], 2)}]",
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
        (
            "ApexStageTwoRawVsMTwoVOneGapDiff",
            _fmt_signed_num(st2_pb_v1["gap_diff_mean_laps"], 2),
            st2_src,
        ),
        (
            "ApexStageTwoRawVsBZeroGapDiff",
            _fmt_signed_num(st2_pb_b0["gap_diff_mean_laps"], 2),
            st2_src,
        ),
        (
            "ApexStageTwoRawVsBZeroStopDiffPP",
            _fmt_signed_num(st2_pb_b0["stop_match_diff_mean"] * 100.0, 1),
            st2_src,
        ),
        (
            "ApexStageTwoRawVsBZeroHardDiffPP",
            _fmt_signed_num(st2_pb_b0["hard_usage_diff_mean"] * 100.0, 1),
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
        ("ApexTSixteenGlobalSpeedupWarm", _fmt_speedup(t16g["speedup_warm_vs_numpy"]), t16_src),
        ("ApexTSixteenGlobalSpeedupEtoE", _fmt_speedup(t16g["speedup_end_to_end_vs_numpy"]), t16_src),
        ("ApexTSixteenLocalStratN", f"{t16l['n_strategies']:,}", t16_src),
        ("ApexTSixteenLocalCompileS", _fmt_num(t16l["compile_s"], 3), t16_src),
        ("ApexTSixteenLocalWarmMs", _fmt_num(t16l["warm_median_s"] * 1000.0, 2), t16_src),
        ("ApexTSixteenLocalTransferMs", _fmt_num(t16l["transfer_s"] * 1000.0, 3), t16_src),
        ("ApexTSixteenLocalEtoEMs", _fmt_num(t16l["end_to_end_jax_median_s"] * 1000.0, 2), t16_src),
        ("ApexTSixteenLocalNumpyS", _fmt_num(t16l["numpy_reference_s"], 3), t16_src),
        ("ApexTSixteenLocalSpeedupWarm", _fmt_speedup(t16l["speedup_warm_vs_numpy"]), t16_src),
        ("ApexTSixteenLocalSpeedupEtoE", _fmt_speedup(t16l["speedup_end_to_end_vs_numpy"]), t16_src),
        ("ApexTSixteenGpuGlobalCompileS", _fmt_num(t16gg["compile_s"], 3), t16gpu_src),
        ("ApexTSixteenGpuGlobalWarmMs", _fmt_num(t16gg["warm_median_s"] * 1000.0, 3), t16gpu_src),
        ("ApexTSixteenGpuGlobalTransferMs", _fmt_num(t16gg["transfer_s"] * 1000.0, 3), t16gpu_src),
        ("ApexTSixteenGpuGlobalEtoEMs", _fmt_num(t16gg["end_to_end_jax_median_s"] * 1000.0, 2), t16gpu_src),
        ("ApexTSixteenGpuGlobalNumpyS", _fmt_num(t16gg["numpy_reference_s"], 3), t16gpu_src),
        ("ApexTSixteenGpuGlobalSpeedupWarm", _fmt_speedup(t16gg["speedup_warm_vs_numpy"]), t16gpu_src),
        ("ApexTSixteenGpuGlobalSpeedupEtoE", _fmt_speedup(t16gg["speedup_end_to_end_vs_numpy"]), t16gpu_src),
        ("ApexTSixteenGpuLocalCompileS", _fmt_num(t16gl["compile_s"], 3), t16gpu_src),
        ("ApexTSixteenGpuLocalWarmMs", _fmt_num(t16gl["warm_median_s"] * 1000.0, 3), t16gpu_src),
        ("ApexTSixteenGpuLocalTransferMs", _fmt_num(t16gl["transfer_s"] * 1000.0, 3), t16gpu_src),
        ("ApexTSixteenGpuLocalEtoEMs", _fmt_num(t16gl["end_to_end_jax_median_s"] * 1000.0, 2), t16gpu_src),
        ("ApexTSixteenGpuLocalNumpyS", _fmt_num(t16gl["numpy_reference_s"], 3), t16gpu_src),
        ("ApexTSixteenGpuLocalSpeedupWarm", _fmt_speedup(t16gl["speedup_warm_vs_numpy"]), t16gpu_src),
        ("ApexTSixteenGpuLocalSpeedupEtoE", _fmt_speedup(t16gl["speedup_end_to_end_vs_numpy"]), t16gpu_src),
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
            _fmt_speedup(t16g["warm_median_s"] / t16gg["warm_median_s"], 2),
            "t16 CPU + WSL2 GPU benchmark.json",
        ),
        (
            "ApexTSixteenCpuVsGpuEtoERatio",
            _fmt_speedup(t16g["end_to_end_jax_median_s"] / t16gg["end_to_end_jax_median_s"], 2),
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
            _fmt_signed_num(h25_sp_pair_all["gap_diff_mean_laps"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutStratAllGapDiffCI",
            (
                f"[{_fmt_signed_num(h25_sp_pair_all['gap_diff_ci95_low'], 2)}, "
                f"{_fmt_signed_num(round(h25_sp_pair_all['gap_diff_ci95_high'], 2), 2)}]"
            ),
            h25_src,
        ),
        (
            "ApexHoldoutStratAllStopDiffPP",
            _fmt_signed_num(h25_sp_pair_all["stop_match_diff_mean"] * 100.0, 1),
            h25_src,
        ),
        (
            "ApexHoldoutStratAllStopDiffPPCI",
            (
                f"[{_fmt_signed_num(h25_sp_pair_all['stop_match_ci95_low'] * 100.0, 1)}, "
                f"{_fmt_signed_num(h25_sp_pair_all['stop_match_ci95_high'] * 100.0, 1)}]"
            ),
            h25_src,
        ),
        (
            "ApexHoldoutStratCleanGapDiff",
            _fmt_signed_num(h25_sp_pair_clean["gap_diff_mean_laps"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutStratCleanGapDiffCI",
            (
                f"[{_fmt_signed_num(h25_sp_pair_clean['gap_diff_ci95_low'], 2)}, "
                f"{_fmt_signed_num(h25_sp_pair_clean['gap_diff_ci95_high'], 2)}]"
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
        # Post-hoc diagnostics (Batch 2A: circuit CIs, H=5 uncertainty decomposition, obs HARD, kappa)
        ("ApexStageTwoExFFourCircuitsN", f"{s2c_ex['n_circuits']}", diag_src),
        ("ApexStageTwoPooledCircuitsN", f"{s2c_pool['n_circuits']}", diag_src),
        *(
            (
                f"ApexStageTwo{cohort_name}{method_name}CIvs{reference_name}",
                f"[{_fmt_signed_pct(ci['ci95_low'], 2)}, {_fmt_signed_pct(ci['ci95_high'], 2)}]",
                diag_src,
            )
            for method_name, method in (("Circuit", "circuit_then_stint"), ("CircuitBlock", "circuit_block"))
            for cohort_name, cohort in (("ExFFour", s2c_ex), ("Pooled", s2c_pool))
            for reference_name, reference in (("MTwoVOne", "vs_M2_v1"), ("BZero", "vs_B0"))
            for ci in (cohort[reference][method],)
        ),
        ("ApexHoldoutPrimaryHfiveRtwoUnitMAE", _fmt_num(h25u_r2u["mae"], 3), diag_src),
        ("ApexHoldoutPrimaryHfiveBzeroUnitMAE", _fmt_num(h25u_b0u["mae"], 3), diag_src),
        ("ApexHoldoutPrimaryHfiveRtwoUnitGaussCRPS", _fmt_num(h25u_r2u["gaussian"]["crps"], 3), diag_src),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitGaussWidthNinety",
            _fmt_num(h25u_r2u["gaussian"]["width_90"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitGaussCovNinetyPct",
            _fmt_pct(h25u_r2u["gaussian"]["coverage_90"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitWithinRMS",
            _fmt_num(h25u_r2u["variance_decomposition"]["within_rms"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitBetweenRMS",
            _fmt_num(h25u_r2u["variance_decomposition"]["between_rms"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitWithinSharePct",
            _fmt_pct(h25u_r2u["variance_decomposition"]["within_share"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitBetweenSharePct",
            _fmt_pct(h25u_r2u["variance_decomposition"]["between_share"], 1),
            diag_src,
        ),
        *(
            (
                f"ApexHoldoutPrimaryHfiveRtwoUnit{suffix}",
                formatter(h25u_r2u["variance_decomposition"][key], digits),
                diag_src,
            )
            for suffix, key, formatter, digits in (
                ("FixedNoiseSharePct", "fixed_noise_share", _fmt_pct, 1),
                ("AnchorSharePct", "anchor_share", _fmt_pct, 1),
                ("FixedNoiseRMS", "fixed_noise_rms", _fmt_num, 3),
                ("AnchorRMS", "anchor_rms", _fmt_num, 3),
            )
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitCovNinetyAbsErrPP",
            _fmt_num(h25u_r2u["mixture"]["cov_90_abs_err"] * 100.0, 2),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveBzeroUnitCovNinetyAbsErrPP",
            _fmt_num(h25u_b0u["mixture"]["cov_90_abs_err"] * 100.0, 2),
            diag_src,
        ),
        ("ApexDevObsDriverHardMeanPct", _fmt_pct(oh_dev["driver_hard_rate_mean"], 1), diag_src),
        ("ApexDevObsDriverHardMedPct", _fmt_pct(oh_dev["driver_hard_rate_median"], 1), diag_src),
        ("ApexDevObsMajHardRacesN", f"{oh_dev['majority_hard_races_n']}", diag_src),
        ("ApexDevObsMajHardPct", _fmt_pct(oh_dev["majority_hard_races_rate"], 1), diag_src),
        ("ApexHoldoutObsDriverHardMeanPct", _fmt_pct(oh_25["driver_hard_rate_mean"], 1), diag_src),
        ("ApexHoldoutObsDriverHardMedPct", _fmt_pct(oh_25["driver_hard_rate_median"], 1), diag_src),
        ("ApexHoldoutObsMajHardRacesN", f"{oh_25['majority_hard_races_n']}", diag_src),
        ("ApexHoldoutObsMajHardPct", _fmt_pct(oh_25["majority_hard_races_rate"], 1), diag_src),
        (
            "ApexRouteAFixedDbZeroOneHardPct",
            _fmt_pct(sa_dev29["global_m2_pava_db_0.10_mean"]["hard_usage_rate"], 1),
            diag_src,
        ),
        (
            "ApexRouteAFixedDbZeroOneGapMean",
            _fmt_num(sa_dev29["global_m2_pava_db_0.10_mean"]["gap_mean_laps"], 2),
            diag_src,
        ),
        (
            "ApexRouteALocalMTwoHardPct",
            _fmt_pct(sa_dev29["local_m2_emp_pava_mean"]["hard_usage_rate"], 1),
            diag_src,
        ),
        (
            "ApexRouteALocalMTwoGapMean",
            _fmt_num(sa_dev29["local_m2_emp_pava_mean"]["gap_mean_laps"], 2),
            diag_src,
        ),
        (
            "ApexRouteALocalMTwoStopMatchPct",
            _fmt_pct(sa_dev29["local_m2_emp_pava_mean"]["modal_stop_agreement_rate"], 1),
            diag_src,
        ),
        (
            "ApexRouteAMatchedExcludedEvent",
            sa_dev28["excluded_events"][0].replace("_", "\\_"),
            diag_src,
        ),
        (
            "ApexRouteAMatchedMTwoGapMean",
            _fmt_num(sa_dev28["arms"]["global_m2_emp_pava_mean"]["gap_mean_laps"], 2),
            diag_src,
        ),
        (
            "ApexRouteAMatchedMTwoStopMatchPct",
            _fmt_pct(sa_dev28["arms"]["global_m2_emp_pava_mean"]["modal_stop_agreement_rate"], 1),
            diag_src,
        ),
        (
            "ApexRouteABZeroTwoStopRecallPct",
            _fmt_pct(sa_dev28["arms"]["global_b0_emp_pava_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexRouteABZeroKappa",
            _fmt_num(sa_dev28["arms"]["global_b0_emp_pava_mean"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexRouteAMTwoEmpPavaKappa",
            _fmt_num(sa_dev29["global_m2_emp_pava_mean"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexRouteAMTwoTwoStopRecallPct",
            _fmt_pct(sa_dev29["global_m2_emp_pava_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexRouteAAssumedRawTwoStopRecallPct",
            _fmt_pct(sa_dev29["global_m2_v1_db_0.3_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutStratNaiveGapMed",
            _fmt_num(sa_25["global_naive_midpoint"]["gap_median_laps"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutStratNaiveGapMean",
            _fmt_num(sa_25["global_naive_midpoint"]["gap_mean_laps"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutStratNaiveMatchPct",
            _fmt_pct(sa_25["global_naive_midpoint"]["modal_stop_agreement_rate"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutStratRtwoUnitTwoStopRecallPct",
            _fmt_pct(sa_25["r2_unit_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutStratRtwoUnitKappa",
            _fmt_num(sa_25["r2_unit_mean"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutStratRtwoHtwoTwoStopRecallPct",
            _fmt_pct(sa_25["r2_h2_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutStratRtwoHtwoKappa",
            _fmt_num(sa_25["r2_h2_mean"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutStratBzeroUnitTwoStopRecallPct",
            _fmt_pct(sa_25["b0_unit_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutStratBzeroUnitKappa",
            _fmt_num(sa_25["b0_unit_mean"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutStratHfourEnsPNinetyTau",
            _fmt_num(sa_25h4["global_boot_r2_ens30_p90"]["mean_tau"], 4),
            diag_src,
        ),
        (
            "ApexHoldoutStratHfourEnsPNinetyMinTau",
            _fmt_num(sa_25h4["global_boot_r2_ens30_p90"]["min_tau"], 4),
            diag_src,
        ),
        (
            "ApexHoldoutStratHfourPitPNinetyTau",
            _fmt_num(sa_25h4["global_pit_shift_r2_h2_p90"]["mean_tau"], 4),
            diag_src,
        ),
        ("ApexStageTwoExFFourRacesN", f"{s2c_ex['n_races']}", diag_src),
        ("ApexStageTwoExFFourStintsN", f"{s2c_ex['n_stints']:,}", diag_src),
        ("ApexStageTwoExFFourRMSE", _fmt_num(s2c_ex["m2_route_a"]["rmse"], 3), diag_src),
        ("ApexStageTwoExFFourCRPS", _fmt_num(s2c_ex["m2_route_a"]["crps"], 3), diag_src),
        ("ApexStageTwoExFFourMTwoVOneRMSE", _fmt_num(s2c_ex["m2_v1"]["rmse"], 3), diag_src),
        ("ApexStageTwoExFFourBZeroRMSE", _fmt_num(s2c_ex["b0"]["rmse"], 3), diag_src),
        ("ApexHoldoutPrimaryHfiveRtwoHtwoMAE", _fmt_num(h25u["R2_h2"]["mae"], 3), diag_src),
        (
            "ApexHoldoutPrimaryHfiveRtwoHtwoWithinRMS",
            _fmt_num(h25u["R2_h2"]["variance_decomposition"]["within_rms"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoHtwoBetweenRMS",
            _fmt_num(h25u["R2_h2"]["variance_decomposition"]["between_rms"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitCleanMatchPct",
            _fmt_pct(sa_25_clean["r2_unit_mean"]["modal_stop_agreement_rate"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitCleanKappa",
            _fmt_num(sa_25_clean["r2_unit_mean"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexRouteAAssumedRawKappa",
            _fmt_num(sa_dev29["global_m2_v1_db_0.3_mean"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexRouteAFixedDbZeroOneStopMatchPct",
            _fmt_pct(sa_dev29["global_m2_pava_db_0.10_mean"]["modal_stop_agreement_rate"], 1),
            diag_src,
        ),
        (
            "ApexRouteALocalMTwoTwoStopRecallPct",
            _fmt_pct(sa_dev29["local_m2_emp_pava_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexRouteALocalMTwoKappa",
            _fmt_num(sa_dev29["local_m2_emp_pava_mean"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexRouteAMatchedBZeroStopMatchPct",
            _fmt_pct(sa_dev28["arms"]["global_b0_emp_pava_mean"]["modal_stop_agreement_rate"], 1),
            diag_src,
        ),
        (
            "ApexRouteAMatchedMTwoTwoStopRecallPct",
            _fmt_pct(sa_dev28["arms"]["global_m2_emp_pava_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexRouteAMatchedMTwoKappa",
            _fmt_num(sa_dev28["arms"]["global_m2_emp_pava_mean"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexRouteAPNinetyStopMatchPct",
            _fmt_pct(sa_dev29["global_m2_emp_pava_p90"]["modal_stop_agreement_rate"], 1),
            diag_src,
        ),
        (
            "ApexRouteAPNinetyKappa",
            _fmt_num(sa_dev29["global_m2_emp_pava_p90"]["confusion"]["cohens_kappa"], 2),
            diag_src,
        ),
        (
            "ApexRouteAAlwaysOneStopMatchPct",
            _fmt_pct(sa_dev29["always_1_stop"]["modal_stop_agreement_rate"], 1),
            diag_src,
        ),
        # Swapped-scale CRPS, overdispersion ratios, and PAVA cell-alteration diagnostics
        (
            "ApexHoldoutSwapRtwoMeanBzeroSigCRPS",
            _fmt_num(h25u_swap["r2_unit_mean_with_b0_sigma"]["crps"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutSwapRtwoMeanBzeroSigCovNinetyPct",
            _fmt_pct(h25u_swap["r2_unit_mean_with_b0_sigma"]["coverage_90"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutSwapBzeroMeanRtwoSigCRPS",
            _fmt_num(h25u_swap["b0_unit_mean_with_r2_unit_sigma"]["crps"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutSwapBzeroMeanRtwoSigCovNinetyPct",
            _fmt_pct(h25u_swap["b0_unit_mean_with_r2_unit_sigma"]["coverage_90"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitEnsRMS",
            _fmt_num(h25u_r2u["variance_decomposition"]["total_rms"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveBzeroUnitEnsRMS",
            _fmt_num(h25u_b0u["variance_decomposition"]["total_rms"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveRtwoUnitDispRatio",
            _fmt_speedup(h25u_r2u["variance_decomposition"]["sigma_to_rmse_ratio"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutPrimaryHfiveBzeroUnitDispRatio",
            _fmt_speedup(h25u_b0u["variance_decomposition"]["sigma_to_rmse_ratio"], 2),
            diag_src,
        ),
        ("ApexPavaTotalCells", f"{int(pava_aud['total_cells']):,}", diag_src),
        ("ApexPavaAlteredCells", f"{int(pava_aud['altered_cells']):,}", diag_src),
        ("ApexPavaEarlyTotalCells", f"{int(pava_aud['early_tau_le_5']['total_cells']):,}", diag_src),
        ("ApexPavaEarlyAlteredCells", f"{int(pava_aud['early_tau_le_5']['altered_cells']):,}", diag_src),
        ("ApexPavaAlteredPct", f"{pava_aud['altered_pct']:.1f}\\%", diag_src),
        ("ApexPavaEarlyAlteredPct", f"{pava_aud['early_tau_le_5']['altered_pct']:.1f}\\%", diag_src),
        ("ApexPavaLateAlteredPct", f"{pava_aud['later_tau_gt_5']['altered_pct']:.1f}\\%", diag_src),
        ("ApexPavaHardAlteredPct", f"{pava_roles['HARD']['altered_pct']:.1f}\\%", diag_src),
        ("ApexPavaHardMeanDeltaS", _fmt_signed_num(pava_roles["HARD"]["mean_delta_s"], 3), diag_src),
        (
            "ApexPavaHardEarlyMeanDeltaS",
            _fmt_signed_num(pava_roles["HARD"]["early_tau_le_5_mean_delta_s"], 3),
            diag_src,
        ),
        ("ApexPavaMediumAlteredPct", f"{pava_roles['MEDIUM']['altered_pct']:.1f}\\%", diag_src),
        ("ApexPavaMediumMeanDeltaS", _fmt_signed_num(pava_roles["MEDIUM"]["mean_delta_s"], 3), diag_src),
        ("ApexPavaSoftAlteredPct", f"{pava_roles['SOFT']['altered_pct']:.1f}\\%", diag_src),
        ("ApexPavaSoftMeanDeltaS", _fmt_signed_num(pava_roles["SOFT"]["mean_delta_s"], 3), diag_src),
        (
            "ApexPavaSoftEarlyMeanDeltaS",
            _fmt_signed_num(pava_roles["SOFT"]["early_tau_le_5_mean_delta_s"], 3),
            diag_src,
        ),
        # Export previously hardcoded prose metrics from verified saved JSONs
        ("ApexGOneBTwoHOneMAE", _fmt_num(g1_scores["B2"]["1"]["mae"], 3), "G1 review.json"),
        ("ApexGOneBTwoHTenRMSE", _fmt_num(g1_scores["B2"]["10"]["rmse"], 3), "G1 review.json"),
        ("ApexStageOneFWearMargin", _fmt_num(st1["min_rho_margin"], 6), st1_src),
        ("ApexStageOneBWearMargin", _fmt_num(st1b["min_rho_margin"], 6), st1b_src),
        (
            "ApexStageTwoFFiveWearMargin",
            _fmt_signed_sci_tex(s2_folds_map["F5"]["min_rho_margin_over_2x_floor"], 1),
            st2_src,
        ),
        (
            "ApexStageTwoFSixWearMargin",
            _fmt_signed_sci_tex(s2_folds_map["F6"]["min_rho_margin_over_2x_floor"], 1),
            st2_src,
        ),
        ("ApexStageTwoFFiveSevR", _fmt_num(s2_folds_map["F5"]["severity_slope_pearson_r"], 3), st2_src),
        (
            "ApexStageTwoFThreeVsMTwoVOnePct",
            _fmt_signed_pct(s2_folds_map["F3"]["h5_vs_m2_v1"]["rel_rmse_reduction"], 2),
            st2_src,
        ),
        (
            "ApexStageTwoRawVsMTwoVOneGapCI",
            (
                f"[{_fmt_signed_num(st2_pb_v1['gap_ci95_low'], 2)}, "
                f"{_fmt_signed_num(st2_pb_v1['gap_ci95_high'], 2)}]"
            ),
            st2_src,
        ),
        (
            "ApexHoldoutStratHtwoVsUnitGapDiff",
            _fmt_signed_num(h25_sp["paired_all"]["r2_h2_vs_r2_unit"]["gap_diff_mean_laps"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutStratHtwoVsUnitGapCI",
            (
                f"[{_fmt_signed_num(h25_sp['paired_all']['r2_h2_vs_r2_unit']['gap_diff_ci95_low'], 2)}, "
                f"{_fmt_signed_num(h25_sp['paired_all']['r2_h2_vs_r2_unit']['gap_diff_ci95_high'], 2)}]"
            ),
            h25_src,
        ),
        (
            "ApexHoldoutStratCsixHtwoMatchPct",
            _fmt_pct(h25_sc6["all_arms"]["r2_h2_mean"]["modal_stop_agreement_rate"], 1),
            h25_src,
        ),
        (
            "ApexHoldoutStratRtwoUnitTwoStopMatches",
            f"{int(sa_25['r2_unit_mean']['confusion']['c22'])}",
            diag_src,
        ),
        (
            "ApexHoldoutStratRtwoHtwoTwoStopMatches",
            f"{int(sa_25['r2_h2_mean']['confusion']['c22'])}",
            diag_src,
        ),
        (
            "ApexHoldoutStratPrimaryTwoStopN",
            f"{int(sa_25['r2_unit_mean']['confusion']['c21'] + sa_25['r2_unit_mean']['confusion']['c22'])}",
            diag_src,
        ),
        (
            "ApexRouteAMatchedBZeroGapMean",
            _fmt_num(sa_dev28["arms"]["global_b0_emp_pava_mean"]["gap_mean_laps"], 2),
            diag_src,
        ),
        ("ApexHoldoutPrimaryHfiveNStints", f"{int(h25_h5['R2_unit']['n_stints'])}", h25_src),
        (
            "ApexHoldoutStratBzeroUnitTwoStopMatches",
            f"{int(sa_25['b0_unit_mean']['confusion']['c22'])}",
            diag_src,
        ),
        (
            "ApexHoldoutStratBzeroHtwoTwoStopMatches",
            f"{int(h25_diag['b0_h2_two_stop_matches'])}",
            h25_src,
        ),
        (
            "ApexHoldoutStratHtwoVsBzeroHtwoGapDiff",
            _fmt_signed_num(h25_sp["paired_all"]["r2_h2_vs_b0_h2"]["gap_diff_mean_laps"], 2),
            h25_src,
        ),
        (
            "ApexHoldoutStratHtwoVsBzeroHtwoGapCI",
            (
                f"[{_fmt_signed_num(h25_sp['paired_all']['r2_h2_vs_b0_h2']['gap_diff_ci95_low'], 2)}, "
                f"{_fmt_signed_num(h25_sp['paired_all']['r2_h2_vs_b0_h2']['gap_diff_ci95_high'], 2)}]"
            ),
            h25_src,
        ),
        # Round-5 zero-fit audits: public commit anchor, dev CRPS,
        # 2025 CRPS/Cov90 CIs & PIT, ex-Lusail, flip cost
        ("ApexHoldoutPublicCommitShort", "d5a8deb", "git history rewrite anchor"),
        ("ApexDevMTwoVOneHFiveCRPS", _fmt_num(dev_m2["crps"], 3), diag_src),
        ("ApexDevMTwoVOneHFiveCovNinetyPct", _fmt_pct(dev_m2["coverage_90"], 2), diag_src),
        ("ApexDevMTwoVOneHFiveWidthNinety", _fmt_num(dev_m2["width_90"], 2), diag_src),
        ("ApexDevBZeroHFiveCRPS", _fmt_num(dev_b0["crps"], 3), diag_src),
        ("ApexDevBZeroHFiveCovNinetyPct", _fmt_pct(dev_b0["coverage_90"], 2), diag_src),
        ("ApexDevBZeroHFiveWidthNinety", _fmt_num(dev_b0["width_90"], 2), diag_src),
        ("ApexDevFrozenMemberNoiseMin", _fmt_num(dev_noise["min"], 3), diag_src),
        ("ApexDevFrozenMemberNoiseMax", _fmt_num(dev_noise["max"], 3), diag_src),
        ("ApexDevFrozenMemberNoiseRMS", _fmt_num(dev_noise["rms"], 3), diag_src),
        ("ApexDevFrozenFThreeOutlierLow", _fmt_num(dev_noise["f3_outlier_scales_s"][0], 3), diag_src),
        ("ApexDevFrozenFThreeOutlierHigh", _fmt_num(dev_noise["f3_outlier_scales_s"][1], 3), diag_src),
        ("ApexDevBZeroPooledNoise", _fmt_num(dev_noise["b0_pooled_noise_s"], 3), diag_src),
        (
            "ApexHoldoutHFiveCRPSDiffVsBZero",
            _fmt_signed_num(h25u_pair["r2_unit_minus_b0_unit_crps"]["diff_mean"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutHFiveCRPSDiffVsBZeroCI",
            (
                f"[{_fmt_signed_num(h25u_pair['r2_unit_minus_b0_unit_crps']['ci95_low'], 3)}, "
                f"{_fmt_signed_num(h25u_pair['r2_unit_minus_b0_unit_crps']['ci95_high'], 3)}]"
            ),
            diag_src,
        ),
        (
            "ApexHoldoutHFiveCRPSDiffHtwoVsUnit",
            _fmt_signed_num(h25u_pair["r2_h2_minus_r2_unit_crps"]["diff_mean"], 3),
            diag_src,
        ),
        (
            "ApexHoldoutHFiveCRPSDiffHtwoVsUnitCI",
            (
                f"[{_fmt_signed_num(h25u_pair['r2_h2_minus_r2_unit_crps']['ci95_low'], 3)}, "
                f"{_fmt_signed_num(h25u_pair['r2_h2_minus_r2_unit_crps']['ci95_high'], 3)}]"
            ),
            diag_src,
        ),
        (
            "ApexHoldoutHFiveCovNinetyDiffVsBZeroPP",
            _fmt_signed_num(h25u_pair["r2_unit_minus_b0_unit_cov90_pp"]["diff_mean"], 2),
            diag_src,
        ),
        (
            "ApexHoldoutHFiveCovNinetyDiffVsBZeroPPCI",
            (
                f"[{_fmt_signed_num(h25u_pair['r2_unit_minus_b0_unit_cov90_pp']['ci95_low'], 2)}, "
                f"{_fmt_signed_num(h25u_pair['r2_unit_minus_b0_unit_cov90_pp']['ci95_high'], 2)}]"
            ),
            diag_src,
        ),
        (
            "ApexHoldoutRtwoUnitPitTailPct",
            _fmt_pct(h25u_r2u["pit_calibration"]["tail_bin_share"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutRtwoUnitPitCentralPct",
            _fmt_pct(h25u_r2u["pit_calibration"]["central_40_share"], 1),
            diag_src,
        ),
        ("ApexHoldoutRtwoUnitPitKS", _fmt_num(h25u_r2u["pit_calibration"]["ks_stat_uniform"], 3), diag_src),
        (
            "ApexHoldoutRtwoHtwoPitTailPct",
            _fmt_pct(h25u_r2h["pit_calibration"]["tail_bin_share"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutRtwoHtwoPitCentralPct",
            _fmt_pct(h25u_r2h["pit_calibration"]["central_40_share"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutBzeroUnitPitTailPct",
            _fmt_pct(h25u_b0u["pit_calibration"]["tail_bin_share"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutBzeroUnitPitCentralPct",
            _fmt_pct(h25u_b0u["pit_calibration"]["central_40_share"], 1),
            diag_src,
        ),
        ("ApexHoldoutBzeroUnitPitKS", _fmt_num(h25u_b0u["pit_calibration"]["ks_stat_uniform"], 3), diag_src),
        (
            "ApexHoldoutStratExLusailTwoStopN",
            str(
                int(
                    sa_25_ex["r2_unit_mean"]["confusion"]["c21"]
                    + sa_25_ex["r2_unit_mean"]["confusion"]["c22"]
                )
            ),
            diag_src,
        ),
        (
            "ApexHoldoutStratExLusailRtwoUnitTwoStopMatches",
            f"{int(sa_25_ex['r2_unit_mean']['confusion']['c22'])}",
            diag_src,
        ),
        (
            "ApexHoldoutStratExLusailRtwoUnitTwoStopPct",
            _fmt_pct(sa_25_ex["r2_unit_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutStratExLusailRtwoHtwoTwoStopMatches",
            f"{int(sa_25_ex['r2_h2_mean']['confusion']['c22'])}",
            diag_src,
        ),
        (
            "ApexHoldoutStratExLusailRtwoHtwoTwoStopPct",
            _fmt_pct(sa_25_ex["r2_h2_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutStratExLusailBzeroUnitTwoStopMatches",
            f"{int(sa_25_ex['b0_unit_mean']['confusion']['c22'])}",
            diag_src,
        ),
        (
            "ApexHoldoutStratExLusailBzeroUnitTwoStopPct",
            _fmt_pct(sa_25_ex["b0_unit_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        (
            "ApexHoldoutStratExLusailBzeroHtwoTwoStopMatches",
            f"{int(sa_25_ex['b0_h2_mean']['confusion']['c22'])}",
            diag_src,
        ),
        (
            "ApexHoldoutStratExLusailBzeroHtwoTwoStopPct",
            _fmt_pct(sa_25_ex["b0_h2_mean"]["confusion"]["recall_2stop"], 1),
            diag_src,
        ),
        ("ApexHoldoutStratObjFlipCostMed", _fmt_num(sa_25_gaps["median_mean_cost_s"], 2), diag_src),
        ("ApexHoldoutStratObjFlipCostMin", _fmt_num(sa_25_gaps["min_mean_cost_s"], 2), diag_src),
        ("ApexHoldoutStratObjFlipCostMax", _fmt_num(sa_25_gaps["max_mean_cost_s"], 2), diag_src),
        ("ApexHoldoutStratObjRolloutStdMin", _fmt_num(sa_25_gaps["rollout_std_min_s"], 2), diag_src),
        ("ApexHoldoutStratObjRolloutStdMax", _fmt_num(sa_25_gaps["rollout_std_max_s"], 2), diag_src),
        ("ApexHoldoutStratObjMcSeMin", _fmt_num(sa_25_gaps["single_arm_mc_se_min_s"], 2), diag_src),
        ("ApexHoldoutStratObjMcSeMax", _fmt_num(sa_25_gaps["single_arm_mc_se_max_s"], 2), diag_src),
        ("ApexHoldoutStratAllGapSignFlipP", _fmt_num(sa_25_perm["primary_16_p_two_sided"], 3), diag_src),
        ("ApexHoldoutStratCleanGapSignFlipP", _fmt_num(sa_25_perm["clean_13_p_two_sided"], 3), diag_src),
        ("ApexFrozenEmpOffsetMH", _fmt_num(sa_cal["delta_b_medium_vs_hard_s"], 3), diag_src),
        ("ApexFrozenEmpOffsetSM", _fmt_num(sa_cal["delta_b_soft_vs_medium_s"], 3), diag_src),
        ("ApexFrozenEmpPairsHM", f"{int(sa_cal['n_pairs_hm'])}", diag_src),
        ("ApexFrozenEmpPairsMH", f"{int(sa_cal['n_pairs_mh'])}", diag_src),
        ("ApexFrozenEmpPairsMS", f"{int(sa_cal['n_pairs_ms'])}", diag_src),
        ("ApexFrozenEmpPairsSM", f"{int(sa_cal['n_pairs_sm'])}", diag_src),
        ("ApexFrozenClippedCircuitsN", f"{len(sa_cal['clipped_floor_0p4_circuits'])}", diag_src),
        ("ApexFrozenTotalCircuitsN", f"{int(sa_cal['n_circuits_total'])}", diag_src),
        ("ApexFrozenPrimaryClippedN", f"{len(sa_cal['primary_2025_clipped_circuits'])}", diag_src),
        ("ApexStageTwoHighLRCrossEvents", f"{int(sa_cross['events_with_all_5_crossover'])}", diag_src),
        ("ApexStageTwoHighLREventTablesN", f"{int(sa_cross['n_event_tables'])}", diag_src),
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
    diag = metrics["posthoc_diagnostics"]
    s2c = diag["stage2_circuit_bootstrap"]
    s2c_ex = s2c["ex_f4"]
    s2c_pool = s2c["pooled_6fold"]
    dev_u = diag["dev_m2_v1_h5_uncertainty"]
    dev_m2 = dev_u["models"]["M2_v1"]
    dev_b0 = dev_u["models"]["B0"]
    h25u_all = diag["holdout_2025_uncertainty"]
    h25u = h25u_all["models"]
    h25u_pair = h25u_all["paired_probabilistic_ci"]
    oh_dev = diag["observed_hard_usage"]["dev_primary_29"]
    sa = diag["strategy_audits"]
    sa_dev29 = sa["dev_primary_29"]
    sa_dev28 = sa["dev_matched_28"]["arms"]
    sa_25_16 = sa["holdout_2025_primary_16"]
    sa_25_15 = sa["holdout_2025_primary_ex_lusail_15"]
    sa_25_13 = sa["holdout_2025_clean_13"]
    sa_25_3 = sa["holdout_2025_c6_3"]

    g1_rows: list[str] = []
    for model in ("B0", "B1", "B2", "B3"):
        for idx, horizon in enumerate((1, 3, 5, 10)):
            r = scores[model][str(horizon)]
            label = model if idx == 0 else ""
            g1_rows.append(
                f"    {label} & {horizon} & {r['rmse']:.3f} & {r['mae']:.3f} & "
                f"{r['crps']:.3f} & {r['coverage_50']:.3f} & {r['coverage_90']:.3f} \\\\"
            )
        g1_rows.append("    \\midrule")
    g1_rows.append(
        f"    \\texttt{{M2}} (pooled 6-fold) & 5 & {dev_m2['rmse']:.3f} & {dev_m2['mae']:.3f} & "
        f"{dev_m2['crps']:.3f} & {dev_m2['coverage_50']:.3f} & {dev_m2['coverage_90']:.3f} \\\\"
    )

    def _ra_row(title: str, row: Mapping[str, Any], cm: Mapping[str, Any] | None) -> str:
        hard_str = "--" if row["hard_usage_rate"] is None else f"{row['hard_usage_rate'] * 100.0:.1f}"
        rec2_str = "--" if cm is None else f"{cm['recall_2stop'] * 100.0:.1f}"
        kap_str = "--" if cm is None else _fmt_num(cm["cohens_kappa"], 2)
        return (
            f"    {title} & {row['n_events']} & {hard_str} & {row['gap_median_laps']:.2f} & "
            f"{row['gap_mean_laps']:.2f} & {row['modal_stop_agreement_rate'] * 100.0:.1f} & "
            f"{rec2_str} & {kap_str} \\\\"
        )

    ra_rows = [
        _ra_row(
            "Global M2 (assumed $\\Delta b = 0.3\\,\\mathrm{s}$, raw)",
            arms["global_m2_v1_db_0.3_mean"],
            sa_dev29["global_m2_v1_db_0.3_mean"]["confusion"],
        ),
        _ra_row(
            "Global M2 (assumed $\\Delta b = 0.3\\,\\mathrm{s}$ + PAVA)",
            arms["global_m2_pava_db_0.30_mean"],
            sa_dev29["global_m2_pava_db_0.30_mean"]["confusion"],
        ),
        _ra_row(
            "Global M2 ($\\Delta b = 0.10\\,\\mathrm{s}$ + PAVA)",
            sa_dev29["global_m2_pava_db_0.10_mean"],
            sa_dev29["global_m2_pava_db_0.10_mean"]["confusion"],
        ),
        _ra_row(
            "Global M2 (emp.\\ offsets, raw)",
            arms["global_m2_emp_unproj_mean"],
            sa_dev29["global_m2_emp_unproj_mean"]["confusion"],
        ),
        _ra_row(
            "Global M2 (emp.\\ offsets + PAVA, mean)",
            arms["global_m2_emp_pava_mean"],
            sa_dev29["global_m2_emp_pava_mean"]["confusion"],
        ),
        _ra_row(
            "Global M2 (emp.\\ offsets + PAVA, p90)",
            arms["global_m2_emp_pava_p90"],
            sa_dev29["global_m2_emp_pava_p90"]["confusion"],
        ),
        _ra_row(
            "Local window M2 (emp.\\ + PAVA, mean)",
            sa_dev29["local_m2_emp_pava_mean"],
            sa_dev29["local_m2_emp_pava_mean"]["confusion"],
        ),
        _ra_row(
            "Global naive midpoint heuristic",
            arms["global_naive_midpoint"],
            sa_dev29["always_1_stop"]["confusion"],
        ),
        "    \\midrule",
        _ra_row(
            "Global M2 (emp.\\ + PAVA, matched)",
            sa_dev28["global_m2_emp_pava_mean"],
            sa_dev28["global_m2_emp_pava_mean"]["confusion"],
        ),
        _ra_row(
            "Global B0 (emp.\\ + PAVA, matched)",
            arms["global_b0_emp_pava_mean"],
            sa_dev28["global_b0_emp_pava_mean"]["confusion"],
        ),
        "    \\midrule",
        _ra_row("2024 matched M2 (no severity)", h2["global_m2_emp_pava_mean"], None),
        _ra_row("2024 matched M2 (2023 severity)", h2["global_m2_h2_sev_emp_pava_mean"], None),
    ]

    cm_dev29 = sa_dev29["global_m2_emp_pava_mean"]["confusion"]
    dev29_n = int(cm_dev29["c11"] + cm_dev29["c12"] + cm_dev29["c21"] + cm_dev29["c22"])
    dev29_actual_1s = int(cm_dev29["c11"] + cm_dev29["c12"])
    dev29_actual_2s = int(cm_dev29["c21"] + cm_dev29["c22"])
    dev28_n = int(ra["primary_b0_paired_events"])
    h2_2024_n = int(h2["global_m2_emp_pava_mean"]["n_events"])
    h2_2024_rec = sa["dev_h2_2024_primary_two_stop_recall"]

    parts = [
        "% Auto-generated by scripts/export_paper_artifacts.py. Do not edit by hand.",
        "",
        "\\newcommand{\\ApexTableGOneMid}{%",
        "\\begin{table}[htbp]",
        "  \\centering",
        (
            "  \\caption{Cross-validation baseline benchmark across six circuit-grouped folds "
            "($\\phi_{\\mathrm{mid}} = 0.06$, 40 dry events, 2023--2024); bottom reference row "
            f"appends the matched pooled $H=5$ \\texttt{{M2}} evaluation (W90 {dev_m2['width_90']:.2f}"
            f"\\,s vs.\\ \\texttt{{B0}} {dev_b0['width_90']:.2f}\\,s; artifact mapping in "
            "\\path{docs/publication.md}).}"
        ),
        "  \\label{tab:g1_mid}",
        "  \\small",
        "  \\begin{tabular}{lrrrrrr}",
        "    \\toprule",
        "    Model & $H$ & RMSE (s) & MAE (s) & CRPS (s) & Cov-50 & Cov-90 \\\\",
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
            f"  \\caption{{Zero-training global and local-window strategy evaluation "
            f"({ra['n_rollouts']} rollouts, seed {ra['seed']}) on "
            f"clean primary dry development races ($N={dev29_n}$: {dev29_actual_1s} actual 1-stop, "
            f"{dev29_actual_2s} actual 2-stop; observed "
            f"teams use \\texttt{{HARD}} in {oh_dev['majority_hard_races_n']}/{dev29_n} = "
            f"{oh_dev['majority_hard_races_rate'] * 100.0:.1f}\\% majority-\\texttt{{HARD}} races, driver "
            f"mean {oh_dev['driver_hard_rate_mean'] * 100.0:.1f}\\%, median "
            f"{oh_dev['driver_hard_rate_median'] * 100.0:.1f}\\%) and 2024 matched known-circuit "
            "empirical-severity scaling (2023 wear slopes applied on development base models, offsets, "
            "heat, and pit-loss inputs; contrast with strictly 2023-trained Table~\\ref{tab:stage1b_h2}). "
            "The local arm is an "
            "observed-stop-conditioned sensitivity check. It centers windows on observed stops, builds "
            "two-stop windows differently for observed one- and two-stop outcomes, and uses 4-lap "
            f"spacing for two stops (global: 5 laps). Matched $N={dev28_n}$ rows exclude "
            "\\texttt{2024\\_melbourne} where \\texttt{B0} lacks a nominated-compound slope. Two-stop recall "
            "(2S Rec.) and Cohen's $\\kappa_{\\mathrm{C}}$ use $\\{1,2\\}$-stop primary cohorts. "
            f"The $N={h2_2024_n}$ matched 2024 rows include two secondary 3-stop races (-- denotes a mixed "
            "denominator). Primary 2024 2-stop recall rises from "
            f"{h2_2024_rec['base_two_stop_recall'] * 100.0:.1f}\\% to "
            f"{h2_2024_rec['h2_two_stop_recall'] * 100.0:.1f}\\% with severity scaling.}}"
        ),
        "  \\label{tab:route_a_strategy}",
        "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{1.5pt}",
        "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrr}",
        "    \\toprule",
        (
            "    Arm & $N$ & HARD (\\%) & Med.\\ gap & Mean gap & Match (\\%) & "
            "2S Rec.\\ (\\%) & $\\kappa_{\\mathrm{C}}$ \\\\"
        ),
        "    \\midrule",
        *ra_rows,
        "    \\bottomrule",
        "  \\end{tabular*}",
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
            "\\begin{table}[htbp]",
            "  \\centering",
            (
                "  \\caption{Hierarchical \\texttt{M2} pilot (outer fold "
                "\\texttt{F4}, $\\phi_{\\mathrm{mid}}=0.06$, 7 races, 262 stints) vs.\\ frozen "
                "\\texttt{M2} and \\texttt{B0} (2,000 paired race-then-stint draws).}"
            ),
            "  \\label{tab:stage1_f4}",
            "  \\small",
            "  \\setlength{\\tabcolsep}{3.5pt}",
            "  \\begin{tabular}{rrrrrlrr}",
            "    \\toprule",
            (
                "    $H$ & $n$ & Hier.\\ M2 (s) & CRPS (s) & M2 (s) & "
                "vs.\\ M2 Red.\\ (95\\% CI) & B0 (s) & vs.\\ B0 \\\\"
            ),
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
            "\\begin{table}[htbp]",
            "  \\centering",
            (
                "  \\caption{Prior-season severity transfer (2023$\\rightarrow$2024) of hierarchical "
                "\\texttt{M2} (trained purely on 2023, evaluated on 17 matched 2024 known circuits at "
                "$\\phi_{\\mathrm{mid}}=0.06$): learned 2023 circuit severity $\\alpha_j$ vs.\\ "
                "forced unit $\\alpha=1$ (L-CRPS and U-CRPS denote learned vs.\\ unit CRPS).}"
            ),
            "  \\label{tab:stage1b_h2}",
            "  \\small",
            "  \\setlength{\\tabcolsep}{3.5pt}",
            "  \\begin{tabular}{rrrrrrl}",
            "    \\toprule",
            (
                "    $H$ & $n$ & Learned (s) & Unit $\\alpha=1$ (s) & L-CRPS (s) & "
                "U-CRPS (s) & Paired Red.\\ (95\\% CI) \\\\"
            ),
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
    ex_m2_ci = s2c_ex["vs_M2_v1"]["circuit_then_stint"]
    ex_b0_ci = s2c_ex["vs_B0"]["circuit_then_stint"]
    pl_m2_ci = s2c_pool["vs_M2_v1"]["circuit_then_stint"]
    pl_b0_ci = s2c_pool["vs_B0"]["circuit_then_stint"]

    st2_rows: list[str] = [
        (
            f"    \\textbf{{ex-F4 ($H=5$, 19 circ.)*}} & {s2c_ex['n_forecasts']:,} & "
            f"{s2c_ex['m2_route_a']['rmse']:.3f} & {s2c_ex['m2_route_a']['crps']:.3f} & "
            f"{s2c_ex['m2_v1']['rmse']:.3f} & "
            f"{_fmt_signed_pct(s2c_ex['vs_M2_v1']['rel_rmse_reduction'], 2)} "
            f"[{_fmt_signed_pct(ex_m2_ci['ci95_low'], 2)}, {_fmt_signed_pct(ex_m2_ci['ci95_high'], 2)}] & "
            f"{s2c_ex['b0']['rmse']:.3f} & "
            f"{_fmt_signed_pct(s2c_ex['vs_B0']['rel_rmse_reduction'], 2)} "
            f"[{_fmt_signed_pct(ex_b0_ci['ci95_low'], 2)}, {_fmt_signed_pct(ex_b0_ci['ci95_high'], 2)}] \\\\"
        ),
        "    \\midrule",
    ]
    for h_str in ("1", "3", "5", "10"):
        row = st2["horizons"][h_str]
        m = row["M2_route_a"]
        rm2 = row["references"]["M2_v1"]
        rb0 = row["references"]["B0"]
        h_lbl = f"Pooled ($H={h_str}$, 23 circ.)" if h_str == "5" else f"Pooled ($H={h_str}$)"
        st2_rows.append(
            f"    {h_lbl} & {row['n_forecasts']:,} & {m['rmse']:.3f} & {m['crps']:.3f} & "
            f"{rm2['rmse']:.3f} & {_fmt_signed_pct(rm2['rel_rmse_reduction'], 2)} "
            f"[{_fmt_signed_pct(rm2['ci95_low'], 2)}, {_fmt_signed_pct(rm2['ci95_high'], 2)}] & "
            f"{rb0['rmse']:.3f} & {_fmt_signed_pct(rb0['rel_rmse_reduction'], 2)} "
            f"[{_fmt_signed_pct(rb0['ci95_low'], 2)}, {_fmt_signed_pct(rb0['ci95_high'], 2)}] \\\\"
        )
        if h_str == "5":
            st2_rows.append(
                "    \\quad\\textit{Circuit-clustered CI*} & "
                f"{s2c_pool['n_forecasts']:,} & -- & -- & -- & "
                f"\\textit{{{_fmt_signed_pct(s2c_pool['vs_M2_v1']['rel_rmse_reduction'], 2)} "
                f"[{_fmt_signed_pct(pl_m2_ci['ci95_low'], 2)}, "
                f"{_fmt_signed_pct(pl_m2_ci['ci95_high'], 2)}]}} & -- & "
                f"\\textit{{{_fmt_signed_pct(s2c_pool['vs_B0']['rel_rmse_reduction'], 2)} "
                f"[{_fmt_signed_pct(pl_b0_ci['ci95_low'], 2)}, "
                f"{_fmt_signed_pct(pl_b0_ci['ci95_high'], 2)}]}} \\\\"
            )

    fold_rows: list[str] = []
    for row in st2["per_fold"]:
        lr_str = _fmt_sci_tex(float(row["learning_rate"]), sig_digits=2)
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
            "\\begin{table}[htbp]",
            "  \\centering",
            (
                "  \\caption{Six-fold circuit-grouped cross-validation forecast evaluation of "
                "hierarchical \\texttt{M2} (\\texttt{F1}--\\texttt{F6}, $\\phi_{\\mathrm{mid}}=0.06$, "
                "40 dry events, 23 circuits) vs.\\ frozen \\texttt{M2} and \\texttt{B0}. "
                "Top post-hoc \\texttt{ex-F4} summary row reports the five newly added folds "
                "(\\texttt{ex-F4}: \\texttt{F1},\\texttt{F2},\\texttt{F3},\\texttt{F5},\\texttt{F6}, "
                "19 circuits, 33 races) excluding pilot fold \\texttt{F4}. Starred rows (*) report "
                "two-stage circuit-then-stint 95\\% bootstrap CIs (2,000 draws); unstarred pooled "
                "six-fold rows report 2,000 paired "
                "race-then-stint draws (circuit-clustered pooled $H=5$ CIs: "
                f"{_fmt_signed_pct(s2c_pool['vs_M2_v1']['rel_rmse_reduction'], 2)} "
                f"[{_fmt_signed_pct(pl_m2_ci['ci95_low'], 2)}, "
                f"{_fmt_signed_pct(pl_m2_ci['ci95_high'], 2)}] vs.\\ \\texttt{{M2}}, "
                f"{_fmt_signed_pct(s2c_pool['vs_B0']['rel_rmse_reduction'], 2)} "
                f"[{_fmt_signed_pct(pl_b0_ci['ci95_low'], 2)}, "
                f"{_fmt_signed_pct(pl_b0_ci['ci95_high'], 2)}] vs.\\ \\texttt{{B0}}).}}"
            ),
            "  \\label{tab:stage2_pooled_forecasts}",
            "  \\scriptsize",
            "  \\setlength{\\tabcolsep}{1.3pt}",
            "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrlrl}",
            "    \\toprule",
            (
                "    Cohort / $H$ & $n$ & Hier.\\ M2 & CRPS & M2 & "
                "vs.\\ M2 (95\\% CI) & B0 & vs.\\ B0 (95\\% CI) \\\\"
            ),
            "    \\midrule",
            *st2_rows,
            "    \\bottomrule",
            "  \\end{tabular*}",
            "\\end{table}%",
            "}",
            "",
            "\\newcommand{\\ApexTableStageTwoFoldAudit}{%",
            "\\begin{table}[htbp]",
            "  \\centering",
            (
                "  \\caption{Per-fold hierarchical \\texttt{M2} circuit-grouped cross-validation audit "
                "across \\texttt{F1}--\\texttt{F6} (pooled six-fold CV; artifact mapping in "
                "\\path{docs/publication.md}). Folds selecting high learning rate ($0.1$) pass "
                "$H=5$ parity and \\texttt{HARD} usage yet fail three physical admissibility checks "
                "(Adm.).}"
            ),
            "  \\label{tab:stage2_folds}",
            "  \\footnotesize",
            "  \\setlength{\\tabcolsep}{3.2pt}",
            "  \\begin{tabular}{llrrrrrrrr}",
            "    \\toprule",
            (
                "    Fold & LR & Adm. & Coll. & Sev.\\ $r$ & $H=5$ (s) & vs.\\ M2 & vs.\\ B0 & "
                "HARD & Rank $\\tau_K$ \\\\"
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
            f"{_fmt_speedup(r['speedup_warm_vs_numpy'])} & "
            f"{_fmt_speedup(r['speedup_end_to_end_vs_numpy'])} \\\\"
        )

    h25 = metrics["holdout_2025"]
    h25_fc = h25["forecasts_primary"]
    h25_nonc6 = h25["forecasts_non_c6_events"]
    h25_nc = h25["forecasts_nonconsecutive"]
    h25_c6 = h25["forecasts_c6_only"]

    def _fmt_paired_ci(paired_dict: Mapping[str, Any], *, suppress_small_n_ci: bool = False) -> str:
        red = _fmt_signed_pct(paired_dict["rel_rmse_reduction"], 2)
        n_races = paired_dict.get("n_races")
        if paired_dict.get("ci_status") == "bootstrap_95" and not (
            suppress_small_n_ci and n_races is not None and int(n_races) < 3
        ):
            lo = _fmt_signed_pct(paired_dict["ci95_low"], 2)
            hi = _fmt_signed_pct(paired_dict["ci95_high"], 2)
            return f"{red} [{lo}, {hi}]"
        if n_races is not None and int(n_races) == 2:
            return f"{red} [n/a, 2 races]"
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
        f"    Nonconsec.\\ C1--C5 (2 ev.) & 5 & {nc_h5['R2_unit']['n_forecasts']:,} & "
        f"{nc_h5['R2_unit']['rmse']:.3f} & {nc_h5['R2_h2']['rmse']:.3f} & "
        f"{nc_h5['B0_unit']['rmse']:.3f} & {_fmt_paired_ci(nc_pr5, suppress_small_n_ci=True)} \\\\"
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

    h25_elig = h25["eligibility_summary"]
    n_elig_dry = int(h25_elig["n_eligible_dry"])
    n_conf = int(h25_elig["n_configured"])
    n_c6_elig = len(h25_elig["eligible_c6_events"])
    cm_25_16 = sa_25_16["r2_unit_mean"]["confusion"]
    n25_16 = int(sa_25_16["r2_unit_mean"]["n_events"])
    act25_1s = int(cm_25_16["c11"] + cm_25_16["c12"])
    act25_2s = int(cm_25_16["c21"] + cm_25_16["c22"])
    n25_clean = int(sa_25_13["r2_unit_mean"]["n_events"])
    n25_c6 = int(sa_25_3["r2_unit_mean"]["n_events"])
    n25_ex = int(sa_25_15["r2_unit_mean"]["n_events"])
    ex_2s = int(sa_25_15["r2_unit_mean"]["confusion"]["c21"] + sa_25_15["r2_unit_mean"]["confusion"]["c22"])
    n_h25_rollouts = int(sa["holdout_2025_r2_h2_mean_vs_p90_gaps"]["n_rollouts"])

    h25_st_rows: list[str] = []
    strat_groups = [
        (f"Primary ($N={n25_16}$)", h25["strategy_primary"]["all_arms"], sa_25_16),
        (f"Clean 1/2-stop ($N={n25_clean}$)", h25["strategy_primary"]["primary_clean_arms"], sa_25_13),
        (f"C6$\\rightarrow$C5 sens.\\ ($N={n25_c6}$)", h25["strategy_c6"]["all_arms"], sa_25_3),
    ]
    arm_labels = (
        ("r2_unit_mean", "\\texttt{M2-unit} (mean)"),
        ("r2_h2_mean", "\\texttt{M2-scaled} (mean)"),
        ("b0_unit_mean", "\\texttt{B0-unit} (mean)"),
        ("b0_h2_mean", "\\texttt{B0-scaled} (mean)"),
        ("global_naive_midpoint", "Naive midpoint"),
    )
    for g_idx, (cohort_label, arm_map, audit_map) in enumerate(strat_groups):
        for a_idx, (arm_key, arm_label) in enumerate(arm_labels):
            row = arm_map[arm_key]
            cm = audit_map[arm_key]["confusion"]
            lbl = cohort_label if a_idx == 0 else ""
            hard_s = "--" if row["hard_usage_rate"] is None else f"{row['hard_usage_rate'] * 100.0:.1f}"
            h25_st_rows.append(
                f"    {lbl} & {arm_label} & {hard_s} & {row['gap_median_laps']:.2f} & "
                f"{row['gap_mean_laps']:.2f} & {row['modal_stop_agreement_rate'] * 100.0:.1f} & "
                f"{cm['recall_2stop'] * 100.0:.1f} & {_fmt_num(cm['cohens_kappa'], 2)} \\\\"
            )
        if g_idx + 1 < len(strat_groups):
            h25_st_rows.append("    \\midrule")

    ex_r2u_rec = sa_25_15["r2_unit_mean"]["confusion"]["recall_2stop"] * 100.0
    ex_r2h_rec = sa_25_15["r2_h2_mean"]["confusion"]["recall_2stop"] * 100.0
    ex_b0u_rec = sa_25_15["b0_unit_mean"]["confusion"]["recall_2stop"] * 100.0
    ex_b0h_rec = sa_25_15["b0_h2_mean"]["confusion"]["recall_2stop"] * 100.0
    h25_pre_short = h25["pre_holdout_git_commit"][:8]
    parts.extend(
        [
            "\\newcommand{\\ApexTableBenchmarkTSixteen}{%",
            "\\begin{table}[htbp]",
            "  \\centering",
            (
                "  \\caption{Hardware simulator throughput benchmark (Windows \\texttt{cpu:0} vs.\\ "
                f"WSL2 \\texttt{{cuda:0}} RTX 5060 float64, JAX \\texttt{{{t16_ver['jax']}}} vs.\\ "
                f"NumPy \\texttt{{{t16_ver['numpy']}}}) on 30-member frozen \\texttt{{M2}} tables "
                f"(\\texttt{{2024\\_bahrain}}, $L={t16g['race_length']}$, {t16g['n_rollouts']} CRN rollouts, "
                f"{t16g['warm_runs']} warm runs synced via \\path{{jax.block_until_ready}}; max "
                "JAX--NumPy discrepancy $0.00\\,\\mathrm{s}$). Comp.\\ denotes JIT compile time; "
                "warm/E2E speedups compare against NumPy within each OS environment (same laptop hardware); "
                "*Trans.\\ (ms) is unvalidated due to host-buffer reuse in the D2H loop (E2E is timed "
                "independently via \\texttt{simulate()}). Remote datacenter GPUs remain \\texttt{NOT RUN}.}"
            ),
            "  \\label{tab:t16_benchmark}",
            "  \\scriptsize",
            "  \\setlength{\\tabcolsep}{2.0pt}",
            "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrrr}",
            "    \\toprule",
            (
                "    Workload & Strat. & Comp.\\ (s) & Warm (ms) & Trans.\\ (ms)* & "
                "E2E (ms) & NumPy (s) & Warm Sp. & E2E Sp. \\\\"
            ),
            "    \\midrule",
            _t16_tex_row("Global (CPU)", t16g, 2),
            _t16_tex_row("Local window (CPU)", t16l, 2),
            "    \\midrule",
            _t16_tex_row("Global (RTX 5060)", t16gg, 3),
            _t16_tex_row("Local window (RTX 5060)", t16gl, 3),
            "    \\bottomrule",
            "  \\end{tabular*}",
            "\\end{table}%",
            "}",
            "",
            "\\newcommand{\\ApexTableHoldoutTwentyFive}{%",
            "\\begin{table}[t]",
            "  \\centering",
            (
                "  \\caption{One-shot 2025 temporal holdout (pre-holdout commit "
                f"\\texttt{{{h25_pre_short}}}, {n_elig_dry} eligible dry events of {n_conf}). "
                "Top: conditional rolling forecasts (RMSE in s); primary C1--C5 excludes C6 stints "
                f"across all {n_elig_dry} dry events, while non-C6 events exclude the {n_c6_elig} "
                "C6-nominated races (2-race subsets omit invalid bootstrap CIs). "
                "Bottom: retrospective single-car strategy evaluation "
                f"({n_h25_rollouts} rollouts); primary strategy excludes the {n_c6_elig} "
                f"C6-nominated events ($N={n25_16}$: {act25_1s} actual 1-stop, "
                f"{act25_2s} actual 2-stop), and C6$\\rightarrow$C5 strategy excludes "
                "\\texttt{2025\\_montreal} for unsupported "
                f"2023--2024 pit loss ($N={n25_c6}$). Actual stop count and first-stop lap take "
                "the modal count and rounded median first stop of clean green 1/2-stop finishers "
                f"(falling back to all finishers with stops when $<3$ clean finishers exist); "
                f"the clean subset ($N={n25_clean}$) requires supported pit loss, median stops in "
                "$[1,2]$, and $\\ge 5$ clean 1/2-stop finishers. "
                "2S Rec.\\ and $\\kappa_{\\mathrm{C}}$ report 2-stop recall and "
                "Cohen's $\\kappa_{\\mathrm{C}}$ against modal actual stops. Because the candidate "
                "grid omits event-specific tyre-set caps (25-lap max at \\texttt{2025\\_lusail}) "
                f"and mandatory 2-stop rules (\\texttt{{2025\\_monaco}}), ex-Lusail ($N={n25_ex}$, "
                f"{ex_2s} regular 2-stop races) 2S recall is {ex_r2u_rec:.1f}\\% "
                f"(\\texttt{{M2-unit}}), {ex_r2h_rec:.1f}\\% (\\texttt{{M2-scaled}}), "
                f"{ex_b0u_rec:.1f}\\% (\\texttt{{B0-unit}}), and "
                f"{ex_b0h_rec:.1f}\\% (\\texttt{{B0-scaled}}).}}"
            ),
            "  \\label{tab:holdout_2025}",
            "  \\scriptsize",
            (
                "  \\vspace{2pt}\\noindent{\\scriptsize\\textbf{(a) Conditional rolling forecasts "
                "(RMSE, s)}}\\par\\vspace{2pt}"
            ),
            "  \\setlength{\\tabcolsep}{1.5pt}",
            "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrl}",
            "    \\toprule",
            (
                "    Stratum & $H$ & $n$ & \\texttt{M2-unit} & \\texttt{M2-scaled} & "
                "\\texttt{B0-unit} & \\texttt{M2-unit} vs.\\ \\texttt{B0-unit} (95\\% CI) \\\\"
            ),
            "    \\midrule",
            *h25_fc_rows,
            "    \\bottomrule",
            "  \\end{tabular*}",
            (
                f"  \\vspace{{6pt}}\\noindent{{\\scriptsize\\textbf{{(b) Retrospective single-car "
                f"strategy ({n_h25_rollouts} rollouts)}}}}\\par\\vspace{{2pt}}"
            ),
            "  \\scriptsize",
            "  \\setlength{\\tabcolsep}{1.6pt}",
            "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrr}",
            "    \\toprule",
            (
                "    Strategy cohort ($N$) & Arm & HARD (\\%) & Med.\\ gap & "
                "Mean gap & Match (\\%) & 2S Rec.\\ (\\%) & $\\kappa_{\\mathrm{C}}$ \\\\"
            ),
            "    \\midrule",
            *h25_st_rows,
            "    \\bottomrule",
            "  \\end{tabular*}",
            "\\end{table}%",
            "}",
            "",
        ]
    )

    def _unc_row(
        label: str,
        rmse_v: float,
        mae_v: float,
        dist: Mapping[str, Any],
        ens_rms_s: float,
        within_rms_s: float | None,
        betw_rms_s: float | None,
    ) -> str:
        w_str = f"{within_rms_s:.3f}" if within_rms_s is not None else "--"
        b_str = f"{betw_rms_s:.3f}" if betw_rms_s is not None else "--"
        return (
            f"    {label} & {rmse_v:.3f} & {mae_v:.3f} & {dist['crps']:.3f} & {dist['width_90']:.2f} & "
            f"{dist['coverage_90'] * 100.0:.2f} & {dist['cov_90_abs_err'] * 100.0:.2f} & "
            f"{ens_rms_s:.3f} & {w_str} & {b_str} \\\\"
        )

    r2u = h25u["R2_unit"]
    r2h = h25u["R2_h2"]
    b0u = h25u["B0_unit"]
    swap = diag["holdout_2025_uncertainty"]["swapped_scale_sensitivity"]
    sw_r2b0 = swap["r2_unit_mean_with_b0_sigma"]
    sw_b0r2 = swap["b0_unit_mean_with_r2_unit_sigma"]
    unc_rows = [
        _unc_row(
            "\\texttt{M2-unit} (Mixture)",
            r2u["rmse"],
            r2u["mae"],
            r2u["mixture"],
            r2u["variance_decomposition"]["total_rms"],
            r2u["variance_decomposition"]["within_rms"],
            r2u["variance_decomposition"]["between_rms"],
        ),
        _unc_row(
            "\\texttt{M2-unit} (Matched Gauss.)",
            r2u["rmse"],
            r2u["mae"],
            r2u["gaussian"],
            r2u["variance_decomposition"]["total_rms"],
            r2u["variance_decomposition"]["within_rms"],
            r2u["variance_decomposition"]["between_rms"],
        ),
        _unc_row(
            "\\texttt{M2-scaled} (Mixture)",
            r2h["rmse"],
            r2h["mae"],
            r2h["mixture"],
            r2h["variance_decomposition"]["total_rms"],
            r2h["variance_decomposition"]["within_rms"],
            r2h["variance_decomposition"]["between_rms"],
        ),
        _unc_row(
            "\\texttt{M2-scaled} (Matched Gauss.)",
            r2h["rmse"],
            r2h["mae"],
            r2h["gaussian"],
            r2h["variance_decomposition"]["total_rms"],
            r2h["variance_decomposition"]["within_rms"],
            r2h["variance_decomposition"]["between_rms"],
        ),
        _unc_row(
            "\\texttt{B0-unit} (Single Gauss.)",
            b0u["rmse"],
            b0u["mae"],
            b0u["mixture"],
            b0u["variance_decomposition"]["total_rms"],
            b0u["variance_decomposition"]["within_rms"],
            b0u["variance_decomposition"]["between_rms"],
        ),
        "    \\midrule",
        _unc_row(
            "\\texttt{M2-unit} mean + \\texttt{B0} $\\sigma$",
            sw_r2b0["rmse"],
            sw_r2b0["mae"],
            sw_r2b0,
            sw_r2b0["sigma_rms"],
            None,
            None,
        ),
        _unc_row(
            "\\texttt{B0-unit} mean + \\texttt{M2} $\\sigma$",
            sw_b0r2["rmse"],
            sw_b0r2["mae"],
            sw_b0r2,
            sw_b0r2["sigma_rms"],
            None,
            None,
        ),
    ]

    def _cm_row(cohort: str, arm_lbl: str, entry: Mapping[str, Any]) -> str:
        cm = entry["confusion"]
        return (
            f"    {cohort} & {arm_lbl} & {cm['c11']} & {cm['c12']} & {cm['c21']} & {cm['c22']} & "
            f"{cm['match_rate'] * 100.0:.1f} & {cm['recall_2stop'] * 100.0:.1f} & "
            f"{cm['balanced_accuracy'] * 100.0:.1f} & {_fmt_num(cm['cohens_kappa'], 2)} \\\\"
        )

    cm_rows = [
        _cm_row("Dev ($N=29$)", "M2 (assumed $\\Delta b=0.3$, raw)", sa_dev29["global_m2_v1_db_0.3_mean"]),
        _cm_row("", "M2 (assumed $\\Delta b=0.3$ + PAVA)", sa_dev29["global_m2_pava_db_0.30_mean"]),
        _cm_row("", "M2 (emp.\\ offsets, raw)", sa_dev29["global_m2_emp_unproj_mean"]),
        _cm_row("", "M2 (emp.\\ + PAVA, mean)", sa_dev29["global_m2_emp_pava_mean"]),
        _cm_row("", "M2 (emp.\\ + PAVA, p90)", sa_dev29["global_m2_emp_pava_p90"]),
        _cm_row("", "Local M2 (emp.\\ + PAVA)", sa_dev29["local_m2_emp_pava_mean"]),
        _cm_row("", "Always 1-stop (naive mid.)", sa_dev29["always_1_stop"]),
        "    \\midrule",
        _cm_row("Dev ($N=28$)", "M2 (emp.\\ + PAVA, matched)", sa_dev28["global_m2_emp_pava_mean"]),
        _cm_row("", "B0 (emp.\\ + PAVA, matched)", sa_dev28["global_b0_emp_pava_mean"]),
        "    \\midrule",
        _cm_row("2025 ($N=16$)", "\\texttt{M2-unit} (mean)", sa_25_16["r2_unit_mean"]),
        _cm_row("", "\\texttt{M2-scaled} (mean)", sa_25_16["r2_h2_mean"]),
        _cm_row("", "\\texttt{B0-unit} (mean)", sa_25_16["b0_unit_mean"]),
        _cm_row("", "\\texttt{B0-scaled} (mean)", sa_25_16["b0_h2_mean"]),
        _cm_row("", "Always 1-stop (naive mid.)", sa_25_16["global_naive_midpoint"]),
        "    \\midrule",
        _cm_row("ex-Lus.\\ ($N=15$)", "\\texttt{M2-unit} (mean)", sa_25_15["r2_unit_mean"]),
        _cm_row("", "\\texttt{M2-scaled} (mean)", sa_25_15["r2_h2_mean"]),
        _cm_row("", "\\texttt{B0-unit} (mean)", sa_25_15["b0_unit_mean"]),
        _cm_row("", "\\texttt{B0-scaled} (mean)", sa_25_15["b0_h2_mean"]),
    ]

    crps_d = h25u_pair["r2_unit_minus_b0_unit_crps"]
    crps_h2d = h25u_pair["r2_h2_minus_r2_unit_crps"]
    cov_d = h25u_pair["r2_unit_minus_b0_unit_cov90_pp"]
    pit_r2u = r2u["pit_calibration"]
    pit_r2h = r2h["pit_calibration"]
    pit_b0u = b0u["pit_calibration"]

    parts.extend(
        [
            "\\newcommand{\\ApexTableHoldoutUncertainty}{%",
            "\\begin{table}[htbp]",
            "  \\centering",
            (
                "  \\caption{Matched-distribution uncertainty audit ($H=5$, $n=7{,}086$) and "
                "stop-count confusion breakdown (zero-fit post-hoc audit). "
                "Top: mixture, moment-matched single-Gaussian, and swapped-scale CRPS scores alongside "
                "law-of-total-variance components ($\\sigma_{\\mathrm{within}}^2 + "
                "\\sigma_{\\mathrm{betw.}}^2 = \\sigma_{\\mathrm{ens}}^2$); $\\sigma$ columns report RMS "
                "across origins and $|\\Delta_{90}| = |\\mathrm{cov}_{90}-90\\%|$. "
                f"Paired 2025 $H=5$ CRPS difference (2,000 race-then-stint draws) is "
                f"{_fmt_signed_num(crps_d['diff_mean'], 3)}\\,s "
                f"[{_fmt_signed_num(crps_d['ci95_low'], 3)}, {_fmt_signed_num(crps_d['ci95_high'], 3)}] "
                f"for \\texttt{{M2-unit}} minus \\texttt{{B0-unit}} "
                f"(Cov-90 diff {_fmt_signed_num(cov_d['diff_mean'], 2)}\\,pp "
                f"[{_fmt_signed_num(cov_d['ci95_low'], 2)}, {_fmt_signed_num(cov_d['ci95_high'], 2)}]) and "
                f"{_fmt_signed_num(crps_h2d['diff_mean'], 3)}\\,s "
                f"[{_fmt_signed_num(crps_h2d['ci95_low'], 3)}, {_fmt_signed_num(crps_h2d['ci95_high'], 3)}] "
                "for \\texttt{M2-scaled} minus \\texttt{M2-unit}; 10-bin PIT tail (outer 20\\%) / "
                "central-40\\% "
                f"shares confirm hump-shaped overdispersion ({pit_r2u['tail_bin_share'] * 100.0:.1f}\\% / "
                f"{pit_r2u['central_40_share'] * 100.0:.1f}\\% for \\texttt{{M2-unit}}, "
                f"{pit_r2h['tail_bin_share'] * 100.0:.1f}\\% / {pit_r2h['central_40_share'] * 100.0:.1f}\\% "
                f"for \\texttt{{M2-scaled}}, {pit_b0u['tail_bin_share'] * 100.0:.1f}\\% / "
                f"{pit_b0u['central_40_share'] * 100.0:.1f}\\% for \\texttt{{B0-unit}}). "
                "Bottom: 1-stop vs.\\ 2-stop confusion across Dev ($N=29$, matched $N=28$), "
                "all 2025 ($N=16$), and ex-Lusail ($N=15$, removing 25-lap stint cap).}"
            ),
            "  \\label{tab:holdout_uncertainty}",
            "  \\scriptsize",
            (
                "  \\vspace{2pt}\\noindent{\\scriptsize\\textbf{(a) Frozen 2025 $H=5$ uncertainty, "
                "swapped-scale, \\& calibration audit ($n=7{,}086$)}}\\par\\vspace{2pt}"
            ),
            "  \\setlength{\\tabcolsep}{0.9pt}",
            "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrrrr}",
            "    \\toprule",
            (
                "    Model (Dist.) & \\shortstack{RMSE\\\\(s)} & \\shortstack{MAE\\\\(s)} & "
                "\\shortstack{CRPS\\\\(s)} & \\shortstack{W90\\\\(s)} & "
                "\\shortstack{Cov-90\\\\(\\%)} & \\shortstack{$|\\Delta_{90}|$\\\\(pp)} & "
                "\\shortstack{$\\sigma_{\\mathrm{ens}}$\\\\(s)} & "
                "\\shortstack{$\\sigma_{\\mathrm{within}}$\\\\(s)} & "
                "\\shortstack{$\\sigma_{\\mathrm{betw.}}$\\\\(s)} \\\\"
            ),
            "    \\midrule",
            *unc_rows,
            "    \\bottomrule",
            "  \\end{tabular*}",
            (
                "  \\vspace{6pt}\\noindent{\\scriptsize\\textbf{(b) Stop-count confusion counts "
                "\\& agreement}}\\par\\vspace{2pt}"
            ),
            "  \\setlength{\\tabcolsep}{0.9pt}",
            "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrrrr}",
            "    \\toprule",
            (
                "    Cohort ($N$) & Arm & 1S$\\rightarrow$1S & 1S$\\rightarrow$2S & "
                "2S$\\rightarrow$1S & 2S$\\rightarrow$2S & Match (\\%) & 2S Rec.\\ (\\%) & "
                "Bal.\\ Acc.\\ (\\%) & $\\kappa_{\\mathrm{C}}$ \\\\"
            ),
            "    \\midrule",
            *cm_rows,
            "    \\bottomrule",
            "  \\end{tabular*}",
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
    with macros_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(macros_tex)
    with tables_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(tables_tex)

    def _portable_path(p: Path) -> str:
        try:
            return p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()

    provenance = {
        "schema": "apexpinn.paper_provenance/v1",
        "source_hash_normalization": "lf",
        "sources": metrics["sources"],
        "outputs": {
            "metrics_macros_tex": {
                "path": _portable_path(macros_path),
                "sha256": digest_text_lf(macros_path),
            },
            "tables_tex": {
                "path": _portable_path(tables_path),
                "sha256": digest_text_lf(tables_path),
            },
        },
        "metrics": metrics,
    }
    write_json(target_dir / "provenance.json", provenance)
    return provenance
