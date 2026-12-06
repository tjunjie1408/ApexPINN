"""Zero-fit post-hoc quantitative diagnostics for the ApexPINN NeurIPS manuscript."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402

from apexpinn.cloud.artifacts import digest, write_json  # noqa: E402
from apexpinn.eval.bootstrap import paired_bootstrap_rel_rmse  # noqa: E402
from apexpinn.eval.holdout_2025 import DEFAULT_STRATEGY_N_ROLLOUTS  # noqa: E402
from apexpinn.eval.metrics import crps_gaussian_mixture, mae, rmse  # noqa: E402
from apexpinn.eval.protocol import ForecastRecord  # noqa: E402
from apexpinn.eval.route_a_stage1_review import (  # noqa: E402
    FROZEN_BASELINE_MID_PARQUET,
    FROZEN_ROUTE_A_EVAL_JSON,
    HARD_USAGE_MIN,
    load_baseline_parquet_records,
    load_forecast_jsonl,
)
from apexpinn.eval.route_a_stage2_pooled import (  # noqa: E402
    DEFAULT_POOLED_OUT_DIR,
    DEFAULT_STAGE2_REVIEW_PATHS,
    _check_record_alignment,
    _resolve_m2_v1_forecasts_path,
    _resolve_ra_forecasts_path,
)
from apexpinn.eval.route_a_stage2_review import STAGE2_FOLDS  # noqa: E402
from apexpinn.models.r2_freeze import (  # noqa: E402
    DEFAULT_R2_BUNDLE_DIR,
    PRIMARY_STRATUM,
    build_r2_race_tables,
    extract_r2_raw_race_values,
    load_r2_frozen_bundle,
)
from apexpinn.sim.calibration import project_tables_monotone_pava  # noqa: E402
from apexpinn.sim.tables import DRY_NOMINATION_KEYS  # noqa: E402

DEFAULT_GOLD_DEV_MID_DIR = Path("data/gold_development_frozen_v1/phi_mid")
DEFAULT_GOLD_HOLDOUT_2025_PARQUET = Path("data/gold_holdout_2025/laps.parquet")
DEFAULT_HOLDOUT_2025_DIR = Path("data/reviews/holdout_2025_r2_20261202")
DEFAULT_M2_SIXFOLD_REVIEW_JSON = Path("data/reviews/m2_mid_sixfold_20261112_final_v1/review.json")
DEFAULT_OUT_PATH = Path("data/reviews/paper_posthoc_diagnostics_20261204/diagnostics.json")

DEV_STRATEGY_ARMS: tuple[str, ...] = (
    "global_naive_midpoint",
    "global_m2_v1_db_0.3_mean",
    "global_m2_pava_db_0.30_mean",
    "global_m2_emp_unproj_mean",
    "global_m2_emp_pava_mean",
    "global_m2_emp_pava_p90",
    "global_m2_pava_db_0.10_mean",
    "local_m2_emp_pava_mean",
)
DEV_MATCHED_ARMS: tuple[str, ...] = (
    "global_m2_emp_pava_mean",
    "global_m2_emp_pava_p90",
    "global_b0_emp_pava_mean",
    "global_naive_midpoint",
)
HOLDOUT_STRATEGY_ARMS: tuple[str, ...] = (
    "r2_unit_mean",
    "r2_h2_mean",
    "b0_unit_mean",
    "b0_h2_mean",
    "global_naive_midpoint",
)


def _read_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _cluster_then_stint_bootstrap(
    target: np.ndarray,
    prediction: np.ndarray,
    baseline: np.ndarray,
    *,
    cluster_ids: np.ndarray,
    stint_ids: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Two-stage cluster-then-stint percentile bootstrap generalizing paired_bootstrap_rel_rmse."""
    unique_clusters = sorted(set(cluster_ids.tolist()))
    if len(unique_clusters) < 2:
        raise ValueError("cluster-level bootstrap requires at least two clusters")
    clusters: list[list[np.ndarray]] = []
    for cid in unique_clusters:
        mask = cluster_ids == cid
        within = sorted(set(stint_ids[mask].tolist()))
        clusters.append([np.flatnonzero(mask & (stint_ids == sid)) for sid in within])

    rng = np.random.default_rng(seed)
    sq_model = (prediction - target) ** 2
    sq_base = (baseline - target) ** 2
    reductions = np.empty(n_resamples, dtype=np.float64)
    n_clusters = len(clusters)
    for draw in range(n_resamples):
        chosen: list[np.ndarray] = []
        for c_idx in rng.integers(n_clusters, size=n_clusters):
            c_stints = clusters[int(c_idx)]
            chosen.extend(c_stints[int(i)] for i in rng.integers(len(c_stints), size=len(c_stints)))
        indices = np.concatenate(chosen)
        denom = float(np.mean(sq_base[indices]))
        if denom <= 0.0:
            raise ValueError("zero baseline RMSE in cluster-then-stint bootstrap replicate")
        reductions[draw] = 1.0 - math.sqrt(float(np.mean(sq_model[indices])) / denom)

    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(reductions, [tail, 1.0 - tail])
    return {"ci95_low": float(lo), "ci95_high": float(hi)}


def _cluster_block_bootstrap(
    target: np.ndarray,
    prediction: np.ndarray,
    baseline: np.ndarray,
    *,
    cluster_ids: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Whole-circuit block percentile bootstrap resampling unique circuits with replacement."""
    unique_clusters = sorted(set(cluster_ids.tolist()))
    if len(unique_clusters) < 2:
        raise ValueError("circuit-block bootstrap requires at least two clusters")
    blocks = [np.flatnonzero(cluster_ids == cid) for cid in unique_clusters]

    rng = np.random.default_rng(seed)
    sq_model = (prediction - target) ** 2
    sq_base = (baseline - target) ** 2
    reductions = np.empty(n_resamples, dtype=np.float64)
    n_clusters = len(blocks)
    for draw in range(n_resamples):
        indices = np.concatenate([blocks[int(i)] for i in rng.integers(n_clusters, size=n_clusters)])
        denom = float(np.mean(sq_base[indices]))
        if denom <= 0.0:
            raise ValueError("zero baseline RMSE in circuit-block bootstrap replicate")
        reductions[draw] = 1.0 - math.sqrt(float(np.mean(sq_model[indices])) / denom)

    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(reductions, [tail, 1.0 - tail])
    return {"ci95_low": float(lo), "ci95_high": float(hi)}


def _load_event_to_circuit_map(repo_root: Path, sources: dict[str, dict[str, str]]) -> dict[str, str]:
    gold_root = (repo_root / DEFAULT_GOLD_DEV_MID_DIR).resolve()
    manifest_path = gold_root / "manifest.json"
    manifest = _read_json(manifest_path)
    sources["gold_development_manifest"] = {
        "path": manifest_path.relative_to(repo_root).as_posix(),
        "sha256": digest(manifest_path),
    }

    event_to_circuit: dict[str, str] = {}
    for fold in STAGE2_FOLDS:
        pq_path = gold_root / fold / "laps.parquet"
        expected_sha = str(manifest["folds"][fold]["files"]["laps.parquet"]["sha256"])
        actual_sha = digest(pq_path)
        if actual_sha != expected_sha:
            raise ValueError(f"{fold} Gold laps.parquet SHA-256 mismatch at {pq_path}")
        sources[f"gold_dev_{fold.lower()}_laps"] = {
            "path": pq_path.relative_to(repo_root).as_posix(),
            "sha256": actual_sha,
        }
        df = pd.read_parquet(pq_path, columns=["session_id", "circuit_id", "split_fold", "event_is_dry"])
        sub = df.loc[df["split_fold"].eq(fold) & df["event_is_dry"].eq(True)].drop_duplicates()
        for row in sub.itertuples(index=False):
            eid = str(row.session_id)
            cid = str(row.circuit_id)
            if eid in event_to_circuit and event_to_circuit[eid] != cid:
                raise ValueError(f"conflicting circuit_id for event {eid}")
            event_to_circuit[eid] = cid

    f1_all = pd.read_parquet(
        gold_root / "F1" / "laps.parquet", columns=["session_id", "circuit_id", "event_is_dry"]
    )
    f1_dry = f1_all.loc[f1_all["event_is_dry"].eq(True)].drop_duplicates()
    f1_map = {str(r.session_id): str(r.circuit_id) for r in f1_dry.itertuples(index=False)}
    if event_to_circuit != f1_map:
        raise ValueError("fold-sliced dry event->circuit map disagrees with F1/laps.parquet")
    if len(event_to_circuit) != 40 or len(set(event_to_circuit.values())) != 23:
        raise ValueError(
            f"expected 40 dry events across 23 circuits, got {len(event_to_circuit)} / "
            f"{len(set(event_to_circuit.values()))}"
        )
    return event_to_circuit


def _compute_stage2_bootstrap(
    repo_root: Path,
    event_to_circuit: Mapping[str, str],
    sources: dict[str, dict[str, str]],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    pooled_rev_path = (repo_root / DEFAULT_POOLED_OUT_DIR / "review.json").resolve()
    pooled_rev = _read_json(pooled_rev_path)
    sources["route_a_stage2_pooled"] = {
        "path": pooled_rev_path.relative_to(repo_root).as_posix(),
        "sha256": digest(pooled_rev_path),
    }

    b_parquet = (repo_root / FROZEN_BASELINE_MID_PARQUET).resolve()
    b_parquet_sha = digest(b_parquet)
    expected_b_sha = str(pooled_rev["sources"]["baseline_mid_parquet_sha256"])
    if b_parquet_sha != expected_b_sha:
        raise ValueError(f"baseline_mid_parquet SHA-256 mismatch: {b_parquet_sha} != {expected_b_sha}")
    sources["baseline_mid_parquet"] = {
        "path": b_parquet.relative_to(repo_root).as_posix(),
        "sha256": b_parquet_sha,
    }

    per_fold_rev_lookup = {str(row["fold"]): row for row in pooled_rev["per_fold"]}
    h5_by_fold: dict[str, list[tuple[ForecastRecord, ForecastRecord, ForecastRecord]]] = {}
    max_reconcile_diff = 0.0

    for fold in STAGE2_FOLDS:
        rev_rel = DEFAULT_STAGE2_REVIEW_PATHS[fold]
        rev_path = (repo_root / rev_rel).resolve()
        rev_sha = digest(rev_path)
        pooled_fold_src = pooled_rev["sources"]["fold_reviews"][fold]
        if rev_sha != str(pooled_fold_src["review_sha256"]):
            raise ValueError(f"Fold {fold} review.json SHA-256 mismatch")
        sources[f"stage2_review_{fold.lower()}"] = {
            "path": rev_path.relative_to(repo_root).as_posix(),
            "sha256": rev_sha,
        }
        fold_rev = _read_json(rev_path)

        ra_path = _resolve_ra_forecasts_path(fold, fold_rev, repo_root)
        v1_path = _resolve_m2_v1_forecasts_path(fold_rev, repo_root)
        ra_sha = digest(ra_path)
        v1_sha = digest(v1_path)
        if ra_sha != str(pooled_fold_src["ra_forecasts_sha256"]):
            raise ValueError(f"Fold {fold} ra_forecasts SHA-256 mismatch against pooled review")
        if v1_sha != str(pooled_fold_src["m2_v1_forecasts_sha256"]):
            raise ValueError(f"Fold {fold} m2_v1_forecasts SHA-256 mismatch against pooled review")
        sources[f"stage2_ra_forecasts_{fold.lower()}"] = {
            "path": ra_path.relative_to(repo_root).as_posix(),
            "sha256": ra_sha,
        }
        sources[f"stage2_m2_v1_forecasts_{fold.lower()}"] = {
            "path": v1_path.relative_to(repo_root).as_posix(),
            "sha256": v1_sha,
        }

        ra_recs = load_forecast_jsonl(ra_path)
        v1_recs = load_forecast_jsonl(v1_path)
        b0_recs = load_baseline_parquet_records(b_parquet, fold=fold, models=("B0",))["B0"]
        _check_record_alignment(ra_recs, v1_recs, f"{fold}/M2_v1")
        _check_record_alignment(ra_recs, b0_recs, f"{fold}/B0")

        ra_h5 = {(r.fold, r.event_id, r.stint_id, r.t0, r.horizon): r for r in ra_recs if int(r.horizon) == 5}
        v1_h5 = {(r.fold, r.event_id, r.stint_id, r.t0, r.horizon): r for r in v1_recs if int(r.horizon) == 5}
        b0_h5 = {(r.fold, r.event_id, r.stint_id, r.t0, r.horizon): r for r in b0_recs if int(r.horizon) == 5}
        if not (ra_h5.keys() == v1_h5.keys() == b0_h5.keys()):
            raise ValueError(f"Fold {fold} H=5 join key mismatch")

        triples: list[tuple[ForecastRecord, ForecastRecord, ForecastRecord]] = []
        for k in sorted(ra_h5):
            r_ra, r_v1, r_b0 = ra_h5[k], v1_h5[k], b0_h5[k]
            if r_ra.y_true != r_v1.y_true or r_ra.y_true != r_b0.y_true:
                raise ValueError(f"Fold {fold} y_true mismatch at key {k}")
            if r_ra.event_id not in event_to_circuit:
                raise ValueError(f"Event {r_ra.event_id} missing from circuit map")
            triples.append((r_ra, r_v1, r_b0))

        y_arr = [t[0].y_true for t in triples]
        ra_rmse = rmse(y_arr, [t[0].y_pred for t in triples])
        v1_rmse = rmse(y_arr, [t[1].y_pred for t in triples])
        b0_rmse = rmse(y_arr, [t[2].y_pred for t in triples])
        pf = per_fold_rev_lookup[fold]
        diffs = (
            abs(ra_rmse - float(pf["h5_rmse_route_a_s"])),
            abs(v1_rmse - float(pf["h5_rmse_m2_v1_s"])),
            abs(b0_rmse - float(pf["h5_rmse_b0_s"])),
        )
        max_reconcile_diff = max(max_reconcile_diff, *diffs)
        if max(diffs) > 1e-12:
            raise ValueError(f"Fold {fold} H=5 RMSE reconciliation diff {max(diffs)} > 1e-12")
        h5_by_fold[fold] = triples

    def _summarize_subset(folds: Sequence[str], expected_n: int, expected_circuits: int) -> dict[str, Any]:
        triples = [t for fold in folds for t in h5_by_fold[fold]]
        if len(triples) != expected_n:
            raise ValueError(f"expected n={expected_n} H=5 records for {folds}, got {len(triples)}")
        ra_recs = [t[0] for t in triples]
        v1_recs = [t[1] for t in triples]
        b0_recs = [t[2] for t in triples]

        y = np.asarray([r.y_true for r in ra_recs], dtype=np.float64)
        pred = np.asarray([r.y_pred for r in ra_recs], dtype=np.float64)
        v1_pred = np.asarray([r.y_pred for r in v1_recs], dtype=np.float64)
        b0_pred = np.asarray([r.y_pred for r in b0_recs], dtype=np.float64)
        race_ids = np.asarray([r.event_id for r in ra_recs], dtype=object)
        stint_ids = np.asarray([r.stint_id for r in ra_recs], dtype=object)
        circuit_ids = np.asarray([event_to_circuit[r.event_id] for r in ra_recs], dtype=object)

        n_circuits = len(set(circuit_ids.tolist()))
        if n_circuits != expected_circuits:
            raise ValueError(f"expected {expected_circuits} circuits for {folds}, got {n_circuits}")

        ra_crps = float(
            np.mean([crps_gaussian_mixture(r.y_true, r.member_means_s, r.member_sigma_s) for r in ra_recs])
        )
        ra_rmse = rmse(y, pred)
        v1_rmse = rmse(y, v1_pred)
        b0_rmse = rmse(y, b0_pred)

        out: dict[str, Any] = {
            "folds": list(folds),
            "n_forecasts": len(triples),
            "n_races": len(set(race_ids.tolist())),
            "n_circuits": n_circuits,
            "n_stints": len(set(stint_ids.tolist())),
            "m2_route_a": {"rmse": ra_rmse, "mae": mae(y, pred), "crps": ra_crps},
            "m2_v1": {"rmse": v1_rmse, "mae": mae(y, v1_pred)},
            "b0": {"rmse": b0_rmse, "mae": mae(y, b0_pred)},
        }

        for ref_name, ref_pred, ref_recs in (("M2_v1", v1_pred, v1_recs), ("B0", b0_pred, b0_recs)):
            race_boot = paired_bootstrap_rel_rmse(
                y,
                pred,
                ref_pred,
                race_ids=race_ids,
                stint_ids=stint_ids,
                n_resamples=n_resamples,
                seed=seed,
            )
            cts_boot = _cluster_then_stint_bootstrap(
                y,
                pred,
                ref_pred,
                cluster_ids=circuit_ids,
                stint_ids=stint_ids,
                n_resamples=n_resamples,
                seed=seed,
            )
            cb_boot = _cluster_block_bootstrap(
                y,
                pred,
                ref_pred,
                cluster_ids=circuit_ids,
                n_resamples=n_resamples,
                seed=seed,
            )
            out[f"vs_{ref_name}"] = {
                "rel_rmse_reduction": float(race_boot.estimate),
                "circuit_then_stint": cts_boot,
                "circuit_block": cb_boot,
                "race_then_stint": {
                    "ci95_low": float(race_boot.ci_low),
                    "ci95_high": float(race_boot.ci_high),
                },
            }
            del ref_recs
        return out

    ex_f4_folds = ("F1", "F2", "F3", "F5", "F6")
    ex_f4 = _summarize_subset(ex_f4_folds, expected_n=11192, expected_circuits=19)
    pooled_6fold = _summarize_subset(STAGE2_FOLDS, expected_n=13960, expected_circuits=23)

    pooled_h5 = pooled_rev["gates"]["forecast_parity"]["horizons"]["5"]
    pooled_diffs = (
        abs(pooled_6fold["m2_route_a"]["rmse"] - float(pooled_h5["M2_route_a"]["rmse"])),
        abs(pooled_6fold["m2_route_a"]["crps"] - float(pooled_h5["M2_route_a"]["crps"])),
        abs(pooled_6fold["m2_v1"]["rmse"] - float(pooled_h5["references"]["M2_v1"]["rmse"])),
        abs(pooled_6fold["b0"]["rmse"] - float(pooled_h5["references"]["B0"]["rmse"])),
        abs(
            pooled_6fold["vs_M2_v1"]["race_then_stint"]["ci95_low"]
            - float(pooled_h5["references"]["M2_v1"]["ci95_low"])
        ),
        abs(
            pooled_6fold["vs_B0"]["race_then_stint"]["ci95_high"]
            - float(pooled_h5["references"]["B0"]["ci95_high"])
        ),
    )
    max_reconcile_diff = max(max_reconcile_diff, *pooled_diffs)
    if max(pooled_diffs) > 1e-12:
        raise ValueError(f"Pooled 6-fold H=5 reconciliation diff {max(pooled_diffs)} > 1e-12")

    return {
        "horizon": 5,
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence": 0.95,
        "max_reconcile_diff": max_reconcile_diff,
        "ex_f4": ex_f4,
        "pooled_6fold": pooled_6fold,
    }


def _gaussian_score_summary(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    z50: float,
    z90: float,
    inv_sqrt_pi: float,
    inv_sqrt_2pi: float,
) -> dict[str, float]:
    """Compute RMSE, MAE, closed-form Gaussian CRPS, interval widths, and coverages."""
    rmse_val = float(np.sqrt(np.mean((mu - y) ** 2)))
    mae_val = float(np.mean(np.abs(mu - y)))
    z = (y - mu) / sigma
    phi_z = np.exp(-0.5 * z**2) * inv_sqrt_2pi
    crps_gauss = float(np.mean(sigma * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * phi_z - inv_sqrt_pi)))
    abs_err = np.abs(y - mu)
    cov50 = float(np.mean(abs_err <= z50 * sigma))
    cov90 = float(np.mean(abs_err <= z90 * sigma))
    w50 = float(np.mean(2.0 * z50 * sigma))
    w90 = float(np.mean(2.0 * z90 * sigma))
    return {
        "rmse": rmse_val,
        "mae": mae_val,
        "crps": crps_gauss,
        "width_50": w50,
        "width_90": w90,
        "coverage_50": cov50,
        "coverage_90": cov90,
        "cov_90_err": cov90 - 0.90,
        "cov_90_abs_err": abs(cov90 - 0.90),
        "sigma_rms": float(np.sqrt(np.mean(sigma**2))),
    }


def _normal_abs_mean_vec(delta: np.ndarray, scale: np.ndarray, *, inv_sqrt_2pi: float) -> np.ndarray:
    z = np.divide(delta, scale, out=np.zeros_like(delta), where=scale > 0.0)
    value = scale * (2.0 * inv_sqrt_2pi) * np.exp(-0.5 * z**2) + delta * (2.0 * ndtr(z) - 1.0)
    return np.where(scale > 0.0, value, np.abs(delta))


def _vectorized_mixture_crps(
    y: np.ndarray,
    mem_mu: np.ndarray,
    mem_sig: np.ndarray,
    *,
    inv_sqrt_2pi: float,
) -> np.ndarray:
    """Vectorized exact equal-weight Gaussian-mixture CRPS matching metrics.crps_gaussian_mixture."""
    first = np.mean(_normal_abs_mean_vec(mem_mu - y[:, None], mem_sig, inv_sqrt_2pi=inv_sqrt_2pi), axis=1)
    diff = mem_mu[:, :, None] - mem_mu[:, None, :]
    pair_sig = np.hypot(mem_sig[:, :, None], mem_sig[:, None, :])
    second = np.mean(_normal_abs_mean_vec(diff, pair_sig, inv_sqrt_2pi=inv_sqrt_2pi), axis=(1, 2))
    return np.maximum(first - 0.5 * second, 0.0)


def _vectorized_mixture_quantile(mem_mu: np.ndarray, mem_sig: np.ndarray, probability: float) -> np.ndarray:
    """Vectorized generalized-inverse equal-weight Gaussian-mixture quantile."""
    comp_q = mem_mu + mem_sig * float(ndtri(probability))
    lo = np.min(comp_q, axis=1)
    hi = np.max(comp_q, axis=1)

    def _cdf(val: np.ndarray) -> np.ndarray:
        z = np.divide(val[:, None] - mem_mu, mem_sig, out=np.zeros_like(mem_mu), where=mem_sig > 0.0)
        return np.mean(np.where(mem_sig > 0.0, ndtr(z), (val[:, None] >= mem_mu).astype(np.float64)), axis=1)

    lo_hit = _cdf(lo) >= probability
    for _ in range(128):
        mid = lo + 0.5 * (hi - lo)
        done = (mid == lo) | (mid == hi)
        if np.all(done):
            break
        ge = _cdf(mid) >= probability
        hi = np.where(~done & ge, mid, hi)
        lo = np.where(~done & ~ge, mid, lo)
    return np.where(lo_hit, lo, hi)


def _pit_calibration_summary(
    y: np.ndarray,
    mem_mu: np.ndarray,
    mem_sig: np.ndarray,
) -> dict[str, Any]:
    """Summarize exact Gaussian-mixture Probability Integral Transform (PIT) histogram and KS statistic."""
    z = np.divide(y[:, None] - mem_mu, mem_sig, out=np.zeros_like(mem_mu), where=mem_sig > 0.0)
    cdf_vals = np.where(mem_sig > 0.0, ndtr(z), (y[:, None] >= mem_mu).astype(np.float64))
    pit = np.mean(cdf_vals, axis=1)
    counts, _ = np.histogram(pit, bins=np.linspace(0.0, 1.0, 11))
    probs = counts / float(len(pit))
    sorted_pit = np.sort(pit)
    n_obs = len(sorted_pit)
    upper_cdf = np.arange(1, n_obs + 1, dtype=np.float64) / float(n_obs)
    lower_cdf = np.arange(0, n_obs, dtype=np.float64) / float(n_obs)
    ks_stat = float(max(np.max(upper_cdf - sorted_pit), np.max(sorted_pit - lower_cdf)))
    return {
        "n": n_obs,
        "bin_counts_10": [int(c) for c in counts],
        "bin_proportions_10": [float(p) for p in probs],
        "tail_bin_share": float(probs[0] + probs[-1]),
        "central_40_share": float(np.sum(probs[3:7])),
        "max_abs_bin_dev_from_0p1": float(np.max(np.abs(probs - 0.1))),
        "pit_mean": float(np.mean(pit)),
        "pit_std": float(np.std(pit, ddof=0)),
        "ks_stat_uniform": ks_stat,
    }


def _paired_race_stint_diff_ci(
    left_vals: np.ndarray,
    right_vals: np.ndarray,
    *,
    race_ids: np.ndarray,
    group_ids: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Paired race-then-stint percentile bootstrap on mean(left - right)."""
    diff = left_vals - right_vals
    unique_races = sorted(set(race_ids.tolist()))
    clusters: list[list[np.ndarray]] = []
    for race in unique_races:
        race_mask = race_ids == race
        within = sorted(set(group_ids[race_mask].tolist()))
        clusters.append([np.flatnonzero(race_mask & (group_ids == gid)) for gid in within])
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    n_clusters = len(clusters)
    for draw in range(n_resamples):
        chosen: list[np.ndarray] = []
        for r_idx in rng.integers(n_clusters, size=n_clusters):
            r_groups = clusters[int(r_idx)]
            chosen.extend(r_groups[int(i)] for i in rng.integers(len(r_groups), size=len(r_groups)))
        indices = np.concatenate(chosen)
        boot_diffs[draw] = float(np.mean(diff[indices]))
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot_diffs, [tail, 1.0 - tail])
    return {
        "diff_mean": float(np.mean(diff)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_races": n_clusters,
        "n_groups": sum(len(c) for c in clusters),
    }


def _exact_sign_flip_p_value(diffs: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value over all 2^N symmetric sign draws."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.size
    if n <= 0 or n > 20:
        raise ValueError(f"exact sign-flip test requires 1 <= N <= 20, got {n}")
    obs = abs(float(np.mean(arr)))
    masks = np.arange(1 << n, dtype=np.uint32)[:, None]
    signs = np.where((masks >> np.arange(n, dtype=np.uint32)) & 1, 1.0, -1.0)
    abs_means = np.abs((signs @ arr) / float(n))
    return float(np.mean(abs_means >= obs - 1e-12))


def _compute_dev_m2_v1_h5_uncertainty(
    repo_root: Path,
    h25_rev: Mapping[str, Any],
    sources: dict[str, dict[str, str]],
) -> dict[str, Any]:
    m2_path = (repo_root / DEFAULT_M2_SIXFOLD_REVIEW_JSON).resolve()
    m2_rev = _read_json(m2_path)
    if m2_rev.get("schema") != "apexpinn.fold_review/v1":
        raise ValueError(f"unexpected M2 sixfold review schema: {m2_rev.get('schema')!r}")
    sources["m2_mid_sixfold_review"] = {
        "path": m2_path.relative_to(repo_root).as_posix(),
        "sha256": digest(m2_path),
    }
    bundle_dir = (repo_root / DEFAULT_R2_BUNDLE_DIR).resolve()
    manifest = _read_json(bundle_dir / "sha256_manifest.json")
    manifest_files = manifest["files"]

    static_spec_path = bundle_dir / "static_spec.json"
    static_spec_sha = digest(static_spec_path)
    if static_spec_sha != str(manifest_files["static_spec.json"]["sha256"]):
        raise ValueError("R2 static_spec.json SHA-256 mismatch against sha256_manifest.json")
    static_spec = _read_json(static_spec_path)
    if static_spec.get("schema") != "apexpinn.r2_static_spec/v1":
        raise ValueError(f"unexpected static_spec schema: {static_spec.get('schema')!r}")

    sigma_path = bundle_dir / "calibration_sigma.json"
    sigma_sha = digest(sigma_path)
    if sigma_sha != str(manifest_files["calibration_sigma.json"]["sha256"]):
        raise ValueError("R2 calibration_sigma.json SHA-256 mismatch against sha256_manifest.json")
    member_noise = np.asarray(_read_json(sigma_path)["member_noise_s"], dtype=np.float64)
    f3_indices = [idx for idx, member in enumerate(static_spec["members"]) if str(member.get("fold")) == "F3"]
    if not f3_indices:
        raise ValueError("static_spec.json missing F3 fold member indices")

    pooled_h5 = {
        str(row["model"]): row
        for row in m2_rev["metrics"]
        if row.get("dimension") == "pooled" and int(row.get("horizon", -1)) == 5
    }
    models_out: dict[str, Any] = {}
    for model_name in ("M2", "B0", "B1", "B2", "B3"):
        row = pooled_h5[model_name]
        out_name = "M2_v1" if model_name == "M2" else model_name
        models_out[out_name] = {
            "n_forecasts": int(row["n"]),
            "rmse": float(row["rmse"]),
            "mae": float(row["mae"]),
            "crps": float(row["crps"]),
            "coverage_50": float(row["coverage_50"]),
            "width_50": float(row["width_50"]),
            "coverage_90": float(row["coverage_90"]),
            "width_90": float(row["width_90"]),
        }
    return {
        "horizon": 5,
        "models": models_out,
        "frozen_r2_member_noise_s": {
            "n_members": int(member_noise.size),
            "min": float(np.min(member_noise)),
            "max": float(np.max(member_noise)),
            "rms": float(math.sqrt(float(np.mean(member_noise**2)))),
            "f3_outlier_scales_s": sorted(
                float(member_noise[idx]) for idx in f3_indices if member_noise[idx] > 1.5
            ),
            "b0_pooled_noise_s": float(h25_rev["provenance"]["b0_noise_s"]),
        },
    }


def _compute_holdout_uncertainty(
    repo_root: Path,
    sources: dict[str, dict[str, str]],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    h25_dir = (repo_root / DEFAULT_HOLDOUT_2025_DIR).resolve()
    rev_path = h25_dir / "review.json"
    fc_path = h25_dir / "forecasts_primary.jsonl"
    h25_rev = _read_json(rev_path)
    provenance = h25_rev["provenance"]
    bundle_dir = repo_root / DEFAULT_R2_BUNDLE_DIR
    manifest_path = bundle_dir / "sha256_manifest.json"
    sigma_path = bundle_dir / "calibration_sigma.json"
    manifest_sha = digest(manifest_path)
    if manifest_sha != provenance["bundle_manifest_sha256"]:
        raise ValueError("R2 bundle manifest SHA-256 does not match the 2025 review")
    sigma_sha = digest(sigma_path)
    if sigma_sha != _read_json(manifest_path)["files"][sigma_path.name]["sha256"]:
        raise ValueError("R2 calibration_sigma.json SHA-256 does not match the frozen bundle")
    member_noise = np.asarray(_read_json(sigma_path)["member_noise_s"], dtype=np.float64)
    if member_noise.shape != (int(provenance["n_members"]),) or not np.all(
        np.isfinite(member_noise) & (member_noise > 0.0)
    ):
        raise ValueError("R2 calibration requires one finite positive residual scale per member")
    member_noise_var = member_noise**2
    fixed_noise_var = float(np.mean(member_noise_var))

    fc_sha = digest(fc_path)
    expected_fc_sha = str(provenance["forecasts_primary_jsonl"]["sha256"])
    if fc_sha != expected_fc_sha:
        raise ValueError(f"2025 forecasts_primary.jsonl SHA-256 mismatch: {fc_sha} != {expected_fc_sha}")

    sources["holdout_2025_review"] = {
        "path": rev_path.relative_to(repo_root).as_posix(),
        "sha256": digest(rev_path),
    }
    sources["holdout_2025_forecasts_primary"] = {
        "path": fc_path.relative_to(repo_root).as_posix(),
        "sha256": fc_sha,
    }
    sources["holdout_2025_r2_bundle_manifest"] = {
        "path": manifest_path.relative_to(repo_root).as_posix(),
        "sha256": manifest_sha,
    }
    sources["holdout_2025_r2_calibration_sigma"] = {
        "path": sigma_path.relative_to(repo_root).as_posix(),
        "sha256": sigma_sha,
    }

    target_models = ("R2_unit", "R2_h2", "B0_unit")
    rows_by_model: dict[str, list[dict[str, Any]]] = {m: [] for m in target_models}
    with fc_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if int(row["horizon"]) == 5 and row["model"] in rows_by_model:
                rows_by_model[str(row["model"])].append(row)

    saved_h5 = h25_rev["forecasts"]["primary_c1_c5"]["summary"]["horizons"]["5"]
    z50 = float(ndtri(0.75))
    z90 = float(ndtri(0.95))
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    model_audits: dict[str, Any] = {}
    arrays_by_model: dict[str, tuple[list[tuple[str, str, int]], np.ndarray, np.ndarray, np.ndarray]] = {}
    per_origin_by_model: dict[str, dict[str, np.ndarray]] = {}
    max_reconcile_diff = 0.0
    for model_name in target_models:
        rows = rows_by_model[model_name]
        if len(rows) != 7086:
            raise ValueError(f"expected n=7086 H=5 rows for {model_name}, got {len(rows)}")
        keys = [(str(r["event_id"]), str(r["stint_id"]), int(r["t0"])) for r in rows]
        race_arr = np.asarray([str(r["event_id"]) for r in rows], dtype=object)
        group_arr = np.asarray([str(r["stint_id"]) for r in rows], dtype=object)
        y = np.asarray([float(r["y_true"]) for r in rows], dtype=np.float64)
        mu = np.asarray([float(r["y_pred"]) for r in rows], dtype=np.float64)
        sigma = np.asarray([float(r["sigma_s"]) for r in rows], dtype=np.float64)
        mem_mu = np.asarray([r["member_means_s"] for r in rows], dtype=np.float64)
        mem_sig = np.asarray([r["member_sigma_s"] for r in rows], dtype=np.float64)

        if np.any(sigma <= 0.0):
            raise ValueError(f"non-positive sigma_s encountered for {model_name}")

        within_var = np.mean(mem_sig**2, axis=1)
        between_var = np.var(mem_mu, axis=1, ddof=0)
        total_var = within_var + between_var
        sig_diff = float(np.max(np.abs(sigma - np.sqrt(total_var))))
        mu_diff = float(np.max(np.abs(mu - np.mean(mem_mu, axis=1))))

        mix_crps_vec = _vectorized_mixture_crps(y, mem_mu, mem_sig, inv_sqrt_2pi=inv_sqrt_2pi)
        q05 = _vectorized_mixture_quantile(mem_mu, mem_sig, 0.05)
        q95 = _vectorized_mixture_quantile(mem_mu, mem_sig, 0.95)
        cov90_vec = ((y >= q05) & (y <= q95)).astype(np.float64)
        pit_summary = _pit_calibration_summary(y, mem_mu, mem_sig)

        gauss_stats = _gaussian_score_summary(
            y,
            mu,
            sigma,
            z50=z50,
            z90=z90,
            inv_sqrt_pi=inv_sqrt_pi,
            inv_sqrt_2pi=inv_sqrt_2pi,
        )
        rmse_val = gauss_stats["rmse"]
        mae_val = gauss_stats["mae"]
        ref = saved_h5[model_name]
        rmse_diff = abs(rmse_val - float(ref["rmse"]))
        mae_diff = abs(mae_val - float(ref["mae"]))
        mix_crps_diff = abs(float(np.mean(mix_crps_vec)) - float(ref["crps"]))
        mix_cov90_diff = abs(float(np.mean(cov90_vec)) - float(ref["coverage_90"]))
        max_reconcile_diff = max(
            max_reconcile_diff, sig_diff, mu_diff, rmse_diff, mae_diff, mix_crps_diff, mix_cov90_diff
        )
        if max(sig_diff, mu_diff, rmse_diff, mae_diff, mix_crps_diff, mix_cov90_diff) > 1e-12:
            raise ValueError(
                f"2025 H=5 reconciliation failed for {model_name}: "
                f"crps={mix_crps_diff}, cov90={mix_cov90_diff}"
            )

        mix_cov90 = float(ref["coverage_90"])
        within_var_mean = float(np.mean(within_var))
        between_var_mean = float(np.mean(between_var))
        total_var_mean = float(np.mean(total_var))
        total_rms = math.sqrt(total_var_mean)

        variance_decomposition: dict[str, Any] = {
            "within_var_mean": within_var_mean,
            "within_rms": math.sqrt(within_var_mean),
            "between_var_mean": between_var_mean,
            "between_rms": math.sqrt(between_var_mean),
            "total_var_mean": total_var_mean,
            "total_rms": total_rms,
            "sigma_to_rmse_ratio": total_rms / rmse_val,
            "within_share": within_var_mean / total_var_mean,
            "between_share": between_var_mean / total_var_mean,
            "max_sigma_s_reconcile_diff": sig_diff,
        }
        if model_name in ("R2_unit", "R2_h2"):
            if mem_sig.shape[1] != member_noise_var.size or not np.all(mem_sig**2 >= member_noise_var):
                raise ValueError(f"2025 H=5 member variance below frozen residual variance for {model_name}")
            anchor_var = within_var - fixed_noise_var
            min_anchor_var = float(np.min(anchor_var))
            anchor_var_mean = float(np.mean(anchor_var))
            split_diff = abs(fixed_noise_var + anchor_var_mean - within_var_mean)
            if min_anchor_var < 0.0 or split_diff > 1e-12:
                raise ValueError(f"2025 H=5 within-member variance decomposition failed for {model_name}")
            max_reconcile_diff = max(max_reconcile_diff, split_diff)
            variance_decomposition.update(
                fixed_noise_var_mean=fixed_noise_var,
                fixed_noise_rms=math.sqrt(fixed_noise_var),
                fixed_noise_share=fixed_noise_var / total_var_mean,
                anchor_var_mean=anchor_var_mean,
                anchor_rms=math.sqrt(anchor_var_mean),
                anchor_share=anchor_var_mean / total_var_mean,
                min_anchor_var=min_anchor_var,
                within_split_reconcile_diff=split_diff,
            )

        arrays_by_model[model_name] = (keys, y, mu, sigma)
        per_origin_by_model[model_name] = {
            "races": race_arr,
            "groups": group_arr,
            "crps": mix_crps_vec,
            "cov90": cov90_vec,
        }
        model_audits[model_name] = {
            "n_forecasts": len(rows),
            "rmse": rmse_val,
            "mae": mae_val,
            "mixture": {
                "crps": float(ref["crps"]),
                "width_50": float(ref["width_50"]),
                "width_90": float(ref["width_90"]),
                "coverage_50": float(ref["coverage_50"]),
                "coverage_90": mix_cov90,
                "cov_90_err": mix_cov90 - 0.90,
                "cov_90_abs_err": abs(mix_cov90 - 0.90),
            },
            "pit_calibration": pit_summary,
            "gaussian": {
                "crps": gauss_stats["crps"],
                "width_50": gauss_stats["width_50"],
                "width_90": gauss_stats["width_90"],
                "coverage_50": gauss_stats["coverage_50"],
                "coverage_90": gauss_stats["coverage_90"],
                "cov_90_err": gauss_stats["cov_90_err"],
                "cov_90_abs_err": gauss_stats["cov_90_abs_err"],
            },
            "variance_decomposition": variance_decomposition,
        }

    r2_po = per_origin_by_model["R2_unit"]
    r2h_po = per_origin_by_model["R2_h2"]
    b0_po = per_origin_by_model["B0_unit"]
    paired_probabilistic_ci = {
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence": 0.95,
        "r2_unit_minus_b0_unit_crps": _paired_race_stint_diff_ci(
            r2_po["crps"],
            b0_po["crps"],
            race_ids=r2_po["races"],
            group_ids=r2_po["groups"],
            n_resamples=n_resamples,
            seed=seed,
        ),
        "r2_h2_minus_r2_unit_crps": _paired_race_stint_diff_ci(
            r2h_po["crps"],
            r2_po["crps"],
            race_ids=r2_po["races"],
            group_ids=r2_po["groups"],
            n_resamples=n_resamples,
            seed=seed,
        ),
        "r2_unit_minus_b0_unit_cov90_pp": _paired_race_stint_diff_ci(
            r2_po["cov90"] * 100.0,
            b0_po["cov90"] * 100.0,
            race_ids=r2_po["races"],
            group_ids=r2_po["groups"],
            n_resamples=n_resamples,
            seed=seed,
        ),
    }

    r2_keys, r2_y, r2_mu, r2_sig = arrays_by_model["R2_unit"]
    b0_keys, b0_y, b0_mu, b0_sig = arrays_by_model["B0_unit"]
    if r2_keys != b0_keys or float(np.max(np.abs(r2_y - b0_y))) > 1e-12:
        raise ValueError("R2_unit and B0_unit H=5 forecast keys or targets are not aligned")
    swapped_scale_sensitivity = {
        "n_forecasts": len(r2_y),
        "r2_unit_mean_with_b0_sigma": _gaussian_score_summary(
            r2_y,
            r2_mu,
            b0_sig,
            z50=z50,
            z90=z90,
            inv_sqrt_pi=inv_sqrt_pi,
            inv_sqrt_2pi=inv_sqrt_2pi,
        ),
        "b0_unit_mean_with_r2_unit_sigma": _gaussian_score_summary(
            r2_y,
            b0_mu,
            r2_sig,
            z50=z50,
            z90=z90,
            inv_sqrt_pi=inv_sqrt_pi,
            inv_sqrt_2pi=inv_sqrt_2pi,
        ),
    }

    saved_horizons: dict[str, Any] = {}
    for h_str in ("1", "3", "5", "10"):
        h_src = h25_rev["forecasts"]["primary_c1_c5"]["summary"]["horizons"][h_str]
        saved_horizons[h_str] = {
            m: {
                "n_forecasts": int(h_src[m]["n_forecasts"]),
                "rmse": float(h_src[m]["rmse"]),
                "mae": float(h_src[m]["mae"]),
                "crps": float(h_src[m]["crps"]),
                "width_50": float(h_src[m]["width_50"]),
                "width_90": float(h_src[m]["width_90"]),
                "coverage_50": float(h_src[m]["coverage_50"]),
                "coverage_90": float(h_src[m]["coverage_90"]),
            }
            for m in target_models
        }

    return {
        "horizon": 5,
        "n_forecasts": 7086,
        "max_reconcile_diff": max_reconcile_diff,
        "models": model_audits,
        "paired_probabilistic_ci": paired_probabilistic_ci,
        "swapped_scale_sensitivity": swapped_scale_sensitivity,
        "horizons_saved_mixture": saved_horizons,
    }, h25_rev


def _observed_hard_usage(
    parquet_path: Path,
    event_ids: Sequence[str],
) -> dict[str, Any]:
    df = pd.read_parquet(parquet_path, columns=["session_id", "driver_id", "race_lap", "obs_compound"])
    df = df.drop_duplicates(subset=["session_id", "driver_id", "race_lap"])

    per_race_rates: list[float] = []
    for eid in sorted(event_ids):
        ev = df.loc[df["session_id"].eq(eid)]
        if ev.empty:
            raise ValueError(f"event {eid} missing from {parquet_path}")
        is_hard = ev["obs_compound"].astype("string").str.upper().eq("HARD").fillna(False)
        drv_used_hard = is_hard.groupby(ev["driver_id"], sort=True).any()
        per_race_rates.append(float(drv_used_hard.mean()))

    arr = np.asarray(per_race_rates, dtype=np.float64)
    maj_n = int(np.sum(arr >= 0.5))
    any_n = int(np.sum(arr > 0.0))
    return {
        "n_events": len(per_race_rates),
        "driver_hard_rate_mean": float(np.mean(arr)),
        "driver_hard_rate_median": float(np.median(arr)),
        "majority_hard_races_n": maj_n,
        "majority_hard_races_rate": float(maj_n / len(per_race_rates)),
        "any_hard_races_n": any_n,
    }


def _confusion_metrics(pairs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Compute binary {1, 2} stop-count confusion matrix, recalls, balanced accuracy, and Cohen's kappa."""
    n = len(pairs)
    if n <= 0:
        raise ValueError("confusion metrics require non-empty pairs")
    for actual, pred in pairs:
        if actual not in (1, 2) or pred not in (1, 2):
            raise ValueError(f"stop counts must be in {{1, 2}}, got actual={actual}, pred={pred}")

    c11 = sum(1 for a, p in pairs if a == 1 and p == 1)
    c12 = sum(1 for a, p in pairs if a == 1 and p == 2)
    c21 = sum(1 for a, p in pairs if a == 2 and p == 1)
    c22 = sum(1 for a, p in pairs if a == 2 and p == 2)

    match_rate = (c11 + c22) / n
    recall_1stop = c11 / (c11 + c12) if (c11 + c12) > 0 else 0.0
    recall_2stop = c22 / (c21 + c22) if (c21 + c22) > 0 else 0.0
    balanced_accuracy = 0.5 * (recall_1stop + recall_2stop)
    chance = ((c11 + c12) * (c11 + c21) + (c21 + c22) * (c12 + c22)) / (n * n)
    denom = 1.0 - chance
    cohens_kappa = (match_rate - chance) / denom if abs(denom) > 1e-15 else 0.0

    return {
        "n": n,
        "c11": c11,
        "c12": c12,
        "c21": c21,
        "c22": c22,
        "match_rate": float(match_rate),
        "recall_1stop": float(recall_1stop),
        "recall_2stop": float(recall_2stop),
        "balanced_accuracy": float(balanced_accuracy),
        "cohens_kappa": float(cohens_kappa),
    }


def _summarize_strategy_arm(events: Sequence[Mapping[str, Any]], arm_key: str) -> dict[str, Any]:
    pairs = [(int(ev["modal_clean_stops"]), int(ev["arms"][arm_key]["n_stops"])) for ev in events]
    gaps = np.asarray(
        [
            abs(float(ev["arms"][arm_key]["first_stop_lap"]) - float(ev["actual_first_stop_median"]))
            for ev in events
        ],
        dtype=np.float64,
    )
    has_compounds = all("compounds" in ev["arms"][arm_key] for ev in events)
    hard_rate = (
        float(np.mean([int(0 in ev["arms"][arm_key]["compounds"]) for ev in events]))
        if has_compounds
        else None
    )
    cm = _confusion_metrics(pairs)
    return {
        "n_events": len(events),
        "hard_usage_rate": hard_rate,
        "gap_median_laps": float(np.median(gaps)),
        "gap_mean_laps": float(np.mean(gaps)),
        "modal_stop_agreement_rate": cm["match_rate"],
        "confusion": cm,
    }


def _compute_strategy_audits(
    repo_root: Path,
    h25_rev: Mapping[str, Any],
    sources: dict[str, dict[str, str]],
) -> dict[str, Any]:
    ra_path = (repo_root / FROZEN_ROUTE_A_EVAL_JSON).resolve()
    ra = _read_json(ra_path)
    if ra.get("schema") != "apexpinn.route_a_eval/v1":
        raise ValueError(f"unexpected route_a_eval schema: {ra.get('schema')!r}")
    sources["route_a_eval"] = {
        "path": ra_path.relative_to(repo_root).as_posix(),
        "sha256": digest(ra_path),
    }
    bundle_dir = (repo_root / DEFAULT_R2_BUNDLE_DIR).resolve()
    manifest_files = _read_json(bundle_dir / "sha256_manifest.json")["files"]
    cb_path = bundle_dir / "calibration_bundle.json"
    if digest(cb_path) != str(manifest_files["calibration_bundle.json"]["sha256"]):
        raise ValueError("R2 calibration_bundle.json SHA-256 mismatch against sha256_manifest.json")
    cb = _read_json(cb_path)
    if cb.get("schema") != "apexpinn.r2_calibration_bundle/v1":
        raise ValueError(f"unexpected calibration_bundle schema: {cb.get('schema')!r}")
    s2_pooled_path = (repo_root / DEFAULT_POOLED_OUT_DIR / "review.json").resolve()
    s2_pooled_rev = _read_json(s2_pooled_path)
    if s2_pooled_rev.get("schema") != "apexpinn.route_a_stage2_pooled_review/v1":
        raise ValueError(f"unexpected pooled stage2 schema: {s2_pooled_rev.get('schema')!r}")

    dev_primary = [ev for ev in ra["events"] if ev.get("stratum") == "primary_clean_green_1_or_2_stop"]
    if len(dev_primary) != 29:
        raise ValueError(f"expected 29 Dev primary events, got {len(dev_primary)}")

    dev_matched = [ev for ev in dev_primary if ev["arms"].get("global_b0_emp_pava_mean") is not None]
    excluded = sorted(
        str(ev["event_id"]) for ev in dev_primary if ev["arms"].get("global_b0_emp_pava_mean") is None
    )
    if excluded != ["2024_melbourne"] or len(dev_matched) != 28:
        raise ValueError(f"unexpected Dev matched N=28 exclusion: {excluded} (n={len(dev_matched)})")

    dev_29_summary = {
        ("always_1_stop" if arm == "global_naive_midpoint" else arm): {
            "source_arm": arm,
            **_summarize_strategy_arm(dev_primary, arm),
        }
        for arm in DEV_STRATEGY_ARMS
    }
    dev_28_summary = {
        ("always_1_stop" if arm == "global_naive_midpoint" else arm): {
            "source_arm": arm,
            **_summarize_strategy_arm(dev_matched, arm),
        }
        for arm in DEV_MATCHED_ARMS
    }

    h25_events = list(h25_rev["strategy"]["primary_c1_c5"]["events"])
    if len(h25_events) != 16:
        raise ValueError(f"expected 16 primary 2025 strategy events, got {len(h25_events)}")
    h25_clean = [ev for ev in h25_events if ev.get("stratum") == "primary_clean_green_1_or_2_stop"]
    if len(h25_clean) != 13:
        raise ValueError(f"expected 13 clean 2025 strategy events, got {len(h25_clean)}")
    h25_c6 = list(h25_rev["strategy"]["sensitivity_c6_to_c5"]["events"])
    if len(h25_c6) != 3:
        raise ValueError(f"expected 3 C6->C5 sensitivity strategy events, got {len(h25_c6)}")

    h25_ex_lusail = [ev for ev in h25_events if str(ev["event_id"]) != "2025_lusail"]
    if len(h25_ex_lusail) != 15:
        raise ValueError(f"expected 15 ex-Lusail primary 2025 strategy events, got {len(h25_ex_lusail)}")

    def _event_gap_diffs(events_subset: Sequence[Mapping[str, Any]]) -> np.ndarray:
        return np.asarray(
            [
                abs(
                    float(ev["arms"]["r2_unit_mean"]["first_stop_lap"])
                    - float(ev["actual_first_stop_median"])
                )
                - abs(
                    float(ev["arms"]["b0_unit_mean"]["first_stop_lap"])
                    - float(ev["actual_first_stop_median"])
                )
                for ev in events_subset
            ],
            dtype=np.float64,
        )

    r2_h2_flip_costs: list[float] = []
    r2_h2_stds: list[float] = []
    r2_h2_stop_changed = 0
    for ev in h25_events:
        arm_m = ev["arms"]["r2_h2_mean"]
        arm_p = ev["arms"]["r2_h2_p90"]
        r2_h2_stds.extend([float(arm_m["std_s"]), float(arm_p["std_s"])])
        if arm_m["strategy_id"] != arm_p["strategy_id"]:
            r2_h2_flip_costs.append(float(arm_p["mean_s"]) - float(arm_m["mean_s"]))
        if int(arm_m["n_stops"]) != int(arm_p["n_stops"]):
            r2_h2_stop_changed += 1

    emp = cb["empirical_offsets"]
    sev_map = cb["circuit_severity"]
    clipped_circuits = sorted(k for k, v in sev_map.items() if abs(float(v["severity_scale"]) - 0.4) < 1e-6)
    primary_clipped = sorted(
        str(ev["circuit_id"]) for ev in h25_events if str(ev["circuit_id"]) in clipped_circuits
    )
    high_lr_crossovers = dict(
        s2_pooled_rev["gates"]["raw_strategy_sanity"]["table_crossover_summary"]["high_lr_folds"]
    )

    h4_all = h25_rev["strategy"]["primary_c1_c5"]["summary"]["h4_all"]
    strat_summary = h25_rev["strategy"]["primary_c1_c5"]["summary"]
    n_rollouts = int(
        strat_summary.get("n_rollouts")
        or h25_rev["provenance"].get("strategy_n_rollouts")
        or DEFAULT_STRATEGY_N_ROLLOUTS
    )
    if n_rollouts < 1:
        raise ValueError(f"expected positive n_rollouts for holdout MC SE, got {n_rollouts}")
    ra_2024_prim_2s = [
        ev
        for ev in ra["events"]
        if str(ev["event_id"]).startswith("2024_")
        and ev.get("stratum") == "primary_clean_green_1_or_2_stop"
        and int(ev["modal_clean_stops"]) == 2
    ]
    h2_2024_primary_recall = {
        "n_two_stop_races": len(ra_2024_prim_2s),
        "base_two_stop_recall": (
            float(sum(int(ev["arms"]["global_m2_emp_pava_mean"]["n_stops"]) == 2 for ev in ra_2024_prim_2s))
            / float(len(ra_2024_prim_2s))
        ),
        "h2_two_stop_recall": (
            float(
                sum(
                    int(ev["arms"]["global_m2_h2_sev_emp_pava_mean"]["n_stops"]) == 2
                    for ev in ra_2024_prim_2s
                )
            )
            / float(len(ra_2024_prim_2s))
        ),
    }
    return {
        "hard_usage_min": float(HARD_USAGE_MIN),
        "dev_primary_29": dev_29_summary,
        "dev_matched_28": {
            "excluded_events": excluded,
            "arms": dev_28_summary,
        },
        "dev_h2_2024_primary_two_stop_recall": h2_2024_primary_recall,
        "holdout_2025_primary_16": {
            arm: _summarize_strategy_arm(h25_events, arm) for arm in HOLDOUT_STRATEGY_ARMS
        },
        "holdout_2025_primary_ex_lusail_15": {
            arm: _summarize_strategy_arm(h25_ex_lusail, arm) for arm in HOLDOUT_STRATEGY_ARMS
        },
        "holdout_2025_clean_13": {
            arm: _summarize_strategy_arm(h25_clean, arm) for arm in HOLDOUT_STRATEGY_ARMS
        },
        "holdout_2025_c6_3": {arm: _summarize_strategy_arm(h25_c6, arm) for arm in HOLDOUT_STRATEGY_ARMS},
        "holdout_2025_r2_h2_mean_vs_p90_gaps": {
            "n_rollouts": n_rollouts,
            "n_events": len(h25_events),
            "n_flipped": len(r2_h2_flip_costs),
            "n_stop_changed": r2_h2_stop_changed,
            "median_mean_cost_s": float(np.median(r2_h2_flip_costs)),
            "min_mean_cost_s": float(np.min(r2_h2_flip_costs)),
            "max_mean_cost_s": float(np.max(r2_h2_flip_costs)),
            "rollout_std_min_s": float(np.min(r2_h2_stds)),
            "rollout_std_max_s": float(np.max(r2_h2_stds)),
            "single_arm_mc_se_min_s": float(np.min(r2_h2_stds) / math.sqrt(float(n_rollouts))),
            "single_arm_mc_se_max_s": float(np.max(r2_h2_stds) / math.sqrt(float(n_rollouts))),
        },
        "holdout_2025_gap_exact_sign_flip": {
            "primary_16_p_two_sided": _exact_sign_flip_p_value(_event_gap_diffs(h25_events)),
            "ex_lusail_15_p_two_sided": _exact_sign_flip_p_value(_event_gap_diffs(h25_ex_lusail)),
            "clean_13_p_two_sided": _exact_sign_flip_p_value(_event_gap_diffs(h25_clean)),
        },
        "frozen_calibration_details": {
            "delta_b_medium_vs_hard_s": float(emp["delta_b_medium_vs_hard_s"]),
            "delta_b_soft_vs_medium_s": float(emp["delta_b_soft_vs_medium_s"]),
            "n_pairs_hm": int(emp["n_pairs_hm"]),
            "n_pairs_mh": int(emp["n_pairs_mh"]),
            "n_pairs_ms": int(emp["n_pairs_ms"]),
            "n_pairs_sm": int(emp["n_pairs_sm"]),
            "n_circuits_total": len(sev_map),
            "clipped_floor_0p4_circuits": clipped_circuits,
            "primary_2025_clipped_circuits": primary_clipped,
        },
        "stage2_high_lr_crossovers": high_lr_crossovers,
        "holdout_2025_h4_extra": {
            "global_boot_r2_ens30_p90": dict(h4_all["global_boot_r2_ens30_p90"]),
            "global_pit_shift_r2_h2_p90": dict(h4_all["global_pit_shift_r2_h2_p90"]),
        },
    }


def _compute_pava_alteration_audit(
    repo_root: Path,
    h25_rev: Mapping[str, Any],
    sources: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Audit how often lapwise PAVA alters min-anchored frozen R2 shapes across 2025 races."""
    bundle_dir = (repo_root / DEFAULT_R2_BUNDLE_DIR).resolve()
    manifest_files = _read_json(bundle_dir / "sha256_manifest.json")["files"]
    bundle = load_r2_frozen_bundle(bundle_dir)
    for key_name, fname in (
        ("holdout_2025_r2_static_spec", "static_spec.json"),
        ("holdout_2025_r2_calibration_bundle", "calibration_bundle.json"),
    ):
        fpath = bundle_dir / fname
        actual_sha = digest(fpath)
        if actual_sha != str(manifest_files[fname]["sha256"]):
            raise ValueError(f"R2 {fname} SHA-256 mismatch against sha256_manifest.json")
        sources[key_name] = {
            "path": fpath.relative_to(repo_root).as_posix(),
            "sha256": actual_sha,
        }

    elig_map = {str(row["event_id"]): row for row in h25_rev["eligibility"]}
    events_spec = bundle.calibration_bundle["events_2025"]
    offsets = np.asarray(
        bundle.calibration_bundle["empirical_offsets"]["offsets_hms_s"],
        dtype=np.float64,
    )[None, :, None]
    primary_events = list(h25_rev["strategy"]["primary_c1_c5"]["events"])
    if len(primary_events) != 16:
        raise ValueError(f"expected 16 primary 2025 strategy events, got {len(primary_events)}")

    altered_chunks: list[np.ndarray] = []
    delta_chunks: list[np.ndarray] = []
    early_mask_chunks: list[np.ndarray] = []
    max_reconcile_diff = 0.0
    total_laps = 0

    for ev in primary_events:
        eid = str(ev["event_id"])
        race_len = int(ev["race_length"])
        total_laps += race_len
        alloc = dict(events_spec[eid]["raw_compounds"])
        if alloc != dict(elig_map[eid]["raw_allocation"]):
            raise ValueError(f"allocation mismatch between static_spec and 2025 review for {eid}")

        extracted = extract_r2_raw_race_values(
            bundle,
            event_id=eid,
            allocation=alloc,
            race_length=race_len,
            mode=PRIMARY_STRATUM,
            raw_energy_index=None,
        )
        tbl = build_r2_race_tables(
            bundle,
            event_id=eid,
            allocation=alloc,
            race_length=race_len,
            mode=PRIMARY_STRATUM,
            severity_arm="unit",
            raw_energy_index=None,
        )
        if extracted is None or tbl is None:
            raise RuntimeError(f"unexpected None R2 tables for primary event {eid}")
        raw_vals = extracted[0]
        mono_vals = project_tables_monotone_pava(raw_vals)
        reconcile_diff = float(np.max(np.abs((mono_vals + offsets) - tbl.values_s)))
        max_reconcile_diff = max(max_reconcile_diff, reconcile_diff)
        if reconcile_diff > 1e-12:
            raise ValueError(f"PAVA audit table mismatch on {eid}: {reconcile_diff}")

        delta = mono_vals - raw_vals
        altered = np.abs(delta) > 1e-12
        tau_idx = np.arange(1, race_len + 1, dtype=np.int64)
        early = np.broadcast_to(tau_idx <= 5, raw_vals.shape)
        altered_chunks.append(altered)
        delta_chunks.append(delta)
        early_mask_chunks.append(early)

    altered_all = np.concatenate(altered_chunks, axis=2)
    delta_all = np.concatenate(delta_chunks, axis=2)
    early_all = np.concatenate(early_mask_chunks, axis=2)
    later_all = ~early_all

    total_cells = int(altered_all.size)
    altered_cells = int(np.sum(altered_all))
    early_total = int(np.sum(early_all))
    later_total = int(np.sum(later_all))
    early_altered = int(np.sum(altered_all & early_all))
    later_altered = int(np.sum(altered_all & later_all))

    by_role: dict[str, Any] = {}
    for role_idx, role_name in enumerate(DRY_NOMINATION_KEYS):
        role_alt = altered_all[:, role_idx, :]
        role_del = delta_all[:, role_idx, :]
        role_early = early_all[:, role_idx, :]
        by_role[role_name] = {
            "total_cells": int(role_alt.size),
            "altered_cells": int(np.sum(role_alt)),
            "altered_pct": 100.0 * float(np.mean(role_alt)),
            "mean_delta_s": float(np.mean(role_del)),
            "early_tau_le_5_total_cells": int(np.sum(role_early)),
            "early_tau_le_5_altered_cells": int(np.sum(role_alt & role_early)),
            "early_tau_le_5_altered_pct": 100.0 * float(np.sum(role_alt & role_early) / np.sum(role_early)),
            "early_tau_le_5_mean_delta_s": float(np.mean(role_del[role_early])),
        }

    return {
        "n_races": len(primary_events),
        "n_members": int(altered_all.shape[0]),
        "total_race_laps": total_laps,
        "total_cells": total_cells,
        "altered_cells": altered_cells,
        "altered_pct": 100.0 * float(altered_cells / total_cells),
        "early_tau_le_5": {
            "total_cells": early_total,
            "altered_cells": early_altered,
            "altered_pct": 100.0 * float(early_altered / early_total),
        },
        "later_tau_gt_5": {
            "total_cells": later_total,
            "altered_cells": later_altered,
            "altered_pct": 100.0 * float(later_altered / later_total),
        },
        "by_role": by_role,
        "max_reconcile_diff": max_reconcile_diff,
    }


def compute_diagnostics(
    *,
    repo_root: Path = Path("."),
    out_path: Path = DEFAULT_OUT_PATH,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute all zero-fit post-hoc paper diagnostics from verified saved artifacts."""
    resolved_root = repo_root.resolve()
    resolved_out = out_path if out_path.is_absolute() else (resolved_root / out_path).resolve()
    sources: dict[str, dict[str, str]] = {}

    event_to_circuit = _load_event_to_circuit_map(resolved_root, sources)
    stage2_boot = _compute_stage2_bootstrap(
        resolved_root, event_to_circuit, sources, n_resamples=n_resamples, seed=seed
    )
    holdout_unc, h25_rev = _compute_holdout_uncertainty(
        resolved_root, sources, n_resamples=n_resamples, seed=seed
    )
    dev_m2_unc = _compute_dev_m2_v1_h5_uncertainty(resolved_root, h25_rev, sources)
    strategy_audits = _compute_strategy_audits(resolved_root, h25_rev, sources)
    pava_audit = _compute_pava_alteration_audit(resolved_root, h25_rev, sources)

    dev_primary_ids = [
        ev["event_id"]
        for ev in _read_json(resolved_root / FROZEN_ROUTE_A_EVAL_JSON)["events"]
        if ev.get("stratum") == "primary_clean_green_1_or_2_stop"
    ]
    h25_primary_ids = [ev["event_id"] for ev in h25_rev["strategy"]["primary_c1_c5"]["events"]]

    dev_f1_pq = (resolved_root / DEFAULT_GOLD_DEV_MID_DIR / "F1" / "laps.parquet").resolve()
    h25_pq = (resolved_root / DEFAULT_GOLD_HOLDOUT_2025_PARQUET).resolve()
    h25_pq_sha = digest(h25_pq)
    if h25_pq_sha != str(h25_rev["provenance"]["holdout_gold_sha256"]):
        raise ValueError("2025 holdout Gold laps.parquet SHA-256 mismatch")
    sources["gold_holdout_2025_laps"] = {
        "path": h25_pq.relative_to(resolved_root).as_posix(),
        "sha256": h25_pq_sha,
    }

    observed_hard = {
        "dev_primary_29": _observed_hard_usage(dev_f1_pq, dev_primary_ids),
        "holdout_2025_primary_16": _observed_hard_usage(h25_pq, h25_primary_ids),
    }

    payload: dict[str, Any] = {
        "schema": "apexpinn.paper_posthoc_diagnostics/v1",
        "evidence": "Observed",
        "zero_fit": True,
        "sources": dict(sorted(sources.items())),
        "stage2_circuit_bootstrap": stage2_boot,
        "dev_m2_v1_h5_uncertainty": dev_m2_unc,
        "holdout_2025_uncertainty": holdout_unc,
        "pava_alteration_audit": pava_audit,
        "observed_hard_usage": observed_hard,
        "strategy_audits": strategy_audits,
    }
    write_json(resolved_out, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = compute_diagnostics(
        repo_root=args.repo,
        out_path=args.out,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "schema": result["schema"],
                "out": str(args.out),
                "swapped_scale_sensitivity": result["holdout_2025_uncertainty"]["swapped_scale_sensitivity"],
                "pava_alteration_audit": result["pava_alteration_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
