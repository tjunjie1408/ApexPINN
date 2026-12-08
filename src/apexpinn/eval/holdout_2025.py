"""Zero-fit one-shot 2025 temporal holdout evaluation for frozen R2 (PLAN T18)."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import yaml

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.contracts import Decisions, SimulationOutput, load_decisions
from apexpinn.data import manifest as mf
from apexpinn.data.extract import BRONZE_FILES
from apexpinn.data.gold import (
    _decisions_hash,
    _normalize,
    _proxy_values,
    _valid_proxy,
    _validate_silver,
    event_eligibility,
)
from apexpinn.data.guards import _one_stint, _rejection_reason
from apexpinn.data.silver import PRIMARY_KEY, build_silver
from apexpinn.eval.protocol import (
    ForecastRecord,
    OriginAudit,
    paired_comparison,
    score_forecasts,
    summarize_origins,
)
from apexpinn.eval.route_a_eval import (
    EVENT_BOOTSTRAP_DRAWS,
    EVENT_BOOTSTRAP_SEED,
    PRIMARY,
    SECONDARY,
    _aggregate_global_h4,
    _aggregate_route_a_arm,
)
from apexpinn.eval.strategy_eval import EventReference, _best_summary, _kendall_tau, _rank_by_metric
from apexpinn.models.ode_model import FORECAST_PAD, _pad_edge, _round_up, _solve_at
from apexpinn.models.r2_freeze import (
    DEFAULT_GOLD_MID_ROOT,
    DEFAULT_R2_BUNDLE_DIR,
    SOURCE_FOLDS,
    LoadedR2Bundle,
    _clip_normalize,
    _resolve_severity_scale,
    build_r2_race_tables,
    load_r2_frozen_bundle,
)
from apexpinn.models.stints import anchor_offset as _array_anchor
from apexpinn.models.stints import build_prediction
from apexpinn.physics.residuals import COMPOUNDS, PhysicsParams, observation
from apexpinn.sim.c6_policy import (
    DEFAULT_ALLOCATION_PATH,
    DEFAULT_HOLD_R2_POLICY_PATH,
    PRIMARY_STRATUM,
    SENSITIVITY_STRATUM,
    is_nonconsecutive_allocation,
    load_holdout_r2_policy,
    resolve_allocation_for_strategy,
    resolve_compound_for_forecast,
)
from apexpinn.sim.pit_loss import PitLossEstimate
from apexpinn.sim.reference_numpy import simulate_numpy
from apexpinn.sim.simulator import RaceConfig, simulate
from apexpinn.sim.strategies import generate_global_candidate_strategies
from apexpinn.sim.tables import (
    DRY_NOMINATION_KEYS,
    build_race_tables_from_b0,
    derive_table_variant,
    recover_b0_fold_parameters,
)

DEFAULT_HOLDOUT_BRONZE_ROOT = Path("data/bronze_holdout_2025")
DEFAULT_HOLDOUT_SILVER_ROOT = Path("data/silver_holdout_2025")
DEFAULT_HOLDOUT_GOLD_ROOT = Path("data/gold_holdout_2025")
DEFAULT_HOLDOUT_OUT_DIR = Path("data/reviews/holdout_2025_r2_20261202")
DEFAULT_HOLDOUT_REPORT_PATH = Path("reports/holdout_2025.md")
DEFAULT_BASELINE_MID_PARQUET = Path("data/cloud_baselines/phi_mid.parquet")
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
PROTECTED_DIRS = ("configs", "experiments", "src", "scripts", "tests", "paper")
HORIZONS_ALL = (1, 3, 5, 10)
SOLVE_CHUNK_SIZE = 256
DEFAULT_STRATEGY_N_ROLLOUTS = 256


@dataclass(frozen=True)
class _ForecastGroupSpec:
    """Stacked PhysicsParams sharing identical (lower, upper, rtol, atol, max_steps)."""

    group_id: str
    member_indices: tuple[int, ...]
    lower: float
    upper: float
    rtol: float
    atol: float
    max_steps: int
    stacked_physics: PhysicsParams
    member_noise_s: np.ndarray


@dataclass(frozen=True)
class R2ForecastEngine:
    """Compiled batched 30-member forward ODE solver parameterized per normalizer group."""

    bundle: LoadedR2Bundle
    groups: tuple[_ForecastGroupSpec, ...]
    member_noise_s: np.ndarray
    n_members: int


def _resolve_repo_path(path: str | Path, repo_root: Path) -> Path:
    p = Path(path)
    return p.resolve() if p.is_absolute() else (repo_root / p).resolve()


def _check_safe_holdout_paths(
    *,
    repo_root: Path,
    bronze_root: Path,
    silver_root: Path,
    gold_root: Path,
    out_dir: Path,
    report_path: Path,
) -> None:
    resolved_repo = repo_root.resolve()
    forbidden_dev_paths = (
        resolved_repo / "data" / "bronze",
        resolved_repo / "data" / "gold_development_frozen_v1",
        resolved_repo / "data" / "frozen_predictors",
    )
    for write_target in (silver_root, gold_root, out_dir, report_path):
        wt = write_target.resolve()
        if wt == bronze_root.resolve() or wt.is_relative_to(bronze_root.resolve()):
            raise ValueError(f"refusing to write holdout artifact inside Bronze root: {wt}")
        for base in (resolved_repo, Path.cwd().resolve()):
            for name in PROTECTED_DIRS:
                target = (base / name).resolve()
                if wt == target or wt.is_relative_to(target):
                    raise ValueError(f"refusing to write holdout artifact into protected path: {wt}")
            reports_dir = (base / "reports").resolve()
            if write_target is not report_path and (wt == reports_dir or wt.is_relative_to(reports_dir)):
                raise ValueError(f"refusing to write non-report holdout directory inside reports/: {wt}")
        for dev in forbidden_dev_paths:
            dev_res = dev.resolve()
            if wt == dev_res or wt.is_relative_to(dev_res):
                raise ValueError(f"refusing to write into frozen development path: {wt}")


def _check_one_shot_guard(
    out_dir: Path,
    report_path: Path,
    *,
    allow_superseded_rerun: bool,
    superseded_reason: str | None,
) -> None:
    existing = [
        p
        for p in (
            out_dir / "review.json",
            out_dir / "verification.json",
            report_path,
        )
        if p.exists()
    ]
    if existing and not (allow_superseded_rerun and superseded_reason and superseded_reason.strip()):
        joined = ", ".join(str(p) for p in existing)
        raise FileExistsError(
            f"One-shot holdout guard triggered; existing artifacts found ({joined}). "
            "Rerunning T18 requires explicit allow_superseded_rerun=True with a logged superseded_reason."
        )


def prepare_holdout_2025_datasets(
    *,
    bronze_root: Path,
    silver_root: Path,
    gold_root: Path,
    decisions: Decisions,
    allocations: Mapping[str, Mapping[str, str]],
    bundle: LoadedR2Bundle,
    decisions_path: Path,
    allocations_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build 2025 Silver and zero-fit Holdout Gold parquets/manifests from verified 2025 Bronze."""
    if len(decisions.holdout_events) != 24:
        raise ValueError(f"expected 24 configured 2025 holdout events, got {len(decisions.holdout_events)}")
    phi = float(decisions.phi_mid)
    all_dev_norm = bundle.normalizer["all_dev"]
    dev_lower = float(all_dev_norm["lower"])
    dev_upper = float(all_dev_norm["upper"])
    required = BRONZE_FILES

    inputs: dict[str, Any] = {}
    silver_frames: list[pd.DataFrame] = []
    silver_root.mkdir(parents=True, exist_ok=True)
    gold_root.mkdir(parents=True, exist_ok=True)

    for event_id in sorted(decisions.holdout_events):
        event_dir = bronze_root / event_id
        problems = mf.verify_event(event_dir, required_files=required)
        if problems:
            raise ValueError(f"{event_id}: 2025 Bronze verification failed: {problems}")
        manifest = mf.read_manifest(event_dir)
        if manifest is None or manifest.get("event_id") != event_id:
            raise ValueError(f"{event_id}: 2025 Bronze manifest event_id mismatch")
        if int(manifest.get("season", -1)) != 2025:
            raise ValueError(f"{event_id}: expected season 2025 in Bronze manifest")
        source_sha = mf.sha256_file(event_dir / "manifest.json")
        inputs[event_id] = {
            "bronze_directory": str(event_dir),
            "manifest_sha256": source_sha,
            "event_name": manifest.get("event_name", ""),
            "laps_rows": int(manifest["files"]["laps.parquet"]["rows"]),
        }

        frame = build_silver(
            *(pd.read_parquet(event_dir / name) for name in required),
            event_id=event_id,
            decisions=decisions,
            allocation=allocations[event_id],
            phi=phi,
            source_version=source_sha,
        )
        if not frame["dataset_split"].eq("holdout").all():
            raise ValueError(f"{event_id}: expected dataset_split == 'holdout'")
        ev_silver_dir = silver_root / event_id / "phi_mid"
        (ev_silver_dir / "manifest.json").unlink(missing_ok=True)
        silver_meta = mf.write_parquet(frame, ev_silver_dir / "laps.parquet")
        mf.write_manifest(
            ev_silver_dir,
            {
                "schema": "apexpinn.silver_holdout_manifest/v1",
                "event_id": event_id,
                "phi": phi,
                "bronze_manifest_sha256": source_sha,
                "files": {"laps.parquet": silver_meta},
                "scored_laps": int(frame["is_scored_lap"].sum()),
                "normalization": "NOT FITTED; zero-fit holdout preparation",
            },
        )
        silver_frames.append(frame)

    silver = pd.concat(silver_frames, ignore_index=True).sort_values(list(PRIMARY_KEY)).reset_index(drop=True)
    _validate_silver(silver, decisions)

    # Zero-fit feature eligibility and read-only all_dev proxy annotation (model folds use fold bounds).
    elig_df = event_eligibility(silver).set_index("session_id")
    values = _proxy_values(silver, str(decisions.heat_load_proxy["formula"]))
    reasons = silver["session_id"].map(elig_df["reason"])
    missing = ~silver["proxy_telemetry_missing"].eq(False).fillna(False)
    reasons = reasons.mask(reasons.eq("") & missing, "missing_telemetry")
    reasons = reasons.mask(reasons.eq("") & ~_valid_proxy(values), "invalid_proxy")

    gold = silver.copy(deep=True)
    gold["proxy_speed_trap"] = _proxy_values(gold, "speed_trap")
    gold["proxy_q_heat"] = _normalize(values, dev_lower, dev_upper).where(reasons.eq(""))
    gold["proxy_q_clipped"] = _valid_proxy(values) & ((values < dev_lower) | (values > dev_upper))
    gold["feature_exclusion_reason"] = reasons
    gold["is_model_input_lap"] = gold["is_scored_lap"].eq(True) & reasons.eq("")
    gold["normalization_source"] = "frozen_all_dev_2023_2024_zero_fit"

    (gold_root / "manifest.json").unlink(missing_ok=True)
    gold_meta = mf.write_parquet(gold, gold_root / "laps.parquet")
    pit_map = bundle.calibration_bundle["pit_loss"]

    eligibility_records: list[dict[str, Any]] = []
    for event_id in sorted(decisions.holdout_events):
        ev = gold.loc[gold["session_id"].eq(event_id)]
        elig_row = elig_df.loc[event_id]
        raw_alloc = dict(allocations[event_id])
        has_c6 = any(raw_alloc.get(r) == "C6" for r in ("HARD", "MEDIUM", "SOFT"))
        nonconsec = is_nonconsecutive_allocation(raw_alloc)
        circuit = str(ev["circuit_id"].iloc[0])
        pit_status = str(pit_map[circuit]["status"]) if circuit in pit_map else "unsupported"
        observed_compounds = sorted(str(x) for x in ev["obs_compound"].dropna().astype(str).unique())
        c_numbers = sorted(str(x) for x in ev["compound_c"].dropna().astype(str).unique())
        eligibility_records.append(
            {
                "event_id": event_id,
                "circuit_id": circuit,
                "fold": decisions.circuit_to_fold[circuit],
                "is_dry": bool(elig_row["is_dry"]),
                "telemetry_missing_share": float(elig_row["telemetry_missing_share"]),
                "eligible": bool(elig_row["eligible"]),
                "reason": str(elig_row["reason"]),
                "n_rows": int(len(ev)),
                "n_stints": int(ev["stint_id"].nunique()),
                "n_scored_laps": int(ev["is_scored_lap"].sum()),
                "n_model_input_laps": int(ev["is_model_input_lap"].sum()),
                "n_c6_laps": int(ev["compound_c"].eq("C6").sum()),
                "n_c6_stints": int(ev.loc[ev["compound_c"].eq("C6"), "stint_id"].nunique()),
                "raw_allocation": {r: raw_alloc[r] for r in ("HARD", "MEDIUM", "SOFT")},
                "observed_compounds": observed_compounds,
                "mapped_c_numbers": c_numbers,
                "has_c6": has_c6,
                "is_nonconsecutive": nonconsec,
                "pit_loss_2023_2024_status": pit_status,
                "h2_severity_scale_2023_2024": _resolve_severity_scale(
                    bundle, circuit, "h2_causal_2023_2024"
                ),
                "bronze_manifest_sha256": inputs[event_id]["manifest_sha256"],
            }
        )

    gold_receipt = {
        "schema": "apexpinn.holdout_2025_gold/v1",
        "evidence": "Observed",
        "zero_fit_on_holdout": True,
        "frozen_all_dev_bounds": {"lower": dev_lower, "upper": dev_upper},
        "config_sha256": mf.sha256_file(decisions_path),
        "allocations_sha256": mf.sha256_file(allocations_path),
        "bundle_manifest_sha256": digest(bundle.bundle_dir / "sha256_manifest.json"),
        "files": {"laps.parquet": gold_meta},
        "inputs": inputs,
        "eligibility": eligibility_records,
    }
    mf.write_manifest(gold_root, gold_receipt)
    return silver, gold, gold_receipt


def build_r2_forecast_engine(bundle: LoadedR2Bundle) -> R2ForecastEngine:
    """Group the 30 frozen R2 members by (lower, upper, rtol, atol, max_steps) for batched JIT solves."""
    folds_spec = bundle.static_spec["folds"]
    folds_norm = bundle.normalizer["folds"]
    grouped: dict[tuple[float, float, float, float, int], list[tuple[int, Any]]] = {}

    for fold in SOURCE_FOLDS:
        start_idx, end_idx = (int(x) for x in folds_spec[fold]["member_slice"])
        f_norm = folds_norm[fold]
        lo = float(f_norm["lower"])
        hi = float(f_norm["upper"])
        for global_idx in range(start_idx, end_idx):
            model = bundle.predictor.models[global_idx]
            key = (lo, hi, float(model.rtol), float(model.atol), int(model.max_steps))
            grouped.setdefault(key, []).append((global_idx, model))

    groups: list[_ForecastGroupSpec] = []
    for idx, ((lo, hi, rtol, atol, max_steps), items) in enumerate(sorted(grouped.items())):
        mem_ids = tuple(g_idx for g_idx, _ in items)
        phys_list = [m.physics for _, m in items]
        stacked = PhysicsParams(
            raw_k=jnp.stack([p.raw_k for p in phys_list], axis=0),
            raw_rho=jnp.stack([p.raw_rho for p in phys_list], axis=0),
            raw_gamma=jnp.stack([p.raw_gamma for p in phys_list], axis=0),
            raw_h_opt=jnp.stack([p.raw_h_opt for p in phys_list], axis=0),
            raw_kappa=jnp.stack([p.raw_kappa for p in phys_list], axis=0),
        )
        noises = np.asarray([float(m.noise_s) for _, m in items], dtype=np.float64)
        groups.append(
            _ForecastGroupSpec(
                group_id=f"G{idx}",
                member_indices=mem_ids,
                lower=lo,
                upper=hi,
                rtol=rtol,
                atol=atol,
                max_steps=max_steps,
                stacked_physics=stacked,
                member_noise_s=noises,
            )
        )
    return R2ForecastEngine(
        bundle=bundle,
        groups=tuple(groups),
        member_noise_s=bundle.predictor.member_noise_s(),
        n_members=len(bundle.predictor.models),
    )


def _solve_group_bucket_jit(
    stacked_physics: PhysicsParams,
    compound_batch: jax.Array,
    q_pad_batch: jax.Array,
    ts_pad_batch: jax.Array,
    rtol: float,
    atol: float,
    max_steps: int,
) -> jax.Array:
    """Solve one padded shape bucket over (batch_origins, group_members, T_pad) using Diffrax Tsit5."""

    def solve_one_origin(c_idx, q_pad, ts_pad):
        def solve_one_member(phys):
            h, w = _solve_at(phys, c_idx, q_pad, ts_pad, rtol, atol, max_steps)
            return observation(phys, c_idx, h, w, 0.0)

        return jax.vmap(solve_one_member)(stacked_physics)

    return jax.vmap(solve_one_origin)(compound_batch, q_pad_batch, ts_pad_batch)


_SOLVE_GROUP_BUCKET = jax.jit(_solve_group_bucket_jit, static_argnums=(4, 5, 6))


@dataclass(frozen=True)
class PooledB0Comparator:
    """Zero-fit pooled 6-fold recovered B0 slopes and noise floor."""

    slopes_by_compound: dict[str, float]
    noise_s: float
    fold_count_by_compound: dict[str, int]
    model_hash: str
    parquet_sha256: str


def build_pooled_b0_comparator(
    *,
    parquet_path: Path = DEFAULT_BASELINE_MID_PARQUET,
    gold_root: Path = DEFAULT_GOLD_MID_ROOT,
) -> PooledB0Comparator:
    """Pool algebraically recovered B0 slopes across F1..F6 with zero fitting."""
    fold_params = recover_b0_fold_parameters(parquet_path, gold_root, folds=SOURCE_FOLDS)
    slopes: dict[str, float] = {}
    counts: dict[str, int] = {}
    for comp in COMPOUNDS:
        vals = [
            float(fold_params[f]["slopes_by_compound"][comp])
            for f in SOURCE_FOLDS
            if comp in fold_params[f]["slopes_by_compound"]
        ]
        if not vals:
            raise ValueError(f"missing recovered B0 slope across all folds for compound {comp}")
        slopes[comp] = float(np.mean(vals))
        counts[comp] = len(vals)
    noise_s = float(np.mean([float(fold_params[f]["noise_s"]) for f in SOURCE_FOLDS]))
    hash_payload = {
        "schema": "apexpinn.pooled_b0_comparator/v1",
        "slopes_by_compound": slopes,
        "noise_s": noise_s,
        "parquet_sha256": digest(parquet_path),
    }
    return PooledB0Comparator(
        slopes_by_compound=slopes,
        noise_s=noise_s,
        fold_count_by_compound=counts,
        model_hash=hashlib.sha256(json.dumps(hash_payload, sort_keys=True).encode()).hexdigest(),
        parquet_sha256=hash_payload["parquet_sha256"],
    )


def _anchor_ensemble_prediction(
    shape_hist: np.ndarray,
    shape_future: np.ndarray,
    y_hist: np.ndarray,
    member_noise_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Anchor heterogeneous ensemble members against y_hist using exact Gaussian-mixture variance."""
    n_members, n_hist = shape_hist.shape
    member_means = np.empty((n_members, shape_future.shape[1]), dtype=np.float64)
    member_sigmas = np.empty((n_members, shape_future.shape[1]), dtype=np.float64)
    for idx in range(n_members):
        b_m, var_m = _array_anchor(y_hist, shape_hist[idx])
        noise_m = float(member_noise_s[idx])
        sig_m = float(np.sqrt(max(var_m, noise_m**2) / n_hist + noise_m**2))
        member_means[idx] = b_m + shape_future[idx]
        member_sigmas[idx] = sig_m
    mean_s = np.mean(member_means, axis=0)
    sigma_s = np.sqrt(np.mean(member_sigmas**2, axis=0) + np.var(member_means, axis=0))
    return mean_s, sigma_s, member_means, member_sigmas


def evaluate_holdout_forecasts(
    gold: pd.DataFrame,
    *,
    engine: R2ForecastEngine,
    b0_comp: PooledB0Comparator,
    decisions: Decisions,
    eligibility_by_event: Mapping[str, Mapping[str, Any]],
    mode: str,
    gold_hash: str,
    policy_sha256: str,
    pre_holdout_git_commit: str,
    horizons: Sequence[int] = HORIZONS_ALL,
) -> dict[str, Any]:
    """Run zero-fit rolling causal forecasts for R2_{unit,h2} and B0_{unit,h2} under a C6 stratum."""
    if mode not in (PRIMARY_STRATUM, SENSITIVITY_STRATUM):
        raise ValueError(f"unsupported forecast mode {mode!r}")
    phi = float(decisions.phi_mid)
    k_min = int(decisions.k_min)
    bundle = engine.bundle
    b0_hash = b0_comp.model_hash
    r2_hash = str(bundle.static_spec["model_hash"])

    audit_rows: list[OriginAudit] = []
    # Origin candidate tasks passing strictly past-only validation.
    pending_tasks: list[dict[str, Any]] = []

    ordered_gold = gold.sort_values(list(PRIMARY_KEY), kind="stable")
    for event_id, ev_df in ordered_gold.groupby("session_id", sort=True):
        ev_meta = eligibility_by_event[str(event_id)]
        ev_eligible = bool(ev_meta["eligible"])
        ev_reason = str(ev_meta["reason"])
        circuit = str(ev_meta["circuit_id"])
        fold = decisions.circuit_to_fold[circuit]
        has_c6 = bool(ev_meta["has_c6"])
        nonconsec = bool(ev_meta["is_nonconsecutive"])

        for stint_id, raw_stint in ev_df.groupby("stint_id", sort=True):
            stint = _one_stint(raw_stint)
            raw_comps = stint["compound_c"].dropna().astype(str).unique()
            raw_comp = str(raw_comps[0]) if len(raw_comps) == 1 else "INVALID"
            max_stint_lap = int(stint["stint_lap"].max())

            for horizon in horizons:
                for t0 in range(k_min, max_stint_lap - int(horizon) + 1):
                    # Past-only metadata dict; y_true never read before origin check succeeds.
                    cond_base = {
                        "phi": phi,
                        "k_min": k_min,
                        "validation_only": False,
                        "config_status": decisions.status,
                        "evaluation_stage": "holdout_2025_oneshot",
                        "pre_holdout_git_commit": pre_holdout_git_commit,
                    }
                    inst_base = {
                        "method": "rolling original-lap holdout_2025/v1",
                        "gold_hash": gold_hash,
                        "normalization_hash": policy_sha256,
                        "evaluated_fold": fold,
                        "c6_stratum": mode,
                        "has_c6_event": has_c6,
                        "is_nonconsecutive_event": nonconsec,
                    }
                    pop_fields = {
                        "fold": fold,
                        "event_id": str(event_id),
                        "stint_id": str(stint_id),
                        "t0_original_lap": int(t0),
                        "horizon_actual_laps": int(horizon),
                    }

                    reason = ""
                    resolved_comp: str | None = None
                    comp_reason = ""
                    if not ev_eligible:
                        reason = f"event_ineligible: {ev_reason}"
                    else:
                        reason = _rejection_reason(stint, int(t0), int(horizon), k_min)

                    if not reason:
                        if len(raw_comps) != 1 or raw_comp == "INVALID":
                            reason = f"input_quality: missing_or_inconsistent_compound_{raw_comps.tolist()}"
                        else:
                            try:
                                resolved_comp, comp_reason = resolve_compound_for_forecast(
                                    raw_comp, mode=mode
                                )
                            except ValueError as exc:
                                reason = f"input_quality: {exc}"
                            else:
                                if resolved_comp is None:
                                    reason = comp_reason

                    # Strictly past-only slicing (`stint_lap <= t0`) BEFORE reading any past values.
                    past_tau = np.empty(0, dtype=np.float64)
                    past_y = np.empty(0, dtype=np.float64)
                    past_raw_e = np.empty(0, dtype=np.float64)
                    y_true = np.nan

                    if not reason:
                        past = stint.loc[stint["stint_lap"] <= t0]
                        first = past.iloc[0]
                        clean = past.loc[past["is_scored_lap"].eq(True)]
                        if int(first["stint_lap"]) != 1 or pd.isna(first["obs_fresh_tyre"]):
                            reason = "input_quality: stint_start_context_missing"
                        elif not clean["proxy_telemetry_missing"].eq(False).fillna(False).all():
                            reason = "input_quality: missing_telemetry"
                        else:
                            past_tau = clean["stint_lap"].to_numpy(dtype=np.float64, copy=True)
                            past_y = clean["proxy_y"].to_numpy(dtype=np.float64, copy=True)
                            past_raw_e = clean["proxy_energy_index"].to_numpy(dtype=np.float64, copy=True)
                            age_at_origin = float(past.loc[t0, "obs_tyre_life"])
                            if not np.isfinite(age_at_origin) or age_at_origin < 0:
                                reason = "input_quality: invalid_obs_tyre_life"
                            elif not (
                                np.isfinite(past_y).all()
                                and np.isfinite(past_raw_e).all()
                                and np.all(past_raw_e >= 0.0)
                            ):
                                reason = "input_quality: nonfinite_or_negative_past_proxy"
                            else:
                                y_true_val = float(stint.loc[t0 + horizon, "proxy_y"])
                                if not np.isfinite(y_true_val):
                                    reason = "target_nonfinite"
                                else:
                                    y_true = y_true_val

                    audit_rows.append(
                        OriginAudit(
                            fold=fold,
                            event_id=str(event_id),
                            stint_id=str(stint_id),
                            t0=int(t0),
                            horizon=int(horizon),
                            eligible=not reason,
                            reason=reason,
                            quantity={"metric": "origin_eligibility", "unit": "boolean"},
                            population=pop_fields,
                            conditions={**cond_base, "model": "R2"},
                            instrument={**inst_base, "model_hash": r2_hash},
                            status="Observed",
                        )
                    )

                    if not reason:
                        assert resolved_comp is not None
                        c_idx = COMPOUNDS.index(resolved_comp)
                        tau_future = np.arange(t0 + 1, t0 + horizon + 1, dtype=np.float64)
                        ts = np.concatenate([past_tau, tau_future])
                        n_ts = int(ts.shape[0])
                        k_knots = int(t0 + horizon)
                        k_pad = _round_up(k_knots, FORECAST_PAD)
                        ts_pad_len = _round_up(n_ts, FORECAST_PAD)
                        ts_pad = _pad_edge(ts, ts_pad_len)

                        tau_all = np.arange(k_knots + 1, dtype=np.float64)
                        window = past_tau > (t0 - 3)
                        q_pads: dict[str, np.ndarray] = {}
                        for grp in engine.groups:
                            q_hist = _clip_normalize(past_raw_e, grp.lower, grp.upper)
                            q_bar = float(np.mean(q_hist[window] if np.any(window) else q_hist[-1:]))
                            interp = np.interp(tau_all, past_tau, q_hist)
                            q_knots = np.where(tau_all > t0, q_bar, interp)
                            q_pads[grp.group_id] = _pad_edge(q_knots, k_pad + 1)

                        pending_tasks.append(
                            {
                                "event_id": str(event_id),
                                "circuit_id": circuit,
                                "fold": fold,
                                "stint_id": str(stint_id),
                                "t0": int(t0),
                                "horizon": int(horizon),
                                "target_stint_lap": int(t0 + horizon),
                                "resolved_compound": resolved_comp,
                                "raw_compound": raw_comp,
                                "compound_resolution": comp_reason,
                                "c_idx": c_idx,
                                "n_hist": int(past_tau.shape[0]),
                                "n_ts": n_ts,
                                "past_tau": past_tau,
                                "tau_future": tau_future,
                                "past_y": past_y,
                                "y_true": y_true,
                                "ts_pad": ts_pad,
                                "q_pads": q_pads,
                                "bucket": (k_pad, ts_pad_len),
                                "h2_severity_scale": _resolve_severity_scale(
                                    bundle, circuit, "h2_causal_2023_2024"
                                ),
                                "pop_fields": pop_fields,
                                "cond_base": cond_base,
                                "inst_base": inst_base,
                            }
                        )

    # Batch-solve unit ODE shapes per padded bucket and normalizer group.
    records_r2_unit: list[ForecastRecord] = []
    records_r2_h2: list[ForecastRecord] = []
    records_b0_unit: list[ForecastRecord] = []
    records_b0_h2: list[ForecastRecord] = []

    if pending_tasks:
        n_tasks = len(pending_tasks)
        all_unit_g: list[np.ndarray] = [
            np.empty((engine.n_members, pending_tasks[i]["n_ts"]), dtype=np.float64) for i in range(n_tasks)
        ]
        by_bucket: dict[tuple[int, int], list[int]] = {}
        for i, task in enumerate(pending_tasks):
            by_bucket.setdefault(task["bucket"], []).append(i)

        for (_k_pad, _ts_pad_len), task_indices in sorted(by_bucket.items()):
            for start in range(0, len(task_indices), SOLVE_CHUNK_SIZE):
                chunk_idx = task_indices[start : start + SOLVE_CHUNK_SIZE]
                c_arr = jnp.asarray([pending_tasks[i]["c_idx"] for i in chunk_idx], dtype=jnp.int32)
                ts_arr = jnp.asarray(
                    np.stack([pending_tasks[i]["ts_pad"] for i in chunk_idx], axis=0), dtype=jnp.float64
                )
                for grp in engine.groups:
                    q_arr = jnp.asarray(
                        np.stack([pending_tasks[i]["q_pads"][grp.group_id] for i in chunk_idx], axis=0),
                        dtype=jnp.float64,
                    )
                    solved = _SOLVE_GROUP_BUCKET(
                        grp.stacked_physics,
                        c_arr,
                        q_arr,
                        ts_arr,
                        grp.rtol,
                        grp.atol,
                        grp.max_steps,
                    )
                    solved_np = np.asarray(jax.block_until_ready(solved), dtype=np.float64)
                    for pos, t_idx in enumerate(chunk_idx):
                        n_ts = pending_tasks[t_idx]["n_ts"]
                        for local_m, global_m in enumerate(grp.member_indices):
                            all_unit_g[t_idx][global_m] = solved_np[pos, local_m, :n_ts]

        for t_idx, task in enumerate(pending_tasks):
            g_unit = all_unit_g[t_idx]
            n_hist = task["n_hist"]
            past_y = task["past_y"]
            sev_h2 = float(task["h2_severity_scale"])
            resolved_comp = task["resolved_compound"]
            b0_slope = float(b0_comp.slopes_by_compound[resolved_comp])
            pop_fields = task["pop_fields"]
            cond_base = task["cond_base"]
            inst_base = task["inst_base"]

            g_unit_hist, g_unit_fut = g_unit[:, :n_hist], g_unit[:, n_hist:]
            for model_name, scale, out_list in (
                ("R2_unit", 1.0, records_r2_unit),
                ("R2_h2", sev_h2, records_r2_h2),
            ):
                mean_s, sigma_s, mem_means, mem_sigmas = _anchor_ensemble_prediction(
                    g_unit_hist * scale,
                    g_unit_fut * scale,
                    past_y,
                    engine.member_noise_s,
                )
                out_list.append(
                    ForecastRecord(
                        model=model_name,
                        fold=task["fold"],
                        event_id=task["event_id"],
                        stint_id=task["stint_id"],
                        t0=task["t0"],
                        horizon=task["horizon"],
                        target_stint_lap=task["target_stint_lap"],
                        phi=phi,
                        y_true=task["y_true"],
                        y_pred=float(mean_s[-1]),
                        sigma_s=float(sigma_s[-1]),
                        member_means_s=tuple(float(v) for v in mem_means[:, -1]),
                        member_sigma_s=tuple(float(v) for v in mem_sigmas[:, -1]),
                        quantity={"metric": "race-lap-trend-corrected lap time", "unit": "s"},
                        population=pop_fields,
                        conditions={**cond_base, "model": model_name},
                        instrument={
                            **inst_base,
                            "model_hash": r2_hash,
                            "raw_compound": task["raw_compound"],
                            "resolved_compound": resolved_comp,
                            "compound_resolution": task["compound_resolution"],
                            "severity_scale": scale,
                        },
                        status="Observed",
                    )
                )

            b0_hist_base = b0_slope * task["past_tau"]
            b0_fut_base = b0_slope * task["tau_future"]
            for model_name, scale, out_list in (
                ("B0_unit", 1.0, records_b0_unit),
                ("B0_h2", sev_h2, records_b0_h2),
            ):
                b0_pred = build_prediction(
                    (b0_hist_base * scale)[None, :],
                    (b0_fut_base * scale)[None, :],
                    past_y,
                    b0_comp.noise_s,
                )
                out_list.append(
                    ForecastRecord(
                        model=model_name,
                        fold=task["fold"],
                        event_id=task["event_id"],
                        stint_id=task["stint_id"],
                        t0=task["t0"],
                        horizon=task["horizon"],
                        target_stint_lap=task["target_stint_lap"],
                        phi=phi,
                        y_true=task["y_true"],
                        y_pred=float(b0_pred.mean_s[-1]),
                        sigma_s=float(b0_pred.sigma_s[-1]),
                        member_means_s=(float(b0_pred.member_means_s[0, -1]),),
                        member_sigma_s=(float(b0_pred.sigma_s[-1]),),
                        quantity={"metric": "race-lap-trend-corrected lap time", "unit": "s"},
                        population=pop_fields,
                        conditions={**cond_base, "model": model_name},
                        instrument={
                            **inst_base,
                            "model_hash": b0_hash,
                            "raw_compound": task["raw_compound"],
                            "resolved_compound": resolved_comp,
                            "compound_resolution": task["compound_resolution"],
                            "severity_scale": scale,
                        },
                        status="Observed",
                    )
                )

    return {
        "mode": mode,
        "audit": audit_rows,
        "records": {
            "R2_unit": records_r2_unit,
            "R2_h2": records_r2_h2,
            "B0_unit": records_b0_unit,
            "B0_h2": records_b0_h2,
        },
    }


def _summarize_forecast_dict(
    records_by_model: Mapping[str, Sequence[ForecastRecord]],
    *,
    phi: float,
    bootstrap_draws: int = EVENT_BOOTSTRAP_DRAWS,
    seed: int = EVENT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Score each model per horizon and run paired race-then-stint bootstrap comparisons."""
    models = ("R2_unit", "R2_h2", "B0_unit", "B0_h2")
    if not records_by_model["R2_unit"]:
        return {"n_total_records": 0, "horizons": {}, "paired": {}}

    scores_table: dict[str, dict[str, dict[str, Any]]] = {str(h): {} for h in HORIZONS_ALL}
    for m_name in models:
        recs = list(records_by_model[m_name])
        if not recs:
            continue
        metrics = score_forecasts(recs)
        by_h: dict[str, dict[str, Any]] = {}
        for row in metrics:
            h_str = str(int(row.conditions["horizon_actual_laps"]))
            bucket = by_h.setdefault(
                h_str,
                {
                    "n_forecasts": int(row.population["n_forecasts"]),
                    "n_events": len(row.population["events"]),
                    "n_stints": len({r.stint_id for r in recs if r.horizon == int(h_str)}),
                },
            )
            bucket[str(row.quantity["metric"])] = float(row.value) if row.value is not None else None
        for h_str, vals in by_h.items():
            scores_table[h_str][m_name] = vals

    pairs = (
        ("R2_unit_vs_B0_unit", "R2_unit", "B0_unit"),
        ("R2_h2_vs_B0_unit", "R2_h2", "B0_unit"),
        ("R2_h2_vs_R2_unit", "R2_h2", "R2_unit"),
        ("R2_h2_vs_B0_h2", "R2_h2", "B0_h2"),
        ("B0_h2_vs_B0_unit", "B0_h2", "B0_unit"),
    )
    paired_table: dict[str, dict[str, Any]] = {}
    available_horizons = sorted({r.horizon for r in records_by_model["R2_unit"]})
    for h in available_horizons:
        h_pairs: dict[str, Any] = {}
        for pair_key, left_m, right_m in pairs:
            left_h = [r for r in records_by_model[left_m] if r.horizon == h]
            if not left_h:
                continue
            unique_races = sorted({r.event_id for r in left_h})
            if len(unique_races) >= 2:
                boot = paired_comparison(
                    list(records_by_model[left_m]),
                    list(records_by_model[right_m]),
                    horizon=h,
                    phi=phi,
                    seed=seed,
                    n_resamples=bootstrap_draws,
                )
                h_pairs[pair_key] = {
                    "rel_rmse_reduction": float(boot.estimate),
                    "ci95_low": float(boot.ci_low),
                    "ci95_high": float(boot.ci_high),
                    "ci_status": "bootstrap_95",
                    "n_races": int(boot.n_races),
                    "n_stints": int(boot.n_stints),
                }
            else:
                right_h = [r for r in records_by_model[right_m] if r.horizon == h]
                right_by_key = {r.key: r for r in right_h}
                left_by_key = {r.key: r for r in left_h}
                if left_by_key.keys() != right_by_key.keys():
                    raise ValueError("paired comparisons require identical nonempty forecast keys")
                keys_sorted = sorted(left_by_key)
                y_arr = np.asarray([left_by_key[k].y_true for k in keys_sorted], dtype=np.float64)
                l_arr = np.asarray([left_by_key[k].y_pred for k in keys_sorted], dtype=np.float64)
                r_arr = np.asarray([right_by_key[k].y_pred for k in keys_sorted], dtype=np.float64)
                rmse_l = float(np.sqrt(np.mean((l_arr - y_arr) ** 2)))
                rmse_r = float(np.sqrt(np.mean((r_arr - y_arr) ** 2)))
                red = None if rmse_r == 0.0 else 1.0 - rmse_l / rmse_r
                h_pairs[pair_key] = {
                    "rel_rmse_reduction": red,
                    "ci95_low": None,
                    "ci95_high": None,
                    "ci_status": "insufficient_races_lt_2",
                    "n_races": len(unique_races),
                    "n_stints": len({r.stint_id for r in left_h}),
                }
        paired_table[str(h)] = h_pairs

    return {
        "n_total_records": len(records_by_model["R2_unit"]),
        "horizons": scores_table,
        "paired": paired_table,
    }


def _save_forecasts_jsonl(records: Sequence[ForecastRecord], path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(asdict(rec), sort_keys=True) + "\n")
    tmp.replace(path)
    return {"bytes": int(path.stat().st_size), "sha256": digest(path), "rows": len(records)}


def build_holdout_event_references(
    gold: pd.DataFrame,
    pit_losses_2023_2024: Mapping[str, Mapping[str, Any]],
    decisions: Decisions,
    eligibility_by_event: Mapping[str, Mapping[str, Any]],
) -> list[EventReference]:
    """Build 2025 S5b observed stop/pace references while reading ONLY frozen 2023-2024 pit loss."""
    if gold.empty or not gold["dataset_split"].eq("holdout").all():
        raise ValueError("build_holdout_event_references requires non-empty holdout Gold rows")
    references: list[EventReference] = []
    for event_id, ev in gold.groupby("session_id", sort=True):
        meta = eligibility_by_event[str(event_id)]
        if not bool(meta["eligible"]):
            continue
        circuit = str(ev["circuit_id"].iloc[0])
        fold = decisions.circuit_to_fold[circuit]
        race_length = int(ev["race_length"].max())
        scored_y = ev.loc[ev["is_scored_lap"].eq(True), "proxy_y"].to_numpy(dtype=np.float64)
        base_pace_s = float(np.median(scored_y))
        input_q = ev.loc[ev["is_model_input_lap"].eq(True), "proxy_q_heat"].to_numpy(dtype=np.float64)
        circuit_q_scenario = float(np.mean(input_q)) if input_q.size else 0.5

        ev_sorted = ev.sort_values(["driver_id", "race_lap"], kind="stable")
        green_by_lap = dict(
            zip(
                zip(
                    ev_sorted["driver_id"].astype(str),
                    ev_sorted["race_lap"].astype(int),
                    strict=True,
                ),
                ev_sorted["obs_track_status"].astype("string").eq("1").fillna(False).tolist(),
                strict=True,
            )
        )
        finisher_stops: list[tuple[int, ...]] = []
        clean_12_stops: list[tuple[int, ...]] = []
        for driver_id, drv in ev_sorted.groupby("driver_id", sort=False):
            max_lap = int(drv["race_lap"].max())
            if max_lap < 0.9 * race_length:
                continue
            stop_laps = tuple(
                int(lap)
                for lap in drv.loc[drv["obs_pit_in_s"].notna() & (drv["race_lap"] < race_length), "race_lap"]
            )
            finisher_stops.append(stop_laps)
            if 1 <= len(stop_laps) <= 2:
                all_green = all(
                    green_by_lap.get((str(driver_id), lap), False)
                    and green_by_lap.get((str(driver_id), lap + 1), False)
                    for lap in stop_laps
                )
                if all_green:
                    clean_12_stops.append(stop_laps)

        with_stops = [s for s in finisher_stops if len(s) >= 1]
        median_stops = float(np.median([len(s) for s in finisher_stops])) if finisher_stops else 0.0
        pit_status = (
            str(pit_losses_2023_2024[circuit]["status"]) if circuit in pit_losses_2023_2024 else "unsupported"
        )
        if pit_status == "unsupported":
            stratum = "excluded_unsupported"
        elif pit_status != "small_sample" and 1.0 <= median_stops <= 2.0 and len(clean_12_stops) >= 5:
            stratum = PRIMARY
        else:
            stratum = SECONDARY

        ref_pool = clean_12_stops if len(clean_12_stops) >= 3 else with_stops
        if ref_pool:
            first_med = min(max(int(round(float(np.median([s[0] for s in ref_pool])))), 2), race_length - 1)
            counts = Counter(len(s) for s in ref_pool)
            modal_stops = min(counts.items(), key=lambda item: (-item[1], item[0]))[0]
            if modal_stops >= 2:
                two_plus = [s for s in ref_pool if len(s) >= 2]
                s1 = min(max(int(round(float(np.median([s[0] for s in two_plus])))), 2), race_length - 6)
                s2 = min(max(int(round(float(np.median([s[1] for s in two_plus])))), s1 + 5), race_length - 1)
                actual_stops: tuple[int, ...] = (s1, s2)
            else:
                actual_stops = (first_med,)
        else:
            first_med = race_length // 2
            modal_stops = 1
            actual_stops = (first_med,)

        references.append(
            EventReference(
                event_id=str(event_id),
                fold=fold,
                circuit_id=circuit,
                race_length=race_length,
                base_pace_s=base_pace_s,
                n_finishers=len(finisher_stops),
                n_clean_green_12_finishers=len(clean_12_stops),
                median_finisher_stops=median_stops,
                modal_clean_stops=int(modal_stops),
                actual_first_stop_median=int(first_med),
                actual_stops=actual_stops,
                stratum=stratum,
                pit_loss_status=pit_status,
                circuit_q_mean_scenario=circuit_q_scenario,
            )
        )
    return references


def _evaluate_strategy_event(
    ev: EventReference,
    pit: PitLossEstimate,
    bundle: LoadedR2Bundle,
    b0_comp: PooledB0Comparator,
    allocation: Mapping[str, str],
    *,
    c6_mode: str,
    phi: float,
    n_rollouts: int,
    key: jax.Array,
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    """Run global zero-fit strategy optimization + H4 stability on one eligible 2025 event."""
    if pit.median_s is None or pit.iqr_s is None or not pit.samples_s:
        raise ValueError(f"{ev.event_id}: runnable strategy race requires frozen 2023-2024 pit loss")
    batch = generate_global_candidate_strategies(
        ev.race_length, n_compounds=3, max_stops=2, step_1stop=1, step_2stop=5, min_stint_laps=5
    )
    race = RaceConfig(
        race_length=ev.race_length,
        base_pace_s=ev.base_pace_s,
        phi=phi,
        pit_loss_samples_s=pit.samples_s,
    )
    offsets = tuple(float(x) for x in bundle.calibration_bundle["empirical_offsets"]["offsets_hms_s"])
    r2_unit = build_r2_race_tables(
        bundle,
        event_id=ev.event_id,
        allocation=allocation,
        race_length=ev.race_length,
        mode=c6_mode,
        severity_arm="unit",
        raw_energy_index=None,
    )
    r2_h2 = build_r2_race_tables(
        bundle,
        event_id=ev.event_id,
        allocation=allocation,
        race_length=ev.race_length,
        mode=c6_mode,
        severity_arm="h2_causal_2023_2024",
        raw_energy_index=None,
    )
    expected_alloc = resolve_allocation_for_strategy(ev.event_id, allocation, mode=c6_mode)
    if r2_unit is None or r2_h2 is None or expected_alloc is None:
        raise RuntimeError(f"{ev.event_id}: unexpected None R2 race tables under mode={c6_mode}")
    expected_c_names = tuple(expected_alloc.model_compounds[role] for role in DRY_NOMINATION_KEYS)
    expected_circuit_id = str(ev.event_id).split("_", 1)[1] if "_" in str(ev.event_id) else None
    norm_cfg = bundle.normalizer
    expected_raw_q = float(
        norm_cfg["circuit_raw_energy_median_s"].get(
            expected_circuit_id, norm_cfg["unseen_circuit_fallback_raw_energy"]
        )
    )
    expected_q_by_fold = {
        fold: float(
            _clip_normalize(
                np.array([expected_raw_q]),
                norm_cfg["folds"][fold]["lower"],
                norm_cfg["folds"][fold]["upper"],
            )[0]
        )
        for fold in SOURCE_FOLDS
    }
    expected_sev_scale = _resolve_severity_scale(bundle, expected_circuit_id, "h2_causal_2023_2024")
    model_alloc = expected_alloc.model_compounds
    if r2_unit.metadata.get("model_compounds") != model_alloc:
        raise ValueError(f"{ev.event_id}: R2 model_compounds mismatch against independent allocation")
    if tuple(r2_unit.compound_names) != expected_c_names or tuple(r2_h2.compound_names) != expected_c_names:
        raise ValueError(f"{ev.event_id}: R2 compound_names mismatch against independent allocation")
    if abs(float(r2_h2.metadata["severity_scale"]) - expected_sev_scale) > 1e-12:
        raise ValueError(f"{ev.event_id}: R2 severity_scale mismatch against bundle calibration")

    b0_params = {
        "slopes_by_compound": b0_comp.slopes_by_compound,
        "noise_s": b0_comp.noise_s,
        "model_hashes": [b0_comp.model_hash],
    }
    b0_unit = build_race_tables_from_b0(
        b0_params,
        model_alloc,
        race_length=ev.race_length,
        compound_offsets_s=offsets,
        monotone_project=True,
        severity_scale=1.0,
    )
    b0_h2 = build_race_tables_from_b0(
        b0_params,
        model_alloc,
        race_length=ev.race_length,
        compound_offsets_s=offsets,
        monotone_project=True,
        severity_scale=expected_sev_scale,
    )
    if tuple(b0_unit.compound_names) != expected_c_names or tuple(b0_h2.compound_names) != expected_c_names:
        raise ValueError(f"{ev.event_id}: B0 compound_names mismatch against independent allocation")

    expected_table_hashes = {
        "r2_unit": identity(
            {
                "bundle_model_hash": str(bundle.static_spec["model_hash"]),
                "event_id": str(ev.event_id),
                "mode": str(c6_mode),
                "stratum": str(expected_alloc.stratum),
                "race_length": int(ev.race_length),
                "severity_arm": "unit",
                "severity_scale": 1.0,
                "compound_names": list(expected_c_names),
                "compound_offsets_s": list(offsets),
                "monotone_project": "pava",
                "zero_anchor": bool(bundle.predictor.zero_anchor),
                "noise_mode": "calibrated_h5",
                "raw_energy_index": expected_raw_q,
                "q_by_fold": expected_q_by_fold,
            }
        ),
        "r2_h2": identity(
            {
                "bundle_model_hash": str(bundle.static_spec["model_hash"]),
                "event_id": str(ev.event_id),
                "mode": str(c6_mode),
                "stratum": str(expected_alloc.stratum),
                "race_length": int(ev.race_length),
                "severity_arm": "h2_causal_2023_2024",
                "severity_scale": float(expected_sev_scale),
                "compound_names": list(expected_c_names),
                "compound_offsets_s": list(offsets),
                "monotone_project": "pava",
                "zero_anchor": bool(bundle.predictor.zero_anchor),
                "noise_mode": "calibrated_h5",
                "raw_energy_index": expected_raw_q,
                "q_by_fold": expected_q_by_fold,
            }
        ),
        "b0_unit": identity(
            {
                "model": "B0",
                "model_hash": str(b0_comp.model_hash),
                "race_length": int(ev.race_length),
                "compound_names": list(expected_c_names),
                "compound_offsets_s": list(offsets),
                "monotone_project": True,
                "severity_scale": 1.0,
                "noise_mode": "calibrated_h5",
                "slopes_s_per_lap": [float(b0_comp.slopes_by_compound[c]) for c in expected_c_names],
            }
        ),
        "b0_h2": identity(
            {
                "model": "B0",
                "model_hash": str(b0_comp.model_hash),
                "race_length": int(ev.race_length),
                "compound_names": list(expected_c_names),
                "compound_offsets_s": list(offsets),
                "monotone_project": True,
                "severity_scale": float(expected_sev_scale),
                "noise_mode": "calibrated_h5",
                "slopes_s_per_lap": [float(b0_comp.slopes_by_compound[c]) for c in expected_c_names],
            }
        ),
    }
    for label, tbl in (("r2_unit", r2_unit), ("r2_h2", r2_h2), ("b0_unit", b0_unit), ("b0_h2", b0_h2)):
        if not isinstance(tbl.table_config_hash, str) or not tbl.table_config_hash:
            raise ValueError(f"missing table_config_hash on {label} for {ev.event_id}")
        if tbl.metadata.get("table_config_hash") != tbl.table_config_hash:
            raise ValueError(f"metadata table_config_hash mismatch on {label} for {ev.event_id}")
        if tbl.table_config_hash != expected_table_hashes[label]:
            raise ValueError(
                f"unexpected {label} table_config_hash on {ev.event_id}: "
                f"{tbl.table_config_hash} != {expected_table_hashes[label]}"
            )
    if abs(expected_sev_scale - 1.0) > 1e-12:
        if r2_unit.table_config_hash == r2_h2.table_config_hash:
            raise ValueError(f"expected distinct r2_unit vs r2_h2 table_config_hash on {ev.event_id}")
        if b0_unit.table_config_hash == b0_h2.table_config_hash:
            raise ValueError(f"expected distinct b0_unit vs b0_h2 table_config_hash on {ev.event_id}")

    arms: dict[str, Any] = {}
    outputs: dict[str, SimulationOutput] = {}
    for arm_prefix, tables, expected_hash in (
        ("r2_unit", r2_unit, r2_unit.model_hash),
        ("r2_h2", r2_h2, r2_h2.model_hash),
        ("b0_unit", b0_unit, b0_comp.model_hash),
        ("b0_h2", b0_h2, b0_comp.model_hash),
    ):
        assert tables is not None
        out = simulate(
            tables,
            batch,
            replace(
                race,
                expected_model_hash=expected_hash,
                expected_table_config_hash=expected_table_hashes[arm_prefix],
            ),
            n_rollouts=n_rollouts,
            key=key,
        )
        outputs[arm_prefix] = out
        arms[f"{arm_prefix}_mean"] = _best_summary(out, batch, metric="mean_s")
        arms[f"{arm_prefix}_p90"] = _best_summary(out, batch, metric="p90_s")

    midpoint = ev.race_length // 2
    arms["global_naive_midpoint"] = {
        "strategy_id": f"1S_L{midpoint}",
        "stop_laps": [midpoint],
        "n_stops": 1,
        "first_stop_lap": midpoint,
        "is_extreme_boundary": midpoint <= 2 or midpoint >= ev.race_length - 2,
        "is_min_stint_boundary": False,
    }

    # H4 rank stability on R2_h2 (the prospective H2-calibrated R2 table) vs deterministic point rollout.
    h2_out = outputs["r2_h2"]
    h2_p90_rank = _rank_by_metric(h2_out.p90_s)
    point_tables = derive_table_variant(
        r2_h2,
        variant="point_mean",
        values_s=r2_h2.values_s.mean(axis=0, keepdims=True),
        member_noise_s=np.zeros(1, dtype=np.float64),
    )
    point_race = replace(
        race,
        use_lap_noise=False,
        deterministic_pit_loss=True,
        expected_table_config_hash=point_tables.table_config_hash,
    )
    point_rank = simulate_numpy(point_tables, batch, point_race).rank

    half_iqr = 0.5 * float(pit.iqr_s)
    h4_samples: dict[str, list[float]] = {
        "global_pit_shift_r2_h2_mean": [],
        "global_pit_shift_r2_h2_p90": [],
        "global_pit_shift_r2_point_mean": [],
        "global_boot_r2_ens30_mean": [],
        "global_boot_r2_ens30_p90": [],
        "global_boot_r2_single1_point": [],
    }
    for shift in (-half_iqr, half_iqr):
        sh_out = simulate(
            r2_h2,
            batch,
            replace(
                race,
                pit_loss_shift_s=shift,
                expected_model_hash=r2_h2.model_hash,
                expected_table_config_hash=expected_table_hashes["r2_h2"],
            ),
            n_rollouts=n_rollouts,
            key=key,
        )
        h4_samples["global_pit_shift_r2_h2_mean"].append(_kendall_tau(h2_out.rank, sh_out.rank))
        h4_samples["global_pit_shift_r2_h2_p90"].append(
            _kendall_tau(h2_p90_rank, _rank_by_metric(sh_out.p90_s))
        )
        pt_sh = simulate_numpy(point_tables, batch, replace(point_race, pit_loss_shift_s=shift))
        h4_samples["global_pit_shift_r2_point_mean"].append(_kendall_tau(point_rank, pt_sh.rank))

    for draw in boot_indices:
        draw_list = [int(idx) for idx in draw]
        ens = derive_table_variant(
            r2_h2,
            variant="bootstrap_ensemble",
            values_s=r2_h2.values_s[draw],
            member_noise_s=r2_h2.member_noise_s[draw],
            extra_metadata={"bootstrap_draw": draw_list},
        )
        b_out = simulate(
            ens,
            batch,
            replace(
                race,
                expected_model_hash=r2_h2.model_hash,
                expected_table_config_hash=ens.table_config_hash,
            ),
            n_rollouts=n_rollouts,
            key=key,
        )
        h4_samples["global_boot_r2_ens30_mean"].append(_kendall_tau(h2_out.rank, b_out.rank))
        h4_samples["global_boot_r2_ens30_p90"].append(_kendall_tau(h2_p90_rank, _rank_by_metric(b_out.p90_s)))
        single = derive_table_variant(
            point_tables,
            variant="bootstrap_single_member",
            values_s=r2_h2.values_s[draw[:1]],
            extra_metadata={"single_draw": draw_list[0]},
        )
        s_out = simulate_numpy(
            single, batch, replace(point_race, expected_table_config_hash=single.table_config_hash)
        )
        h4_samples["global_boot_r2_single1_point"].append(_kendall_tau(point_rank, s_out.rank))

    h4 = {k: float(np.mean(vals)) for k, vals in h4_samples.items()}
    return {
        **asdict(ev),
        "c6_stratum": c6_mode,
        "has_c6": bool(r2_unit.metadata["remapped_roles"]),
        "remapped_roles": dict(r2_unit.metadata["remapped_roles"]),
        "is_nonconsecutive": bool(r2_unit.metadata["is_nonconsecutive"]),
        "severity_scale": expected_sev_scale,
        "pit_loss_median_s": pit.median_s,
        "pit_loss_iqr_s": pit.iqr_s,
        "n_global_candidates": len(batch.strategy_ids),
        "arms": arms,
        "h4": h4,
    }


def _paired_strategy_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    candidate_arm: str,
    reference_arm: str,
    *,
    n_draws: int = EVENT_BOOTSTRAP_DRAWS,
    seed: int = EVENT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    diffs: list[tuple[float, float, float]] = []
    for row in rows:
        cand = row["arms"].get(candidate_arm)
        ref = row["arms"].get(reference_arm)
        if cand is None or ref is None:
            continue
        actual = float(row["actual_first_stop_median"])
        modal = int(row["modal_clean_stops"])
        cand_hard = float(0 in cand["compounds"]) if "compounds" in cand else 0.0
        ref_hard = float(0 in ref["compounds"]) if "compounds" in ref else 0.0
        diffs.append(
            (
                abs(float(cand["first_stop_lap"]) - actual) - abs(float(ref["first_stop_lap"]) - actual),
                float(int(cand["n_stops"]) == modal) - float(int(ref["n_stops"]) == modal),
                cand_hard - ref_hard,
            )
        )
    if not diffs:
        return {"n_events": 0}
    arr = np.asarray(diffs, dtype=np.float64)
    draws = np.random.default_rng(seed).integers(0, len(arr), size=(n_draws, len(arr)))
    sampled = arr[draws].mean(axis=1)
    means = arr.mean(axis=0)
    lo, hi = np.percentile(sampled, (2.5, 97.5), axis=0)
    return {
        "n_events": len(arr),
        "gap_diff_mean_laps": float(means[0]),
        "gap_diff_ci95_low": float(lo[0]),
        "gap_diff_ci95_high": float(hi[0]),
        "stop_match_diff_mean": float(means[1]),
        "stop_match_ci95_low": float(lo[1]),
        "stop_match_ci95_high": float(hi[1]),
        "hard_usage_diff_mean": float(means[2]),
    }


def _summarize_strategy_group(
    rows: Sequence[dict[str, Any]],
    *,
    n_rollouts: int | None = None,
) -> dict[str, Any]:
    arm_keys = (
        "r2_unit_mean",
        "r2_unit_p90",
        "r2_h2_mean",
        "r2_h2_p90",
        "b0_unit_mean",
        "b0_unit_p90",
        "b0_h2_mean",
        "b0_h2_p90",
        "global_naive_midpoint",
    )
    primary = [r for r in rows if r["stratum"] == PRIMARY]
    secondary = [r for r in rows if r["stratum"] == SECONDARY]
    out: dict[str, Any] = {
        "n_total": len(rows),
        "n_primary_clean": len(primary),
        "n_secondary": len(secondary),
        "all_arms": {arm: _aggregate_route_a_arm(rows, arm) for arm in arm_keys},
        "primary_clean_arms": {arm: _aggregate_route_a_arm(primary, arm) for arm in arm_keys},
        "secondary_arms": {arm: _aggregate_route_a_arm(secondary, arm) for arm in arm_keys},
        "paired_all": {
            "r2_h2_vs_r2_unit": _paired_strategy_bootstrap(rows, "r2_h2_mean", "r2_unit_mean"),
            "r2_h2_vs_b0_h2": _paired_strategy_bootstrap(rows, "r2_h2_mean", "b0_h2_mean"),
            "r2_unit_vs_b0_unit": _paired_strategy_bootstrap(rows, "r2_unit_mean", "b0_unit_mean"),
        },
        "paired_primary_clean": {
            "r2_h2_vs_r2_unit": _paired_strategy_bootstrap(primary, "r2_h2_mean", "r2_unit_mean"),
            "r2_h2_vs_b0_h2": _paired_strategy_bootstrap(primary, "r2_h2_mean", "b0_h2_mean"),
            "r2_unit_vs_b0_unit": _paired_strategy_bootstrap(primary, "r2_unit_mean", "b0_unit_mean"),
        },
        "h4_all": _aggregate_global_h4(rows),
        "h4_primary_clean": _aggregate_global_h4(primary),
    }
    if n_rollouts is not None:
        out["n_rollouts"] = int(n_rollouts)
    return out


def _fmt_paired(pair: Mapping[str, Any]) -> str:
    est = pair.get("rel_rmse_reduction")
    if est is None:
        return "n/a"
    lo = pair.get("ci95_low")
    hi = pair.get("ci95_high")
    if lo is None or hi is None:
        return f"{float(est) * 100.0:+.2f}% [n/a (<2 races)]"
    return f"{float(est) * 100.0:+.2f}% [{float(lo) * 100.0:+.2f}%, {float(hi) * 100.0:+.2f}%]"


def render_holdout_2025_report(review: Mapping[str, Any]) -> str:
    """Render concise, zero-em-dash Markdown report from holdout_2025 review.json."""
    prov = review["provenance"]
    elig_sum = review["eligibility_summary"]
    fc_prim = review["forecasts"]["primary_c1_c5"]["summary"]
    fc_c6 = review["forecasts"]["sensitivity_c6_only"]["summary"]
    fc_nonconsec = review["forecasts"]["primary_nonconsecutive_subset"]["summary"]
    st_prim = review["strategy"]["primary_c1_c5"]["summary"]
    st_c6 = review["strategy"]["sensitivity_c6_to_c5"]["summary"]

    lines = [
        "# 2025 Temporal Holdout Evaluation (PLAN T18, Zero-Fit R2)",
        "",
        f"- **Schema / Execution Mode**: `{review['schema']}` (`one_shot_holdout = True`, `zero_fit = True`, "
        f"`rerun_superseded = {prov['allow_superseded_rerun']}`)",
        f"- **Generated UTC**: `{review['generated_utc']}`",
        f"- **Pre-Holdout Git Commit**: `{prov['pre_holdout_git_commit']}`",
        f"- **Frozen Policy**: `{prov['policy_path']}` (SHA-256 `{prov['policy_sha256']}`)",
        f"- **C6 Policy ID**: `{prov['c6_policy_id']}`",
        f"- **R2 Frozen Predictor**: `{prov['predictor_id']}` (`n_members = {prov['n_members']}`, "
        f"`model_hash = {prov['r2_model_hash']}`, bundle SHA-256 `{prov['bundle_manifest_sha256']}`)",
        f"- **B0 Comparator Hash**: `{prov['b0_model_hash']}` (pooled F1-F6 recovered slopes, zero 2025 fit)",
        f"- **2025 Holdout Gold SHA-256**: `{prov['holdout_gold_sha256']}`",
        "",
        "## 2025 Calendar Eligibility and C6 / Pit-Loss Classification (24 Configured Events)",
        "",
        f"- Eligible dry events: `{elig_sum['n_eligible_dry']} / {elig_sum['n_configured']}` "
        f"(excluded events: `{elig_sum['excluded_events']}`)",
        f"- Eligible `C6` events: `{elig_sum['eligible_c6_events']}`; eligible primary non-`C6` events: "
        f"`{elig_sum['eligible_primary_events']}`; nonconsecutive `C1..C5` events: "
        f"`{elig_sum['eligible_nonconsecutive_events']}`",
        f"- Strategy runnable primary events: `{st_prim['n_total']}` "
        f"(`{st_prim['n_primary_clean']}` clean green 1/2-stop, "
        f"`{st_prim['n_secondary']}` secondary); strategy runnable `C6->C5` sensitivity events: "
        f"`{st_c6['n_total']}` (any unsupported 2023-2024 pit-loss circuits are excluded).",
        "",
        "| Event | Circuit | Dry | Missing % | Eligible | Scored Laps "
        "| Has C6 | Nonconsec. | Pit Status (23-24) | H2 Scale |",
        "| --- | --- | --- | ---: | --- | ---: | --- | --- | --- | ---: |",
    ]
    for row in review["eligibility"]:
        lines.append(
            f"| `{row['event_id']}` | `{row['circuit_id']}` | `{row['is_dry']}` | "
            f"{row['telemetry_missing_share'] * 100.0:.2f}% | `{row['eligible']}` | {row['n_scored_laps']} | "
            f"`{row['has_c6']}` | `{row['is_nonconsecutive']}` | `{row['pit_loss_2023_2024_status']}` | "
            f"{row['h2_severity_scale_2023_2024']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Rolling Forecast Evaluation: Primary In-Domain C1..C5 (C6 Stints Excluded)",
            "",
            (
                "| h | n | Stints | R2_unit RMSE | R2_unit CRPS | R2_h2 RMSE "
                "| R2_h2 CRPS | B0_unit RMSE | B0_h2 RMSE | R2_h2 vs B0_unit (95% CI) "
                "| R2_h2 vs R2_unit (95% CI) |"
            ),
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for h_str in sorted(fc_prim["horizons"], key=int):
        hr = fc_prim["horizons"][h_str]
        if not hr:
            continue
        r2u, r2h = hr["R2_unit"], hr["R2_h2"]
        b0u, b0h = hr["B0_unit"], hr["B0_h2"]
        p_b0 = fc_prim["paired"][h_str]["R2_h2_vs_B0_unit"]
        p_unit = fc_prim["paired"][h_str]["R2_h2_vs_R2_unit"]
        lines.append(
            f"| {h_str} | {r2u['n_forecasts']:,} | {r2u['n_stints']:,} | "
            f"{r2u['rmse']:.3f} | {r2u['crps']:.3f} | {r2h['rmse']:.3f} | {r2h['crps']:.3f} | "
            f"{b0u['rmse']:.3f} | {b0h['rmse']:.3f} | "
            f"{_fmt_paired(p_b0)} | {_fmt_paired(p_unit)} |"
        )

    lines.extend(["", "## Forecast Sensitivity Strata (C6->C5 Proxy and Nonconsecutive C1..C5 Events)", ""])
    lines.append(
        "| Stratum | h | n | R2_unit RMSE | R2_h2 RMSE | R2_h2 CRPS "
        "| B0_unit RMSE | R2_h2 vs B0_unit (95% CI) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for label, sub in (("C6->C5 sensitivity only", fc_c6), ("Nonconsecutive C1..C5", fc_nonconsec)):
        if not sub["horizons"]:
            lines.append(f"| {label} | - | 0 | n/a | n/a | n/a | n/a | n/a |")
            continue
        for h_str in sorted(sub["horizons"], key=int):
            hr = sub["horizons"][h_str]
            if not hr:
                continue
            r2u, r2h, b0u = hr["R2_unit"], hr["R2_h2"], hr["B0_unit"]
            p_b0 = sub["paired"][h_str]["R2_h2_vs_B0_unit"]
            lines.append(
                f"| {label} | {h_str} | {r2u['n_forecasts']:,} | {r2u['rmse']:.3f} | {r2h['rmse']:.3f} | "
                f"{r2h['crps']:.3f} | {b0u['rmse']:.3f} | {_fmt_paired(p_b0)} |"
            )

    lines.extend(
        [
            "",
            "## Strategy Simulation (S5b and H4): Primary In-Domain vs. C6->C5 Proxy Sensitivity",
            "",
            "| Cohort | Arm | N | HARD % | Med Gap | Mean Gap | Stop Match % |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cohort_name, group_sum in (
        ("Primary C1..C5 (All runnable)", st_prim["all_arms"]),
        ("Primary C1..C5 (Clean green 1/2-stop)", st_prim["primary_clean_arms"]),
        ("Sensitivity C6->C5 (All runnable)", st_c6["all_arms"]),
    ):
        for arm_name in (
            "r2_h2_mean",
            "r2_h2_p90",
            "r2_unit_mean",
            "b0_h2_mean",
            "b0_unit_mean",
            "global_naive_midpoint",
        ):
            row = group_sum[arm_name]
            n_ev = int(row["n_events"])
            if n_ev == 0:
                lines.append(f"| {cohort_name} | `{arm_name}` | 0 | n/a | n/a | n/a | n/a |")
            else:
                hard_s = "n/a" if row["hard_usage_rate"] is None else f"{row['hard_usage_rate'] * 100.0:.1f}%"
                lines.append(
                    f"| {cohort_name} | `{arm_name}` | {n_ev} | {hard_s} | {row['gap_median_laps']:.2f} | "
                    f"{row['gap_mean_laps']:.2f} | {row['modal_stop_agreement_rate'] * 100.0:.1f}% |"
                )

    lines.extend(["", "### H4 Rank Stability on Primary C1..C5 Runnable Races (30-Member R2_h2)", ""])
    lines.append("| Cohort | Perturbation | Events | Mean tau | Median tau | Min tau |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for cohort_label, h4_map in (
        ("All runnable", st_prim["h4_all"]),
        ("Primary clean", st_prim["h4_primary_clean"]),
    ):
        for field, vals in sorted(h4_map.items()):
            lines.append(
                f"| {cohort_label} | `{field}` | {vals['n_events']} | "
                f"{vals['mean_tau']:.4f} | {vals['median_tau']:.4f} | {vals['min_tau']:.4f} |"
            )

    text = "\n".join(lines) + "\n"
    if "\u2014" in text:
        raise ValueError("Holdout 2025 report contains forbidden Unicode em dash")
    return text


def run_holdout_2025_evaluation(
    *,
    pre_holdout_git_commit: str,
    repo_root: str | Path = ".",
    bronze_root: str | Path = DEFAULT_HOLDOUT_BRONZE_ROOT,
    silver_root: str | Path = DEFAULT_HOLDOUT_SILVER_ROOT,
    gold_root: str | Path = DEFAULT_HOLDOUT_GOLD_ROOT,
    bundle_dir: str | Path = DEFAULT_R2_BUNDLE_DIR,
    policy_path: str | Path = DEFAULT_HOLD_R2_POLICY_PATH,
    baseline_parquet: str | Path = DEFAULT_BASELINE_MID_PARQUET,
    dev_gold_root: str | Path = DEFAULT_GOLD_MID_ROOT,
    out_dir: str | Path = DEFAULT_HOLDOUT_OUT_DIR,
    report_path: str | Path = DEFAULT_HOLDOUT_REPORT_PATH,
    n_rollouts: int = DEFAULT_STRATEGY_N_ROLLOUTS,
    n_bootstrap: int = 20,
    seed: int = 0,
    allow_superseded_rerun: bool = False,
    superseded_reason: str | None = None,
) -> dict[str, Any]:
    """Execute zero-fit one-shot 2025 temporal holdout evaluation (PLAN T18)."""
    if not jax.config.x64_enabled:
        raise RuntimeError("Holdout 2025 evaluation requires jax_enable_x64=True")
    if not COMMIT_SHA_RE.match(pre_holdout_git_commit):
        raise ValueError(
            f"pre_holdout_git_commit must be a 40-char lowercase SHA, got {pre_holdout_git_commit!r}"
        )
    if n_rollouts < 1 or n_bootstrap < 1:
        raise ValueError("n_rollouts and n_bootstrap must be positive")

    resolved_repo = Path(repo_root).resolve()
    res_bronze = _resolve_repo_path(bronze_root, resolved_repo)
    res_silver = _resolve_repo_path(silver_root, resolved_repo)
    res_gold = _resolve_repo_path(gold_root, resolved_repo)
    res_bundle = _resolve_repo_path(bundle_dir, resolved_repo)
    res_policy = _resolve_repo_path(policy_path, resolved_repo)
    res_baseline = _resolve_repo_path(baseline_parquet, resolved_repo)
    res_dev_gold = _resolve_repo_path(dev_gold_root, resolved_repo)
    res_out = _resolve_repo_path(out_dir, resolved_repo)
    res_report = _resolve_repo_path(report_path, resolved_repo)

    _check_safe_holdout_paths(
        repo_root=resolved_repo,
        bronze_root=res_bronze,
        silver_root=res_silver,
        gold_root=res_gold,
        out_dir=res_out,
        report_path=res_report,
    )
    _check_one_shot_guard(
        res_out,
        res_report,
        allow_superseded_rerun=allow_superseded_rerun,
        superseded_reason=superseded_reason,
    )

    started = time.perf_counter()
    policy = load_holdout_r2_policy(res_policy, repo_root=resolved_repo)
    decisions_rel = Path(str(policy["decisions_path"]))
    decisions_path = decisions_rel if decisions_rel.is_absolute() else (resolved_repo / decisions_rel)
    decisions = load_decisions(decisions_path)
    if decisions.status != "frozen":
        raise ValueError(f"decisions must have status='frozen', got {decisions.status!r}")
    if _decisions_hash(decisions) != str(policy["decisions_sha256"]):
        raise ValueError("decisions SHA-256 mismatch against holdout policy")

    alloc_rel = Path(str(policy.get("compound_allocation_path", DEFAULT_ALLOCATION_PATH)))
    alloc_path = alloc_rel if alloc_rel.is_absolute() else (resolved_repo / alloc_rel)
    allocations = dict((yaml.safe_load(alloc_path.read_text(encoding="utf-8")) or {}).get("events") or {})

    bundle = load_r2_frozen_bundle(res_bundle)
    b0_comp = build_pooled_b0_comparator(parquet_path=res_baseline, gold_root=res_dev_gold)
    engine = build_r2_forecast_engine(bundle)

    _, gold, gold_receipt = prepare_holdout_2025_datasets(
        bronze_root=res_bronze,
        silver_root=res_silver,
        gold_root=res_gold,
        decisions=decisions,
        allocations=allocations,
        bundle=bundle,
        decisions_path=decisions_path,
        allocations_path=alloc_path,
    )

    gold_hash = str(gold_receipt["files"]["laps.parquet"]["sha256"])
    policy_sha256 = mf.sha256_file(res_policy)
    eligibility_list = gold_receipt["eligibility"]
    elig_by_event = {row["event_id"]: row for row in eligibility_list}

    # 1. Forecasting under strict C1..C5 primary vs isolated C6->C5 sensitivity.
    fc_primary = evaluate_holdout_forecasts(
        gold,
        engine=engine,
        b0_comp=b0_comp,
        decisions=decisions,
        eligibility_by_event=elig_by_event,
        mode=PRIMARY_STRATUM,
        gold_hash=gold_hash,
        policy_sha256=policy_sha256,
        pre_holdout_git_commit=pre_holdout_git_commit,
    )
    fc_c6 = evaluate_holdout_forecasts(
        gold,
        engine=engine,
        b0_comp=b0_comp,
        decisions=decisions,
        eligibility_by_event=elig_by_event,
        mode=SENSITIVITY_STRATUM,
        gold_hash=gold_hash,
        policy_sha256=policy_sha256,
        pre_holdout_git_commit=pre_holdout_git_commit,
    )

    phi = float(decisions.phi_mid)
    nonconsec_events = {e["event_id"] for e in eligibility_list if e["is_nonconsecutive"]}
    c6_events = {e["event_id"] for e in eligibility_list if e["has_c6"]}

    prim_recs = fc_primary["records"]
    c6_recs = fc_c6["records"]
    combined_recs = {
        m: sorted([*prim_recs[m], *c6_recs[m]], key=lambda r: r.key)
        for m in ("R2_unit", "R2_h2", "B0_unit", "B0_h2")
    }
    non_c6_event_recs = {
        m: [r for r in prim_recs[m] if r.event_id not in c6_events]
        for m in ("R2_unit", "R2_h2", "B0_unit", "B0_h2")
    }
    nonconsec_recs = {
        m: [r for r in prim_recs[m] if r.event_id in nonconsec_events]
        for m in ("R2_unit", "R2_h2", "B0_unit", "B0_h2")
    }

    per_event_fc: list[dict[str, Any]] = []
    for ev_id in sorted(decisions.holdout_events):
        row = {
            "event_id": ev_id,
            "eligible": elig_by_event[ev_id]["eligible"],
            "has_c6": elig_by_event[ev_id]["has_c6"],
        }
        sub_h5 = {
            m: [r for r in prim_recs[m] if r.event_id == ev_id and r.horizon == 5]
            for m in ("R2_unit", "R2_h2", "B0_unit")
        }
        if sub_h5["R2_unit"]:
            row["primary_h5_n"] = len(sub_h5["R2_unit"])
            row["primary_h5_r2_unit_rmse"] = float(
                np.sqrt(np.mean([(r.y_true - r.y_pred) ** 2 for r in sub_h5["R2_unit"]]))
            )
            row["primary_h5_r2_h2_rmse"] = float(
                np.sqrt(np.mean([(r.y_true - r.y_pred) ** 2 for r in sub_h5["R2_h2"]]))
            )
            row["primary_h5_b0_unit_rmse"] = float(
                np.sqrt(np.mean([(r.y_true - r.y_pred) ** 2 for r in sub_h5["B0_unit"]]))
            )
        else:
            row["primary_h5_n"] = 0
        sub_c6_h5 = {
            m: [r for r in c6_recs[m] if r.event_id == ev_id and r.horizon == 5] for m in ("R2_unit", "R2_h2")
        }
        if sub_c6_h5["R2_unit"]:
            row["c6_h5_n"] = len(sub_c6_h5["R2_unit"])
            row["c6_h5_r2_unit_rmse"] = float(
                np.sqrt(np.mean([(r.y_true - r.y_pred) ** 2 for r in sub_c6_h5["R2_unit"]]))
            )
            row["c6_h5_r2_h2_rmse"] = float(
                np.sqrt(np.mean([(r.y_true - r.y_pred) ** 2 for r in sub_c6_h5["R2_h2"]]))
            )
        else:
            row["c6_h5_n"] = 0
        per_event_fc.append(row)

    # 2. Strategy simulation (strictly frozen 2023-2024 pit loss, offsets, PAVA, energy, severity).
    pit_map_raw = bundle.calibration_bundle["pit_loss"]
    pit_objs = {
        c: PitLossEstimate(**{**vals, "samples_s": tuple(float(x) for x in vals["samples_s"])})
        for c, vals in pit_map_raw.items()
    }
    ev_refs = build_holdout_event_references(gold, pit_map_raw, decisions, elig_by_event)
    boot_indices = np.random.default_rng(seed).integers(
        0, engine.n_members, size=(n_bootstrap, engine.n_members)
    )
    crn_key = jax.random.key(seed)

    strat_primary_rows: list[dict[str, Any]] = []
    strat_c6_rows: list[dict[str, Any]] = []
    strat_excluded_events: list[dict[str, Any]] = []
    for ev in ev_refs:
        ev_meta = elig_by_event[ev.event_id]
        if ev.stratum == "excluded_unsupported":
            strat_excluded_events.append(
                {
                    "event_id": ev.event_id,
                    "circuit_id": ev.circuit_id,
                    "has_c6": bool(ev_meta["has_c6"]),
                    "reason": f"pit_loss_2023_2024_{ev.pit_loss_status}",
                }
            )
            continue
        mode = SENSITIVITY_STRATUM if ev_meta["has_c6"] else PRIMARY_STRATUM
        row = _evaluate_strategy_event(
            ev,
            pit_objs[ev.circuit_id],
            bundle,
            b0_comp,
            allocations[ev.event_id],
            c6_mode=mode,
            phi=phi,
            n_rollouts=n_rollouts,
            key=crn_key,
            boot_indices=boot_indices,
        )
        if mode == SENSITIVITY_STRATUM:
            strat_c6_rows.append(row)
        else:
            strat_primary_rows.append(row)

    prim_jsonl_meta = _save_forecasts_jsonl(
        [*prim_recs["R2_unit"], *prim_recs["R2_h2"], *prim_recs["B0_unit"], *prim_recs["B0_h2"]],
        res_out / "forecasts_primary.jsonl",
    )
    c6_jsonl_meta = _save_forecasts_jsonl(
        [*c6_recs["R2_unit"], *c6_recs["R2_h2"], *c6_recs["B0_unit"], *c6_recs["B0_h2"]],
        res_out / "forecasts_sensitivity_c6.jsonl",
    )

    elig_summary = {
        "n_configured": len(eligibility_list),
        "n_eligible_dry": sum(1 for r in eligibility_list if r["eligible"]),
        "excluded_events": [r["event_id"] for r in eligibility_list if not r["eligible"]],
        "eligible_c6_events": [r["event_id"] for r in eligibility_list if r["eligible"] and r["has_c6"]],
        "eligible_primary_events": [
            r["event_id"] for r in eligibility_list if r["eligible"] and not r["has_c6"]
        ],
        "eligible_nonconsecutive_events": [
            r["event_id"] for r in eligibility_list if r["eligible"] and r["is_nonconsecutive"]
        ],
    }

    prim_origin_summary = [asdict(m) for m in summarize_origins(fc_primary["audit"])]
    c6_origin_summary = [asdict(m) for m in summarize_origins(fc_c6["audit"])]

    try:
        rel_policy = res_policy.relative_to(resolved_repo).as_posix()
    except ValueError:
        rel_policy = res_policy.as_posix()

    review_payload: dict[str, Any] = {
        "schema": "apexpinn.holdout_2025_review/v1",
        "evidence": "Observed",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_s": float(time.perf_counter() - started),
        "provenance": {
            "pre_holdout_git_commit": pre_holdout_git_commit,
            "policy_path": rel_policy,
            "policy_sha256": policy_sha256,
            "c6_policy_id": str(policy["c6_policy"]["policy_id"]),
            "decisions_sha256": _decisions_hash(decisions),
            "predictor_id": str(bundle.static_spec["predictor_id"]),
            "n_members": int(bundle.static_spec["n_members"]),
            "r2_model_hash": str(bundle.static_spec["model_hash"]),
            "bundle_manifest_sha256": digest(res_bundle / "sha256_manifest.json"),
            "b0_model_hash": b0_comp.model_hash,
            "b0_slopes_by_compound": dict(b0_comp.slopes_by_compound),
            "b0_noise_s": float(b0_comp.noise_s),
            "holdout_gold_sha256": gold_hash,
            "allow_superseded_rerun": bool(allow_superseded_rerun),
            "superseded_reason": superseded_reason,
            "forecasts_primary_jsonl": prim_jsonl_meta,
            "forecasts_sensitivity_c6_jsonl": c6_jsonl_meta,
            "strategy_n_rollouts": int(n_rollouts),
        },
        "eligibility_summary": elig_summary,
        "eligibility": eligibility_list,
        "origin_audit_summary": {
            "primary_c1_c5": prim_origin_summary,
            "sensitivity_c6_to_c5": c6_origin_summary,
        },
        "forecasts": {
            "primary_c1_c5": {"summary": _summarize_forecast_dict(prim_recs, phi=phi)},
            "primary_non_c6_events_only": {"summary": _summarize_forecast_dict(non_c6_event_recs, phi=phi)},
            "primary_nonconsecutive_subset": {"summary": _summarize_forecast_dict(nonconsec_recs, phi=phi)},
            "sensitivity_c6_only": {"summary": _summarize_forecast_dict(c6_recs, phi=phi)},
            "sensitivity_all_with_c6_as_c5": {"summary": _summarize_forecast_dict(combined_recs, phi=phi)},
            "per_event_h5": per_event_fc,
        },
        "strategy": {
            "excluded_unsupported_events": strat_excluded_events,
            "primary_c1_c5": {
                "summary": _summarize_strategy_group(strat_primary_rows, n_rollouts=n_rollouts),
                "events": strat_primary_rows,
            },
            "sensitivity_c6_to_c5": {
                "summary": _summarize_strategy_group(strat_c6_rows, n_rollouts=n_rollouts),
                "events": strat_c6_rows,
            },
        },
    }

    write_json(res_out / "eligibility_2025.json", {"eligibility": eligibility_list, "summary": elig_summary})
    review_path = res_out / "review.json"
    write_json(review_path, review_payload)
    verification = {
        "schema": "apexpinn.holdout_2025_verification/v1",
        "evidence": "Observed",
        "one_shot_verified": True,
        "zero_fit_verified": True,
        "zero_c6_in_primary_forecasts": all(
            r.instrument["raw_compound"] != "C6" for r in prim_recs["R2_unit"]
        ),
        "zero_c6_events_in_primary_strategy": all(not r["has_c6"] for r in strat_primary_rows),
        "key_alignment_primary": (
            {r.key for r in prim_recs["R2_unit"]}
            == {r.key for r in prim_recs["R2_h2"]}
            == {r.key for r in prim_recs["B0_unit"]}
            == {r.key for r in prim_recs["B0_h2"]}
        ),
        "key_alignment_c6_sensitivity": (
            {r.key for r in c6_recs["R2_unit"]}
            == {r.key for r in c6_recs["R2_h2"]}
            == {r.key for r in c6_recs["B0_unit"]}
            == {r.key for r in c6_recs["B0_h2"]}
        ),
        "review_sha256": digest(review_path),
        "holdout_gold_sha256": gold_hash,
        "pre_holdout_git_commit": pre_holdout_git_commit,
    }
    write_json(res_out / "verification.json", verification)

    report_text = render_holdout_2025_report(review_payload)
    res_report.parent.mkdir(parents=True, exist_ok=True)
    tmp = res_report.with_name(res_report.name + ".tmp")
    tmp.write_text(report_text, encoding="utf-8")
    tmp.replace(res_report)
    return json.loads(json.dumps(review_payload))
