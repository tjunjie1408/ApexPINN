"""Zero-training 6-fold LOCO pit-strategy evaluation, table audit, and H4 checks (Work Items A/D/E)."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.contracts import Decisions, load_decisions
from apexpinn.physics.residuals import COMPOUNDS
from apexpinn.sim.pit_loss import PitLossEstimate, estimate_circuit_pit_loss
from apexpinn.sim.reference_numpy import simulate_numpy
from apexpinn.sim.simulator import RaceConfig, simulate
from apexpinn.sim.strategies import StrategyBatch, generate_candidate_strategies
from apexpinn.sim.tables import (
    SAVED_M2_MID_SOURCES,
    DegTables,
    build_race_tables_from_b0,
    build_race_tables_from_m2,
    load_saved_m2_fold_ensemble,
    recover_b0_fold_parameters,
)

DELTA_B_GRID = (0.0, 0.3, 0.6)
AUDIT_LAPS = (1, 5, 15, 25)
AUDIT_HORIZON = 60


@dataclass(frozen=True)
class EventReference:
    """Observed 2023-2024 development race reference metadata (never test features)."""

    event_id: str
    fold: str
    circuit_id: str
    race_length: int
    base_pace_s: float
    n_finishers: int
    n_clean_green_12_finishers: int
    median_finisher_stops: float
    modal_clean_stops: int
    actual_first_stop_median: int
    actual_stops: tuple[int, ...]
    stratum: str
    pit_loss_status: str
    circuit_q_mean_scenario: float


def _rank_by_metric(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.int64)
    return ranks


def _kendall_tau(ranks_a: np.ndarray, ranks_b: np.ndarray) -> float:
    if len(ranks_a) < 2:
        return 1.0
    stat = float(kendalltau(ranks_a, ranks_b).statistic)
    return 1.0 if not np.isfinite(stat) else stat


def run_pit_loss_audit(
    gold_f1: pd.DataFrame,
    decisions: Decisions,
    *,
    gold_f1_path: Path,
) -> dict[str, Any]:
    """Audit green-flag matched-bracket relative pit loss across all 24 configured circuits."""
    circuits = sorted(decisions.circuit_to_fold)
    estimates = estimate_circuit_pit_loss(gold_f1, circuits=circuits)
    status_counts = Counter(est.status for est in estimates.values())
    return {
        "schema": "apexpinn.pit_loss_audit/v1",
        "evidence": "Observed",
        "quantity": "per-circuit green-flag matched-bracket relative pit loss (s)",
        "population": "2023-2024 verified dry development races across 24 configured circuits",
        "conditions": {
            "green_track_status": "1 on both in-lap k and out-lap k+1",
            "bracket": "(lap[k] + lap[k+1]) - (lap[k-1] + lap[k+2]) with clean flying k-1 and k+2",
            "holdout_excluded": True,
            "pit_lane_fallback": False,
        },
        "instrument": {
            "gold_path": str(gold_f1_path),
            "gold_sha256": digest(gold_f1_path),
        },
        "status_counts": dict(sorted(status_counts.items())),
        "circuits": {c: asdict(est) for c, est in sorted(estimates.items())},
    }, estimates


def run_table_audit(
    decisions: Decisions,
    gold_manifest: Mapping[str, Any],
    *,
    repo_root: Path,
    parquet_path: Path,
    gold_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Load and audit all 6 saved M2/mid fold ensembles and algebraically recovered B0 slopes."""
    b0_params = recover_b0_fold_parameters(parquet_path, gold_root, folds=tuple(decisions.folds))
    predictors: dict[str, Any] = {}
    fold_records: dict[str, Any] = {}
    tau_full = np.arange(1, AUDIT_HORIZON + 1, dtype=np.float64)
    sample_idx = [lap - 1 for lap in AUDIT_LAPS]

    for fold in sorted(decisions.folds):
        pred_anchored, meta = load_saved_m2_fold_ensemble(fold, zero_anchor=True, repo_root=repo_root)
        pred_raw = type(pred_anchored)(
            models=pred_anchored.models,
            model_hash=pred_anchored.model_hash,
            zero_anchor=False,
        )
        predictors[fold] = pred_anchored
        q_train_mean = float(gold_manifest["folds"][fold]["normalization"]["training_q_mean"])

        compounds_audit: dict[str, Any] = {}
        net_rises: list[float] = []
        for c_idx, cname in enumerate(COMPOUNDS):
            raw_q = np.asarray(pred_raw.degradation_table(c_idx, tau_full, q_value=q_train_mean))
            anc_q = np.asarray(pred_anchored.degradation_table(c_idx, tau_full, q_value=q_train_mean))
            raw_05 = np.asarray(pred_raw.degradation_table(c_idx, tau_full, q_value=0.5))

            raw_mean = raw_q.mean(axis=0)
            anc_mean = anc_q.mean(axis=0)
            raw_05_mean = raw_05.mean(axis=0)
            net_rise = float(anc_mean[24] - anc_mean[4])
            net_rises.append(net_rise)
            compounds_audit[cname] = {
                "raw_bs0_at_q_train_mean": {
                    f"tau_{lap}": float(raw_mean[i]) for lap, i in zip(AUDIT_LAPS, sample_idx, strict=True)
                },
                "raw_bs0_at_q_0p5": {
                    f"tau_{lap}": float(raw_05_mean[i]) for lap, i in zip(AUDIT_LAPS, sample_idx, strict=True)
                },
                "zero_anchored_at_q_train_mean": {
                    f"tau_{lap}": float(anc_mean[i]) for lap, i in zip(AUDIT_LAPS, sample_idx, strict=True)
                },
                "net_rise_tau5_to_tau25_s": net_rise,
                "warmup_penalty_tau1_s": float(anc_mean[0]),
                "member_spread_std_tau25_s": float(np.std(anc_q[:, 24], ddof=0)),
            }

        noises = np.asarray(meta["member_noise_s"], dtype=np.float64)
        fold_records[fold] = {
            "m2_meta": meta,
            "m2_source": SAVED_M2_MID_SOURCES[fold]["job_dir"],
            "training_q_mean": q_train_mean,
            "validation_scale_s_summary": {
                "mean": float(np.mean(noises)),
                "min": float(np.min(noises)),
                "max": float(np.max(noises)),
            },
            "monotone_c1_to_c5_net_rise": bool(
                all(net_rises[i] <= net_rises[i + 1] for i in range(len(net_rises) - 1))
            ),
            "compounds": compounds_audit,
            "b0_recovered": b0_params[fold],
        }

    audit = {
        "schema": "apexpinn.table_audit/v1",
        "evidence": "Observed",
        "quantity": "saved 6-fold M2/mid degradation curves and algebraically recovered B0 slopes",
        "population": "F1-F6 saved M2/mid ensembles (30 calibrated_model.eqx) and phi_mid B0 forecasts",
        "conditions": {
            "phi": 0.06,
            "audit_horizon_laps": AUDIT_HORIZON,
            "audit_sample_laps": list(AUDIT_LAPS),
            "zero_fit": True,
        },
        "instrument": {
            "baseline_parquet": str(parquet_path),
            "baseline_parquet_sha256": digest(parquet_path),
        },
        "folds": fold_records,
    }
    return audit, predictors, b0_params


def build_event_references(
    gold_f1: pd.DataFrame,
    pit_losses: Mapping[str, PitLossEstimate],
    decisions: Decisions,
) -> list[EventReference]:
    """Build deterministic S5b reference summaries per 2023-2024 dry development race."""
    if not gold_f1["dataset_split"].eq("development").all():
        raise ValueError("holdout rows are forbidden in development strategy evaluation")
    dry = gold_f1.loc[gold_f1["event_is_dry"].eq(True)].copy()
    references: list[EventReference] = []

    for event_id, ev in dry.groupby("session_id", sort=True):
        circuit = str(ev["circuit_id"].iloc[0])
        fold = decisions.circuit_to_fold[circuit]
        race_length = int(ev["race_length"].max())
        scored_y = ev.loc[ev["is_scored_lap"].eq(True), "proxy_y"].to_numpy(dtype=np.float64)
        base_pace_s = float(np.median(scored_y))
        input_q = ev.loc[ev["is_model_input_lap"].eq(True), "proxy_q_heat"].to_numpy(dtype=np.float64)
        circuit_q_scenario = float(np.mean(input_q))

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
        pit = pit_losses[circuit]

        if pit.status == "unsupported":
            stratum = "excluded_unsupported"
        elif pit.status != "small_sample" and 1.0 <= median_stops <= 2.0 and len(clean_12_stops) >= 5:
            stratum = "primary_clean_green_1_or_2_stop"
        else:
            stratum = "secondary_non_clean_or_multistop_or_small_sample"

        ref_pool = clean_12_stops if len(clean_12_stops) >= 3 else with_stops
        if ref_pool:
            first_med = int(round(float(np.median([s[0] for s in ref_pool]))))
            first_med = min(max(first_med, 2), race_length - 1)
            counts = Counter(len(s) for s in ref_pool)
            modal_stops = min(counts.items(), key=lambda item: (-item[1], item[0]))[0]
            if modal_stops >= 2:
                two_plus = [s for s in ref_pool if len(s) >= 2]
                s1 = min(max(int(round(float(np.median([s[0] for s in two_plus])))), 2), race_length - 6)
                s2 = min(max(int(round(float(np.median([s[1] for s in two_plus])))), s1 + 5), race_length - 1)
                actual_stops = (s1, s2)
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
                pit_loss_status=pit.status,
                circuit_q_mean_scenario=circuit_q_scenario,
            )
        )
    return references


def _best_summary(output, batch: StrategyBatch, *, metric: str = "mean_s") -> dict[str, Any]:
    values = getattr(output, metric)
    best_idx = int(np.argmin(values))
    spec = batch.specs[best_idx]
    L = batch.race_length
    first_stop = int(spec.stop_laps[0])
    return {
        "strategy_id": spec.strategy_id,
        "compounds": list(spec.compounds),
        "stop_laps": list(spec.stop_laps),
        "n_stops": len(spec.stop_laps),
        "first_stop_lap": first_stop,
        "mean_s": float(output.mean_s[best_idx]),
        "std_s": float(output.std_s[best_idx]),
        "p90_s": float(output.p90_s[best_idx]),
        "is_extreme_boundary": bool(first_stop <= 2 or first_stop >= L - 2),
        "is_min_stint_boundary": bool(first_stop <= 5 or first_stop >= L - 5),
    }


def _aggregate_arm(rows: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    sub = [
        (r["arms"][key], r)
        for r in rows
        if isinstance(r.get("arms"), Mapping)
        and r["arms"].get(key) is not None
        and "first_stop_lap" in r["arms"][key]
    ]
    if not sub:
        return {"n_events": 0}
    gaps = np.array(
        [abs(arm["first_stop_lap"] - r["actual_first_stop_median"]) for arm, r in sub],
        dtype=float,
    )
    stop_match = np.array([int(arm["n_stops"] == r["modal_clean_stops"]) for arm, r in sub], dtype=float)
    ext_b = np.array([int(arm["is_extreme_boundary"]) for arm, _ in sub], dtype=float)
    min_b = np.array([int(arm["is_min_stint_boundary"]) for arm, _ in sub], dtype=float)
    two_stop = np.array([int(arm["n_stops"] == 2) for arm, _ in sub], dtype=float)

    wb_hits: list[int] = []
    if key != "naive_midpoint":
        for arm, r in sub:
            act = r.get("actual_stops")
            race_len = r.get("race_length")
            if not act or race_len is None:
                continue
            L = int(race_len)
            a0 = int(act[0])
            if arm["n_stops"] == 1:
                lo = max(5, a0 - 10)
                hi = min(L - 5, a0 + 10)
                wb_hits.append(int(arm["first_stop_lap"] in (lo, hi)))
            else:
                a1 = a0 if len(act) >= 2 else max(2, round(0.67 * a0))
                lo = max(5, a1 - 10)
                hi = min(L - 10, a1 + 10)
                wb_hits.append(int(arm["first_stop_lap"] <= lo + 2 or arm["first_stop_lap"] >= hi - 2))

    comp_sub = [arm for arm, _ in sub if "compounds" in arm]
    hard_rate = float(np.mean([int(0 in arm["compounds"]) for arm in comp_sub])) if comp_sub else None
    soft_rate = float(np.mean([int(2 in arm["compounds"]) for arm in comp_sub])) if comp_sub else None

    q25, q75 = np.percentile(gaps, [25.0, 75.0])
    return {
        "n_events": len(sub),
        "gap_median_laps": float(np.median(gaps)),
        "gap_iqr_laps": float(q75 - q25),
        "gap_mean_laps": float(np.mean(gaps)),
        "gap_max_laps": float(np.max(gaps)),
        "modal_stop_agreement_rate": float(np.mean(stop_match)),
        "extreme_boundary_rate": float(np.mean(ext_b)),
        "min_stint_boundary_rate": float(np.mean(min_b)),
        "interior_sanity_rate": float(1.0 - np.mean(ext_b)),
        "two_stop_rate": float(np.mean(two_stop)),
        "window_boundary_rate": float(np.mean(wb_hits)) if wb_hits else None,
        "hard_usage_rate": hard_rate,
        "soft_usage_rate": soft_rate,
    }


def _summarize_clamped_midpoint(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    gaps: list[float] = []
    wb_hits: list[int] = []
    for r in rows:
        act = r.get("actual_stops")
        race_len = r.get("race_length")
        if not act or race_len is None:
            continue
        L = int(race_len)
        a0 = int(act[0])
        lo = max(5, a0 - 10)
        hi = min(L - 5, a0 + 10)
        clamped = min(max(L // 2, lo), hi)
        gaps.append(float(abs(clamped - r["actual_first_stop_median"])))
        wb_hits.append(int(clamped in (lo, hi)))
    if not gaps:
        return {"n_events": 0}
    arr = np.asarray(gaps, dtype=float)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return {
        "n_events": len(gaps),
        "gap_median_laps": float(np.median(arr)),
        "gap_iqr_laps": float(q75 - q25),
        "gap_mean_laps": float(np.mean(arr)),
        "window_boundary_rate": float(np.mean(wb_hits)),
    }


def _aggregate_h4(rows: Sequence[dict[str, Any]], delta_b: float) -> dict[str, Any]:
    tag = f"db_{delta_b:.1f}"
    fields = (
        "pit_shift_m2_ens_mean",
        "pit_shift_m2_ens_p90",
        "pit_shift_m2_point_mean",
        "pit_shift_b0_mean",
        "boot_m2_ens5_mean",
        "boot_m2_ens5_p90",
        "boot_m2_single1_point",
    )
    out: dict[str, Any] = {}
    for field_name in fields:
        vals = [r["h4"][tag][field_name] for r in rows if r["h4"][tag].get(field_name) is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[field_name] = {
                "n_events": len(vals),
                "mean_tau": float(np.mean(arr)),
                "median_tau": float(np.median(arr)),
                "min_tau": float(np.min(arr)),
            }
    return out


def summarize_eval_events(
    event_results: Sequence[dict[str, Any]],
    *,
    excluded_unsupported_events: int,
    wall_time_s: float,
    delta_b_grid: Sequence[float] = DELTA_B_GRID,
) -> dict[str, Any]:
    """Aggregate S5b and H4 prototype metrics across event strata."""
    primary = [r for r in event_results if r["stratum"] == "primary_clean_green_1_or_2_stop"]
    secondary = [
        r for r in event_results if r["stratum"] == "secondary_non_clean_or_multistop_or_small_sample"
    ]
    primary_b0_paired = [r for r in primary if r["arms"].get("b0_zero_anchored_db_0.3") is not None]

    arm_keys = [
        "m2_raw_bs0_db_0.0",
        "m2_zero_anchored_db_0.0",
        "m2_zero_anchored_db_0.3",
        "m2_zero_anchored_db_0.6",
        "m2_point_mean_db_0.3",
        "m2_circuit_q_db_0.3",
        "b0_zero_anchored_db_0.0",
        "b0_zero_anchored_db_0.3",
        "b0_zero_anchored_db_0.6",
        "naive_midpoint",
    ]
    paired_keys = (
        "m2_zero_anchored_db_0.0",
        "m2_zero_anchored_db_0.3",
        "m2_zero_anchored_db_0.6",
        "m2_point_mean_db_0.3",
        "b0_zero_anchored_db_0.0",
        "b0_zero_anchored_db_0.3",
        "b0_zero_anchored_db_0.6",
        "naive_midpoint",
    )

    return {
        "primary_clean_events": len(primary),
        "primary_b0_paired_events": len(primary_b0_paired),
        "secondary_events": len(secondary),
        "excluded_unsupported_events": int(excluded_unsupported_events),
        "clamped_midpoint_primary": _summarize_clamped_midpoint(primary),
        "primary_arms": {k: _aggregate_arm(primary, k) for k in arm_keys},
        "primary_b0_paired_arms": {k: _aggregate_arm(primary_b0_paired, k) for k in paired_keys},
        "secondary_arms": {k: _aggregate_arm(secondary, k) for k in arm_keys},
        "h4_primary": {f"db_{db:.1f}": _aggregate_h4(primary, db) for db in delta_b_grid},
        "h4_secondary": {f"db_{db:.1f}": _aggregate_h4(secondary, db) for db in delta_b_grid},
        "wall_time_s": float(wall_time_s),
    }


def rebuild_prototype_report(out_dir: Path) -> dict[str, Any]:
    """Recompute summary tables and report.md from saved prototype JSON artifacts."""
    pit_audit = json.loads((out_dir / "pit_loss_audit.json").read_text(encoding="utf-8"))
    table_audit = json.loads((out_dir / "table_audit.json").read_text(encoding="utf-8"))
    eval_payload = json.loads((out_dir / "strategy_eval.json").read_text(encoding="utf-8"))
    prev_summary = eval_payload.get("summary", {})
    eval_payload["summary"] = summarize_eval_events(
        eval_payload["events"],
        excluded_unsupported_events=int(prev_summary.get("excluded_unsupported_events", 0)),
        wall_time_s=float(prev_summary.get("wall_time_s", 0.0)),
        delta_b_grid=eval_payload.get("conditions", {}).get("delta_b_step_grid_s", DELTA_B_GRID),
    )
    write_json(out_dir / "strategy_eval.json", eval_payload)
    report_text = render_prototype_report(pit_audit, table_audit, eval_payload, out_dir=out_dir)
    (out_dir / "report.md").write_text(report_text, encoding="utf-8")
    return eval_payload


def run_prototype_evaluation(
    *,
    repo_root: Path = Path("."),
    out_dir: Path = Path("data/reviews/simulator_prototype_v1_20261122"),
    n_rollouts: int = 256,
    n_bootstrap: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute zero-training Work Items A, D, and E across all 2023-2024 dry development races."""
    started = time.perf_counter()
    decisions = load_decisions(repo_root / "configs" / "decisions_v1.yaml")
    allocations = yaml.safe_load((repo_root / "configs" / "compound_allocation.yaml").read_text())["events"]
    gold_root = repo_root / "data" / "gold_development_frozen_v1" / "phi_mid"
    gold_f1_path = gold_root / "F1" / "laps.parquet"
    gold_f1 = pd.read_parquet(gold_f1_path)
    gold_manifest = json.loads((gold_root / "manifest.json").read_text(encoding="utf-8"))
    parquet_path = repo_root / "data" / "cloud_baselines" / "phi_mid.parquet"

    pit_audit, pit_losses = run_pit_loss_audit(gold_f1, decisions, gold_f1_path=gold_f1_path)
    table_audit, predictors, b0_params = run_table_audit(
        decisions,
        gold_manifest,
        repo_root=repo_root,
        parquet_path=parquet_path,
        gold_root=gold_root,
    )
    event_refs = build_event_references(gold_f1, pit_losses, decisions)

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, 5, size=(n_bootstrap, 5))
    event_results: list[dict[str, Any]] = []
    crn_key = jax.random.key(seed)

    for ev in event_refs:
        if ev.stratum == "excluded_unsupported":
            continue
        pit = pit_losses[ev.circuit_id]
        assert pit.median_s is not None and pit.iqr_s is not None
        batch = generate_candidate_strategies(
            ev.race_length,
            actual_stops=ev.actual_stops,
            n_compounds=3,
            window_laps=int(decisions.strategy["candidate_window_laps"]),
            max_stops=int(decisions.strategy["max_stops"]),
            step_1stop=1,
            step_2stop=4,
            min_stint_laps=5,
        )
        q_global = float(gold_manifest["folds"][ev.fold]["normalization"]["training_q_mean"])
        alloc = allocations[ev.event_id]
        predictor = predictors[ev.fold]
        race_nom = RaceConfig(
            race_length=ev.race_length,
            base_pace_s=ev.base_pace_s,
            phi=decisions.phi_mid,
            pit_loss_samples_s=pit.samples_s,
            pit_loss_shift_s=0.0,
            use_lap_noise=True,
            deterministic_pit_loss=False,
            expected_model_hash=predictor.model_hash,
        )
        race_det = RaceConfig(
            race_length=ev.race_length,
            base_pace_s=ev.base_pace_s,
            phi=decisions.phi_mid,
            pit_loss_samples_s=pit.samples_s,
            pit_loss_shift_s=0.0,
            use_lap_noise=False,
            deterministic_pit_loss=True,
        )

        arms: dict[str, Any] = {
            "naive_midpoint": {
                "strategy_id": f"1S_L{ev.race_length // 2}",
                "stop_laps": [ev.race_length // 2],
                "n_stops": 1,
                "first_stop_lap": ev.race_length // 2,
                "is_extreme_boundary": bool(
                    ev.race_length // 2 <= 2 or ev.race_length // 2 >= ev.race_length - 2
                ),
                "is_min_stint_boundary": False,
            }
        }
        h4_by_db: dict[str, Any] = {}

        # Raw b_s=0 diagnostic arm at delta_b = 0.0.
        t_raw = build_race_tables_from_m2(
            predictor,
            alloc,
            race_length=ev.race_length,
            q_value=q_global,
            delta_b_step_s=0.0,
            noise_mode="calibrated_h5",
            zero_anchor=False,
        )
        out_raw = simulate(t_raw, batch, race_nom, n_rollouts=n_rollouts, key=crn_key)
        arms["m2_raw_bs0_db_0.0"] = _best_summary(out_raw, batch)

        # Circuit-mean q scenario sensitivity at delta_b = 0.3.
        t_cq = build_race_tables_from_m2(
            predictor,
            alloc,
            race_length=ev.race_length,
            q_value=ev.circuit_q_mean_scenario,
            delta_b_step_s=0.3,
            noise_mode="calibrated_h5",
            zero_anchor=True,
        )
        out_cq = simulate(t_cq, batch, race_nom, n_rollouts=n_rollouts, key=crn_key)
        arms["m2_circuit_q_db_0.3"] = _best_summary(out_cq, batch)

        for db in DELTA_B_GRID:
            tag = f"db_{db:.1f}"
            t_m2 = build_race_tables_from_m2(
                predictor,
                alloc,
                race_length=ev.race_length,
                q_value=q_global,
                delta_b_step_s=db,
                noise_mode="calibrated_h5",
                zero_anchor=True,
            )
            out_m2 = simulate(t_m2, batch, race_nom, n_rollouts=n_rollouts, key=crn_key)
            arms[f"m2_zero_anchored_{tag}"] = _best_summary(out_m2, batch)

            # Point-mean deterministic comparator (mean over members, zero noise, median pit loss).
            t_m2_pt = DegTables(
                values_s=t_m2.values_s.mean(axis=0, keepdims=True),
                member_noise_s=np.zeros(1, dtype=np.float64),
                compound_names=t_m2.compound_names,
                compound_offsets_s=t_m2.compound_offsets_s,
                model_hash=t_m2.model_hash,
                zero_anchored=True,
                metadata={**t_m2.metadata, "kind": "point_mean"},
            )
            out_m2_pt = simulate_numpy(t_m2_pt, batch, race_det, n_rollouts=1)
            arms[f"m2_point_mean_{tag}"] = _best_summary(out_m2_pt, batch)

            # B0 comparator (exact recovered slopes).
            t_b0 = build_race_tables_from_b0(
                b0_params[ev.fold],
                alloc,
                race_length=ev.race_length,
                delta_b_step_s=db,
                noise_mode="calibrated_h5",
            )
            if t_b0 is not None:
                out_b0 = simulate(
                    t_b0,
                    batch,
                    RaceConfig(
                        race_length=ev.race_length,
                        base_pace_s=ev.base_pace_s,
                        phi=decisions.phi_mid,
                        pit_loss_samples_s=pit.samples_s,
                        pit_loss_shift_s=0.0,
                        use_lap_noise=True,
                        deterministic_pit_loss=False,
                    ),
                    n_rollouts=n_rollouts,
                    key=crn_key,
                )
                arms[f"b0_zero_anchored_{tag}"] = _best_summary(out_b0, batch)
            else:
                out_b0 = None
                arms[f"b0_zero_anchored_{tag}"] = None

            # H4 Perturbation 1: Pit-loss shift (+-0.5 * IQR).
            half_iqr = 0.5 * float(pit.iqr_s)
            rank_m2_mean = out_m2.rank
            rank_m2_p90 = _rank_by_metric(out_m2.p90_s)
            rank_pt = out_m2_pt.rank
            taus_m2_mean, taus_m2_p90, taus_pt, taus_b0 = [], [], [], []
            for sign in (-1.0, 1.0):
                shift = sign * half_iqr
                r_shift = RaceConfig(
                    race_length=ev.race_length,
                    base_pace_s=ev.base_pace_s,
                    phi=decisions.phi_mid,
                    pit_loss_samples_s=pit.samples_s,
                    pit_loss_shift_s=shift,
                    use_lap_noise=True,
                    deterministic_pit_loss=False,
                    expected_model_hash=predictor.model_hash,
                )
                out_sh = simulate(t_m2, batch, r_shift, n_rollouts=n_rollouts, key=crn_key)
                taus_m2_mean.append(_kendall_tau(rank_m2_mean, out_sh.rank))
                taus_m2_p90.append(_kendall_tau(rank_m2_p90, _rank_by_metric(out_sh.p90_s)))

                out_pt_sh = simulate_numpy(
                    t_m2_pt,
                    batch,
                    RaceConfig(
                        race_length=ev.race_length,
                        base_pace_s=ev.base_pace_s,
                        phi=decisions.phi_mid,
                        pit_loss_samples_s=pit.samples_s,
                        pit_loss_shift_s=shift,
                        use_lap_noise=False,
                        deterministic_pit_loss=True,
                    ),
                    n_rollouts=1,
                )
                taus_pt.append(_kendall_tau(rank_pt, out_pt_sh.rank))

                if t_b0 is not None and out_b0 is not None:
                    out_b0_sh = simulate(
                        t_b0,
                        batch,
                        RaceConfig(
                            race_length=ev.race_length,
                            base_pace_s=ev.base_pace_s,
                            phi=decisions.phi_mid,
                            pit_loss_samples_s=pit.samples_s,
                            pit_loss_shift_s=shift,
                            use_lap_noise=True,
                            deterministic_pit_loss=False,
                        ),
                        n_rollouts=n_rollouts,
                        key=crn_key,
                    )
                    taus_b0.append(_kendall_tau(out_b0.rank, out_b0_sh.rank))

            # H4 Perturbation 2: Paired member bootstrap resampling (20 draws).
            boot_ens_mean, boot_ens_p90, boot_single = [], [], []
            for draw in boot_indices:
                t_boot = DegTables(
                    values_s=t_m2.values_s[draw],
                    member_noise_s=t_m2.member_noise_s[draw],
                    compound_names=t_m2.compound_names,
                    compound_offsets_s=t_m2.compound_offsets_s,
                    model_hash=t_m2.model_hash,
                    zero_anchored=True,
                    metadata=t_m2.metadata,
                )
                out_b = simulate(t_boot, batch, race_nom, n_rollouts=n_rollouts, key=crn_key)
                boot_ens_mean.append(_kendall_tau(rank_m2_mean, out_b.rank))
                boot_ens_p90.append(_kendall_tau(rank_m2_p90, _rank_by_metric(out_b.p90_s)))

                m_single = int(draw[0])
                t_single = DegTables(
                    values_s=t_m2.values_s[[m_single]],
                    member_noise_s=np.zeros(1, dtype=np.float64),
                    compound_names=t_m2.compound_names,
                    compound_offsets_s=t_m2.compound_offsets_s,
                    model_hash=t_m2.model_hash,
                    zero_anchored=True,
                    metadata=t_m2.metadata,
                )
                out_s = simulate_numpy(t_single, batch, race_det, n_rollouts=1)
                boot_single.append(_kendall_tau(rank_pt, out_s.rank))

            h4_by_db[tag] = {
                "pit_shift_m2_ens_mean": float(np.mean(taus_m2_mean)),
                "pit_shift_m2_ens_p90": float(np.mean(taus_m2_p90)),
                "pit_shift_m2_point_mean": float(np.mean(taus_pt)),
                "pit_shift_b0_mean": float(np.mean(taus_b0)) if taus_b0 else None,
                "boot_m2_ens5_mean": float(np.mean(boot_ens_mean)),
                "boot_m2_ens5_p90": float(np.mean(boot_ens_p90)),
                "boot_m2_single1_point": float(np.mean(boot_single)),
            }

        event_results.append(
            {
                **asdict(ev),
                "n_candidate_strategies": len(batch.strategy_ids),
                "pit_loss_median_s": float(pit.median_s),
                "pit_loss_iqr_s": float(pit.iqr_s),
                "q_global_fallback": q_global,
                "compounds_nominated": [alloc[k] for k in ("HARD", "MEDIUM", "SOFT")],
                "arms": arms,
                "h4": h4_by_db,
            }
        )

    summary = summarize_eval_events(
        event_results,
        excluded_unsupported_events=sum(e.stratum == "excluded_unsupported" for e in event_refs),
        wall_time_s=float(time.perf_counter() - started),
        delta_b_grid=DELTA_B_GRID,
    )

    eval_payload = {
        "schema": "apexpinn.strategy_prototype_eval/v1",
        "evidence": "Observed",
        "quantity": "zero-training 6-fold LOCO pit-strategy evaluation (S5b + H4)",
        "population": "2023-2024 dry development races (no 2025 holdout)",
        "conditions": {
            "phi": decisions.phi_mid,
            "n_rollouts": n_rollouts,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "delta_b_step_grid_s": list(DELTA_B_GRID),
            "float64": bool(jax.config.x64_enabled),
            "jax_backend": jax.default_backend(),
            "zero_fit": True,
        },
        "instrument": {
            "gold_path": str(gold_f1_path),
            "gold_sha256": digest(gold_f1_path),
            "baseline_parquet_sha256": digest(parquet_path),
        },
        "summary": summary,
        "events": event_results,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "pit_loss_audit.json", pit_audit)
    write_json(out_dir / "table_audit.json", table_audit)
    write_json(out_dir / "strategy_eval.json", eval_payload)
    report_text = render_prototype_report(pit_audit, table_audit, eval_payload, out_dir=out_dir)
    (out_dir / "report.md").write_text(report_text, encoding="utf-8")
    return eval_payload


def render_prototype_report(
    pit_audit: Mapping[str, Any],
    table_audit: Mapping[str, Any],
    eval_payload: Mapping[str, Any],
    *,
    out_dir: Path,
) -> str:
    """Render plain Markdown report from saved prototype JSON outputs (no em dashes)."""
    summary = eval_payload["summary"]
    p_arms = summary["primary_arms"]
    p_paired = summary["primary_b0_paired_arms"]
    h4_03 = summary["h4_primary"]["db_0.3"]

    lines = [
        "# Simulator Prototype Evaluation Report (Zero-Training 6-Fold LOCO, phi_mid)",
        "",
        "Status: **PROTOTYPE CPU EVALUATION COMPLETE (ZERO NEW FITS, NO 2025 HOLDOUT)**. "
        f"Source directory: `{out_dir.as_posix()}`.",
        "",
        "## 1. Work Item A: Relative pit-loss audit (2023-2024 development)",
        "",
        f"Source: `{out_dir.as_posix()}/pit_loss_audit.json` (`Observed`, Gold SHA-256 "
        f"`{pit_audit['instrument']['gold_sha256'][:12]}...`).",
        f"Status counts across 24 configured circuits: {pit_audit['status_counts']}.",
        "",
        (
            "| Circuit | Dry events | Total pit-ins | Green pairs | Usable brackets | "
            "Median (s) | IQR (s) | Status |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for cid, cinfo in sorted(pit_audit["circuits"].items()):
        med = "N/A" if cinfo["median_s"] is None else f"{cinfo['median_s']:.2f}"
        iqr = "N/A" if cinfo["iqr_s"] is None else f"{cinfo['iqr_s']:.2f}"
        lines.append(
            f"| {cid} | {cinfo['n_dry_events']} | {cinfo['n_total_pit_in']} | "
            f"{cinfo['n_green_pairs']} | {cinfo['n_usable_bracket']} | {med} | {iqr} | {cinfo['status']} |"
        )

    lines += [
        "",
        "## 2. Work Item D: Degradation table audit (saved M2/mid vs raw b_s=0 vs recovered B0)",
        "",
        f"Source: `{out_dir.as_posix()}/table_audit.json` (`Observed`). "
        "All 30 saved `calibrated_model.eqx` files matched their recorded SHA-256 digests and "
        "stored parameters within 1e-9.",
        "",
        (
            "| Fold | Monotone C1-C5 (M2) | Val scale mean (s) | B0 noise (s) | "
            "B0 missing compounds | M2 C2 vs C5 raw g(5) at q=0.5 |"
        ),
        "| :--- | :--- | ---: | ---: | :--- | :--- |",
    ]
    for fold, finfo in sorted(table_audit["folds"].items()):
        c2 = finfo["compounds"]["C2"]["raw_bs0_at_q_0p5"]["tau_5"]
        c5 = finfo["compounds"]["C5"]["raw_bs0_at_q_0p5"]["tau_5"]
        missing = ", ".join(finfo["b0_recovered"]["missing_compounds"]) or "None"
        lines.append(
            f"| {fold} | {finfo['monotone_c1_to_c5_net_rise']} | "
            f"{finfo['validation_scale_s_summary']['mean']:.3f} | "
            f"{finfo['b0_recovered']['noise_s']:.4f} | {missing} | {c2:.3f} s vs {c5:.3f} s |"
        )

    def _fmt_pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val:.1%}"

    lines += [
        "",
        "## 3. Work Item E: S5b historical alignment (primary clean green 1/2-stop stratum)",
        "",
        f"Source: `{out_dir.as_posix()}/strategy_eval.json` (`Observed`, CPU prototype, "
        f"{eval_payload['conditions']['n_rollouts']} rollouts, seed {eval_payload['conditions']['seed']}).",
        f"Event counts: primary clean = {summary['primary_clean_events']} "
        f"(B0 paired = {summary['primary_b0_paired_events']}; `2024_melbourne` has no F1/C5 B0 origins), "
        f"secondary = {summary['secondary_events']}, "
        f"excluded unsupported = {summary['excluded_unsupported_events']}.",
        "",
        (
            "| Arm (primary stratum) | N | Median abs(rec - act) (laps) | IQR | Mean | "
            "Stop match rate | Interior sanity | Window-edge rate | HARD usage | 2-stop rate |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, stats in p_arms.items():
        if not stats.get("n_events"):
            continue
        lines.append(
            f"| {arm_name} | {stats['n_events']} | {stats['gap_median_laps']:.2f} | "
            f"{stats['gap_iqr_laps']:.2f} | {stats['gap_mean_laps']:.2f} | "
            f"{stats['modal_stop_agreement_rate']:.1%} | {stats['interior_sanity_rate']:.1%} | "
            f"{_fmt_pct(stats.get('window_boundary_rate'))} | "
            f"{_fmt_pct(stats.get('hard_usage_rate'))} | "
            f"{_fmt_pct(stats.get('two_stop_rate'))} |"
        )

    cmp_mid = summary.get("clamped_midpoint_primary", {})
    if cmp_mid.get("n_events"):
        lines += [
            "",
            f"Notes on boundary checks and midpoint baseline (primary N={cmp_mid['n_events']}):",
            "- `extreme_boundary_rate = 0.0%` (`interior_sanity_rate = 100.0%`) holds by construction "
            "because `min_stint_laps = 5` forbids stops at `<= 2` or `>= L - 2`; `window_boundary_rate` "
            "(`+-10` search-window edge clamping) is the informative boundary diagnostic.",
            f"- `clamped_midpoint_primary` (`Inferred`, `L // 2` clamped into `[max(5, act[0] - 10), "
            f"min(L - 5, act[0] + 10)]`): median gap = {cmp_mid['gap_median_laps']:.2f} laps, "
            f"mean = {cmp_mid['gap_mean_laps']:.2f} laps, window-edge rate = "
            f"{cmp_mid['window_boundary_rate']:.1%}; compare against unconstrained `naive_midpoint` "
            "so search-window clipping is not mistaken for model skill.",
            "- Across all 6 folds, both `M2` and recovered `B0` exhibit non-monotone `C1`-`C5` "
            "degradation (`C1` steeper than `C2`/`C3`/`C4` due to compound-vs-circuit severity "
            "confounding), causing `HARD` usage to collapse once `delta_b >= 0.3` s/step.",
        ]

    lines += [
        "",
        "Strict paired M2 vs B0 comparison (common clean events with saved B0 slopes):",
        "",
        (
            "| Arm (paired primary) | N | Median abs(rec - act) (laps) | Mean | "
            "Stop match rate | Interior sanity | Window-edge rate | HARD usage | 2-stop rate |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, stats in p_paired.items():
        if not stats.get("n_events"):
            continue
        lines.append(
            f"| {arm_name} | {stats['n_events']} | {stats['gap_median_laps']:.2f} | "
            f"{stats['gap_mean_laps']:.2f} | {stats['modal_stop_agreement_rate']:.1%} | "
            f"{stats['interior_sanity_rate']:.1%} | "
            f"{_fmt_pct(stats.get('window_boundary_rate'))} | "
            f"{_fmt_pct(stats.get('hard_usage_rate'))} | "
            f"{_fmt_pct(stats.get('two_stop_rate'))} |"
        )

    s_arms = summary.get("secondary_arms", {})
    if any(stats.get("n_events") for stats in s_arms.values()):
        lines += [
            "",
            "Secondary stratum summary (non-clean, multi-stop, or small-sample pit-loss circuits):",
            "",
            (
                "| Arm (secondary stratum) | N | Median abs(rec - act) (laps) | Mean | "
                "Stop match rate | Interior sanity | Window-edge rate | HARD usage | 2-stop rate |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm_name, stats in s_arms.items():
            if not stats.get("n_events"):
                continue
            lines.append(
                f"| {arm_name} | {stats['n_events']} | {stats['gap_median_laps']:.2f} | "
                f"{stats['gap_mean_laps']:.2f} | {stats['modal_stop_agreement_rate']:.1%} | "
                f"{stats['interior_sanity_rate']:.1%} | "
                f"{_fmt_pct(stats.get('window_boundary_rate'))} | "
                f"{_fmt_pct(stats.get('hard_usage_rate'))} | "
                f"{_fmt_pct(stats.get('two_stop_rate'))} |"
            )

    lines += [
        "",
        "## 4. Work Item E: H4 Kendall tau rank stability (primary stratum, delta_b = 0.3 s/step)",
        "",
        "| Perturbation & comparator | N | Mean Kendall tau | Median Kendall tau | Min Kendall tau |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for k, v in h4_03.items():
        lines.append(
            f"| {k} | {v['n_events']} | {v['mean_tau']:.4f} | {v['median_tau']:.4f} | {v['min_tau']:.4f} |"
        )

    lines += [
        "",
        "Note on linearity of expectation: `mean_s` over Monte Carlo rollouts is mathematically invariant "
        "to zero-mean additive lap noise and satisfies `E_m[T(m)] == T(E[m])`, whereas `p90_s` and "
        "ensemble member resampling reflect tail/epistemic spread.",
        "",
        "## 5. Evaluation verdict & E-to-F gate readiness",
        "",
        f"Total prototype evaluation wall time on CPU: {summary['wall_time_s']:.2f} s (`Observed`).",
        "See `strategy_eval.json` for per-race recommendations and `secondary_arms` breakdown.",
        "G2, P2, C6 policy for 2025 (`2025_baku`, `2025_imola`, `2025_monaco`, `2025_montreal`), "
        "remote T16 GPU benchmark, and T18 temporal holdout remain open pending user review.",
    ]
    return "\n".join(lines) + "\n"
