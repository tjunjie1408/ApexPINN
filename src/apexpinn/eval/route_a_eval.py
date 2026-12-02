"""Zero-fit Route A strategy evaluation over the six development LOCO folds."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import yaml

from apexpinn.cloud.artifacts import write_json
from apexpinn.contracts import SimulationOutput, load_decisions
from apexpinn.eval.strategy_eval import (
    EventReference,
    _aggregate_arm,
    _best_summary,
    _kendall_tau,
    _rank_by_metric,
    build_event_references,
    run_pit_loss_audit,
)
from apexpinn.models.frozen import FrozenPredictor
from apexpinn.sim.calibration import (
    estimate_empirical_compound_offsets,
    estimate_past_season_circuit_severity,
)
from apexpinn.sim.pit_loss import PitLossEstimate
from apexpinn.sim.reference_numpy import simulate_numpy
from apexpinn.sim.simulator import RaceConfig, simulate
from apexpinn.sim.strategies import (
    StrategyBatch,
    generate_candidate_strategies,
    generate_global_candidate_strategies,
)
from apexpinn.sim.tables import (
    DRY_NOMINATION_KEYS,
    DegTables,
    build_race_tables_from_b0,
    build_race_tables_from_m2,
    load_saved_m2_fold_ensemble,
    recover_b0_fold_parameters,
)

DEFAULT_OUT_DIR = Path("data/reviews/simulator_route_a_v2_20261123")
FOLDS = tuple(f"F{i}" for i in range(1, 7))
PRIMARY = "primary_clean_green_1_or_2_stop"
SECONDARY = "secondary_non_clean_or_multistop_or_small_sample"
EXCLUDED = "excluded_unsupported"
EVENT_BOOTSTRAP_DRAWS = 2000
EVENT_BOOTSTRAP_SEED = 0
M2_PAVA = "global_m2_emp_pava"
B0_PAVA = "global_b0_emp_pava"
M2_SEVERITY = "global_m2_h2_sev_emp_pava"
B0_SEVERITY = "global_b0_h2_sev_emp_pava"
H2_ARMS = (
    f"{M2_PAVA}_mean",
    f"{M2_PAVA}_p90",
    f"{M2_SEVERITY}_mean",
    f"{M2_SEVERITY}_p90",
    f"{B0_PAVA}_mean",
    f"{B0_SEVERITY}_mean",
)


def _global_h4(
    m2_tables: DegTables,
    m2_output: SimulationOutput,
    b0_tables: DegTables | None,
    b0_output: SimulationOutput | None,
    batch: StrategyBatch,
    race: RaceConfig,
    *,
    half_iqr: float,
    n_rollouts: int,
    key: jax.Array,
    boot_indices: np.ndarray,
) -> dict[str, float | None]:
    point_tables = replace(
        m2_tables, values_s=m2_tables.values_s.mean(axis=0, keepdims=True), member_noise_s=np.zeros(1)
    )
    point_race = replace(race, use_lap_noise=False, deterministic_pit_loss=True)
    point_rank = simulate_numpy(point_tables, batch, point_race).rank
    m2_p90_rank = _rank_by_metric(m2_output.p90_s)
    samples: dict[str, list[float]] = {
        "global_pit_shift_m2_ens_mean": [],
        "global_pit_shift_m2_ens_p90": [],
        "global_pit_shift_m2_point_mean": [],
        "global_pit_shift_b0_mean": [],
        "global_boot_m2_ens5_mean": [],
        "global_boot_m2_ens5_p90": [],
        "global_boot_m2_single1_point": [],
    }

    for shift in (-half_iqr, half_iqr):
        shifted_race = replace(race, pit_loss_shift_s=shift)
        shifted = simulate(m2_tables, batch, shifted_race, n_rollouts=n_rollouts, key=key)
        samples["global_pit_shift_m2_ens_mean"].append(_kendall_tau(m2_output.rank, shifted.rank))
        samples["global_pit_shift_m2_ens_p90"].append(
            _kendall_tau(m2_p90_rank, _rank_by_metric(shifted.p90_s))
        )
        point_shifted = simulate_numpy(point_tables, batch, replace(point_race, pit_loss_shift_s=shift))
        samples["global_pit_shift_m2_point_mean"].append(_kendall_tau(point_rank, point_shifted.rank))
        if b0_tables is not None and b0_output is not None:
            b0_race = replace(shifted_race, expected_model_hash=b0_tables.model_hash)
            b0_shifted = simulate(b0_tables, batch, b0_race, n_rollouts=n_rollouts, key=key)
            samples["global_pit_shift_b0_mean"].append(_kendall_tau(b0_output.rank, b0_shifted.rank))

    for draw in boot_indices:
        ensemble = replace(
            m2_tables, values_s=m2_tables.values_s[draw], member_noise_s=m2_tables.member_noise_s[draw]
        )
        boot = simulate(ensemble, batch, race, n_rollouts=n_rollouts, key=key)
        samples["global_boot_m2_ens5_mean"].append(_kendall_tau(m2_output.rank, boot.rank))
        samples["global_boot_m2_ens5_p90"].append(_kendall_tau(m2_p90_rank, _rank_by_metric(boot.p90_s)))
        single = replace(point_tables, values_s=m2_tables.values_s[draw[:1]])
        single_out = simulate_numpy(single, batch, point_race)
        samples["global_boot_m2_single1_point"].append(_kendall_tau(point_rank, single_out.rank))

    return {field: float(np.mean(taus)) if taus else None for field, taus in samples.items()}


def _evaluate_event(
    ev: EventReference,
    pit: PitLossEstimate,
    predictor: FrozenPredictor,
    b0_params: Mapping[str, Any],
    allocation: Mapping[str, str],
    *,
    phi: float,
    q_global: float,
    empirical_offsets: Sequence[float],
    severity_scale: float | None,
    n_rollouts: int,
    key: jax.Array,
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    if pit.median_s is None or pit.iqr_s is None:
        raise ValueError(f"{ev.event_id}: included races require pit-loss estimates")
    batch_global = generate_global_candidate_strategies(
        ev.race_length, n_compounds=3, max_stops=2, step_1stop=1, step_2stop=5, min_stint_laps=5
    )
    batch_local = generate_candidate_strategies(
        ev.race_length,
        actual_stops=ev.actual_stops,
        n_compounds=3,
        window_laps=10,
        max_stops=2,
        step_1stop=1,
        step_2stop=4,
        min_stint_laps=5,
    )
    race = RaceConfig(
        race_length=ev.race_length,
        base_pace_s=ev.base_pace_s,
        phi=phi,
        pit_loss_samples_s=pit.samples_s,
        expected_model_hash=predictor.model_hash,
    )
    m2 = partial(
        build_race_tables_from_m2,
        predictor,
        allocation,
        race_length=ev.race_length,
        q_value=q_global,
        noise_mode="calibrated_h5",
        zero_anchor=True,
    )
    b0 = partial(
        build_race_tables_from_b0,
        b0_params,
        allocation,
        race_length=ev.race_length,
        noise_mode="calibrated_h5",
    )
    arms: dict[str, Any] = {}

    def score(
        name: str, tables: DegTables | None, batch: StrategyBatch = batch_global, *, p90: bool = False
    ) -> SimulationOutput | None:
        output = None
        if tables is not None:
            expected_hash = predictor.model_hash if name.startswith(("global_m2", "local_m2")) else None
            output = simulate(
                tables,
                batch,
                replace(race, expected_model_hash=expected_hash),
                n_rollouts=n_rollouts,
                key=key,
            )
        arms[f"{name}_mean"] = _best_summary(output, batch) if output is not None else None
        if p90:
            arms[f"{name}_p90"] = _best_summary(output, batch, metric="p90_s") if output is not None else None
        return output

    v1 = {"monotone_project": False, "delta_b_step_s": 0.3}
    empirical_pava = {"monotone_project": True, "compound_offsets_s": empirical_offsets}
    pava_db010 = {"monotone_project": True, "delta_b_step_s": 0.10}
    m2_v1 = m2(**v1)
    m2_pava = m2(**empirical_pava)
    b0_pava = b0(**empirical_pava)

    score("global_m2_v1_db_0.3", m2_v1)
    score("global_m2_emp_unproj", m2(monotone_project=False, compound_offsets_s=empirical_offsets))
    m2_output = score(M2_PAVA, m2_pava, p90=True)
    score("global_m2_pava_db_0.10", m2(**pava_db010), p90=True)
    score("global_m2_pava_db_0.30", m2(monotone_project=True, delta_b_step_s=0.30))
    score("global_b0_v1_db_0.3", b0(**v1))
    b0_output = score(B0_PAVA, b0_pava, p90=True)
    score("global_b0_pava_db_0.10", b0(**pava_db010))

    midpoint = ev.race_length // 2
    arms["global_naive_midpoint"] = {
        "strategy_id": f"1S_L{midpoint}",
        "stop_laps": [midpoint],
        "n_stops": 1,
        "first_stop_lap": midpoint,
        "is_extreme_boundary": midpoint <= 2 or midpoint >= ev.race_length - 2,
        "is_min_stint_boundary": False,
    }

    h2_m2 = h2_b0 = None
    if severity_scale is not None:
        h2_m2 = m2(**empirical_pava, severity_scale=severity_scale)
        h2_b0 = b0(**empirical_pava, severity_scale=severity_scale)
    score(M2_SEVERITY, h2_m2, p90=True)
    score(B0_SEVERITY, h2_b0)
    score("local_m2_v1_db_0.3", m2_v1, batch_local)
    score("local_m2_emp_pava", m2_pava, batch_local, p90=True)
    score("local_b0_emp_pava", b0_pava, batch_local)

    assert m2_output is not None  # The focal M2 table is required for every included race.
    h4 = _global_h4(
        m2_pava,
        m2_output,
        b0_pava,
        b0_output,
        batch_global,
        race,
        half_iqr=0.5 * pit.iqr_s,
        n_rollouts=n_rollouts,
        key=key,
        boot_indices=boot_indices,
    )
    return {
        **asdict(ev),
        "n_global_candidates": len(batch_global.strategy_ids),
        "n_local_candidates": len(batch_local.strategy_ids),
        "pit_loss_median_s": pit.median_s,
        "pit_loss_iqr_s": pit.iqr_s,
        "q_global_fallback": q_global,
        "compounds_nominated": [allocation[k] for k in DRY_NOMINATION_KEYS],
        "severity_scale": severity_scale,
        "arms": arms,
        "h4": h4,
    }


def _require_development(frame: pd.DataFrame) -> None:
    if frame.empty or not frame["dataset_split"].eq("development").fillna(False).all():
        raise ValueError("Route A requires non-empty Gold with only development rows")


def run_route_a_evaluation(
    *,
    repo_root: Path = Path("."),
    out_dir: Path = DEFAULT_OUT_DIR,
    n_rollouts: int = 256,
    n_bootstrap: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the saved-model evaluation on CPU and write the three Route A artifacts."""
    if n_rollouts < 1 or n_bootstrap < 1:
        raise ValueError("n_rollouts and n_bootstrap must be positive")
    if not jax.config.x64_enabled:
        raise RuntimeError("Route A requires jax_enable_x64 before initializing JAX arrays")
    _check_output_dir(out_dir, repo_root)
    started = time.perf_counter()
    decisions = load_decisions(repo_root / "configs" / "decisions_v1.yaml")
    if set(decisions.folds) != set(FOLDS):
        raise ValueError("Route A requires the frozen F1-F6 folds")
    allocations = yaml.safe_load(
        (repo_root / "configs" / "compound_allocation.yaml").read_text(encoding="utf-8")
    )["events"]
    gold_root = repo_root / "data" / "gold_development_frozen_v1" / "phi_mid"
    gold_f1_path = gold_root / "F1" / "laps.parquet"
    gold_f1 = pd.read_parquet(gold_f1_path)
    _require_development(gold_f1)
    if not gold_f1["season"].isin((2023, 2024)).all():
        raise ValueError("Route A requires 2023-2024 Gold")
    expected_folds = gold_f1["circuit_id"].map(decisions.circuit_to_fold)
    if not expected_folds.eq(gold_f1["split_fold"]).fillna(False).all():
        raise ValueError("Gold split_fold disagrees with the frozen circuit-to-fold assignment")
    gold_manifest = json.loads((gold_root / "manifest.json").read_text(encoding="utf-8"))
    q_by_fold = {
        fold: float(gold_manifest["folds"][fold]["normalization"]["training_q_mean"]) for fold in FOLDS
    }
    parquet_path = repo_root / "data" / "cloud_baselines" / "phi_mid.parquet"
    for fold in FOLDS[1:]:
        _require_development(pd.read_parquet(gold_root / fold / "laps.parquet", columns=["dataset_split"]))
    pit_audit, pit_losses = run_pit_loss_audit(gold_f1, decisions, gold_f1_path=gold_f1_path)
    event_refs = build_event_references(gold_f1, pit_losses, decisions)
    included = [ev for ev in event_refs if ev.stratum != EXCLUDED]
    excluded = [ev.event_id for ev in event_refs if ev.stratum == EXCLUDED]
    emp_offsets = {fold: estimate_empirical_compound_offsets(gold_f1, exclude_fold=fold) for fold in FOLDS}
    severity_2024 = estimate_past_season_circuit_severity(gold_f1, target_season=2024)
    b0_params = recover_b0_fold_parameters(parquet_path, gold_root, folds=FOLDS)
    boot_indices = np.random.default_rng(seed).integers(0, 5, size=(n_bootstrap, 5))

    events = []
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        saved = {fold: load_saved_m2_fold_ensemble(fold, repo_root=repo_root) for fold in FOLDS}
        cal_audit = {
            "schema": "apexpinn.route_a_calibration/v1",
            "evidence": "Observed",
            "emp_offsets": {fold: asdict(offsets) for fold, offsets in emp_offsets.items()},
            "severity_2024": {circuit: asdict(est) for circuit, est in severity_2024.items()},
            "m2_saved_folds": {fold: meta for fold, (_, meta) in saved.items()},
            "b0_recovered_folds": b0_params,
            "training_q_mean_by_fold": q_by_fold,
            "pit_loss_audit": pit_audit,
        }
        write_json(out_dir / "route_a_calibration.json", cal_audit)
        crn_key = jax.random.key(seed)
        for index, ev in enumerate(included, start=1):
            severity = severity_2024.get(ev.circuit_id) if ev.event_id.startswith("2024_") else None
            row = _evaluate_event(
                ev,
                pit_losses[ev.circuit_id],
                saved[ev.fold][0],
                b0_params[ev.fold],
                allocations[ev.event_id],
                phi=decisions.phi_mid,
                q_global=q_by_fold[ev.fold],
                empirical_offsets=emp_offsets[ev.fold].offsets_hms_s,
                severity_scale=severity.severity_scale if severity is not None else None,
                n_rollouts=n_rollouts,
                key=crn_key,
                boot_indices=boot_indices,
            )
            events.append(row)
            best = row["arms"][f"{M2_PAVA}_mean"]
            stratum = "primary" if ev.stratum == PRIMARY else "secondary"
            print(
                f"[{index}/{len(included)}] {ev.event_id} ({stratum}): m2_pava={best['strategy_id']}",
                flush=True,
            )

    eval_payload = {
        "schema": "apexpinn.route_a_eval/v1",
        "evidence": "Observed",
        "population": "2023-2024 dry development races",
        "conditions": {
            "dataset_split": "development",
            "phi": decisions.phi_mid,
            "n_rollouts": n_rollouts,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "event_bootstrap_draws": EVENT_BOOTSTRAP_DRAWS,
            "event_bootstrap_seed": EVENT_BOOTSTRAP_SEED,
            "jax_backend": "cpu",
            "float64": True,
            "zero_fit": True,
            "prospective_config_prepared": (repo_root / "configs" / "m2_route_a_v1.yaml").is_file(),
        },
        "excluded_unsupported_event_ids": excluded,
        "events": events,
        "summary": summarize_route_a_events(
            events, excluded_unsupported_events=len(excluded), wall_time_s=time.perf_counter() - started
        ),
    }
    _write_evaluation(out_dir, cal_audit, eval_payload)
    return eval_payload


def _aggregate_route_a_arm(rows: Sequence[dict[str, Any]], arm: str) -> dict[str, Any]:
    metrics = _aggregate_arm(rows, arm)
    if not metrics["n_events"]:
        metrics.update(
            dict.fromkeys(
                (
                    "gap_median_laps",
                    "gap_iqr_laps",
                    "gap_mean_laps",
                    "gap_max_laps",
                    "modal_stop_agreement_rate",
                    "min_stint_boundary_rate",
                    "hard_usage_rate",
                    "soft_usage_rate",
                    "two_stop_rate",
                )
            )
        )
    if not arm.startswith("local_") or "window_boundary_rate" not in metrics:
        metrics["window_boundary_rate"] = None
    return metrics


def _paired_bootstrap(
    rows: Sequence[dict[str, Any]], metric: str, *, n_draws: int, seed: int
) -> dict[str, Any]:
    differences = []
    for row in rows:
        m2, b0 = (row["arms"].get(f"{model}_{metric}") for model in (M2_PAVA, B0_PAVA))
        if m2 is None or b0 is None:
            continue
        actual = row["actual_first_stop_median"]
        modal = row["modal_clean_stops"]
        differences.append(
            (
                abs(m2["first_stop_lap"] - actual) - abs(b0["first_stop_lap"] - actual),
                int(m2["n_stops"] == modal) - int(b0["n_stops"] == modal),
            )
        )
    result = {
        "n_events": len(differences),
        "gap_diff_mean_laps": None,
        "ci95_low": None,
        "ci95_high": None,
        "stop_match_diff_mean": None,
        "stop_match_ci95_low": None,
        "stop_match_ci95_high": None,
    }
    if differences:
        values = np.asarray(differences, dtype=np.float64)
        draws = np.random.default_rng(seed).integers(0, len(values), size=(n_draws, len(values)))
        means = values.mean(axis=0)
        low, high = np.percentile(values[draws].mean(axis=1), (2.5, 97.5), axis=0)
        result.update(
            gap_diff_mean_laps=float(means[0]),
            ci95_low=float(low[0]),
            ci95_high=float(high[0]),
            stop_match_diff_mean=float(means[1]),
            stop_match_ci95_low=float(low[1]),
            stop_match_ci95_high=float(high[1]),
        )
    return result


def _aggregate_global_h4(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    samples: dict[str, list[float]] = {}
    for row in rows:
        for field, value in row.get("h4", {}).items():
            if value is not None:
                samples.setdefault(field, []).append(value)
    return {
        field: {
            "n_events": len(taus),
            "mean_tau": float(np.mean(taus)),
            "median_tau": float(np.median(taus)),
            "min_tau": float(np.min(taus)),
        }
        for field, taus in samples.items()
    }


def summarize_route_a_events(
    event_results: Sequence[dict[str, Any]],
    *,
    excluded_unsupported_events: int,
    wall_time_s: float,
    bootstrap_draws: int = EVENT_BOOTSTRAP_DRAWS,
    seed: int = EVENT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Summarize available arm predictions, matched cohorts and paired event differences."""
    if bootstrap_draws < 1:
        raise ValueError("bootstrap_draws must be positive")
    primary = [row for row in event_results if row["stratum"] == PRIMARY]
    secondary = [row for row in event_results if row["stratum"] == SECONDARY]
    paired = [row for row in primary if row["arms"].get(f"{B0_PAVA}_mean") is not None]
    h2 = [row for row in event_results if row["arms"].get(f"{M2_SEVERITY}_mean") is not None]
    arm_names = sorted({arm for row in event_results for arm in row["arms"]})
    cohorts = {
        "primary_arms": primary,
        "primary_b0_paired_arms": paired,
        "secondary_arms": secondary,
        "primary_1stop_arms": [row for row in primary if row["modal_clean_stops"] == 1],
        "primary_2stop_arms": [row for row in primary if row["modal_clean_stops"] >= 2],
    }
    return {
        "primary_clean_events": len(primary),
        "primary_b0_paired_events": len(paired),
        "secondary_events": len(secondary),
        "excluded_unsupported_events": excluded_unsupported_events,
        "wall_time_s": float(wall_time_s),
        **{
            name: {arm: _aggregate_route_a_arm(rows, arm) for arm in arm_names}
            for name, rows in cohorts.items()
        },
        "h2_2024_matched_event_ids": [row["event_id"] for row in h2],
        "h2_2024_matched_arms": {arm: _aggregate_route_a_arm(h2, arm) for arm in H2_ARMS},
        "primary_b0_paired_bootstrap": {
            metric: _paired_bootstrap(paired, metric, n_draws=bootstrap_draws, seed=seed)
            for metric in ("mean", "p90")
        },
        "h4_global_primary": _aggregate_global_h4(primary),
        "h4_global_secondary": _aggregate_global_h4(secondary),
    }


def _check_output_dir(out_dir: Path, repo_root: Path) -> None:
    resolved = out_dir.resolve()
    for root in (repo_root.resolve(), Path.cwd().resolve()):
        prototype = root / "data" / "reviews" / "simulator_prototype_v1_20261122"
        if resolved.is_relative_to(prototype.resolve()):
            raise ValueError("Route A output cannot be written into the frozen prototype directory")
        experiments = root / "experiments"
        if resolved.is_relative_to(experiments):
            parts = resolved.relative_to(experiments).parts
            if parts and parts[0].startswith(("s1", "g0", "g1")):
                raise ValueError("Route A output cannot be written into frozen experiment directories")
    if (out_dir / "report.md").is_symlink():
        raise ValueError("Route A report.md must be a regular output file")


def _write_evaluation(out_dir: Path, cal_audit: dict[str, Any], eval_payload: dict[str, Any]) -> None:
    report = render_route_a_report(cal_audit, eval_payload, out_dir=out_dir)
    write_json(out_dir / "route_a_eval.json", eval_payload)
    (out_dir / "report.md").write_text(report, encoding="utf-8")


def rebuild_route_a_report(out_dir: Path) -> dict[str, Any]:
    """Recompute summaries and report.md from saved Route A JSON without rollouts."""
    _check_output_dir(out_dir, Path.cwd())
    cal_audit = json.loads((out_dir / "route_a_calibration.json").read_text(encoding="utf-8"))
    eval_payload = json.loads((out_dir / "route_a_eval.json").read_text(encoding="utf-8"))
    previous = eval_payload["summary"]
    conditions = eval_payload.get("conditions", {})
    eval_payload["summary"] = summarize_route_a_events(
        eval_payload["events"],
        excluded_unsupported_events=previous["excluded_unsupported_events"],
        wall_time_s=previous["wall_time_s"],
        bootstrap_draws=conditions.get("event_bootstrap_draws", EVENT_BOOTSTRAP_DRAWS),
        seed=conditions.get("event_bootstrap_seed", EVENT_BOOTSTRAP_SEED),
    )
    _write_evaluation(out_dir, cal_audit, eval_payload)
    return eval_payload


def _number(value: float | None, *, percentage: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1%}" if percentage else f"{value:.2f}"


def _arm_table(arms: Mapping[str, Any], *, include_window: bool = False) -> list[str]:
    fields = ("gap_median_laps", "gap_iqr_laps", "gap_mean_laps", "gap_max_laps")
    rate_fields = (
        "modal_stop_agreement_rate",
        "min_stint_boundary_rate",
        "hard_usage_rate",
        "soft_usage_rate",
        "two_stop_rate",
    )
    headers = [
        "Arm",
        "Events",
        "Median abs(rec - act) (laps)",
        "Gap IQR (laps)",
        "Mean gap (laps)",
        "Max gap (laps)",
        "Stop match",
        "Min-stint boundary",
        "Hard use",
        "Soft use",
        "Two stops",
    ]
    if include_window:
        headers.append("Local window edge")
        rate_fields += ("window_boundary_rate",)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for arm, metrics in sorted(arms.items()):
        cells = [f"`{arm}`", str(metrics["n_events"])]
        cells.extend(_number(metrics.get(field)) for field in fields)
        cells.extend(_number(metrics.get(field), percentage=True) for field in rate_fields)
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _calibration_tables(cal_audit: Mapping[str, Any]) -> list[str]:
    lines = [
        "Adjacent-stint offsets exclude the evaluated LOCO fold. Severity uses only 2023 laps.",
        "",
        "| Excluded fold | Hard (s) | Medium (s) | Soft (s) | H/M pairs (H to M / M to H) | "
        "M/S pairs (M to S / S to M) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for fold, offsets in sorted(cal_audit.get("emp_offsets", {}).items()):
        hard, medium, soft = offsets["offsets_hms_s"]
        lines.append(
            f"| {fold} | {hard:.3f} | {medium:.3f} | {soft:.3f} | "
            f"{offsets['n_pairs_hm']} / {offsets['n_pairs_mh']} | "
            f"{offsets['n_pairs_ms']} / {offsets['n_pairs_sm']} |"
        )
    lines += [
        "",
        "| Circuit | Source seasons | Stints | Raw slope ratio | Severity scale |",
        "| --- | --- | --- | --- | --- |",
    ]
    for circuit, severity in sorted(cal_audit.get("severity_2024", {}).items()):
        seasons = ", ".join(map(str, severity["source_seasons"]))
        lines.append(
            f"| {circuit} | {seasons} | {severity['n_stints']} | "
            f"{severity['raw_ratio']:.3f} | {severity['severity_scale']:.3f} |"
        )
    n_members = sum(len(meta["member_eqx_sha256"]) for meta in cal_audit.get("m2_saved_folds", {}).values())
    n_b0 = len(cal_audit.get("b0_recovered_folds", {}))
    lines.extend(
        (
            "",
            f"Verified M2 checkpoint hashes and parameter parity for {n_members} members. "
            f"Recovered B0 parameters for {n_b0} folds.",
        )
    )
    return lines


def render_route_a_report(
    cal_audit: Mapping[str, Any], eval_payload: Mapping[str, Any], *, out_dir: Path
) -> str:
    """Render the calibration, strategy comparison and H4 evidence as GFM."""
    summary = eval_payload["summary"]
    conditions = eval_payload.get("conditions", {})
    lines = [
        "# Route A zero-training LOCO strategy evaluation",
        "",
        "Population is the 2023-2024 dry development races. All Monte Carlo rollouts use CPU and saved "
        "M2/mid members or recovered B0 parameters.",
        "",
        f"Observed results are in `route_a_calibration.json` and `route_a_eval.json` alongside this report "
        f"in `{out_dir.name}`.",
        "",
        f"Primary events: {summary['primary_clean_events']}. B0-paired primary events: "
        f"{summary['primary_b0_paired_events']}. Secondary events: {summary['secondary_events']}. "
        f"Excluded for unsupported pit loss: {summary['excluded_unsupported_events']}.",
        "",
        "## Calibration audit",
        "",
        *_calibration_tables(cal_audit),
        "",
        "## Primary global comparisons",
        "",
        *_arm_table({arm: m for arm, m in summary["primary_arms"].items() if arm.startswith("global_")}),
        "",
        "## Paired primary M2 vs B0",
        "",
        *_arm_table(summary["primary_b0_paired_arms"]),
        "",
        "Inferred paired event-bootstrap intervals use a percentile 95% CI. "
        "A negative M2 minus B0 gap difference means M2 is closer to the observed first stop. "
        "A positive stop-match difference favors M2.",
        "",
        "| Selection metric | Paired events | Mean gap difference (laps) | 95% CI (laps) | "
        "Mean stop-match difference | 95% CI |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for metric, paired in summary["primary_b0_paired_bootstrap"].items():
        lines.append(
            f"| {metric} | {paired['n_events']} | {_number(paired['gap_diff_mean_laps'])} | "
            f"[{_number(paired['ci95_low'])}, {_number(paired['ci95_high'])}] | "
            f"{_number(paired['stop_match_diff_mean'], percentage=True)} | "
            f"[{_number(paired['stop_match_ci95_low'], percentage=True)}, "
            f"{_number(paired['stop_match_ci95_high'], percentage=True)}] |"
        )

    global_local = {}
    for arm, metrics in summary["primary_arms"].items():
        if arm.startswith("local_"):
            global_arm = arm.replace("local_", "global_", 1)
            if global_arm in summary["primary_arms"]:
                global_local[global_arm] = summary["primary_arms"][global_arm]
            global_local[arm] = metrics
    lines.extend(
        [
            "",
            "## Global vs local window",
            "",
            "The local search is conditioned on observed stops with a +/-10 lap window.",
            "",
            *_arm_table(global_local, include_window=True),
            "",
            "## Actual one-stop vs two-stop breakdown",
            "",
            "### Primary actual one-stop",
            "",
            *_arm_table(summary["primary_1stop_arms"], include_window=True),
            "",
            "### Primary actual two-stop or more",
            "",
            *_arm_table(summary["primary_2stop_arms"], include_window=True),
            "",
            "## H2 2024 past-season severity ablation",
            "",
            "Both settings use the same 2024 known-circuit cohort. Each B0 row includes the cohort events "
            "with recovered slopes for every nominated compound.",
            "",
            *_arm_table(summary["h2_2024_matched_arms"]),
            "",
            "## Secondary stratum",
            "",
            *_arm_table(summary["secondary_arms"], include_window=True),
            "",
            "## Global H4 Kendall tau",
            "",
            "Event-level tau averages the two pit-loss shifts (+/-0.5 IQR) or the member bootstrap draws.",
            "",
            "| Stratum | Perturbation | Events | Mean tau | Median tau | Min tau |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for stratum in ("primary", "secondary"):
        for field, metrics in sorted(summary[f"h4_global_{stratum}"].items()):
            lines.append(
                f"| {stratum} | `{field}` | {metrics['n_events']} | "
                f"{metrics['mean_tau']:.4f} | {metrics['median_tau']:.4f} | {metrics['min_tau']:.4f} |"
            )
    config_status = "prepared" if conditions.get("prospective_config_prepared") else "not verified"
    lines.extend(
        (
            "",
            "## Next gate readiness",
            "",
            f"Prospective `configs/m2_route_a_v1.yaml` status: {config_status}. "
            "Local fits run: 0. Prospective Route A fitting and acceptance: NOT RUN.",
            "",
        )
    )
    return "\n".join(lines)
