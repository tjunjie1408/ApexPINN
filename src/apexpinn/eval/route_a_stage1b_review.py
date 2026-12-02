"""Stage 1B H2 pilot Go/No-Go gate evaluator (apexpinn.m2_route_a/v1 on h2_2023_to_2024/mid)."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import yaml

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.cloud.transfer import unpack
from apexpinn.contracts import load_decisions
from apexpinn.eval.metrics import mae, rmse
from apexpinn.eval.protocol import ForecastRecord, paired_comparison
from apexpinn.eval.route_a_eval import (
    PRIMARY,
    SECONDARY,
    _aggregate_global_h4,
    _aggregate_route_a_arm,
    _global_h4,
)
from apexpinn.eval.route_a_stage1_review import (
    _check_safe_out_dir,
    _fmt_pct,
    _fmt_signed_pct,
    _index_by_horizon,
    _score_arm,
    _split_prefixed_h4,
    build_raw_route_a_race_tables,
    evaluate_physics_identifiability,
    load_forecast_jsonl,
    load_route_a_job_models,
)
from apexpinn.eval.strategy_eval import EventReference, build_event_references, run_pit_loss_audit
from apexpinn.models.ode_route_a import CircuitSeverityODEModel
from apexpinn.physics.residuals import COMPOUNDS
from apexpinn.sim.pit_loss import PitLossEstimate
from apexpinn.sim.simulator import RaceConfig
from apexpinn.sim.strategies import generate_global_candidate_strategies
from apexpinn.sim.tables import DRY_NOMINATION_KEYS

STAGE1B_MODE = "h2_2023_to_2024"
STAGE1B_JOB_NAME = "M2_route_a_h2_2023_to_2024_mid"
DEFAULT_HANDOFF_SPEC = Path(
    "data/cloud_handoffs/route_a_m2_h2_2023_to_2024_mid_kaggle_10h_20261123/handoff.json"
)
LEARNED_ARM = "global_m2_route_a_h2_learned"
UNIT_ARM = "global_m2_route_a_h2_unit"
DEFAULT_BOOTSTRAP_DRAWS = 2000
DEFAULT_BOOTSTRAP_SEED = 0
DEFAULT_N_ROLLOUTS = 256
DEFAULT_N_H4_BOOT = 20
_REQUIRED_JOB_FILES = (
    "splits.json",
    "selection.json",
    "diagnostics.json",
    "forecasts.jsonl",
    "forecasts_unit_severity.jsonl",
    *(f"final/member_{i}/calibrated_model.eqx" for i in range(5)),
)


def _md5_file(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _inspect_incomplete_fit_slots(job_dir: Path) -> dict[str, int]:
    counts = {"finished": 0, "running": 0, "failed": 0, "other": 0}
    if not job_dir.is_dir():
        return counts
    for slot_kind in ("trials", "calibration", "final"):
        parent = job_dir / slot_kind
        if not parent.is_dir():
            continue
        for fit_path in sorted(parent.glob("*/fit.json")):
            status = str(json.loads(fit_path.read_text(encoding="utf-8")).get("status", "other"))
            counts[status if status in counts else "other"] += 1
    return counts


def verify_stage1b_import_dir(
    import_dir: Path,
    *,
    repo_root: Path = Path("."),
    expected_manifest_sha256: str | None = None,
    expected_method_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate execution identity, manifest/method hashes, job completeness, and 2023-only isolation."""
    exec_path = import_dir / "execution_identity.json"
    if not exec_path.is_file():
        raise FileNotFoundError(f"Missing execution_identity.json in {import_dir}")
    exec_identity = json.loads(exec_path.read_text(encoding="utf-8"))
    if exec_identity.get("schema") != "apexpinn.route_a_kaggle_execution/v1":
        raise ValueError(f"Unexpected execution_identity schema: {exec_identity.get('schema')!r}")
    expected_selection = {"mode": STAGE1B_MODE, "fold": None, "phi": "mid"}
    if exec_identity.get("selection") != expected_selection:
        raise ValueError(
            f"Expected Stage 1B selection {expected_selection!r}, got {exec_identity.get('selection')!r}"
        )

    handoff_path = repo_root / DEFAULT_HANDOFF_SPEC
    manifest_source = None
    if expected_manifest_sha256 is None and handoff_path.is_file():
        handoff_payload = json.loads(handoff_path.read_text(encoding="utf-8"))
        expected_manifest_sha256 = str(handoff_payload["manifest_sha256"])
        manifest_source = str(DEFAULT_HANDOFF_SPEC)
    if (
        expected_manifest_sha256 is not None
        and exec_identity.get("input_manifest_sha256") != expected_manifest_sha256
    ):
        raise ValueError(
            "Stage 1B input_manifest_sha256 mismatch: "
            f"{exec_identity.get('input_manifest_sha256')} != {expected_manifest_sha256}"
        )

    method_path = repo_root / "configs" / "m2_route_a_v1.yaml"
    method_source = None
    if expected_method_sha256 is None and method_path.is_file():
        expected_method_sha256 = digest(method_path)
        method_source = "configs/m2_route_a_v1.yaml"
    if expected_method_sha256 is not None and exec_identity.get("method_sha256") != expected_method_sha256:
        raise ValueError(
            "Stage 1B method_sha256 mismatch: "
            f"{exec_identity.get('method_sha256')} != {expected_method_sha256}"
        )

    job_dir = import_dir / "run" / "jobs" / STAGE1B_JOB_NAME
    job_path = job_dir / "job.json"
    if not job_path.is_file():
        slot_counts = _inspect_incomplete_fit_slots(job_dir)
        raise RuntimeError(
            f"Stage 1B job incomplete: job.json is absent in {job_dir} "
            f"(fit slots: {slot_counts['finished']}/18 finished, {slot_counts['running']} running, "
            f"{slot_counts['failed']} failed). Resume the paused segment on Kaggle before running review."
        )

    job = json.loads(job_path.read_text(encoding="utf-8"))
    if job.get("status") != "finished" or job.get("population", {}).get("mode") != STAGE1B_MODE:
        raise ValueError(f"Invalid completed Stage 1B job status or mode in {job_path}")
    trials = job.get("trials", ())
    cal_fits = job.get("calibration_fits", ())
    final_fits = job.get("final_fits", ())
    if len(trials) != 8 or len(cal_fits) != 5 or len(final_fits) != 5:
        raise ValueError(
            f"Expected 8/5/5 fit slots in Stage 1B job, got {len(trials)}/{len(cal_fits)}/{len(final_fits)}"
        )

    files = job.get("files") or {}
    missing_req = sorted(set(_REQUIRED_JOB_FILES) - set(files))
    if missing_req:
        raise ValueError(f"Stage 1B job files manifest missing required entries: {missing_req}")
    for rel_name, expected_digest in files.items():
        target = job_dir / rel_name
        if not target.is_file() or digest(target) != expected_digest:
            raise ValueError(f"Stage 1B job payload missing or SHA-256 mismatch: {rel_name}")

    splits = json.loads((job_dir / "splits.json").read_text(encoding="utf-8"))
    train_events = splits.get("final_normalization", {}).get("training_events", ())
    if not train_events or not all(str(ev).startswith("2023_") for ev in train_events):
        raise ValueError("Stage 1B splits.json final_normalization must contain 2023 training events only")

    train_circuits = [str(c) for c in splits["final_train_circuits"]]
    return {
        "evidence": "Observed",
        "execution_identity": exec_identity,
        "handoff_match": {
            "handoff_path": manifest_source,
            "method_path": method_source,
            "input_manifest_sha256_match": expected_manifest_sha256 is not None,
            "method_sha256_match": expected_method_sha256 is not None,
        },
        "job_checks": {
            "job_id": STAGE1B_JOB_NAME,
            "verified_job_files_count": len(files),
            "tuning_trials_finished": sum(1 for row in trials if row.get("status") == "finished"),
            "tuning_trials_total": len(trials),
            "calibration_fits": len(cal_fits),
            "final_members": len(final_fits),
            "distinct_final_states": len({row["state_sha256"] for row in final_fits}),
            "fit_slots_finished": 18,
            "n_train_circuits": len(train_circuits),
            "train_circuits": train_circuits,
            "outer_forecasts": _line_count(job_dir / "forecasts.jsonl"),
            "outer_unit_severity_forecasts": _line_count(job_dir / "forecasts_unit_severity.jsonl"),
            "selection": job.get("selection"),
        },
    }


def _latest_segment_metadata(verified_dir: Path) -> dict[str, Any] | None:
    segments_dir = verified_dir / "segments"
    if not segments_dir.is_dir():
        return None
    segment_files = sorted(segments_dir.glob("segment_*.json"))
    if not segment_files:
        return None
    payloads = [json.loads(p.read_text(encoding="utf-8")) for p in segment_files]
    payloads.sort(key=lambda row: str(row.get("started_at", "")))
    return payloads[-1]


def import_and_verify_stage1b_export(
    export_zip: Path,
    *,
    import_root: Path,
    receipt_path: Path | None = None,
    summary_path: Path | None = None,
    expected_sha256: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_method_sha256: str | None = None,
    repo_root: Path = Path("."),
) -> tuple[Path, dict[str, Any]]:
    """Verify receipt/hashes, safely unpack a Kaggle Stage 1B export ZIP, and validate job payloads."""
    export_zip = export_zip.resolve()
    import_root = import_root.resolve()
    _check_safe_out_dir(import_root, repo_root)
    if not export_zip.is_file():
        raise FileNotFoundError(f"Export ZIP not found: {export_zip}")

    verified_dir = import_root / "verified"
    if verified_dir.exists():
        raise FileExistsError(
            f"Verified import directory already exists: {verified_dir}. "
            f"Pass --import-dir {verified_dir} to re-run Stage 1B review without re-unpacking."
        )

    if receipt_path is None:
        candidate = export_zip.with_name(export_zip.name + ".receipt.json")
        if candidate.is_file():
            receipt_path = candidate
    receipt_sha256_file = None
    receipt_expected_zip_sha = None
    if receipt_path is not None:
        receipt_path = receipt_path.resolve()
        receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt_expected_zip_sha = str(receipt_data["sha256"])
        receipt_sha256_file = digest(receipt_path)

    if (
        expected_sha256 is not None
        and receipt_expected_zip_sha is not None
        and expected_sha256 != receipt_expected_zip_sha
    ):
        raise ValueError("Supplied expected_sha256 differs from receipt sha256")
    archive_sha256 = expected_sha256 or receipt_expected_zip_sha
    if not archive_sha256:
        raise ValueError(
            "Either a matching .receipt.json or expected_sha256 is required to verify export ZIP"
        )

    if summary_path is None:
        candidate_sum = export_zip.with_suffix(".summary.json")
        if candidate_sum.is_file():
            summary_path = candidate_sum
    summary_sha256_file = None
    if summary_path is not None:
        summary_path = summary_path.resolve()
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        if "sha256" in summary_data and str(summary_data["sha256"]) != archive_sha256:
            raise ValueError("Summary archive SHA-256 differs from verified archive SHA-256")
        summary_sha256_file = digest(summary_path)

    manifest = unpack(export_zip, verified_dir, expected_sha256=archive_sha256, kind="results")

    source_dir = import_root / "source_files"
    source_dir.mkdir(parents=True, exist_ok=True)
    for src in [export_zip, receipt_path, summary_path]:
        if src is not None:
            dest = source_dir / src.name
            if not dest.exists():
                shutil.copy2(src, dest)
            elif digest(dest) != digest(src):
                raise ValueError(f"Existing source copy differs: {dest}")

    verification = verify_stage1b_import_dir(
        verified_dir,
        repo_root=repo_root,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_method_sha256=expected_method_sha256,
    )
    import_verification = {
        "schema": "apexpinn.route_a_stage1b_import_verification/v1",
        "evidence": "Observed",
        "archive": {
            "filename": export_zip.name,
            "sha256": archive_sha256,
            "md5": _md5_file(export_zip),
            "size_bytes": export_zip.stat().st_size,
            "payload_count": len(manifest["files"]),
        },
        "receipt_sha256": receipt_sha256_file,
        "summary_sha256": summary_sha256_file,
        "segment": _latest_segment_metadata(verified_dir),
        **verification,
    }
    write_json(import_root / "import_verification.json", import_verification)
    return verified_dir, import_verification


def _reconcile_horizon_metrics(
    job_metrics: Sequence[Mapping[str, Any]] | None,
) -> dict[tuple[int, str], float]:
    lookup: dict[tuple[int, str], float] = {}
    if job_metrics is None:
        return lookup
    for row in job_metrics:
        h = int(row["conditions"]["horizon_actual_laps"])
        name = str(row["quantity"]["metric"])
        if row["value"] is not None:
            lookup[(h, name)] = float(row["value"])
    return lookup


def _metric_summary(
    y_true: list[float],
    y_pred: list[float],
    lookup: Mapping[tuple[int, str], float],
    h: int,
) -> tuple[dict[str, Any], float]:
    r_val = rmse(y_true, y_pred)
    m_val = mae(y_true, y_pred)
    max_diff = 0.0
    for name, val in (("rmse", r_val), ("mae", m_val)):
        if (h, name) in lookup:
            max_diff = max(max_diff, abs(val - lookup[(h, name)]))
    return {
        "rmse": r_val,
        "mae": m_val,
        "crps": lookup.get((h, "crps")),
        "coverage_50": lookup.get((h, "coverage_50")),
        "width_50": lookup.get((h, "width_50")),
        "coverage_90": lookup.get((h, "coverage_90")),
        "width_90": lookup.get((h, "width_90")),
    }, max_diff


def evaluate_stage1b_forecast_transfer(
    learned_records: Sequence[ForecastRecord],
    unit_records: Sequence[ForecastRecord],
    *,
    job_metrics: Sequence[Mapping[str, Any]] | None = None,
    unit_job_metrics: Sequence[Mapping[str, Any]] | None = None,
    primary_horizon: int = 5,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate Group B paired 2023->2024 known-circuit forecast transfer (learned severity vs s=1.0)."""
    learned_list = list(learned_records)
    unit_list = list(unit_records)
    if not learned_list or not unit_list:
        raise ValueError("Stage 1B forecast evaluation requires non-empty learned and unit-severity records")
    if {r.model for r in learned_list} != {"M2_route_a"}:
        raise ValueError("Learned records must have model == 'M2_route_a'")
    if {r.model for r in unit_list} != {"M2_route_a/unit_severity"}:
        raise ValueError("Unit-severity records must have model == 'M2_route_a/unit_severity'")

    phi = float(learned_list[0].phi)
    learned_by_h = _index_by_horizon(learned_list)
    unit_by_h = _index_by_horizon(unit_list)
    if learned_by_h.keys() != unit_by_h.keys():
        raise ValueError(f"horizon mismatch: learned {sorted(learned_by_h)} vs unit {sorted(unit_by_h)}")

    learned_lookup = _reconcile_horizon_metrics(job_metrics)
    unit_lookup = _reconcile_horizon_metrics(unit_job_metrics)
    horizon_rows: dict[str, dict[str, Any]] = {}
    max_reconcile_diff = 0.0

    for h, l_h in learned_by_h.items():
        u_h = unit_by_h[h]
        l_summary, l_diff = _metric_summary(
            [r.y_true for r in l_h], [r.y_pred for r in l_h], learned_lookup, h
        )
        u_summary, u_diff = _metric_summary([r.y_true for r in u_h], [r.y_pred for r in u_h], unit_lookup, h)
        max_reconcile_diff = max(max_reconcile_diff, l_diff, u_diff)

        boot = paired_comparison(
            learned_list,
            unit_list,
            horizon=h,
            phi=phi,
            seed=bootstrap_seed,
            n_resamples=bootstrap_draws,
        )
        horizon_rows[str(h)] = {
            "n_forecasts": len(l_h),
            "learned": l_summary,
            "unit": u_summary,
            "paired": {
                "rmse_diff_s": l_summary["rmse"] - u_summary["rmse"],
                "rmse_ratio_minus_one": l_summary["rmse"] / u_summary["rmse"] - 1.0,
                "rel_rmse_reduction": boot.estimate,
                "ci95_low": boot.ci_low,
                "ci95_high": boot.ci_high,
                "n_races": boot.n_races,
                "n_stints": boot.n_stints,
                "n_records": int(boot.population["n_records"]),
            },
        }

    primary_key = str(primary_horizon)
    if primary_key not in horizon_rows:
        raise ValueError(f"missing primary horizon h={primary_horizon}")

    l_primary_h = {(r.event_id, r.stint_id, r.t0): r for r in learned_by_h[primary_horizon]}
    u_primary_h = {(r.event_id, r.stint_id, r.t0): r for r in unit_by_h[primary_horizon]}
    by_event: dict[str, list[tuple[ForecastRecord, ForecastRecord]]] = {}
    for key in sorted(l_primary_h):
        by_event.setdefault(key[0], []).append((l_primary_h[key], u_primary_h[key]))

    circuit_breakdown: list[dict[str, Any]] = []
    for event_id, pairs in by_event.items():
        circuit_id = event_id.split("_", 1)[1]
        y_t = [a.y_true for a, _ in pairs]
        l_p = [a.y_pred for a, _ in pairs]
        u_p = [b.y_pred for _, b in pairs]
        l_r = rmse(y_t, l_p)
        u_r = rmse(y_t, u_p)
        circuit_breakdown.append(
            {
                "event_id": event_id,
                "circuit_id": circuit_id,
                "n_forecasts": len(pairs),
                "learned_rmse_s": l_r,
                "unit_rmse_s": u_r,
                "rmse_diff_s": l_r - u_r,
                "rel_rmse_reduction": 1.0 - l_r / u_r if u_r > 0 else 0.0,
            }
        )
    circuit_breakdown.sort(key=lambda row: row["circuit_id"])

    p_row = horizon_rows[primary_key]
    p_learned_rmse = float(p_row["learned"]["rmse"])
    p_unit_rmse = float(p_row["unit"]["rmse"])
    passed = bool(p_learned_rmse <= p_unit_rmse)
    return {
        "passed": passed,
        "primary_horizon": int(primary_horizon),
        "primary_learned_rmse_s": p_learned_rmse,
        "primary_unit_rmse_s": p_unit_rmse,
        "primary_rmse_diff_s": p_learned_rmse - p_unit_rmse,
        "primary_paired_bootstrap": dict(p_row["paired"]),
        "max_job_metric_reconcile_diff": max_reconcile_diff,
        "horizons": horizon_rows,
        "primary_circuit_breakdown": circuit_breakdown,
    }


def build_stage1b_support_disclosure(
    pit_losses_2023: Mapping[str, PitLossEstimate],
    known_events: Sequence[EventReference],
    allocations: Mapping[str, Mapping[str, str]],
    diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    """Build strictly causal 2023-only pit-loss and compound-support disclosures per plan.md."""
    support = diagnostics["support"]
    by_circuit_compound = support["stints_by_circuit_compound"]
    global_2023_counts: Counter[str] = Counter()
    for counts in by_circuit_compound.values():
        for compound, cnt in counts.items():
            global_2023_counts[str(compound)] += int(cnt)

    known_circuits = sorted({ev.circuit_id for ev in known_events})
    pit_status_counts = Counter(pit_losses_2023[c].status for c in known_circuits)
    pit_table: list[dict[str, Any]] = []
    small_or_unsupported_pit_circuits: list[str] = []
    for cid in known_circuits:
        pit = pit_losses_2023[cid]
        if pit.status in ("small_sample", "unsupported"):
            small_or_unsupported_pit_circuits.append(cid)
        pit_table.append(
            {
                "circuit_id": cid,
                "status_2023_only": pit.status,
                "n_usable_bracket_2023": pit.n_usable_bracket,
                "median_s": pit.median_s,
                "iqr_s": pit.iqr_s,
            }
        )

    event_support: list[dict[str, Any]] = []
    zero_2023_circuit_compound_events: list[dict[str, Any]] = []
    for ev in known_events:
        alloc = allocations[ev.event_id]
        c_counts = by_circuit_compound.get(ev.circuit_id, {})
        nominated_counts = {
            slot: {"compound": alloc[slot], "stints_2023_at_circuit": int(c_counts.get(alloc[slot], 0))}
            for slot in DRY_NOMINATION_KEYS
        }
        missing_slots = [
            slot for slot, item in nominated_counts.items() if item["stints_2023_at_circuit"] == 0
        ]
        if missing_slots:
            zero_2023_circuit_compound_events.append(
                {
                    "event_id": ev.event_id,
                    "circuit_id": ev.circuit_id,
                    "missing_2023_slots": [
                        f"{slot}={nominated_counts[slot]['compound']}" for slot in missing_slots
                    ],
                }
            )
        event_support.append(
            {
                "event_id": ev.event_id,
                "circuit_id": ev.circuit_id,
                "stratum": ev.stratum,
                "pit_loss_status_2023": pit_losses_2023[ev.circuit_id].status,
                "n_usable_bracket_2023": pit_losses_2023[ev.circuit_id].n_usable_bracket,
                "nominated_2023_support": nominated_counts,
            }
        )

    return {
        "n_known_2024_circuits": len(known_circuits),
        "n_known_2024_events": len(known_events),
        "global_2023_stints_by_compound": {c: int(global_2023_counts.get(c, 0)) for c in COMPOUNDS},
        "pit_loss_2023_status_counts": dict(sorted(pit_status_counts.items())),
        "small_sample_or_unsupported_pit_circuits_2023": sorted(small_or_unsupported_pit_circuits),
        "zero_2023_circuit_compound_events": zero_2023_circuit_compound_events,
        "pit_loss_2023_circuits": pit_table,
        "event_support": event_support,
    }


def _evaluate_stage1b_event(
    ev: EventReference,
    pit: PitLossEstimate,
    models: Sequence[CircuitSeverityODEModel],
    learned_model_hash: str,
    unit_model_hash: str,
    allocation: Mapping[str, str],
    *,
    phi: float,
    q_circuit_2023: float,
    n_rollouts: int,
    key: jax.Array,
    boot_indices: np.ndarray,
    run_h4: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if pit.median_s is None or pit.iqr_s is None:
        raise ValueError(
            f"{ev.event_id}: included known-circuit events require valid 2023 pit-loss estimates"
        )
    batch_global = generate_global_candidate_strategies(
        ev.race_length, n_compounds=3, max_stops=2, step_1stop=1, step_2stop=5, min_stint_laps=5
    )
    race = RaceConfig(
        race_length=ev.race_length,
        base_pace_s=ev.base_pace_s,
        phi=phi,
        pit_loss_samples_s=pit.samples_s,
        expected_model_hash=learned_model_hash,
    )
    learned_tables, learned_audit = build_raw_route_a_race_tables(
        models,
        allocation,
        circuit_id=ev.circuit_id,
        race_length=ev.race_length,
        q_value=q_circuit_2023,
        model_hash=learned_model_hash,
        force_unit_severity=False,
    )
    unit_tables, unit_audit = build_raw_route_a_race_tables(
        models,
        allocation,
        circuit_id=ev.circuit_id,
        race_length=ev.race_length,
        q_value=q_circuit_2023,
        model_hash=unit_model_hash,
        force_unit_severity=True,
    )

    arms: dict[str, Any] = {}
    learned_out = _score_arm(
        LEARNED_ARM, learned_tables, batch_global, race, n_rollouts=n_rollouts, key=key, arms_out=arms
    )
    unit_out = _score_arm(
        UNIT_ARM, unit_tables, batch_global, race, n_rollouts=n_rollouts, key=key, arms_out=arms
    )
    assert learned_out is not None and unit_out is not None

    h4_prefixed: dict[str, float | None] = {}
    if run_h4 and ev.stratum == PRIMARY:
        h4_learned = _global_h4(
            learned_tables,
            learned_out,
            None,
            None,
            batch_global,
            replace(race, expected_model_hash=learned_tables.model_hash),
            half_iqr=0.5 * pit.iqr_s,
            n_rollouts=n_rollouts,
            key=key,
            boot_indices=boot_indices,
        )
        h4_unit = _global_h4(
            unit_tables,
            unit_out,
            None,
            None,
            batch_global,
            replace(race, expected_model_hash=unit_tables.model_hash),
            half_iqr=0.5 * pit.iqr_s,
            n_rollouts=n_rollouts,
            key=key,
            boot_indices=boot_indices,
        )
        for tag, h4_dict in (("learned", h4_learned), ("unit", h4_unit)):
            for field, val in h4_dict.items():
                h4_prefixed[f"{tag}::{field}"] = val

    event_row = {
        **asdict(ev),
        "n_global_candidates": len(batch_global.strategy_ids),
        "pit_loss_2023_median_s": pit.median_s,
        "pit_loss_2023_iqr_s": pit.iqr_s,
        "pit_loss_2023_samples": pit.n_usable_bracket,
        "circuit_q_2023_train_mean": q_circuit_2023,
        "learned_severity_mean": float(np.mean(learned_audit["severities_used"])),
        "compounds_nominated": [allocation[k] for k in DRY_NOMINATION_KEYS],
        "arms": arms,
        "h4": h4_prefixed,
    }
    return event_row, {"learned": learned_audit, "unit": unit_audit}


def evaluate_stage1b_strategy_transfer(
    event_rows: Sequence[dict[str, Any]],
    *,
    support_disclosure: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Group C Stage 1B paired known-circuit strategy transfer on plan.md primary 2-stop gate."""
    primary = [row for row in event_rows if row["stratum"] == PRIMARY]
    secondary = [row for row in event_rows if row["stratum"] == SECONDARY]
    primary_2stop = [row for row in primary if row["modal_clean_stops"] >= 2]
    primary_1stop = [row for row in primary if row["modal_clean_stops"] == 1]
    if not primary_2stop:
        raise ValueError(
            "Stage 1B strategy gate requires non-empty primary_actual_2stop known-circuit cohort"
        )

    arm_keys = (
        f"{LEARNED_ARM}_mean",
        f"{LEARNED_ARM}_p90",
        f"{UNIT_ARM}_mean",
        f"{UNIT_ARM}_p90",
    )
    cohorts = {
        "primary_actual_2stop": primary_2stop,
        "primary_actual_1stop": primary_1stop,
        "primary_all": primary,
        "secondary": secondary,
        "all_known_2024": list(event_rows),
    }
    cohort_summaries = {
        name: {arm: _aggregate_route_a_arm(rows, arm) for arm in arm_keys} for name, rows in cohorts.items()
    }

    learned_2stop = cohort_summaries["primary_actual_2stop"][f"{LEARNED_ARM}_mean"]
    unit_2stop = cohort_summaries["primary_actual_2stop"][f"{UNIT_ARM}_mean"]
    stop_match_ok = bool(
        float(learned_2stop["modal_stop_agreement_rate"]) >= float(unit_2stop["modal_stop_agreement_rate"])
    )
    mean_gap_ok = bool(float(learned_2stop["gap_mean_laps"]) <= float(unit_2stop["gap_mean_laps"]))
    passed = bool(stop_match_ok and mean_gap_ok)

    h4_primary = _aggregate_global_h4(primary)
    h4_summary = {
        "learned": _split_prefixed_h4(h4_primary, "learned"),
        "unit": _split_prefixed_h4(h4_primary, "unit"),
    }

    return {
        "passed": passed,
        "n_events_total": len(event_rows),
        "n_primary_events": len(primary),
        "n_primary_2stop_events": len(primary_2stop),
        "n_primary_1stop_events": len(primary_1stop),
        "n_secondary_events": len(secondary),
        "sub_gates": {
            "primary_2stop_stop_match_non_worse": {
                "passed": stop_match_ok,
                "n_events": len(primary_2stop),
                "learned_rate": float(learned_2stop["modal_stop_agreement_rate"]),
                "unit_rate": float(unit_2stop["modal_stop_agreement_rate"]),
                "diff": float(learned_2stop["modal_stop_agreement_rate"])
                - float(unit_2stop["modal_stop_agreement_rate"]),
            },
            "primary_2stop_mean_gap_non_worse": {
                "passed": mean_gap_ok,
                "n_events": len(primary_2stop),
                "learned_mean_gap_laps": float(learned_2stop["gap_mean_laps"]),
                "unit_mean_gap_laps": float(unit_2stop["gap_mean_laps"]),
                "diff_laps": float(learned_2stop["gap_mean_laps"]) - float(unit_2stop["gap_mean_laps"]),
            },
        },
        "cohorts": cohort_summaries,
        "h4_descriptive_primary": h4_summary,
        "support_disclosure": dict(support_disclosure) if support_disclosure is not None else None,
    }


def _default_stage1b_stem(import_dir: Path | None, export_zip: Path | None) -> str:
    if export_zip is not None:
        return export_zip.stem
    assert import_dir is not None
    return import_dir.parent.name if import_dir.name == "verified" else import_dir.name


def run_stage1b_review(
    *,
    repo_root: Path = Path("."),
    import_dir: Path | None = None,
    export_zip: Path | None = None,
    import_root: Path | None = None,
    receipt_path: Path | None = None,
    summary_path: Path | None = None,
    expected_sha256: str | None = None,
    out_dir: Path | None = None,
    n_rollouts: int = DEFAULT_N_ROLLOUTS,
    n_bootstrap: int = DEFAULT_N_H4_BOOT,
    forecast_bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    run_h4: bool = True,
) -> dict[str, Any]:
    """Verify, optionally unpack, and execute the CPU zero-fit Stage 1B H2 Go/No-Go gate review."""
    if not jax.config.x64_enabled:
        raise RuntimeError("Stage 1B review requires jax_enable_x64=True before JAX execution")
    if (import_dir is None) == (export_zip is None):
        raise ValueError("Supply exactly one of import_dir or export_zip")

    repo_root = repo_root.resolve()
    stem = _default_stage1b_stem(import_dir, export_zip)
    resolved_out = (
        out_dir.resolve()
        if out_dir is not None
        else (repo_root / "data" / "reviews" / f"route_a_stage1b_h2_review_{stem}").resolve()
    )
    _check_safe_out_dir(resolved_out, repo_root)
    started = time.perf_counter()

    import_verification: dict[str, Any]
    if export_zip is not None:
        resolved_import_root = (
            import_root.resolve()
            if import_root is not None
            else (repo_root / "data" / "kaggle_imports" / export_zip.stem).resolve()
        )
        verified_dir, import_verification = import_and_verify_stage1b_export(
            export_zip,
            import_root=resolved_import_root,
            receipt_path=receipt_path,
            summary_path=summary_path,
            expected_sha256=expected_sha256,
            repo_root=repo_root,
        )
    else:
        assert import_dir is not None
        verified_dir = import_dir.resolve()
        import_verification = verify_stage1b_import_dir(verified_dir, repo_root=repo_root)

    job_dir = verified_dir / "run" / "jobs" / STAGE1B_JOB_NAME
    method_path = repo_root / "configs" / "m2_route_a_v1.yaml"
    decisions = load_decisions(repo_root / "configs" / "decisions_v1.yaml")
    allocations = yaml.safe_load((repo_root / "configs" / "compound_allocation.yaml").read_text())["events"]

    models, model_meta = load_route_a_job_models(job_dir, method_path=method_path, model_label=STAGE1B_MODE)
    job = model_meta["job"]
    splits = model_meta["splits"]
    diagnostics = json.loads((job_dir / "diagnostics.json").read_text(encoding="utf-8"))

    gate_a = evaluate_physics_identifiability(
        job,
        diagnostics,
        train_circuit_ids=splits["final_train_circuits"],
    )

    learned_forecasts_path = job_dir / "forecasts.jsonl"
    unit_forecasts_path = job_dir / "forecasts_unit_severity.jsonl"
    learned_records = load_forecast_jsonl(learned_forecasts_path)
    unit_records = load_forecast_jsonl(unit_forecasts_path)
    gate_b = evaluate_stage1b_forecast_transfer(
        learned_records,
        unit_records,
        job_metrics=job.get("metrics"),
        unit_job_metrics=job.get("unit_severity_metrics"),
        primary_horizon=decisions.primary_horizon,
        bootstrap_draws=forecast_bootstrap_draws,
        bootstrap_seed=seed,
    )

    gold_f1_path = repo_root / "data" / "gold_development_frozen_v1" / "phi_mid" / "F1" / "laps.parquet"
    gold_f1 = pd.read_parquet(gold_f1_path)
    if not gold_f1["dataset_split"].eq("development").fillna(False).all():
        raise ValueError("Gold must contain development rows only")
    gold_2023 = gold_f1.loc[gold_f1["season"].eq(2023)].copy()
    pit_audit_2023, pit_losses_2023 = run_pit_loss_audit(gold_2023, decisions, gold_f1_path=gold_f1_path)

    train_circuits = set(splits["final_train_circuits"])
    circuit_q_means = {str(c): float(v) for c, v in splits["final_normalization"]["circuit_q_means"]}
    if missing_q := sorted(train_circuits - set(circuit_q_means)):
        raise ValueError(f"splits.json final_normalization missing 2023 heat means for {missing_q}")

    known_2024_all = [
        ev
        for ev in build_event_references(gold_f1, pit_losses_2023, decisions)
        if ev.event_id.startswith("2024_") and ev.circuit_id in train_circuits
    ]
    excluded_known = [ev.event_id for ev in known_2024_all if ev.stratum == "excluded_unsupported"]
    included_known = [ev for ev in known_2024_all if ev.stratum != "excluded_unsupported"]
    support_disclosure = build_stage1b_support_disclosure(
        pit_losses_2023, included_known, allocations, diagnostics
    )
    support_disclosure["excluded_unsupported_known_2024_events"] = excluded_known
    support_disclosure["pit_loss_audit_2023"] = pit_audit_2023

    learned_hash = model_meta["model_hash"]
    unit_hash = identity({"base": learned_hash, "force_unit_severity": True})
    boot_indices = np.random.default_rng(seed).integers(0, 5, size=(n_bootstrap, 5))

    event_rows: list[dict[str, Any]] = []
    table_audits: list[dict[str, Any]] = []
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        crn_key = jax.random.key(seed)
        for ev in included_known:
            row, t_audit = _evaluate_stage1b_event(
                ev,
                pit_losses_2023[ev.circuit_id],
                models,
                learned_hash,
                unit_hash,
                allocations[ev.event_id],
                phi=decisions.phi_mid,
                q_circuit_2023=circuit_q_means[ev.circuit_id],
                n_rollouts=n_rollouts,
                key=crn_key,
                boot_indices=boot_indices,
                run_h4=run_h4,
            )
            event_rows.append(row)
            table_audits.append(t_audit)

    gate_c = evaluate_stage1b_strategy_transfer(event_rows, support_disclosure=support_disclosure)

    all_passed = bool(gate_a["passed"] and gate_b["passed"] and gate_c["passed"])
    verdict = "PASS" if all_passed else "HOLD_FOR_USER_REVIEW"
    failed_gates: list[str] = []
    if not gate_a["passed"]:
        failed_gates.extend(k for k, v in gate_a["sub_gates"].items() if not v["passed"])
    if not gate_b["passed"]:
        failed_gates.append("h2_forecast_transfer_primary_rmse")
    if not gate_c["passed"]:
        failed_gates.extend(k for k, v in gate_c["sub_gates"].items() if not v["passed"])

    wall_s = time.perf_counter() - started
    exec_identity = json.loads((verified_dir / "execution_identity.json").read_text(encoding="utf-8"))
    review = {
        "schema": "apexpinn.route_a_stage1b_review/v1",
        "evidence": "Observed",
        "stage": "stage_1b_h2_pilot",
        "mode": STAGE1B_MODE,
        "phi_label": "mid",
        "verdict": verdict,
        "stage2_cleared_requires_user_review": True,
        "failed_gates": failed_gates,
        "wall_time_s": wall_s,
        "conditions": {
            "dataset_split": "development",
            "train_seasons": [2023],
            "eval_season": 2024,
            "causal_2023_only_pit_loss": True,
            "causal_2023_only_circuit_q": True,
            "zero_fit": True,
            "jax_backend": "cpu",
            "float64": True,
            "n_rollouts": n_rollouts,
            "n_h4_bootstrap": n_bootstrap if run_h4 else 0,
            "forecast_bootstrap_draws": forecast_bootstrap_draws,
            "seed": seed,
            "selection": model_meta["selection"],
        },
        "sources": {
            "import_dir": str(verified_dir),
            "execution_identity": exec_identity,
            "import_verification": import_verification,
            "calibrated_eqx_sha256": model_meta["calibrated_eqx_sha256"],
            "learned_forecasts_sha256": digest(learned_forecasts_path),
            "unit_forecasts_sha256": digest(unit_forecasts_path),
            "gold_f1_sha256": digest(gold_f1_path),
        },
        "gates": {
            "physics_identifiability": gate_a,
            "forecast_transfer": gate_b,
            "strategy_transfer": gate_c,
        },
        "table_audits": table_audits,
        "known_2024_events": event_rows,
    }

    verification = {
        "schema": "apexpinn.route_a_stage1b_verification/v1",
        "evidence": "Observed",
        "verdict": verdict,
        "checkpoint_parity_max_diff": model_meta["max_param_diff"],
        "forecast_job_reconcile_max_diff": gate_b["max_job_metric_reconcile_diff"],
        "n_known_2024_events_included": len(event_rows),
        "n_primary_events": gate_c["n_primary_events"],
        "n_primary_2stop_events": gate_c["n_primary_2stop_events"],
        "n_primary_1stop_events": gate_c["n_primary_1stop_events"],
        "n_secondary_events": gate_c["n_secondary_events"],
        "excluded_unsupported_known_events": len(excluded_known),
        "fit_slots_total": 18,
        "fit_slots_finished": 18,
    }

    resolved_out.mkdir(parents=True, exist_ok=True)
    report_text = render_stage1b_report(review)
    write_json(resolved_out / "review.json", review)
    write_json(resolved_out / "verification.json", verification)
    (resolved_out / "report.md").write_text(report_text, encoding="utf-8")
    return review


def render_stage1b_report(review: Mapping[str, Any]) -> str:
    """Render the Branch 2 Stage 1B H2 Go/No-Go gate review as plain GFM without em dashes."""
    ga = review["gates"]["physics_identifiability"]
    gb = review["gates"]["forecast_transfer"]
    gc = review["gates"]["strategy_transfer"]
    sg_a = ga["sub_gates"]
    sg_c = gc["sub_gates"]
    sel = review["conditions"]["selection"]
    lr = sel["parameters"]["learning_rate"]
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

    def _opt(val: float | None, digits: int = 4) -> str:
        return "n/a" if val is None else f"{val:.{digits}f}"

    lines = [
        "# Branch 2 Stage 1B H2 Gate Review (`apexpinn.m2_route_a/v1` on `h2_2023_to_2024 / mid`)",
        "",
        f"- **Overall Stage 1B Verdict**: `{review['verdict']}`",
        f"- **Failed sub-gates**: `{review['failed_gates'] or ['None']}`",
        f"- **Execution Identity**: selected `learning_rate = {lr}` (trial {sel['trial']}), "
        "18/18 fit slots finished (2023 only).",
        f"- **Local Evaluation Mode**: CPU float64, `zero_fit = True`, `{n_roll}` simulator rollouts, "
        f"2023-only pit loss & heat inputs, seed `{seed}`, wall time `{review['wall_time_s']:.2f} s`.",
        "",
        "## Group A: 2023 Training Physics and Identifiability",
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
        "## Group B: Paired 2023->2024 Known-Circuit Forecast Transfer (`learned` vs `s = 1.0`)",
        "",
        f"Primary h={gb['primary_horizon']} check (`RMSE(learned) <= RMSE(s=1.0)`): "
        f"**{_status(gb['passed'])}** (`{gb['primary_learned_rmse_s']:.6f} s` vs "
        f"`{gb['primary_unit_rmse_s']:.6f} s`, diff `{gb['primary_rmse_diff_s']:+.6f} s`).",
        "",
        "| Horizon | n | Learned RMSE (s) | Unit s=1.0 RMSE (s) | "
        "Learned CRPS (s) | Unit CRPS (s) | Paired Red. (95% CI) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for h_str, row in gb["horizons"].items():
        lrn = row["learned"]
        unt = row["unit"]
        pr = row["paired"]
        ci = f"[{_fmt_signed_pct(pr['ci95_low'])}, {_fmt_signed_pct(pr['ci95_high'])}]"
        lines.append(
            f"| {h_str} | {row['n_forecasts']} | {lrn['rmse']:.4f} | {unt['rmse']:.4f} | "
            f"{_opt(lrn.get('crps'))} | {_opt(unt.get('crps'))} | "
            f"{_fmt_signed_pct(pr['rel_rmse_reduction'])} {ci} |"
        )

    learned_sev_lookup = {
        row["circuit_id"]: row["ensemble_mean_severity"] for row in ga["circuit_severity_table"]
    }
    lines.extend(
        [
            "",
            "### Known-Circuit `h=5` RMSE Breakdown Alongside 2023 Learned Severity",
            "",
            "| Event | Circuit | Learned Sev `s_j` | n | "
            "Learned RMSE (s) | Unit s=1.0 RMSE (s) | Rel. Red. |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in gb["primary_circuit_breakdown"]:
        sev_val = learned_sev_lookup.get(row["circuit_id"])
        lines.append(
            f"| {row['event_id']} | {row['circuit_id']} | {_opt(sev_val, 3)} | {row['n_forecasts']} | "
            f"{row['learned_rmse_s']:.4f} | {row['unit_rmse_s']:.4f} | "
            f"{_fmt_signed_pct(row['rel_rmse_reduction'])} |"
        )

    sup = gc.get("support_disclosure") or {}
    if sup:
        excl_count = len(sup.get("excluded_unsupported_known_2024_events", []))
        lines.extend(
            [
                "",
                "## Support and 2023-Only Pit-Loss Disclosure",
                "",
                f"- **Known 2024 circuits / events included**: `{sup['n_known_2024_circuits']}` circuits / "
                f"`{sup['n_known_2024_events']}` events (excluded unsupported: `{excl_count}`).",
                f"- **Global 2023 training stints by compound**: `{sup['global_2023_stints_by_compound']}`.",
                f"- **2023-only pit-loss status counts**: `{sup['pit_loss_2023_status_counts']}` "
                f"(small/unsupported: `{sup['small_sample_or_unsupported_pit_circuits_2023'] or ['None']}`).",
                f"- **Zero-stint 2023 circuit-compound slots in 2024 nominations**: "
                f"`{sup['zero_2023_circuit_compound_events'] or ['None']}`.",
            ]
        )

    sm = sg_c["primary_2stop_stop_match_non_worse"]
    mg = sg_c["primary_2stop_mean_gap_non_worse"]
    lines.extend(
        [
            "",
            "## Group C: Paired 2023->2024 Global Strategy Transfer (`plan.md` Gate & Descriptive Cohorts)",
            "",
            f"- **Primary actual 2-stop gate (`N={gc['n_primary_2stop_events']}`, "
            f"mean-ranked)**: **{_status(gc['passed'])}**",
            f"  - Stop-count match non-worse: **{_status(sm['passed'])}** "
            f"(`{_fmt_pct(sm['learned_rate'])}` vs `{_fmt_pct(sm['unit_rate'])}`)",
            f"  - Mean first-stop lap gap non-worse: **{_status(mg['passed'])}** "
            f"(`{mg['learned_mean_gap_laps']:.2f}` vs `{mg['unit_mean_gap_laps']:.2f}` laps)",
            "",
            "| Cohort | Arm | N | HARD (%) | Med. Gap | Mean Gap | Stop Match (%) | Two-Stop (%) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cohort_name in ("primary_actual_2stop", "primary_actual_1stop", "primary_all", "secondary"):
        cohort = gc["cohorts"][cohort_name]
        for arm_name in (f"{LEARNED_ARM}_mean", f"{UNIT_ARM}_mean", f"{LEARNED_ARM}_p90", f"{UNIT_ARM}_p90"):
            a = cohort[arm_name]
            if not a["n_events"]:
                continue
            lines.append(
                f"| {cohort_name} | `{arm_name}` | {a['n_events']} | {_fmt_pct(a['hard_usage_rate'])} | "
                f"{a['gap_median_laps']:.2f} | {a['gap_mean_laps']:.2f} | "
                f"{_fmt_pct(a['modal_stop_agreement_rate'])} | {_fmt_pct(a['two_stop_rate'])} |"
            )

    h4_d = gc.get("h4_descriptive_primary") or {}
    h4_lrn = h4_d.get("learned") or {}
    h4_unt = h4_d.get("unit") or {}
    if h4_lrn and h4_unt:
        lines.extend(
            [
                "",
                "### Descriptive Global H4 Kendall Tau (`primary_all`)",
                "",
                "| Perturbation | Learned Mean Tau | Learned Min Tau | Unit Mean Tau | Unit Min Tau |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for pkey in ("global_boot_m2_ens5_mean", "global_pit_shift_m2_ens_mean"):
            if pkey in h4_lrn and pkey in h4_unt:
                lines.append(
                    f"| `{pkey}` | {h4_lrn[pkey]['mean_tau']:.4f} | {h4_lrn[pkey]['min_tau']:.4f} | "
                    f"{h4_unt[pkey]['mean_tau']:.4f} | {h4_unt[pkey]['min_tau']:.4f} |"
                )

    lines.extend(
        [
            "",
            "### 2024 Known-Circuit Event-Level Recommendations (`mean` ranking)",
            "",
            "| Event | Stratum | Stops (Act) | L1 Med | `s_j` | "
            "Learned (`mean`) | Unit `s=1.0` (`mean`) | Pit 2023 (n) |",
            "| --- | --- | ---: | ---: | ---: | --- | --- | ---: |",
        ]
    )
    for row in review["known_2024_events"]:
        al = row["arms"][f"{LEARNED_ARM}_mean"]
        au = row["arms"][f"{UNIT_ARM}_mean"]
        st_short = "primary" if row["stratum"] == PRIMARY else "secondary"
        lines.append(
            f"| {row['event_id']} | {st_short} | {row['modal_clean_stops']} | "
            f"{row['actual_first_stop_median']} | {row['learned_severity_mean']:.3f} | "
            f"`{al['strategy_id']}` | `{au['strategy_id']}` | {row['pit_loss_2023_samples']} |"
        )
    lines.append("")
    return "\n".join(lines)
