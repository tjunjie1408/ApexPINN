"""Stage 2 LOCO fold Go/No-Go gate evaluator (apexpinn.m2_route_a/v1 on F1..F6 at mid)."""

from __future__ import annotations

import json
import shutil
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

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.transfer import unpack
from apexpinn.contracts import load_decisions
from apexpinn.eval.route_a_eval import (
    B0_PAVA,
    M2_PAVA,
    PRIMARY,
    SECONDARY,
    _aggregate_route_a_arm,
    _global_h4,
)
from apexpinn.eval.route_a_stage1_review import (
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_N_H4_BOOT,
    DEFAULT_N_ROLLOUTS,
    FROZEN_BASELINE_MID_PARQUET,
    FROZEN_ROUTE_A_EVAL_JSON,
    FROZEN_T13_REVIEW_PATH,
    M2_V1_GLOBAL_ARM,
    RAW_ROUTE_A_ARM,
    _check_safe_out_dir,
    _fmt_pct,
    _fmt_signed_pct,
    _score_arm,
    build_raw_route_a_race_tables,
    evaluate_forecast_parity,
    evaluate_physics_identifiability,
    evaluate_stage1_raw_strategy,
    load_baseline_parquet_records,
    load_forecast_jsonl,
    load_route_a_job_models,
)
from apexpinn.eval.route_a_stage1b_review import (
    _inspect_incomplete_fit_slots,
    _latest_segment_metadata,
    _line_count,
    _md5_file,
)
from apexpinn.eval.strategy_eval import EventReference, build_event_references, run_pit_loss_audit
from apexpinn.models.ode_route_a import CircuitSeverityODEModel
from apexpinn.sim.calibration import estimate_empirical_compound_offsets
from apexpinn.sim.pit_loss import PitLossEstimate
from apexpinn.sim.simulator import RaceConfig
from apexpinn.sim.strategies import generate_global_candidate_strategies
from apexpinn.sim.tables import (
    DRY_NOMINATION_KEYS,
    SAVED_M2_MID_SOURCES,
    build_race_tables_from_b0,
    build_race_tables_from_m2,
    load_saved_m2_fold_ensemble,
    recover_b0_fold_parameters,
)

STAGE2_FOLDS = ("F1", "F2", "F3", "F4", "F5", "F6")
_REQUIRED_JOB_FILES = (
    "splits.json",
    "selection.json",
    "diagnostics.json",
    "forecasts.jsonl",
    *(f"final/member_{i}/calibrated_model.eqx" for i in range(5)),
)


def _validate_fold(fold: str) -> str:
    norm = str(fold).upper()
    if norm not in STAGE2_FOLDS:
        raise ValueError(f"Unsupported fold {fold!r}; expected one of {STAGE2_FOLDS}")
    return norm


def _check_safe_stage2_out_dir(out_dir: Path, repo_root: Path) -> None:
    _check_safe_out_dir(out_dir, repo_root)
    resolved = out_dir.resolve()
    extra_frozen_rels = (
        "configs",
        "data/reviews/route_a_stage1_f4_review_20261125",
        "data/reviews/route_a_stage1b_h2_review_20261127",
    )
    for base in (repo_root.resolve(), Path.cwd().resolve()):
        for rel in extra_frozen_rels:
            target = (base / rel).resolve()
            if resolved == target or resolved.is_relative_to(target):
                raise ValueError(f"refusing to write Stage 2 review into protected path {resolved}")


def default_handoff_spec_path(fold: str, repo_root: Path) -> Path:
    """Resolve the prepared Stage 2 / Stage 1 Kaggle handoff spec path for a LOCO fold."""
    norm = _validate_fold(fold)
    dated_suffix = "20261123" if norm == "F4" else "20261127"
    return (
        repo_root
        / "data"
        / "cloud_handoffs"
        / f"route_a_m2_{norm.lower()}_mid_kaggle_10h_{dated_suffix}"
        / "handoff.json"
    )


def verify_stage2_import_dir(
    import_dir: Path,
    *,
    fold: str,
    repo_root: Path = Path("."),
    handoff_spec_path: Path | None = None,
    expected_manifest_sha256: str | None = None,
    expected_method_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate execution identity, manifest/method hashes, job completeness, and fold isolation."""
    norm_fold = _validate_fold(fold)
    job_name = f"M2_route_a_{norm_fold}_mid"

    exec_path = import_dir / "execution_identity.json"
    if not exec_path.is_file():
        raise FileNotFoundError(f"Missing execution_identity.json in {import_dir}")
    exec_identity = json.loads(exec_path.read_text(encoding="utf-8"))
    if exec_identity.get("schema") != "apexpinn.route_a_kaggle_execution/v1":
        raise ValueError(f"Unexpected execution_identity schema: {exec_identity.get('schema')!r}")
    expected_selection = {"mode": "loco", "fold": norm_fold, "phi": "mid"}
    if exec_identity.get("selection") != expected_selection:
        raise ValueError(
            f"Expected Stage 2 selection {expected_selection!r}, got {exec_identity.get('selection')!r}"
        )

    spec_path = (
        handoff_spec_path
        if handoff_spec_path is not None
        else default_handoff_spec_path(norm_fold, repo_root)
    )
    manifest_source = None
    if expected_manifest_sha256 is None and spec_path.is_file():
        handoff_payload = json.loads(spec_path.read_text(encoding="utf-8"))
        expected_manifest_sha256 = str(handoff_payload["manifest_sha256"])
        try:
            manifest_source = str(spec_path.relative_to(repo_root))
        except ValueError:
            manifest_source = str(spec_path)
    if (
        expected_manifest_sha256 is not None
        and exec_identity.get("input_manifest_sha256") != expected_manifest_sha256
    ):
        raise ValueError(
            f"Stage 2 {norm_fold} input_manifest_sha256 mismatch: "
            f"{exec_identity.get('input_manifest_sha256')} != {expected_manifest_sha256}"
        )

    method_path = repo_root / "configs" / "m2_route_a_v1.yaml"
    method_source = None
    if expected_method_sha256 is None and method_path.is_file():
        expected_method_sha256 = digest(method_path)
        method_source = "configs/m2_route_a_v1.yaml"
    if expected_method_sha256 is not None and exec_identity.get("method_sha256") != expected_method_sha256:
        raise ValueError(
            f"Stage 2 {norm_fold} method_sha256 mismatch: "
            f"{exec_identity.get('method_sha256')} != {expected_method_sha256}"
        )

    job_dir = import_dir / "run" / "jobs" / job_name
    job_path = job_dir / "job.json"
    if not job_path.is_file():
        slot_counts = _inspect_incomplete_fit_slots(job_dir)
        raise RuntimeError(
            f"Stage 2 {norm_fold} job incomplete: job.json is absent in {job_dir} "
            f"(fit slots: {slot_counts['finished']}/18 finished, {slot_counts['running']} running, "
            f"{slot_counts['failed']} failed). Resume the paused segment on Kaggle before running review."
        )

    job = json.loads(job_path.read_text(encoding="utf-8"))
    pop = job.get("population") or {}
    if job.get("status") != "finished" or pop.get("mode") != "loco" or pop.get("fold") != norm_fold:
        raise ValueError(f"Invalid completed Stage 2 {norm_fold} job status or population in {job_path}")
    trials = job.get("trials", ())
    cal_fits = job.get("calibration_fits", ())
    final_fits = job.get("final_fits", ())
    if len(trials) != 8 or len(cal_fits) != 5 or len(final_fits) != 5:
        raise ValueError(
            f"Expected 8/5/5 fit slots in Stage 2 {norm_fold} job, "
            f"got {len(trials)}/{len(cal_fits)}/{len(final_fits)}"
        )

    files = job.get("files") or {}
    missing_req = sorted(set(_REQUIRED_JOB_FILES) - set(files))
    if missing_req:
        raise ValueError(f"Stage 2 {norm_fold} job files manifest missing entries: {missing_req}")
    for rel_name, expected_digest in files.items():
        target = job_dir / rel_name
        if not target.is_file() or digest(target) != expected_digest:
            raise ValueError(f"Stage 2 {norm_fold} job payload missing or SHA-256 mismatch: {rel_name}")

    splits = json.loads((job_dir / "splits.json").read_text(encoding="utf-8"))
    final_norm = splits.get("final_normalization") or {}
    if final_norm.get("test_fold") != norm_fold:
        raise ValueError(
            f"Stage 2 {norm_fold} splits.json final_normalization.test_fold mismatch: "
            f"{final_norm.get('test_fold')!r} != {norm_fold!r}"
        )
    train_circuits = [str(c) for c in splits["final_train_circuits"]]
    decisions_path = repo_root / "configs" / "decisions_v1.yaml"
    if "final_test_circuits" in splits:
        test_circuits = [str(c) for c in splits["final_test_circuits"]]
    elif decisions_path.is_file():
        decisions = load_decisions(decisions_path)
        test_circuits = sorted(c for c, f in decisions.circuit_to_fold.items() if f == norm_fold)
    else:
        test_circuits = []
    overlap = sorted(set(train_circuits) & set(test_circuits))
    if overlap or not train_circuits or not test_circuits:
        raise ValueError(
            f"Stage 2 {norm_fold} splits.json train/test circuits invalid or overlapping: {overlap}"
        )
    train_events = [str(ev) for ev in final_norm.get("training_events", ())]
    leaked_events = [ev for ev in train_events if any(ev.endswith(f"_{c}") for c in test_circuits)]
    if leaked_events:
        raise ValueError(f"Stage 2 {norm_fold} splits.json leaks held-out events: {leaked_events}")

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
            "job_id": job_name,
            "fold": norm_fold,
            "verified_job_files_count": len(files),
            "tuning_trials_finished": sum(1 for row in trials if row.get("status") == "finished"),
            "tuning_trials_total": len(trials),
            "calibration_fits": len(cal_fits),
            "final_members": len(final_fits),
            "distinct_final_states": len({row["state_sha256"] for row in final_fits}),
            "fit_slots_finished": 18,
            "n_train_circuits": len(train_circuits),
            "n_test_circuits": len(test_circuits),
            "train_circuits": train_circuits,
            "test_circuits": test_circuits,
            "outer_forecasts": _line_count(job_dir / "forecasts.jsonl"),
            "selection": job.get("selection"),
        },
    }


def import_and_verify_stage2_export(
    export_zip: Path,
    *,
    fold: str,
    import_root: Path,
    receipt_path: Path | None = None,
    summary_path: Path | None = None,
    expected_sha256: str | None = None,
    handoff_spec_path: Path | None = None,
    expected_manifest_sha256: str | None = None,
    expected_method_sha256: str | None = None,
    repo_root: Path = Path("."),
) -> tuple[Path, dict[str, Any]]:
    """Verify receipt/hashes, safely unpack a Kaggle Stage 2 LOCO ZIP, and validate payloads."""
    norm_fold = _validate_fold(fold)
    export_zip = export_zip.resolve()
    import_root = import_root.resolve()
    _check_safe_stage2_out_dir(import_root, repo_root)
    if not export_zip.is_file():
        raise FileNotFoundError(f"Export ZIP not found: {export_zip}")

    verified_dir = import_root / "verified"
    if verified_dir.exists():
        raise FileExistsError(
            f"Verified import directory already exists: {verified_dir}. "
            f"Pass --import-dir {verified_dir} to re-run Stage 2 review without re-unpacking."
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

    verification = verify_stage2_import_dir(
        verified_dir,
        fold=norm_fold,
        repo_root=repo_root,
        handoff_spec_path=handoff_spec_path,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_method_sha256=expected_method_sha256,
    )
    import_verification = {
        "schema": "apexpinn.route_a_stage2_import_verification/v1",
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


def _verify_and_locate_frozen_m2_v1_forecasts(
    fold: str,
    repo_root: Path,
) -> tuple[Path, dict[str, Any]]:
    """Verify frozen M2_v1/mid forecasts against T13 consolidation review and archive manifests."""
    norm_fold = _validate_fold(fold)
    info = SAVED_M2_MID_SOURCES[norm_fold]
    job_dir = repo_root / info["job_dir"]
    forecasts_path = job_dir / "forecasts.jsonl"
    if not forecasts_path.is_file():
        raise FileNotFoundError(f"Missing frozen M2_v1 forecasts file: {forecasts_path}")

    t13_review = json.loads((repo_root / FROZEN_T13_REVIEW_PATH).read_text(encoding="utf-8"))
    cell_key = f"M2/{norm_fold}/mid"
    matching_cells = [c for c in t13_review["cells"] if c["key"] == cell_key]
    if len(matching_cells) != 1:
        raise ValueError(f"Expected single {cell_key} cell in T13 review, found {len(matching_cells)}")
    cell = matching_cells[0]

    manifest_kind = str(info["manifest_kind"])
    actual_forecasts_sha = digest(forecasts_path)
    if manifest_kind == "bundle":
        review_path = repo_root / info["review"]
        if digest(review_path) != str(cell["source_sha256"]):
            raise ValueError(
                f"Frozen {cell_key} recovered review digest differs from T13 consolidation review"
            )
        bundle_path = repo_root / info["bundle_manifest"]
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        manifest_entry = bundle["files"][f"jobs/M2_{norm_fold}_mid_main/forecasts.jsonl"]
        expected_forecasts_sha = str(manifest_entry["sha256"])
        if actual_forecasts_sha != expected_forecasts_sha:
            raise ValueError(
                f"Frozen {cell_key} forecasts.jsonl digest mismatch against bundle_manifest.json"
            )
    elif manifest_kind == "job":
        job_path = job_dir / "job.json"
        if digest(job_path) != str(cell["source_sha256"]):
            raise ValueError(f"Frozen {cell_key} job.json digest differs from T13 consolidation review")
        job_payload = json.loads(job_path.read_text(encoding="utf-8"))
        expected_forecasts_sha = str(job_payload["files"]["forecasts.jsonl"])
        if actual_forecasts_sha != expected_forecasts_sha:
            raise ValueError(f"Frozen {cell_key} forecasts.jsonl digest mismatch against job.json")
    else:
        raise ValueError(f"Unsupported manifest_kind {manifest_kind!r} for fold {norm_fold}")

    return forecasts_path, {
        "cell_key": cell_key,
        "record_kind": str(cell["record_kind"]),
        "manifest_kind": manifest_kind,
        "t13_source": str(cell["source"]),
        "t13_source_sha256": str(cell["source_sha256"]),
        "forecasts_path": str(info["job_dir"] + "/forecasts.jsonl"),
        "forecasts_sha256": actual_forecasts_sha,
    }


def _check_frozen_fold_comparator_parity(
    event_rows: Sequence[Mapping[str, Any]],
    frozen_eval_path: Path,
    *,
    fold: str,
) -> dict[str, Any]:
    """Assert exact recommendation parity for frozen M2_v1, M2_PAVA, and B0_PAVA on one fold."""
    norm_fold = _validate_fold(fold)
    if not frozen_eval_path.is_file():
        return {"checked": False, "reason": f"missing {frozen_eval_path}"}
    frozen = json.loads(frozen_eval_path.read_text(encoding="utf-8"))
    by_id = {row["event_id"]: row for row in frozen["events"] if row["fold"] == norm_fold}
    if len(by_id) != len(event_rows):
        raise ValueError(
            f"{norm_fold} event count mismatch vs frozen eval: got {len(event_rows)}, expected {len(by_id)}"
        )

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
        "fold": norm_fold,
        "n_events_checked": checked,
        "max_mean_s_diff": max_mean_s_diff,
        "source": str(frozen_eval_path),
        "source_sha256": digest(frozen_eval_path),
    }


def _evaluate_fold_event(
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
    run_h4: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if pit.median_s is None or pit.iqr_s is None:
        raise ValueError(f"{ev.event_id}: included fold events require valid pit-loss estimates")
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
    h4_prefixed: dict[str, float | None] = {}
    if run_h4:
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


def _default_stage2_stem(fold: str, import_dir: Path | None, export_zip: Path | None) -> str:
    if export_zip is not None:
        return export_zip.stem
    assert import_dir is not None
    return import_dir.parent.name if import_dir.name == "verified" else f"{fold.lower()}_{import_dir.name}"


def run_stage2_fold_review(
    *,
    fold: str,
    repo_root: Path = Path("."),
    import_dir: Path | None = None,
    export_zip: Path | None = None,
    import_root: Path | None = None,
    receipt_path: Path | None = None,
    summary_path: Path | None = None,
    expected_sha256: str | None = None,
    handoff_spec_path: Path | None = None,
    out_dir: Path | None = None,
    n_rollouts: int = DEFAULT_N_ROLLOUTS,
    n_bootstrap: int = DEFAULT_N_H4_BOOT,
    forecast_bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    run_h4: bool = True,
) -> dict[str, Any]:
    """Verify, optionally unpack, and execute CPU zero-fit Stage 2 LOCO review for one fold."""
    if not jax.config.x64_enabled:
        raise RuntimeError("Stage 2 review requires jax_enable_x64=True before JAX execution")
    if (import_dir is None) == (export_zip is None):
        raise ValueError("Supply exactly one of import_dir or export_zip")

    norm_fold = _validate_fold(fold)
    repo_root = repo_root.resolve()
    stem = _default_stage2_stem(norm_fold, import_dir, export_zip)
    resolved_out = (
        out_dir.resolve()
        if out_dir is not None
        else (repo_root / "data" / "reviews" / f"route_a_stage2_{norm_fold.lower()}_review_{stem}").resolve()
    )
    _check_safe_stage2_out_dir(resolved_out, repo_root)
    started = time.perf_counter()

    import_verification: dict[str, Any]
    if export_zip is not None:
        resolved_import_root = (
            import_root.resolve()
            if import_root is not None
            else (repo_root / "data" / "kaggle_imports" / export_zip.stem).resolve()
        )
        verified_dir, import_verification = import_and_verify_stage2_export(
            export_zip,
            fold=norm_fold,
            import_root=resolved_import_root,
            receipt_path=receipt_path,
            summary_path=summary_path,
            expected_sha256=expected_sha256,
            handoff_spec_path=handoff_spec_path,
            repo_root=repo_root,
        )
    else:
        assert import_dir is not None
        verified_dir = import_dir.resolve()
        import_verification = verify_stage2_import_dir(
            verified_dir,
            fold=norm_fold,
            repo_root=repo_root,
            handoff_spec_path=handoff_spec_path,
        )

    job_dir = verified_dir / "run" / "jobs" / f"M2_route_a_{norm_fold}_mid"
    method_path = repo_root / "configs" / "m2_route_a_v1.yaml"
    decisions = load_decisions(repo_root / "configs" / "decisions_v1.yaml")
    allocations = yaml.safe_load((repo_root / "configs" / "compound_allocation.yaml").read_text())["events"]

    models, model_meta = load_route_a_job_models(job_dir, method_path=method_path, model_label=norm_fold)
    job = model_meta["job"]
    splits = model_meta["splits"]
    diagnostics = json.loads((job_dir / "diagnostics.json").read_text(encoding="utf-8"))

    gate_a = evaluate_physics_identifiability(
        job,
        diagnostics,
        train_circuit_ids=splits["final_train_circuits"],
    )

    ra_forecasts_path = job_dir / "forecasts.jsonl"
    m2_v1_forecasts_path, m2_v1_frozen_ref = _verify_and_locate_frozen_m2_v1_forecasts(norm_fold, repo_root)
    b_parquet_path = repo_root / FROZEN_BASELINE_MID_PARQUET
    ra_records = load_forecast_jsonl(ra_forecasts_path)
    m2_v1_records = load_forecast_jsonl(m2_v1_forecasts_path)
    baseline_records = load_baseline_parquet_records(b_parquet_path, fold=norm_fold)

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
    manifest_q = float(gold_manifest["folds"][norm_fold]["normalization"]["training_q_mean"])
    if abs(q_global - manifest_q) > 1e-12:
        raise ValueError(f"{norm_fold} training_q_mean mismatch: {q_global} != {manifest_q}")

    _, pit_losses = run_pit_loss_audit(gold_f1, decisions, gold_f1_path=gold_f1_path)
    all_fold_refs = [
        ev for ev in build_event_references(gold_f1, pit_losses, decisions) if ev.fold == norm_fold
    ]
    excluded_events = [ev.event_id for ev in all_fold_refs if ev.stratum == "excluded_unsupported"]
    fold_refs = [ev for ev in all_fold_refs if ev.stratum != "excluded_unsupported"]
    emp_offsets = estimate_empirical_compound_offsets(gold_f1, exclude_fold=norm_fold).offsets_hms_s
    b0_params = recover_b0_fold_parameters(b_parquet_path, gold_root, folds=(norm_fold,))[norm_fold]
    boot_indices = np.random.default_rng(seed).integers(0, 5, size=(n_bootstrap, 5))

    event_rows: list[dict[str, Any]] = []
    table_audits: list[dict[str, Any]] = []
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        v1_predictor, v1_meta = load_saved_m2_fold_ensemble(norm_fold, repo_root=repo_root)
        crn_key = jax.random.key(seed)
        for ev in fold_refs:
            row, t_audit = _evaluate_fold_event(
                ev,
                pit_losses[ev.circuit_id],
                models,
                model_meta["model_hash"],
                v1_predictor,
                b0_params,
                allocations[ev.event_id],
                phi=decisions.phi_mid,
                q_global=q_global,
                empirical_offsets=emp_offsets,
                n_rollouts=n_rollouts,
                key=crn_key,
                boot_indices=boot_indices,
                run_h4=run_h4,
            )
            event_rows.append(row)
            table_audits.append(t_audit)

    frozen_eval_path = repo_root / FROZEN_ROUTE_A_EVAL_JSON
    gate_c = evaluate_stage1_raw_strategy(event_rows, frozen_route_a_eval_path=None)
    gate_c["comparator_parity"] = _check_frozen_fold_comparator_parity(
        event_rows, frozen_eval_path, fold=norm_fold
    )
    arm_names = sorted({arm for row in event_rows for arm in row["arms"]})
    secondary_rows = [row for row in event_rows if row["stratum"] == SECONDARY]
    gate_c["n_events_included"] = len(event_rows)
    gate_c["n_secondary_events"] = len(secondary_rows)
    gate_c["excluded_unsupported_events"] = excluded_events
    gate_c["secondary_arms"] = {arm: _aggregate_route_a_arm(secondary_rows, arm) for arm in arm_names}
    gate_c["all_events_arms"] = {arm: _aggregate_route_a_arm(event_rows, arm) for arm in arm_names}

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
    exec_identity = json.loads((verified_dir / "execution_identity.json").read_text(encoding="utf-8"))
    review = {
        "schema": "apexpinn.route_a_stage2_fold_review/v1",
        "evidence": "Observed",
        "stage": "stage_2_loco",
        "mode": "loco",
        "fold": norm_fold,
        "phi_label": "mid",
        "verdict": verdict,
        "failed_gates": failed_gates,
        "wall_time_s": wall_s,
        "conditions": {
            "dataset_split": "development",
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
            "ra_forecasts_sha256": digest(ra_forecasts_path),
            "m2_v1_frozen_ref": m2_v1_frozen_ref,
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
        "fold_events": event_rows,
    }

    verification = {
        "schema": "apexpinn.route_a_stage2_fold_verification/v1",
        "evidence": "Observed",
        "fold": norm_fold,
        "verdict": verdict,
        "checkpoint_parity_max_diff": model_meta["max_param_diff"],
        "forecast_job_reconcile_max_diff": gate_b["max_job_metric_reconcile_diff"],
        "comparator_strategy_parity": gate_c["comparator_parity"],
        "n_events_included": len(event_rows),
        "n_primary_events": gate_c["n_primary_events"],
        "n_primary_1stop_events": gate_c["n_1stop_events"],
        "n_primary_2stop_events": gate_c["n_2stop_events"],
        "n_secondary_events": len(secondary_rows),
        "excluded_unsupported_events": excluded_events,
        "fit_slots_total": 18,
        "fit_slots_finished": 18,
    }

    resolved_out.mkdir(parents=True, exist_ok=True)
    report_text = render_stage2_fold_report(review)
    write_json(resolved_out / "review.json", review)
    write_json(resolved_out / "verification.json", verification)
    (resolved_out / "report.md").write_text(report_text, encoding="utf-8")
    return review


def render_stage2_fold_report(review: Mapping[str, Any]) -> str:
    """Render a Stage 2 LOCO fold Go/No-Go gate review as plain GFM without em dashes."""
    fold = str(review["fold"])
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

    def _opt(val: float | None, digits: int = 4) -> str:
        return "n/a" if val is None else f"{val:.{digits}f}"

    lines = [
        f"# Branch 2 Stage 2 Fold Review (`apexpinn.m2_route_a/v1` on `loco / {fold} / mid`)",
        "",
        f"- **Overall {fold} Verdict**: `{review['verdict']}`",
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
        f"## Group B: Outer Forecast Parity (`{fold} / mid`)",
        "",
        f"Primary h={gb['primary_horizon']} check (`RMSE(Route A)/RMSE(M2_v1) - 1 <= 0.02`): "
        f"**{_status(gb['passed'])}** (`{gb['primary_m2_v1_rmse_ratio_minus_one']:+.6f}`, i.e. "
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
            f"| {h_str} | {row['n_forecasts']} | {m['rmse']:.4f} | {_opt(m.get('crps'))} | "
            f"{_fmt_pct(m.get('coverage_90'), 2)} | {rm2['rmse']:.4f} | "
            f"{_fmt_signed_pct(rm2['rel_rmse_reduction'])} {m2_ci} | "
            f"{rb0['rmse']:.4f} | {_fmt_signed_pct(rb0['rel_rmse_reduction'])} {b0_ci} |"
        )

    lines.extend(
        [
            "",
            f"## Group C: Raw Global Strategy Sanity (`{fold}`, Primary N={gc['n_primary_events']}, "
            f"Secondary N={gc.get('n_secondary_events', 0)})",
            "",
            (
                "| Cohort | Arm | N | HARD (%) | Med. Gap (laps) | Mean Gap (laps) | "
                "Stop Match (%) | Two-Stop (%) |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    cohort_maps = [
        ("primary", gc["primary_arms"]),
        ("secondary", gc.get("secondary_arms") or {}),
        ("all_included", gc.get("all_events_arms") or {}),
    ]
    for cohort_name, arms_map in cohort_maps:
        for arm_name in (
            f"{RAW_ROUTE_A_ARM}_mean",
            f"{RAW_ROUTE_A_ARM}_p90",
            f"{M2_V1_GLOBAL_ARM}_mean",
            f"{M2_PAVA}_mean",
            f"{B0_PAVA}_mean",
        ):
            a = arms_map.get(arm_name)
            if not a or not a["n_events"]:
                continue
            lines.append(
                f"| {cohort_name} | `{arm_name}` | {a['n_events']} | {_fmt_pct(a['hard_usage_rate'])} | "
                f"{_opt(a['gap_median_laps'], 2)} | {_opt(a['gap_mean_laps'], 2)} | "
                f"{_fmt_pct(a['modal_stop_agreement_rate'])} | {_fmt_pct(a['two_stop_rate'])} |"
            )

    raw_h4 = sg_c["h4_tau_vs_m2_v1"]["route_a_raw"]
    v1_h4 = sg_c["h4_tau_vs_m2_v1"]["m2_v1_db_0.3"]
    sub_hard = sg_c["hard_usage_at_least_40pct"]
    sub_s5b = sg_c["s5b_alignment_vs_m2_v1"]
    sub_h4 = sg_c["h4_tau_vs_m2_v1"]
    boot_r = raw_h4.get("global_boot_m2_ens5_mean") or {}
    boot_v = v1_h4.get("global_boot_m2_ens5_mean") or {}
    pit_r = raw_h4.get("global_pit_shift_m2_ens_mean") or {}
    pit_v = v1_h4.get("global_pit_shift_m2_ens_mean") or {}

    lines.extend(
        [
            "",
            "### Strategy Sub-Gates and Global H4 Kendall tau (`primary` cohort)",
            "",
            f"- **HARD >= 40%**: **{_status(sub_hard['passed'])}** "
            f"(`{_fmt_pct(sub_hard['route_a_raw_hard_usage_rate'])}`)",
            f"- **S5b vs `global_m2_v1_db_0.3_mean`**: **{_status(sub_s5b['passed'])}**",
            f"- **H4 tau vs `global_m2_v1_db_0.3_mean`**: **{_status(sub_h4['passed'])}**",
            "",
            "| Perturbation | Route A Raw Mean Tau | Route A Raw Min Tau | "
            "M2_v1 (db=0.3) Mean Tau | M2_v1 Min Tau |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| `global_boot_m2_ens5_mean` | {_opt(boot_r.get('mean_tau'))} | "
            f"{_opt(boot_r.get('min_tau'))} | {_opt(boot_v.get('mean_tau'))} | "
            f"{_opt(boot_v.get('min_tau'))} |",
            f"| `global_pit_shift_m2_ens_mean` | {_opt(pit_r.get('mean_tau'))} | "
            f"{_opt(pit_r.get('min_tau'))} | {_opt(pit_v.get('mean_tau'))} | "
            f"{_opt(pit_v.get('min_tau'))} |",
            "",
            f"### {fold} Event-Level Recommendations",
            "",
            "| Event | Stratum | Actual Stops | Actual L1 Med | Raw Route A (`mean`) | "
            "M2_v1 db=0.3 (`mean`) | M2 emp+PAVA (`mean`) | H4 Boot (Raw/v1) | H4 Pit (Raw/v1) |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for row in review["fold_events"]:
        ar = row["arms"][f"{RAW_ROUTE_A_ARM}_mean"]
        av1 = row["arms"][f"{M2_V1_GLOBAL_ARM}_mean"]
        apv = row["arms"][f"{M2_PAVA}_mean"]
        h4r_b = row["h4"].get("route_a_raw::global_boot_m2_ens5_mean")
        h4v_b = row["h4"].get("m2_v1_db_0.3::global_boot_m2_ens5_mean")
        h4r_p = row["h4"].get("route_a_raw::global_pit_shift_m2_ens_mean")
        h4v_p = row["h4"].get("m2_v1_db_0.3::global_pit_shift_m2_ens_mean")
        st_short = "primary" if row["stratum"] == PRIMARY else "secondary"
        lines.append(
            f"| {row['event_id']} | {st_short} | {row['modal_clean_stops']} | "
            f"{row['actual_first_stop_median']} | `{ar['strategy_id']}` | `{av1['strategy_id']}` | "
            f"`{apv['strategy_id']}` | {_opt(h4r_b, 3)} / {_opt(h4v_b, 3)} | "
            f"{_opt(h4r_p, 3)} / {_opt(h4v_p, 3)} |"
        )
    lines.append("")
    return "\n".join(lines)
