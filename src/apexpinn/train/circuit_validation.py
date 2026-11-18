"""Run sealed circuit-validation studies and inspect proposed studies without fitting."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import yaml

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.data.circuit_partition import METHOD_ID, PARTITION_COLUMNS, make_partition, prepare_fit
from apexpinn.eval.circuit_evaluation import evaluate_role, prepare_role
from apexpinn.train.cloud_checkpoint import CheckpointError


def read_spec(path: Path, *, repository: Path | None = None) -> dict:
    repository = Path.cwd() if repository is None else repository
    method = yaml.safe_load(path.read_text())
    fixed = {
        "method_id": METHOD_ID,
        "python": "3.12",
        "float64": True,
        "seed": 0,
        "ensemble_members": 5,
        "tuning_trials": 20,
        "checkpoint_every": 100,
        "phi_label": "mid",
        "horizons": [1, 3, 5, 10],
        "primary_horizon": 5,
        "primary_models": ["M1", "B1", "B3"],
        "split": "event_compound_whole_stint_sha256_seed0_floor_n_over_5",
        "inner_split": "cyclic_next_group_excluding_reserved_ID",
        "anchor": "original_all_visible_history_mean",
        "bootstrap_resamples": 2000,
        "bootstrap_seed": 0,
        "G2_acceptance": False,
        "P2_decision": False,
    }
    if any(method.get(k) != v for k, v in fixed.items()):
        raise ValueError("changed validation settings require a separate method version")
    kaggle = method.get("execution_id") == "apexpinn.h2_m1_f1_kaggle/v1"
    location = "user_launched_hosted_kaggle_single_T4" if kaggle else "user_launched_hosted_colab_L4"
    if method.get("training_location") != location:
        raise ValueError("circuit validation execution platform differs from its declaration")
    if method.get("status") not in ("proposal_not_sealed", "declared_before_h2_execution"):
        raise ValueError("unsupported circuit validation method status")
    if method["status"] == "proposal_not_sealed":
        scope = {
            "models": ["M1", "M2", "B1", "B3"],
            "secondary_models": ["M2"],
            "folds": [f"F{i}" for i in range(1, 7)],
        }
    else:
        scope = {
            "execution_id": "apexpinn.h2_f1_pilot/v1",
            "scope": "engineering_pilot_not_full_H2",
            "models": ["M1", "B1", "B3"],
            "secondary_models": [],
            "folds": ["F1"],
            "fit_budget": {"M1": 30, "B1": 25, "B3": 25, "total": 80},
            "B1_interruption_policy": "stop_preserve_require_separate_recovery",
            "preflight": "metadata_and_hardware_only_no_fits",
            "trial_preflight": "at_most_one_pending_tuning_slot_already_inside_budget_no_final_fits",
            "baseline_persistence_checks": "roundtrip_same_fit_state_no_extra_optimizer_updates",
        }
        if digest(repository / method["parent_proposal"]) != method["parent_proposal_sha256"]:
            raise ValueError("circuit validation parent proposal changed")
        if kaggle:
            scope.update(
                execution_id="apexpinn.h2_m1_f1_kaggle/v1",
                scope="engineering_pilot_remaining_M1_not_full_H2",
                models=["M1"],
                fit_budget={"M1": 30, "total": 30},
            )
            if digest(repository / method["parent_pilot"]) != method["parent_pilot_sha256"]:
                raise ValueError("circuit validation parent Colab pilot changed")
    if any(method.get(k) != v for k, v in scope.items()):
        raise ValueError("validation scope or interruption policy differs from the approved version")
    if digest(repository / method["base_training_method"]) != method["base_method_sha256"]:
        raise ValueError("circuit validation base training declaration changed")
    return method


def remote_guard() -> None:
    import jax

    from apexpinn.train.cloud_checkpoint import require_remote_gpu

    if os.environ.get("APEXPINN_REMOTE_RUNTIME") not in ("colab", "kaggle"):
        raise RuntimeError("circuit validation supports only the declared hosted Colab or Kaggle runtime")
    require_remote_gpu()
    gpu = "T4" if os.environ["APEXPINN_REMOTE_RUNTIME"] == "kaggle" else "L4"
    if (
        platform.python_version_tuple()[:2] != ("3", "12")
        or len(jax.devices()) != 1
        or gpu not in jax.devices()[0].device_kind
    ):
        raise RuntimeError(f"H2 requires its hosted runtime, Python 3.12, one {gpu} and float64")


def bind_execution(root: Path, run_id: dict, method: dict, partition: dict) -> None:
    path = root / "declaration.json"
    expected = {
        "schema": "apexpinn.h2_execution/v1",
        "identity": run_id,
        "method": method,
        "partition": partition,
    }
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError("execution identity changed; preserve results and use a new output")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("nonempty circuit validation output has no compatible declaration identity")
        write_json(path, expected)


def _fit_model(base, name, parameters, seed, population, folder, run_id):
    from apexpinn.data.guards import batch_from_gold
    from apexpinn.train.circuit_baselines import fit_baseline
    from apexpinn.train.physics_study import fit_once

    batch = batch_from_gold(population.training_frame(), population.normalization)
    stamp = {
        **run_id,
        "h2_fit_stage": population.stage,
        "h2_partition_sha256": population.partition_sha256,
        "h2_fit_stints_sha256": identity(population.fit_stints),
        "h2_normalization_fit_rows_sha256": population.fit_rows_sha256,
        "h2_normalization": json.loads(json.dumps(asdict(population.normalization))),
    }
    if name in ("M1", "M2"):
        return fit_once(base, name, parameters, "main", seed, batch, folder, stamp)
    return fit_baseline(
        name, parameters, seed, batch, folder, stamp, checkpoint_every=base["checkpoint_every"]
    )


def _forecaster(name, model):
    if name in ("M1", "M2"):
        from apexpinn.models.ensemble import PhysicsMember

        return PhysicsMember(model)
    return model


def _fit_receipt(folder: Path) -> dict:
    fit = json.loads((folder / "fit.json").read_text())
    model_file = "model.txt" if (folder / "model.txt").exists() else "model.eqx"
    if fit.get("status") != "finished" or digest(folder / model_file) != fit["model_sha256"]:
        raise CheckpointError("circuit validation completed fit payload changed")
    return fit


def _trial_score(records) -> float:
    from apexpinn.eval.metrics import rmse

    return rmse([r.y_true for r in records], [r.y_pred for r in records])


def run_model(
    frame,
    decisions,
    partition,
    base: dict,
    root: Path,
    run_id: dict,
    name: str,
    fold: str,
    *,
    max_trials_this_call: int | None = None,
) -> dict:
    """One fixed-budget model/fold job. Tests replace the complete fit and forecast boundaries."""
    if max_trials_this_call is not None and (
        isinstance(max_trials_this_call, bool)
        or not isinstance(max_trials_this_call, int)
        or max_trials_this_call < 1
    ):
        raise ValueError("trial limit must be a positive integer")
    remote_guard()
    from apexpinn.models.baselines import BaselineEnsemble
    from apexpinn.models.ensemble import PhysicsEnsemble
    from apexpinn.train.baseline_study import candidate_configs
    from apexpinn.train.physics_study import configurations, save_jsonl

    job = root / "jobs" / f"{name}_{fold}_mid"
    result_path = job / "job.json"
    stamp = {**run_id, "h2_model": name, "h2_outer_fold": fold}
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result.get("run_identity") != run_id or result.get("model") != name or result.get("fold") != fold:
            raise CheckpointError("circuit validation completed job identity changed")
        for filename, sha in result["files"].items():
            if digest(job / filename) != sha:
                raise CheckpointError("circuit validation completed job file changed")
        return result
    inner = prepare_fit(frame, decisions, partition, fold, "inner_fit")
    inner_plan = prepare_role(inner, decisions, partition, fold, "inner_validation", name, horizons=(5,))
    candidates = configurations(base, name) if name in ("M1", "M2") else list(candidate_configs(name))
    if len(candidates) != 20:
        raise ValueError("circuit validation requires exactly twenty unique trial slots")
    f_index = list(decisions.folds).index(fold)
    model_index = {"B1": 1, "B3": 3}.get(name, 1)
    seed_base = base["seed"] + 10000 * f_index + 100 * model_index
    trials, processed = [], 0

    def paused(status):
        result = {
            "schema": "apexpinn.h2_trial_progress/v1",
            "status": status,
            "model": name,
            "fold": fold,
            "run_identity": run_id,
            "attempted_trials": len(trials),
            "completed_trials": len(trials),
            "finished_trials": sum(r["status"] == "finished" for r in trials),
            "failed_trials": sum(r["status"] == "failed" for r in trials),
            "completed_final_fits": 0,
            "processed_slots_this_call": processed,
        }
        write_json(job / "progress.json", result)
        return result

    for trial, parameters in enumerate(candidates):
        path, fit_folder = (
            job / "trials" / f"trial_{trial:02d}.json",
            job / "trial_fits" / f"trial_{trial:02d}",
        )
        trial_identity = {**stamp, "trial": trial, "parameters": parameters, "seed": seed_base + trial}
        if path.exists():
            previous = json.loads(path.read_text())
            if previous.get("identity") != trial_identity:
                raise CheckpointError("circuit validation trial identity changed")
            if previous["status"] in ("finished", "failed"):
                if previous["status"] == "finished":
                    _fit_receipt(fit_folder)
                    if digest(fit_folder / "fit.json") != previous["fit_sha256"]:
                        raise CheckpointError("circuit validation completed trial record changed")
                trials.append(previous)
                continue
        if max_trials_this_call is not None and processed >= max_trials_this_call:
            return paused("PARTIAL_TUNING")
        processed += 1
        record = {"identity": trial_identity, "status": "running"}
        write_json(path, record)
        started = time.perf_counter()
        try:
            fitted, fit = _fit_model(base, name, parameters, seed_base + trial, inner, fit_folder, stamp)
            predictions, _ = evaluate_role(
                _forecaster(name, fitted), inner_plan, fit_folder / "forecast_cache"
            )
            record.update(
                status="finished",
                rmse_s=_trial_score(predictions),
                fit_sha256=digest(fit_folder / "fit.json"),
                fit_recorded_s=fit["elapsed_s"],
            )
        except (CheckpointError, OSError, KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        record.update(
            elapsed_s=time.perf_counter() - started,
            interruption_overhead="Unknown if an uncheckpointed segment was lost",
        )
        write_json(path, record)
        trials.append(record)
        paused("TUNING_RUNNING")
        print(
            json.dumps({"model": name, "fold": fold, "trial": trial, "status": record["status"]}), flush=True
        )
    if max_trials_this_call is not None:
        return paused(
            "TUNING_COMPLETE_FINAL_FITS_PENDING"
            if any(r["status"] == "finished" for r in trials)
            else "TUNING_FAILED_NO_SUCCESSFUL_CANDIDATES"
        )
    successful = [r for r in trials if r["status"] == "finished"]
    if not successful:
        raise RuntimeError("all twenty circuit validation trial slots failed; no additional search permitted")
    chosen = min(successful, key=lambda r: (r["rmse_s"], r["identity"]["trial"]))["identity"]["parameters"]
    write_json(
        job / "selection.json",
        {"parameters": chosen, "rule": "inner h5 RMSE; trial-index tie-break", "run_identity": stamp},
    )
    final = prepare_fit(frame, decisions, partition, fold, "final_fit")
    for tag, population in (("inner", inner), ("final", final)):
        write_json(
            job / f"{tag}_normalization.json",
            {
                "normalization": asdict(population.normalization),
                "fit_stints": population.fit_stints,
                "fit_rows": population.fit_rows,
                "fit_rows_sha256": population.fit_rows_sha256,
            },
        )
    members, scales, finals = [], [], []
    final_seed_base = 1_000_000 + (seed_base if name in ("M1", "M2") else 1000 * f_index + 100 * model_index)
    for member in range(5):
        seed = final_seed_base + member
        noise = None
        if name in ("M1", "M2"):
            folder = job / "scale_fits" / f"member_{member}"
            fitted, fit = _fit_model(base, name, chosen, seed, inner, folder, stamp)
            predictions, _ = evaluate_role(_forecaster(name, fitted), inner_plan, folder / "forecast_cache")
            noise = max(_trial_score(predictions), 1e-6)
            scales.append({"member": member, "seed": seed, "noise_s": noise, "fit": fit})
        folder = job / "final_fits" / f"member_{member}"
        fitted, fit = _fit_model(base, name, chosen, seed, final, folder, stamp)
        if noise is not None:
            import equinox as eqx
            import jax.numpy as jnp

            fitted = eqx.tree_at(lambda m: m.noise_s, fitted, jnp.asarray(noise))
        members.append(_forecaster(name, fitted))
        finals.append({"member": member, "seed": seed, "fit": fit, "used_noise_s": float(fitted.noise_s)})
        write_json(
            job / "progress.json",
            {
                "model": name,
                "status": "FITTING_FINAL_MEMBERS",
                "fold": fold,
                "completed_trials": 20,
                "completed_scale_fits": len(scales),
                "completed_final_fits": len(finals),
            },
        )
    if name in ("M1", "M2") and len({m.state_digest() for m in members}) != 5:
        raise ValueError("circuit validation physics ensemble members are not distinct")
    ensemble = PhysicsEnsemble(tuple(members)) if name in ("M1", "M2") else BaselineEnsemble(tuple(members))
    ensemble_sha = ensemble.state_digest()
    role_counts = {}
    for role in ("id", "ood"):
        plan = prepare_role(final, decisions, partition, fold, role, name)
        records, audit = evaluate_role(ensemble, plan, job / "forecast_cache" / role)
        save_jsonl(job / f"{role}.jsonl", records)
        save_jsonl(job / f"{role}_audit.jsonl", audit)
        role_counts[role] = len(records)
    if ensemble.state_digest() != ensemble_sha:
        raise ValueError("ID/OOD did not use the same unchanged ensemble")
    write_json(
        job / "progress.json",
        {
            "status": "JOB_COMPLETE",
            "model": name,
            "fold": fold,
            "completed_trials": 20,
            "completed_scale_fits": len(scales),
            "completed_final_fits": len(finals),
        },
    )
    result = {
        "schema": "apexpinn.h2_job/v1",
        "run_identity": run_id,
        "model": name,
        "fold": fold,
        "phi": float(frame.phi.iloc[0]),
        "ensemble_sha256": ensemble_sha,
        "role_counts": role_counts,
        "trials": trials,
        "scale_fits": scales,
        "final_fits": finals,
        "partition_sha256": identity(partition),
        "original_T13_cell": False,
        "files": {
            p.relative_to(job).as_posix(): digest(p)
            for p in job.rglob("*")
            if p.is_file() and p.name != "job.json"
        },
    }
    write_json(result_path, result)
    return result


def execute(
    method_path: Path,
    config: Path,
    gold_root: Path,
    root: Path,
    name: str,
    fold: str,
    seal_path: Path | None,
    *,
    preflight: bool = False,
    max_trials_this_call: int | None = None,
) -> dict:
    method = read_spec(method_path)
    if method["status"] != "declared_before_h2_execution" or seal_path is None:
        raise ValueError("declare and seal the validation proposal before execution")
    if name not in method["models"] or fold not in method["folds"]:
        raise ValueError("circuit validation job is outside the declared scope")
    expected_runtime = "kaggle" if method["execution_id"] == "apexpinn.h2_m1_f1_kaggle/v1" else "colab"
    if os.environ.get("APEXPINN_REMOTE_RUNTIME") != expected_runtime:
        raise ValueError("circuit validation runtime differs from the sealed platform declaration")
    remote_guard()
    import jax
    import pandas as pd

    from apexpinn.contracts import load_decisions
    from apexpinn.train.physics_study import read_method

    decisions = load_decisions(config)
    base = read_method(Path(method["base_training_method"]))
    data_acceptance_path, baseline_acceptance_path = (
        Path("experiments/g0_development_20261103/acceptance.json"),
        Path("experiments/g1_real_20261103/acceptance.json"),
    )
    data_acceptance, baseline_acceptance = (
        json.loads(data_acceptance_path.read_text()),
        json.loads(baseline_acceptance_path.read_text()),
    )
    manifest = gold_root / "phi_mid/manifest.json"
    payload = manifest.parent / "F1/laps.parquet"
    if (
        decisions.status != "frozen"
        or baseline_acceptance["conditions"]["G1"] != "PASS"
        or digest(config) != data_acceptance["instrument"]["current_config_sha256"]
    ):
        raise ValueError("circuit validation requires accepted frozen G0/G1/config")
    if digest(manifest) != data_acceptance["phi"]["mid"]["gold_manifest_sha256"]:
        raise ValueError("circuit validation Gold manifest differs from G0")
    if digest(payload) != json.loads(manifest.read_text())["folds"]["F1"]["files"]["laps.parquet"]["sha256"]:
        raise ValueError("circuit validation Gold carrier changed")
    if (
        digest(Path("experiments/g1_real_20261103/review.json"))
        != baseline_acceptance["instrument"]["review_sha256"]
    ):
        raise ValueError("circuit validation G1 review identity differs")
    prerequisites = (Path("reports/s1_identifiability.md"), Path("experiments/pivots.md"))
    if (
        any(not p.is_file() for p in prerequisites)
        or "## P1 (status: decided, R2)" not in prerequisites[1].read_text()
    ):
        raise ValueError("circuit validation requires the existing S1 report and user P1=R2 decision")
    frame = pd.read_parquet(payload, columns=list(PARTITION_COLUMNS) if preflight else None)
    partition = make_partition(frame, decisions)
    from apexpinn.cloud.circuit_pilot_handoff import seal_identity

    expected = seal_identity(Path.cwd(), method_path, method, config, payload, partition)
    sources = expected["source_sha256"]
    if json.loads(seal_path.read_text()) != expected:
        raise ValueError("circuit validation seal/source/data/role identity differs")
    run_id = {
        **expected,
        "seal_sha256": digest(seal_path),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ("jax", "jaxlib", "equinox", "optax", "diffrax", "numpy", "pandas", "lightgbm")
        },
        "devices": [str(d) + ":" + d.device_kind for d in jax.devices()],
    }
    bind_execution(root, run_id, method, partition)
    snapshot_files = [
        *sources,
        str(method_path),
        str(config),
        method["base_training_method"],
        "pyproject.toml",
        "uv.lock",
    ]
    for filename in snapshot_files:
        source = Path(filename)
        relative = source.resolve().relative_to(Path.cwd().resolve())
        destination = root / "source" / relative
        if destination.exists() and digest(destination) != digest(source):
            raise CheckpointError("circuit validation archived source changed")
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
    if preflight:
        result = {
            "schema": "apexpinn.h2_remote_preflight/v1",
            "status": "PREFLIGHT_ONLY_NO_FITS",
            "run_identity": run_id,
            "partition_sha256": identity(partition),
            "scope": expected["execution_scope"],
            "model_fits_started": 0,
            "normalization_estimation": "NOT RUN",
            "baseline_parity": "Pending within budgeted fits",
        }
        write_json(root / "preflight.json", result)
        return result
    return run_model(
        frame, decisions, partition, base, root, run_id, name, fold, max_trials_this_call=max_trials_this_call
    )
