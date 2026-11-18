"""Sealed saved-forecast handoff and hosted CPU execution. No model code is invoked."""

from __future__ import annotations

import inspect
import json
import platform
import shutil
import tempfile
import traceback
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path
from textwrap import dedent

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.cloud.checkpoint_diagnostics import bounded_worker
from apexpinn.cloud.runtime import require_kaggle_environment
from apexpinn.cloud.transfer import pack, safe_name, unpack

METHOD = "configs/h2_f1_uncertainty_v1.yaml"
METHOD_ID = "apexpinn.h2_f1_saved_uncertainty/v1"
KIND = "h2-f1-saved-uncertainty-input"
RESULT_KIND = "h2-f1-saved-uncertainty-result"
ARCHIVE = "h2_f1_uncertainty_v1_inputs.zip"
SOURCES = (
    "src/apexpinn/__init__.py",
    "src/apexpinn/cloud/__init__.py",
    "src/apexpinn/eval/__init__.py",
    "src/apexpinn/cloud/artifacts.py",
    "src/apexpinn/cloud/transfer.py",
    "src/apexpinn/cloud/runtime.py",
    "src/apexpinn/cloud/kaggle_inputs.py",
    "src/apexpinn/cloud/checkpoint_diagnostics.py",
    "src/apexpinn/cloud/forecast_uncertainty.py",
    "src/apexpinn/eval/circuit_validation_report.py",
    "src/apexpinn/eval/forecast_uncertainty.py",
    "scripts/forecast_uncertainty.py",
)
PARENT = "data/kaggle_imports/h2_m1_f1_20261117_1be3a7c5fb91/payload/run/jobs/M1_F1_mid"
BASELINES = "data/colab_imports/h2_f1_evidence_20261117"
PILOT = "data/reviews/h2_f1_pilot_20261117_v1/review.json"
AUDIT = "data/reviews/h2_baseline_checkpoint_audit_20261117_v1/review.json"
DECISION = "data/reviews/post_m1_diagnostic_decision_20261118_v1/review.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_method(method: dict) -> None:
    b, r = method["bootstrap"], method["runtime"]
    semantic = {
        "statistic": "log(OOD_RMSE/ID_RMSE)_M1 - log(OOD_RMSE/ID_RMSE)_baseline",
        "resampling": "global original event then stint; shared across models/roles/fold copies",
        "undefined_replicates": "retain_null_no_redraw; any_undefined_means_INCOMPLETE_no_CI",
        "interval_scope": "per_comparison_not_simultaneous_conditional_fixed_ensembles_F1",
    }
    if any(b.get(k) != v for k, v in semantic.items()) or method["budget"]["production_resamples"] != 2000:
        raise ValueError("statistic or resampling policy differs from declared v1")
    if (
        method["method_id"] != METHOD_ID
        or method["models"] != ["M1", "B1", "B3"]
        or method["folds"] != ["F1"]
        or method["phi"] != 0.06
        or method["horizons"] != [1, 3, 5, 10]
        or method["primary_horizon"] != 5
        or (b["resamples"], b["seed"], b["preflight_resamples"], b["checkpoint_every"]) != (2000, 0, 100, 50)
        or b["ci_quantiles"] != [0.025, 0.975]
        or not b["preflight_included_in_full_budget"]
        or any(
            method["budget"][k] != 0
            for k in (
                "new_model_fits",
                "new_model_predictions",
                "new_noise_calibration",
                "new_optimizer_updates",
            )
        )
        or (r["python"], r["numpy"], r["preflight_timeout_s"], r["full_timeout_s"])
        != ("3.12", "2.5.4", 120, 600)
        or r["GPU_required"]
        or not r["float64"]
    ):
        raise ValueError("saved F1 uncertainty scope differs from the declared v1")


def same_statistics(a, b, *, atol: float, rtol: float) -> bool:
    import numpy as np

    if isinstance(b, dict):
        return (
            isinstance(a, dict)
            and a.keys() == b.keys()
            and all(same_statistics(a[k], v, atol=atol, rtol=rtol) for k, v in b.items())
        )
    if isinstance(b, list):
        return (
            isinstance(a, list)
            and len(a) == len(b)
            and all(same_statistics(x, y, atol=atol, rtol=rtol) for x, y in zip(a, b, strict=True))
        )
    if isinstance(b, float):
        return bool(np.isclose(a, b, atol=atol, rtol=rtol))
    return a == b


def verify_workspace(workspace: Path) -> dict:
    """Verify immutable source, original jobs and matched point statistics. Never resample."""
    from apexpinn.eval.forecast_uncertainty import make_population

    seal = read(workspace / "execution_seal.json")
    if seal["schema"] != "apexpinn.h2_f1_uncertainty_seal/v1":
        raise ValueError("not a saved F1 uncertainty input")
    for name, sha in seal["files_sha256"].items():
        path = workspace / safe_name(name)
        if path.is_symlink() or not path.is_file() or digest(path) != sha:
            raise ValueError(f"sealed input changed: {name}")
    actual = {
        p.relative_to(workspace).as_posix()
        for folder in ("src", "scripts")
        for p in (workspace / folder).rglob("*.py")
    }
    if actual != set(SOURCES):
        raise ValueError("unexpected executable source in uncertainty workspace")
    method = read(workspace / "inputs/method.json")
    validate_method(method)
    if digest(workspace / METHOD) != seal["method_sha256"]:
        raise ValueError("analysis method changed")
    if (
        digest(workspace / "src/apexpinn/eval/circuit_validation_report.py")
        != method["parent"]["bootstrap_source_sha256"]
    ):
        raise ValueError("original bootstrap source changed")
    expected_proofs = {"review.json": "pilot_review_sha256", "baseline_audit.json": "baseline_audit_sha256"}
    for name, key in expected_proofs.items():
        if digest(workspace / "inputs" / name) != method["parent"][key]:
            raise ValueError("original mixed-platform proof changed")
    review = read(workspace / "inputs/review.json")
    audit = read(workspace / "inputs/baseline_audit.json")
    if audit["prior_review_sha256"] != method["parent"]["pilot_review_sha256"]:
        raise ValueError("baseline proof is not linked to this pilot")
    records, jobs = [], {}
    for model in method["models"]:
        folder = workspace / "inputs" / model
        if digest(folder / "job.json") != method["parent"]["job_sha256"][model]:
            raise ValueError("original job receipt changed")
        job = read(folder / "job.json")
        jobs[model] = job
        if job["model"] != model or job["fold"] != "F1" or len(job["final_fits"]) != 5:
            raise ValueError("original pilot job scope differs")
        if (
            job["run_identity"]["execution_id"]
            != review["execution_identities"][model if model == "M1" else "B1_B3"]
        ):
            raise ValueError("original platform identity differs")
        for role in ("id", "ood"):
            path = folder / f"{role}.jsonl"
            if digest(path) != job["files"][path.name]:
                raise ValueError("forecast file differs from original job")
            rows = [json.loads(line) for line in path.read_text().splitlines() if line]
            if len(rows) != job["role_counts"][role] or any(
                r["model"] != model
                or r["conditions"]["h2_role"] != role
                or r["instrument"]["model_hash"] != job["ensemble_sha256"]
                or r["instrument"]["h2_partition_sha256"] != job["partition_sha256"]
                for r in rows
            ):
                raise ValueError("forecast count/model/role/partition differs")
            records.extend(rows)
    signatures = ("h2_fit_stints_sha256", "h2_normalization_fit_rows_sha256", "h2_normalization")
    reference = jobs["M1"]["final_fits"][0]["fit"]["identity"]
    if any(
        any(f["fit"]["identity"][k] != reference[k] for k in signatures)
        for j in jobs.values()
        for f in j["final_fits"]
    ):
        raise ValueError("original final training populations differ")
    population = make_population(records)
    tol = method["integrity"]
    if not same_statistics(
        population["metrics"], review["metrics"], atol=tol["point_replay_atol"], rtol=tol["point_replay_rtol"]
    ):
        raise ValueError("point replay differs from the reviewed pilot")
    if len(records) != 55419 or len(population["contrasts"]) != 8:
        raise ValueError("frozen F1 cohort/contrast count differs")
    # Keep the verified original point summary stable across compatible CPU sessions.
    population["metrics"] = review["metrics"]
    population["contrasts"] = [c for c in review["metrics"]["contrasts"] if c["fold"] is None]
    return {
        "method": method,
        "population": population,
        "binding": {
            "method_id": METHOD_ID,
            "method_sha256": seal["method_sha256"],
            "seal_sha256": digest(workspace / "execution_seal.json"),
            "source_identities": review["execution_identities"],
            "point_metrics_sha256": identity(review["metrics"]),
        },
    }


def prepare(repository: Path, output: Path) -> dict:
    import yaml

    repository, output = repository.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    method = yaml.safe_load((repository / METHOD).read_text())
    validate_method(method)
    for name, key in [
        (PILOT, "pilot_review_sha256"),
        (AUDIT, "baseline_audit_sha256"),
        (DECISION, "decision_review_sha256"),
        ("configs/h2_f1_pilot_v1.yaml", "pilot_config_sha256"),
    ]:
        if digest(repository / name) != method["parent"][key]:
            raise ValueError("parent declaration/review changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "workspace"

        def copy(source: Path, name: str) -> None:
            if source.is_symlink() or not source.is_file():
                raise ValueError("ordinary source files required")
            target = stage / safe_name(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

        for name in (
            *SOURCES,
            METHOD,
            "README.md",
            "docs/forecast_uncertainty_v1.md",
            "docs/forecast_uncertainty_run.md",
        ):
            source = repository / name
            if name == "src/apexpinn/eval/circuit_validation_report.py":
                # Replay the exact bootstrap implementation pinned by the original declaration.
                source = (repository / PARENT).parents[1] / "source/src/apexpinn/eval/h2_report.py"
            copy(source, name)
        for model in method["models"]:
            folder = repository / (PARENT if model == "M1" else BASELINES)
            copy(folder / ("job.json" if model == "M1" else model + "_job.json"), f"inputs/{model}/job.json")
            for role in ("id", "ood"):
                copy(
                    folder / (role + ".jsonl" if model == "M1" else model + "_" + role + ".jsonl"),
                    f"inputs/{model}/{role}.jsonl",
                )
        copy(repository / PILOT, "inputs/review.json")
        copy(repository / AUDIT, "inputs/baseline_audit.json")
        write_json(stage / "inputs/method.json", method)
        (stage / "analysis-requirements.txt").write_text("numpy==" + method["runtime"]["numpy"] + "\n")
        files = {p.relative_to(stage).as_posix(): digest(p) for p in stage.rglob("*") if p.is_file()}
        write_json(
            stage / "execution_seal.json",
            {
                "schema": "apexpinn.h2_f1_uncertainty_seal/v1",
                "status": "PREPARED_NOT_RUN",
                "method_sha256": digest(repository / METHOD),
                "files_sha256": files,
                "source_model_operations": "none; saved-error arithmetic only",
            },
        )
        context = verify_workspace(stage)
        output.mkdir()
        archive = output / ARCHIVE
        pack(stage, [p for p in stage.rglob("*") if p.is_file()], archive, kind=KIND)
        restored = Path(temporary) / "verified"
        unpack(archive, restored, expected_sha256=digest(archive), kind=KIND)
        verify_workspace(restored)
        with zipfile.ZipFile(archive) as zipped:
            import hashlib

            manifest_sha = hashlib.sha256(zipped.read("bundle_manifest.json")).hexdigest()
        write_json(output / "h2_f1_uncertainty_v1_ready.ipynb", notebook(digest(archive), manifest_sha))
        result = {
            "status": "PREPARED_NOT_RUN",
            "archive": archive.name,
            "sha256": digest(archive),
            "bytes": archive.stat().st_size,
            "manifest_sha256": manifest_sha,
            "binding": context["binding"],
            "cohort_rows": 55419,
            "production_resampling": "NOT RUN",
            "new_model_fits": 0,
        }
        write_json(output / "preparation.json", result)
        return result


def require_cpu_runtime(method: dict) -> None:
    require_kaggle_environment()
    import numpy as np

    if platform.python_version_tuple()[:2] != ("3", "12") or np.__version__ != method["runtime"]["numpy"]:
        raise RuntimeError("use the declared Python 3.12 and NumPy CPU environment")


@contextmanager
def exclusive_output(output: Path):
    """POSIX controller lock; the kernel releases it on exit, including timeout/failure."""
    import fcntl

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(output.name + "_active.lock").open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another analysis owns this output; do not launch a duplicate") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def outside_inputs(workspace: Path, output: Path) -> None:
    if output.is_relative_to(workspace) or workspace.is_relative_to(output):
        raise ValueError("output must be outside the immutable input workspace")


def run(workspace: Path, output: Path, phase: str, *, allow_full: bool = False) -> dict:
    require_kaggle_environment()
    workspace, output = workspace.resolve(), output.resolve()
    outside_inputs(workspace, output)
    with exclusive_output(output):
        return _run_locked(workspace, output, phase, allow_full=allow_full)


def _run_locked(workspace: Path, output: Path, phase: str, *, allow_full: bool) -> dict:
    from apexpinn.eval.forecast_uncertainty import render_report, verify_numerical

    context = verify_workspace(workspace)
    if phase == "full":
        if not allow_full or not (output / "preflight.json").exists():
            raise ValueError("first run PHASE='preflight'; after completion select full and ALLOW_FULL=True")
        verify_numerical(output, "preflight.json")
    if phase in ("preflight", "full"):
        status = bounded_worker(
            [
                str(workspace / ".venv/bin/python"),
                "scripts/forecast_uncertainty.py",
                "worker",
                "--root",
                str(workspace),
                "--out",
                str(output),
                "--phase",
                phase,
            ],
            workspace,
            output,
            context["method"]["runtime"][phase + "_timeout_s"],
        )
    elif phase in ("report", "export"):
        status = {"status": phase.upper() + "_ONLY"}
    else:
        raise ValueError("unsupported uncertainty phase")
    if not output.exists():
        raise RuntimeError("no committed output yet; inspect sibling process logs")
    numerical_status, interval_status, report_status = "PARTIAL", "NOT ESTABLISHED", "NOT_RENDERED"
    for name in ("evaluation.json", "preflight.json"):
        if (output / name).exists():
            try:
                result = verify_numerical(output, name)
                numerical_status, interval_status = result["status"], result["interval_status"]
            except (OSError, ValueError, KeyError):
                numerical_status = "NUMERICAL_RECEIPT_INVALID"
            if phase != "export":
                try:
                    render_report(output)
                    report_status = "COMPLETE"
                except Exception:
                    report_status = "FAILED_NUMBERS_PRESERVED"
                    write_json(
                        output / ("report_failure_" + uuid.uuid4().hex + ".json"),
                        {"status": "REPORT_FAILED_NUMBERS_PRESERVED", "traceback": traceback.format_exc()},
                    )
            break
    archive = output.parent / "exports" / (output.name + "_" + uuid.uuid4().hex[:12] + ".zip")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        shutil.copytree(output, stage / "analysis")
        logs = output.parent / (output.name + "_logs")
        if logs.exists():
            shutil.copytree(logs, stage / "logs")
        pack(stage, [p for p in stage.rglob("*") if p.is_file()], archive, kind=RESULT_KIND)
    result = {
        "schema": "apexpinn.h2_f1_uncertainty_export/v1",
        "archive": str(archive),
        "sha256": digest(archive),
        "bytes": archive.stat().st_size,
        "process": status,
        "numerical_status": numerical_status,
        "interval_status": interval_status,
        "report_status": report_status,
    }
    write_json(archive.with_suffix(".summary.json"), result)
    return result


def restore(workspace: Path, output: Path, archive: Path, sha256: str) -> None:
    require_kaggle_environment()
    workspace, output = workspace.resolve(), output.resolve()
    outside_inputs(workspace, output)
    with exclusive_output(output):
        if output.exists():
            raise FileExistsError("restore requires a new output directory")
        context = verify_workspace(workspace)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            root = Path(temporary) / "restored"
            unpack(archive, root, expected_sha256=sha256, kind=RESULT_KIND)
            if read(root / "analysis/declaration.json") != context["binding"]:
                raise ValueError("resume binding differs from this sealed uncertainty analysis")
            from apexpinn.eval.forecast_uncertainty import load_state, verify_numerical

            load_state(root / "analysis", context["binding"])
            for name in ("preflight.json", "evaluation.json"):
                if (root / "analysis" / name).exists():
                    verify_numerical(root / "analysis", name)
            shutil.copytree(root / "analysis", output)
            if (root / "logs").exists():
                logs = output.parent / (output.name + "_logs")
                if logs.exists():
                    logs = logs / ("restored_" + uuid.uuid4().hex)
                shutil.copytree(root / "logs", logs)


def notebook(archive_sha: str = "PREPARE_FIRST", manifest_sha: str = "PREPARE_FIRST") -> dict:
    from apexpinn.cloud.kaggle_inputs import stage_inputs

    cells = []

    def cell(kind, source):
        item = {
            "cell_type": kind,
            "id": f"cell_{len(cells):02d}",
            "metadata": {},
            "source": dedent(source).strip() + "\n",
        }
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell(
        "markdown",
        """
    # F1 saved-forecast uncertainty, no training
    Prepared, NOT RUN. Select Kaggle accelerator **None**, Internet ON. No GPU is needed.
    Attach the private input ZIP/dataset. Default preflight computes the first 100 of 2,000
    resamples, not preliminary confidence intervals. After reviewing it, set PHASE='full' and
    ALLOW_FULL=True in the settings cell, rerun that cell and the run cell. Full continues the same RNG.
    Original models, forecasts and prediction bands remain unchanged. This does not close G2/P2.
    """,
    )
    cell(
        "code",
        """
    import os, sys, subprocess, shutil
    from pathlib import Path
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['APEXPINN_REMOTE_RUNTIME'] = 'kaggle'
    PHASE = 'preflight'  # later full, report, export
    ALLOW_FULL = False
    RESUME_ARCHIVE = ''
    RESUME_SHA256 = ''
    WORKSPACE = Path('/kaggle/working/h2_f1_uncertainty_workspace_v1')
    OUTPUT = Path('/kaggle/working/h2_f1_uncertainty_v1_run01')
    """,
    )
    cell(
        "code",
        "import hashlib, json, stat, tempfile, zipfile\nfrom pathlib import PurePosixPath\n"
        + inspect.getsource(stage_inputs)
        + f"\nWORKSPACE = stage_inputs(Path('/kaggle/input'), WORKSPACE, "
        f"archive_name='{ARCHIVE}', archive_sha256='{archive_sha}', manifest_sha256='{manifest_sha}', "
        f"kind='{KIND}')\n",
    )
    cell(
        "code",
        """
    sys.path.insert(0, str(WORKSPACE / 'src'))
    os.environ['PYTHONPATH'] = str(WORKSPACE / 'src')
    from apexpinn.cloud.runtime import require_kaggle_environment
    require_kaggle_environment()
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'uv==0.12.1'], check=True)
    UV = shutil.which('uv')
    assert UV, 'uv executable missing'
    PYTHON = WORKSPACE / '.venv/bin/python'
    if not PYTHON.exists():
        subprocess.run([UV, 'venv', '--python', '3.12', str(WORKSPACE / '.venv')], check=True)
    subprocess.run([UV, 'pip', 'install', '--python', str(PYTHON),
                    '-r', str(WORKSPACE / 'analysis-requirements.txt')], check=True)
    """,
    )
    cell(
        "code",
        """
    if RESUME_ARCHIVE:
        if not RESUME_SHA256 or OUTPUT.exists():
            raise ValueError('Provide the exact SHA-256 and restore only into a new output')
        subprocess.run([str(PYTHON), 'scripts/forecast_uncertainty.py', 'restore', '--root', str(WORKSPACE),
            '--out', str(OUTPUT), '--archive', RESUME_ARCHIVE, '--sha256', RESUME_SHA256],
            cwd=WORKSPACE, check=True)
    """,
    )
    cell(
        "markdown",
        """
    ## Run the selected phase
    Checkpoint/RNG state persists every 50 replicates. Preflight cap is 120 seconds; full cap is
    600 seconds after environment setup. These are stop budgets, not timing estimates.
    A 30-second heartbeat reports controller liveness only; completed counts show committed work.
    Any undefined replicate is retained; a completed run can honestly report INCOMPLETE_REPLICATES.
    """,
    )
    cell(
        "code",
        """
    if PHASE == 'full' and (not ALLOW_FULL or not (OUTPUT / 'preflight.json').exists()):
        raise ValueError("Run PHASE='preflight' first; after it completes, select full and ALLOW_FULL=True")
    command = [str(PYTHON), 'scripts/forecast_uncertainty.py', 'run', '--root', str(WORKSPACE),
               '--out', str(OUTPUT), '--phase', PHASE]
    if ALLOW_FULL:
        command += ['--allow-full']
    subprocess.run(command, cwd=WORKSPACE, check=True)
    """,
    )
    cell(
        "markdown",
        """
    ## Save and download
    Report and ZIP/receipt/summary export are automatic. Use report to rebuild saved numerical
    output or export to repackage without resampling. Verify the saved version's Outputs tab
    and download all three export files before replacing a session. /kaggle/working alone is not
    an external backup. A fresh session requires the explicitly selected prior result ZIP/SHA.
    No models or original Gold data are included or loaded by this notebook.
    """,
    )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells,
    }
