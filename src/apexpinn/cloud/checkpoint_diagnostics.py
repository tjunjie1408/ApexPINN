"""Verify the inputs and run frozen-checkpoint diagnostics."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from textwrap import dedent

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.cloud.transfer import pack, safe_name, unpack

METHOD_PATH = "configs/h2_m1_diagnostic_v1.yaml"
SELECTION_PATH = "inputs/selection.json"
KIND = "h2-m1-frozen-diagnostic-input"
ARCHIVE = "h2_m1_diagnostic_v1_inputs.zip"
PARENT = "data/kaggle_imports/h2_m1_f1_20261117_1be3a7c5fb91/payload/run"
DESIGN = "data/reviews/h2_m1_diagnostic_design_20261117_v1"
NEW_SOURCES = (
    "src/apexpinn/eval/checkpoint_diagnostics.py",
    "src/apexpinn/eval/checkpoint_replay.py",
    "src/apexpinn/cloud/checkpoint_diagnostics.py",
    "scripts/checkpoint_diagnostics.py",
)


def verify_workspace(workspace: Path) -> dict:
    import yaml

    from apexpinn.eval.checkpoint_diagnostics import METHOD, audit_trace, read

    seal = read(workspace / "execution_seal.json")
    for name, sha in seal["files_sha256"].items():
        path = workspace / safe_name(name)
        if path.is_symlink() or digest(path) != sha:
            raise ValueError(f"diagnostic sealed input changed: {name}")
    if "README.md" not in seal["files_sha256"]:
        raise ValueError("package build README is missing from the sealed carrier")
    actual_sources = {
        p.relative_to(workspace).as_posix()
        for folder in ("src", "scripts")
        for p in (workspace / folder).rglob("*.py")
    }
    expected_sources = {n for n in seal["files_sha256"] if n.startswith(("src/", "scripts/"))}
    if actual_sources != expected_sources:
        raise ValueError("unexpected diagnostic source payload")
    method = yaml.safe_load((workspace / METHOD_PATH).read_text())
    selection = read(workspace / SELECTION_PATH)
    parent = workspace / "inputs/parent"
    job = read(parent / "jobs/M1_F1_mid/job.json")
    declaration = read(parent / "declaration.json")
    if method["method_id"] != METHOD or seal["method_sha256"] != digest(workspace / METHOD_PATH):
        raise ValueError("diagnostic method identity differs")
    pins = method["parent"]
    if (
        digest(parent / "jobs/M1_F1_mid/job.json") != pins["job_sha256"]
        or digest(parent / "declaration.json") != pins["declaration_sha256"]
        or digest(workspace / SELECTION_PATH) != method["selection"]["sha256"]
        or digest(workspace / "inputs/laps.parquet") != declaration["identity"]["gold_sha256"]
        or job["run_identity"] != declaration["identity"]
        or identity(declaration["partition"]) != pins["partition_sha256"]
    ):
        raise ValueError("parent diagnostic provenance differs")
    original = declaration["identity"]
    for name, sha in {**original["source_sha256"], **original["dependencies_sha256"]}.items():
        if digest(workspace / safe_name(name)) != sha:
            raise ValueError(f"original source/dependency changed: {name}")
    for name, sha in {
        "configs/decisions_v1.yaml": original["config_sha256"],
        "configs/t13_cloud_v1.yaml": pins["base_training_method_sha256"],
    }.items():
        if digest(workspace / name) != sha:
            raise ValueError("original numerical declaration changed")
    traces = []
    if len(selection["frozen_members"]) != 10:
        raise ValueError("ten frozen checkpoints required")
    for member in selection["frozen_members"]:
        stage, index = member["stage"], member["member"]
        record = job[stage][index]
        for name, sha in member["files_sha256"].items():
            if job["files"].get(name) != sha or digest(parent / "jobs/M1_F1_mid" / safe_name(name)) != sha:
                raise ValueError("selected frozen checkpoint changed")
        if (
            record["seed"] != member["seed"]
            or record["fit"]["identity"]["batch_sha256"] != member["batch_sha256"]
        ):
            raise ValueError("selected frozen member identity differs")
        traces.append(
            {
                "stage": stage,
                "member": index,
                "rows": audit_trace(record["fit"], method),
                "normalizers": record["fit"]["trace"]["normalizers"],
            }
        )
    return {
        "method": method,
        "selection": selection,
        "job": job,
        "trace_audit": traces,
        "binding": {
            "method_id": METHOD,
            "seal_sha256": digest(workspace / "execution_seal.json"),
            "method_sha256": digest(workspace / METHOD_PATH),
            "selection_sha256": digest(workspace / SELECTION_PATH),
            "parent_job_sha256": pins["job_sha256"],
        },
    }


def prepare(root: Path, output: Path) -> dict:
    """Copy original source and explicitly selected artifacts; never load model payloads."""
    from apexpinn.eval.checkpoint_diagnostics import read

    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    parent = root / PARENT
    selection = read(root / DESIGN / "selection.json")
    ledger = read(root / DESIGN / "source_ledger.json")
    if digest(root / METHOD_PATH) != ledger["method_sha256"]:
        raise ValueError("frozen diagnostic design changed")
    for name, sha in ledger["protected_files_sha256"].items():
        source = parent / "source" / safe_name(name) if name.startswith("src/") else root / safe_name(name)
        if digest(source) != sha:
            raise ValueError(f"protected design input changed: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "workspace"
        stage.mkdir()

        def copy(source: Path, target: str) -> None:
            if source.is_symlink() or not source.is_file():
                raise ValueError("ordinary input files required")
            destination = stage / safe_name(target)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)

        for source in sorted((parent / "source").rglob("*")):
            if source.is_file():
                copy(source, source.relative_to(parent / "source").as_posix())
        copy(root / "README.md", "README.md")
        for name in NEW_SOURCES:
            if (stage / name).exists():
                raise ValueError("diagnostic adapter may not overwrite archived execution source")
            copy(root / name, name)
        copy(root / METHOD_PATH, METHOD_PATH)
        copy(root / DESIGN / "selection.json", SELECTION_PATH)
        copy(root / "docs/checkpoint_diagnostics_v1.md", "docs/checkpoint_diagnostics_v1.md")
        copy(root / "docs/checkpoint_diagnostics_run.md", "docs/checkpoint_diagnostics_run.md")
        copy(root / "data/gold_development_frozen_v1/phi_mid/F1/laps.parquet", "inputs/laps.parquet")
        names = {"declaration.json", "jobs/M1_F1_mid/job.json"}
        for member in selection["frozen_members"]:
            names.update("jobs/M1_F1_mid/" + n for n in member["files_sha256"])
        names.update(
            "jobs/M1_F1_mid/" + n
            for n in ("inner_normalization.json", "final_normalization.json", "id.jsonl", "ood.jsonl")
        )
        for name in sorted(names):
            copy(parent / name, "inputs/parent/" + name)
        files = {p.relative_to(stage).as_posix(): digest(p) for p in stage.rglob("*") if p.is_file()}
        seal = {
            "schema": "apexpinn.h2_m1_diagnostic_seal/v1",
            "status": "PREPARED_NOT_RUN",
            "method_sha256": digest(root / METHOD_PATH),
            "files_sha256": files,
            "user_launch_required": True,
            "training_authorized": False,
            "parent_transport_scope": "Pinned job/state/model/normalization/forecasts; no caches.",
        }
        write_json(stage / "execution_seal.json", seal)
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
        ready = notebook(digest(archive), manifest_sha)
        write_json(output / "h2_m1_diagnostic_v1_ready.ipynb", ready)
        result = {
            "schema": "apexpinn.h2_m1_diagnostic_preparation/v1",
            "status": "PREPARED_NOT_RUN",
            "archive": archive.name,
            "sha256": digest(archive),
            "bytes": archive.stat().st_size,
            "manifest_sha256": manifest_sha,
            "binding": context["binding"],
            "model_operations": "NOT RUN",
            "default_phase": "preflight",
        }
        write_json(output / "preparation.json", result)
        write_json(
            output / "trace_audit.json",
            {"binding": context["binding"], "checkpoints": context["trace_audit"]},
        )
        return result


def bounded_worker(command: list[str], workspace: Path, output: Path, seconds: int) -> dict:
    """Persist output; heartbeat belongs to this controller, not to a GPU progress claim."""
    attempt = output.parent / (output.name + "_logs") / uuid.uuid4().hex
    attempt.parent.mkdir(parents=True, exist_ok=True)
    status = {
        "status": "STARTING",
        "started_at": datetime.now(UTC).isoformat(),
        "limit_s": seconds,
        "command": command,
        "heartbeat_semantics": "controller_liveness_only",
    }
    write_json(attempt.with_suffix(".json"), status)
    started, heartbeat = time.monotonic(), time.monotonic()
    with attempt.with_suffix(".log").open("x", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                command,
                cwd=workspace,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PYTHONUNBUFFERED": "1", "APEXPINN_DIAGNOSTIC_CHILD": "1"},
            )
        except OSError as exc:
            status.update(
                status="START_FAILED",
                error=str(exc),
                returncode=None,
                ended_at=datetime.now(UTC).isoformat(),
                elapsed_s=time.monotonic() - started,
            )
            write_json(attempt.with_suffix(".json"), status)
            return status
        capture_errors = []

        def consume():
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
            except (OSError, ValueError) as exc:
                capture_errors.append(str(exc))

        reader = threading.Thread(target=consume, daemon=True)
        reader.start()
        try:
            while process.poll() is None:
                now = time.monotonic()
                if now - started >= seconds:
                    status["status"] = "TIMEOUT_PARTIAL"
                    break
                if now - heartbeat >= 30:
                    status.update(
                        status="RUNNING", heartbeat_at=datetime.now(UTC).isoformat(), elapsed_s=now - started
                    )
                    write_json(attempt.with_suffix(".json"), status)
                    print(
                        json.dumps(
                            {"controller_heartbeat": status["heartbeat_at"], "elapsed_s": now - started}
                        ),
                        flush=True,
                    )
                    heartbeat = now
                time.sleep(0.2)
        except KeyboardInterrupt:
            status["status"] = "INTERRUPTED_PARTIAL"
        except BaseException:
            status["status"] = "INTERRUPTED_PARTIAL"
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            reader.join(timeout=10)
            if reader.is_alive():
                capture_errors.append("child output stream did not close")
            process.stdout.close()
            status.update(
                returncode=process.returncode,
                ended_at=datetime.now(UTC).isoformat(),
                elapsed_s=time.monotonic() - started,
            )
            if status["status"] not in ("TIMEOUT_PARTIAL", "INTERRUPTED_PARTIAL"):
                status["status"] = "FINISHED" if process.returncode == 0 else "FAILED_PARTIAL"
            if capture_errors:
                status.update(status="LOG_CAPTURE_FAILED", errors=capture_errors)
            write_json(attempt.with_suffix(".json"), status)
    return status


def run(workspace: Path, output: Path, phase: str, *, allow_full: bool = False) -> dict:
    from apexpinn.cloud.runtime import require_kaggle_environment
    from apexpinn.eval.checkpoint_diagnostics import render_report

    require_kaggle_environment()
    workspace, output = workspace.resolve(), output.resolve()
    if output.is_relative_to(workspace) or workspace.is_relative_to(output):
        raise ValueError("outputs must be outside the immutable input workspace")
    context = verify_workspace(workspace)
    if phase == "full" and not allow_full:
        raise ValueError("review preflight, then explicitly allow the full diagnostic")
    if phase in ("preflight", "full"):
        seconds = context["method"]["runtime"][phase + "_process_timeout_s"]
        status = bounded_worker(
            [
                str(workspace / ".venv/bin/python"),
                "scripts/checkpoint_diagnostics.py",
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
            seconds,
        )
    elif phase == "report":
        status = {"status": "REPORT_ONLY"}
    elif phase == "export":
        status = {"status": "EXPORT_ONLY"}
    else:
        raise ValueError("unsupported diagnostic phase")
    if phase != "export" and ((output / "evaluation.json").exists() or (output / "preflight.json").exists()):
        try:
            render_report(output)
        except Exception:
            import traceback

            write_json(
                output / ("report_failure_" + uuid.uuid4().hex + ".json"),
                {"status": "REPORT_FAILED_NUMBERS_PRESERVED", "traceback": traceback.format_exc()},
            )
    if not output.exists():
        raise RuntimeError("No committed output yet; inspect persistent sibling process logs")
    exports = output.parent / "exports"
    archive = exports / (output.name + "_" + uuid.uuid4().hex[:12] + ".zip")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        shutil.copytree(output, stage / "diagnostic")
        logs = output.parent / (output.name + "_logs")
        if logs.exists():
            shutil.copytree(logs, stage / "logs")
        pack(stage, [p for p in stage.rglob("*") if p.is_file()], archive, kind="h2-m1-diagnostic-result")
    from apexpinn.eval.checkpoint_diagnostics import verify_numerical

    numerical_status = "PARTIAL"
    for name in ("evaluation.json", "preflight.json"):
        if (output / name).exists():
            try:
                numerical_status = verify_numerical(output, name)["status"]
            except (OSError, ValueError, KeyError):
                numerical_status = "NUMERICAL_RECEIPT_INVALID"
            break
    result = {
        "schema": "apexpinn.h2_m1_diagnostic_export/v1",
        "process": status,
        "archive": str(archive),
        "sha256": digest(archive),
        "bytes": archive.stat().st_size,
        "numerical_status": numerical_status,
    }
    write_json(archive.with_suffix(".summary.json"), result)
    return result


def restore(workspace: Path, output: Path, archive: Path, sha256: str) -> None:
    """Restore an explicitly selected result export, never merge incompatible sessions."""
    from apexpinn.eval.checkpoint_diagnostics import read

    context = verify_workspace(workspace)
    if output.resolve().is_relative_to(workspace.resolve()) or workspace.resolve().is_relative_to(
        output.resolve()
    ):
        raise ValueError("resume output must be outside the immutable workspace")
    if output.exists():
        raise FileExistsError("preserve the existing output; restore into a new runtime/directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary) / "restored"
        unpack(archive, root, expected_sha256=sha256, kind="h2-m1-diagnostic-result")
        if read(root / "diagnostic/declaration.json") != context["binding"]:
            raise ValueError("resume archive identity differs from this sealed diagnostic")
        shutil.copytree(root / "diagnostic", output)
        if (root / "logs").exists():
            target = output.parent / (output.name + "_logs")
            if target.exists():
                target = target / ("restored_" + uuid.uuid4().hex)
            shutil.copytree(root / "logs", target)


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
    # Frozen H2 M1 diagnostic, not training
    Prepared, NOT RUN. Hosted Kaggle GPU T4 x2, Internet ON; expose only GPU 0.
    Attach the private input dataset. ZIP and auto-extracted layouts are supported.
    Default preflight: one saved member, three fixed training stints and eight replay controls.
    No optimizer updates. Read the preflight result before setting PHASE='full' and ALLOW_FULL=True.
    Full execution has a 30-minute process cap, not a runtime estimate. Stop on integrity failure.
    """,
    )
    cell(
        "code",
        """
    import os, sys, subprocess, shutil
    from pathlib import Path
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['APEXPINN_REMOTE_RUNTIME'] = 'kaggle'
    os.environ['JAX_ENABLE_X64'] = 'true'
    PHASE = 'preflight'  # later: full, report, or export
    ALLOW_FULL = False
    RESUME_ARCHIVE = ''  # exact exported ZIP path under /kaggle/input, or leave empty
    RESUME_SHA256 = ''
    WORKSPACE = Path('/kaggle/working/h2_m1_diagnostic_workspace_v1')
    OUTPUT = Path('/kaggle/working/h2_m1_diagnostic_v1_run01')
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
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'uv==0.12.1'], check=True)
    UV = shutil.which('uv')
    assert UV, 'uv executable missing'
    subprocess.run([UV, 'sync', '--frozen', '--extra', 'cuda', '--no-dev', '--python', '3.12'],
                   cwd=WORKSPACE, check=True)
    PYTHON = WORKSPACE / '.venv/bin/python'
    """,
    )
    cell(
        "code",
        """
    if RESUME_ARCHIVE:
        if not RESUME_SHA256 or OUTPUT.exists():
            raise ValueError('Set the verified SHA-256 and restore only into a new output directory')
        subprocess.run([str(PYTHON), 'scripts/checkpoint_diagnostics.py', 'restore', '--root', str(WORKSPACE),
            '--out', str(OUTPUT), '--archive', RESUME_ARCHIVE, '--sha256', RESUME_SHA256],
            cwd=WORKSPACE, check=True)
    """,
    )
    cell(
        "markdown",
        """
    ## Run the selected phase
    Progress and per-attempt stdout/stderr persist under /kaggle/working.
    Heartbeats prove controller liveness only. Numerical results are saved before report rendering.
    Use report/export to recover output without replaying models. Do not change inputs or tolerances.
    """,
    )
    cell(
        "code",
        """
    command = [str(PYTHON), 'scripts/checkpoint_diagnostics.py', 'run', '--root', str(WORKSPACE),
               '--out', str(OUTPUT), '--phase', PHASE]
    if ALLOW_FULL:
        command += ['--allow-full']
    subprocess.run(command, cwd=WORKSPACE, check=True)
    """,
    )
    cell(
        "markdown",
        """
    ## Preserve the result
    Save Version -> Save & Run All runs in the background within Kaggle's limits.
    After completion, verify the saved version's Outputs tab and download the ZIP, receipt JSON
    and summary JSON from exports/. A live /kaggle/working file alone is not an external backup.
    Preserve/download the preflight export before replacing a session. Resume restoration requires
    an explicitly selected exported ZIP and its SHA-256, using the CLI's restore action.
    Do not assume a disconnected interactive session has preserved these files.
    """,
    )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells,
    }
