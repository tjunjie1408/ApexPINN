"""Prepare or resume a circuit-validation job on hosted Kaggle."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from textwrap import dedent

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.circuit_pilot_handoff import seal_identity
from apexpinn.cloud.circuit_validation_handoff import GOLD, input_names
from apexpinn.cloud.process import run_logged
from apexpinn.cloud.runtime import require_kaggle_environment
from apexpinn.cloud.transfer import pack, safe_name, unpack

METHOD = "configs/h2_m1_f1_kaggle_v1.yaml"
SEAL = "data/h2_m1_f1_kaggle_declaration/execution_seal.json"
KIND = "h2-m1-f1-kaggle-input"
INPUT_NAME = "h2_m1_f1_kaggle_v1_inputs.zip"
RUN_NAME = "h2_m1_f1_kaggle_v1_run01"


def verify_workspace(workspace: Path) -> dict:
    """Validate the separately sealed platform, all payloads and unchanged mathematical inputs."""
    from apexpinn.train.circuit_validation import read_spec

    manifest = json.loads((workspace / "bundle_manifest.json").read_text())
    if manifest.get("schema") != "apexpinn.cloud_bundle/v1" or manifest.get("kind") != KIND:
        raise ValueError("not a circuit validation M1 Kaggle input")
    for name, record in manifest["files"].items():
        path = workspace / safe_name(name)
        if path.is_symlink() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Kaggle payload changed: {name}")
    expected_sources = {p for p in manifest["files"] if p.startswith(("src/", "scripts/"))}
    actual_sources = {
        p.relative_to(workspace).as_posix()
        for folder in ("src", "scripts")
        for p in (workspace / folder).rglob("*.py")
    }
    if expected_sources != actual_sources:
        raise ValueError("unexpected Kaggle source payload")
    method = read_spec(workspace / METHOD, repository=workspace)
    if method["execution_id"] != "apexpinn.h2_m1_f1_kaggle/v1" or method["models"] != ["M1"]:
        raise ValueError("Kaggle handoff is M1/F1 only")
    partition = json.loads((workspace / "data/h2_m1_f1_kaggle_declaration/partition.json").read_text())
    expected = seal_identity(
        workspace,
        workspace / METHOD,
        method,
        workspace / "configs/decisions_v1.yaml",
        workspace / GOLD / "F1/laps.parquet",
        partition,
    )
    if json.loads((workspace / SEAL).read_text()) != expected:
        raise ValueError("Kaggle seal/source/data identity changed")
    return method


def prepare(root: Path, output: Path) -> dict:
    """Build a new M1-only carrier, retaining the parent pilot and exact partition."""
    from apexpinn.cloud.circuit_validation_handoff import _validate_inputs
    from apexpinn.train.circuit_validation import read_spec

    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    _validate_inputs(root)
    method = read_spec(root / METHOD, repository=root)
    parent = root / "data/cloud_handoffs/h2_f1_pilot_v1_20261115/declaration/partition.json"
    partition = json.loads(parent.read_text())
    seal = seal_identity(
        root,
        root / METHOD,
        method,
        root / "configs/decisions_v1.yaml",
        root / GOLD / "F1/laps.parquet",
        partition,
    )
    names = input_names(root) + [METHOD, "configs/h2_f1_pilot_v1.yaml", "docs/circuit_pinn_kaggle_run.md"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "workspace"
        for name in names:
            source = root / name
            if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(root):
                raise ValueError("input must be an ordinary project file")
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        write_json(stage / SEAL, seal)
        write_json(stage / "data/h2_m1_f1_kaggle_declaration/partition.json", partition)
        output.mkdir()
        archive = output / INPUT_NAME
        pack(stage, [p for p in stage.rglob("*") if p.is_file()], archive, kind=KIND)
        unpack(archive, Path(temporary) / "restored", expected_sha256=digest(archive), kind=KIND)
        verify_workspace(Path(temporary) / "restored")
        seal_sha = digest(stage / SEAL)
    result = {
        "schema": "apexpinn.h2_kaggle_preparation/v1",
        "status": "PREPARED_NOT_RUN",
        "archive": INPUT_NAME,
        "sha256": digest(archive),
        "bytes": archive.stat().st_size,
        "seal_sha256": seal_sha,
        "parent_partition_sha256": digest(parent),
        "model": "M1",
        "fold": "F1",
        "fit_slots": 30,
        "runtime_hours": "Unknown",
        "colab_B1_B3": "preserved separately; not included or replayed",
    }
    with zipfile.ZipFile(archive) as zipped:
        import hashlib

        manifest_sha = hashlib.sha256(zipped.read("bundle_manifest.json")).hexdigest()
    write_json(output / "h2_m1_f1_kaggle_v1_ready.ipynb", notebook(digest(archive), manifest_sha))
    write_json(output / "preparation.json", result)
    return result


def notebook(
    input_sha256: str = "REPLACE_WITH_PREPARATION_SHA256",
    manifest_sha256: str = "REPLACE_WITH_MANIFEST_SHA256",
) -> dict:
    """A thin, unexecuted wrapper. Only the user launches remote commands."""
    cells = []

    def cell(kind: str, source: str) -> None:
        item = {"cell_type": kind, "metadata": {}, "source": dedent(source).strip() + "\n"}
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell(
        "markdown",
        """
        # H2 M1/F1 on Kaggle
        Remaining M1 only, 30 fit slots (20 tuning + 5 scale + 5 final).
        Preserve completed Colab B1/B3 separately. No cross-device checkpoint continuation.
        Default preflight starts zero fits. Python 3.12, float64, one visible T4.
        Add the matching private input; intact ZIP and Kaggle-extracted layouts are supported.
        Pinned manifest and payload hashes are checked before importing dataset code.
        Enable Internet for setup.
        Use Save Version -> Save & Run All for a separate background session.
    """,
    )
    cell(
        "markdown",
        "## Verify input transport\nStandard-library verification only; no dataset code or model runs.",
    )
    cell("code", Path(__file__).with_name("kaggle_inputs.py").read_text())
    cell("markdown", "## 1. Select the phase and exact resume inputs")
    cell(
        "code",
        f"""
        from pathlib import Path
        import os
        import sys
        import json
        import hashlib
        import subprocess
        import shutil

        MODE = "preflight"  # then trial_preflight, execute, or export_only
        SEGMENT_HOURS = 6.0  # cooperative target; not a completion estimate
        RESUME_ARCHIVE = ""  # exact prior published ZIP path under /kaggle/input
        RESUME_SHA256 = ""   # exact SHA-256 from that segment's summary
        INPUT_SHA256 = {input_sha256!r}
        MANIFEST_SHA256 = {manifest_sha256!r}
        os.environ.update(APEXPINN_REMOTE_RUNTIME="kaggle", CUDA_VISIBLE_DEVICES="0")
        WORKSPACE = Path("/tmp") / ("apexpinn_h2_kaggle_" + INPUT_SHA256[:12])
        stage_inputs(Path("/kaggle/input"), WORKSPACE,
                     archive_name={INPUT_NAME!r}, archive_sha256=INPUT_SHA256,
                     manifest_sha256=MANIFEST_SHA256, kind={KIND!r})
        sys.path.insert(0, str(WORKSPACE / "src"))
        from apexpinn.cloud.runtime import require_kaggle_environment
        require_kaggle_environment()
    """,
    )
    cell(
        "markdown",
        """
        ## 2. Install the locked environment
        Keep Internet enabled. A DNS failure or package download error is a setup failure,
        not a completed trial. No GPU memory or training timer alone establishes progress.
    """,
    )
    cell(
        "code",
        """
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv==0.12.1"], check=True)
        UV = shutil.which("uv")
        if not UV:
            raise RuntimeError("uv executable is unavailable")
        subprocess.run([UV, "sync", "--frozen", "--extra", "cuda", "--no-dev", "--python", "3.12"],
                       cwd=WORKSPACE, check=True)
        PYTHON = WORKSPACE / ".venv/bin/python"
    """,
    )
    cell(
        "markdown",
        """
        ## 3. Run the selected phase, then export full state
        Default preflight fits nothing. trial_preflight uses one existing budget slot.
        execute continues M1 only. A planned pause preserves its trial budget slot and checkpoint.
        Export prints file progress and saves logs, model/optimizer state and ledgers locally.
        Do not run this cell twice concurrently. Keep all output until backup verification.
    """,
    )
    cell(
        "code",
        """
        command = [str(PYTHON), "scripts/circuit_validation_kaggle.py", "run", "--root", str(WORKSPACE),
                   "--out", "/kaggle/working", "--mode", MODE, "--hours", str(SEGMENT_HOURS)]
        if bool(RESUME_ARCHIVE) != bool(RESUME_SHA256):
            raise ValueError("Supply both resume fields or neither")
        if RESUME_ARCHIVE:
            command += ["--resume", RESUME_ARCHIVE, "--resume-sha256", RESUME_SHA256]
        subprocess.run(command, cwd=WORKSPACE, check=True)
    """,
    )
    cell(
        "markdown",
        """
        ## 4. Download and verify the published output
        Download ZIP, ZIP receipt and summary from the version's Output tab.
        The summary's sha256 is the next session's RESUME_SHA256.
        Add that ZIP as a private input and set RESUME_ARCHIVE to its exact input path.
        A new background session starts fresh unless you supply those resume inputs.
        On an existing live session, clear both resume fields before reusing its saved state.
        An interrupted export is partial; export_only retries without any fitting.
    """,
    )
    cell(
        "code",
        """
        summaries = sorted(Path("/kaggle/working/exports").glob("h2_m1_*.summary.json"))
        for path in summaries:
            print(path.name, path.read_text())
        job = Path("/kaggle/working/h2_m1_f1_kaggle_v1_run01/run/jobs/M1_F1_mid/job.json")
        print("Saved M1 job record exists:", job.is_file())
        print("Keep the archive, receipt and summary before replacing this session.")
    """,
    )
    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
    }


def restore(root: Path, archive: Path | None, sha256: str | None, expected: dict) -> None:
    """Never overlay a live run or treat Colab or changed-device state as compatible."""
    if (archive is None) != (sha256 is None):
        raise ValueError("resume archive and SHA-256 must be supplied together")
    if archive is not None and root.exists():
        raise FileExistsError("restore only into a new session; clear resume fields to reuse live state")
    if archive is not None:
        unpack(archive, root, expected_sha256=sha256, kind="results")
    marker = root / "kaggle_identity.json"
    if marker.exists():
        if json.loads(marker.read_text()) != expected:
            raise ValueError("Kaggle execution identity changed")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("nonempty run has no compatible Kaggle execution identity")
    elif archive is not None:
        raise ValueError("resume archive has no Kaggle execution identity")
    else:
        write_json(marker, expected)


def export(root: Path, exports: Path, tag: str) -> dict:
    """Export from the Kaggle filesystem with visible progress and full-state receipts."""
    from apexpinn.cloud.checkpoint_archive import pack_snapshot

    archive = exports / f"h2_m1_{tag}.zip"
    pack_snapshot(root, archive)
    summary = {"archive": str(archive), "sha256": digest(archive), "bytes": archive.stat().st_size}
    write_json(archive.with_suffix(".summary.json"), summary)
    print(json.dumps(summary), flush=True)
    return summary


def run_segment(
    workspace: Path,
    working: Path,
    *,
    mode: str = "preflight",
    hours: float = 6,
    resume: Path | None = None,
    resume_sha256: str | None = None,
) -> dict:
    require_kaggle_environment()
    if mode not in ("preflight", "trial_preflight", "execute", "export_only") or not 0 < hours <= 8:
        raise ValueError("select a supported mode and a segment target of at most eight hours")
    verify_workspace(workspace)
    os.environ.update(APEXPINN_REMOTE_RUNTIME="kaggle", CUDA_VISIBLE_DEVICES="0")
    expected = {
        "schema": "apexpinn.h2_kaggle_execution/v1",
        "input_manifest_sha256": digest(workspace / "bundle_manifest.json"),
        "seal_sha256": digest(workspace / SEAL),
        "selection": "M1/F1/mid",
        "device_policy": "one visible T4; Python 3.12; float64",
    }
    root = working / RUN_NAME
    import fcntl

    working.mkdir(parents=True, exist_ok=True)
    with (working / ".h2_m1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == "export_only" and not root.exists() and resume is None:
            raise ValueError("no saved run to export")
        restore(root, resume, resume_sha256, expected)
        tag = uuid.uuid4().hex[:12]
        status = {"mode": mode, "status": "RUNNING", "started_at": datetime.now(UTC).isoformat()}
        previous = os.environ.get("APEXPINN_SESSION_DEADLINE")
        os.environ["APEXPINN_SESSION_DEADLINE"] = str(time.monotonic() + hours * 3600)
        command = [
            str(workspace / ".venv/bin/python"),
            "scripts/run_circuit_validation.py",
            "--method",
            METHOD,
            "--seal",
            str(workspace / SEAL),
            "--out",
            str(root / "run"),
            "--model",
            "M1",
            "--fold",
            "F1",
            "--preflight" if mode == "preflight" else "--execute",
        ]
        if mode == "trial_preflight":
            command += ["--max-trials-this-call", "1"]
        try:
            if mode != "export_only":
                run_logged(command, cwd=workspace, logs=root / "logs" / tag)
            status["status"] = "EXPORTED" if mode == "export_only" else "COMMAND_FINISHED"
        except subprocess.CalledProcessError as exc:
            status.update(status="PAUSED" if exc.returncode == 75 else "FAILED", returncode=exc.returncode)
            if exc.returncode != 75:
                raise
        except BaseException as exc:
            status.update(status="INTERRUPTED", error=type(exc).__name__)
            raise
        finally:
            if previous is None:
                os.environ.pop("APEXPINN_SESSION_DEADLINE", None)
            else:
                os.environ["APEXPINN_SESSION_DEADLINE"] = previous
            status["ended_at"] = datetime.now(UTC).isoformat()
            write_json(root / "segments" / f"{tag}.json", status)
            summary = export(root, working / "exports", tag)
        return {**status, **summary}
