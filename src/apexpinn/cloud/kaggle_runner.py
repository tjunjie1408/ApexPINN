"""User-launched Kaggle segments with verified checkpoint handoffs. No Kaggle API credentials."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.checkpoint_archive import pack_snapshot
from apexpinn.cloud.process import run_logged
from apexpinn.cloud.runtime import require_kaggle_environment
from apexpinn.cloud.transfer import unpack

RUN_NAME = "apexpinn_m2_f6_kaggle_v1"
M2_SELECTIONS = (("F6", "mid"), ("F2", "low"), ("F2", "high"), ("F1", "low"), ("F1", "high"))
MAX_SEGMENT_HOURS = 10


def job_slug(fold: str, phi: str) -> str:
    if (fold, phi) not in M2_SELECTIONS:
        raise ValueError(f"no prepared Kaggle route for M2/{fold}/{phi}/main")
    return "f6" if (fold, phi) == M2_SELECTIONS[0] else f"{fold.lower()}_{phi}"


def model_command(python: Path, output: Path, fold: str, phi: str) -> list[str]:
    return [
        str(python),
        "scripts/run_models.py",
        "--method",
        "configs/t13_kaggle_v1.yaml",
        "--out",
        str(output),
        "--model",
        "M2",
        "--fold",
        fold,
        "--phi",
        phi,
        "--variant",
        "main",
    ]


def restore_run(root: Path, archive: Path | None, sha256: str | None, expected: dict) -> None:
    """A new session accepts only an explicitly selected, hash-verified prior segment."""
    if (archive is None) != (sha256 is None):
        raise ValueError("resume archive and SHA-256 must be supplied together")
    if archive is not None:
        if root.exists():
            raise FileExistsError("resume only into a new session; do not overlay a live run")
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as temporary:
            staged = Path(temporary) / "resume"
            unpack(archive, staged, expected_sha256=sha256, kind="results")
            identity = staged / "execution_identity.json"
            if not identity.is_file() or json.loads(identity.read_text()) != expected:
                raise ValueError("Kaggle source/input/method changed; preserve the original execution")
            staged.rename(root)
        return
    identity_path = root / "execution_identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != expected:
            raise ValueError("Kaggle source/input/method changed; preserve the original execution")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("nonempty run lacks an execution identity")
        write_json(identity_path, expected)


def write_resume_text(archive: Path) -> Path:
    """Preserve exact ZIP bytes in a file Kaggle can mount without unpacking it."""
    output = archive.with_suffix(".resume.txt")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        pending = Path(temporary) / output.name
        with archive.open("rb") as source, pending.open("xb") as dest:
            for block in iter(lambda: source.read(57 * 1024), b""):
                dest.write(base64.b64encode(block) + b"\n")
        pending.rename(output)
    return output


def resolve_resume(input_root: Path, selection: str, sha256: str, scratch: Path) -> Path:
    """Resolve a mounted ZIP or its text copy and check the original ZIP hash."""
    path = Path(selection)
    if not path.is_absolute():
        matches = sorted(p for p in input_root.rglob(path.name) if p.is_file())
        if len(matches) != 1:
            raise ValueError(f"Expected one mounted {path.name}, found {len(matches)}: {matches[:5]}")
        path = matches[0]
    if not path.is_file():
        raise FileNotFoundError(f"Resume input is unavailable: {path}")
    if path.name.endswith(".resume.txt"):
        archive = scratch / "resume.zip"
        with path.open("rb") as source, archive.open("xb") as dest:
            for line in source:
                dest.write(base64.b64decode(line.rstrip(b"\r\n"), validate=True))
    elif path.suffix == ".zip":
        archive = path
    else:
        raise ValueError("Select an intact resume ZIP or its .resume.txt copy")
    if digest(archive) != sha256:
        raise ValueError("Resume ZIP SHA-256 mismatch")
    return archive


def export_segment(root: Path, exports: Path, segment: str, *, label: str, status: dict) -> dict:
    """Preserve full-state checkpoints and logs, not just fitted parameters or a report."""
    archive = exports / f"{label}_{segment}.zip"
    pack_snapshot(root, archive)
    archive_receipt = json.loads(archive.with_suffix(".zip.receipt.json").read_text())
    receipt = {"archive": str(archive), "sha256": archive_receipt["sha256"], "bytes": archive.stat().st_size}
    if status["status"] == "PAUSED":
        try:
            receipt["resume_text"] = str(write_resume_text(archive))
        except OSError as exc:
            receipt["resume_text_error"] = str(exc)
    write_json(exports / f"{label}_{segment}.summary.json", {**status, **receipt})
    print(json.dumps({"checkpoint_export": receipt}), flush=True)
    return receipt


def run_segment(
    python: Path,
    workspace: Path,
    working: Path,
    *,
    bundle_manifest_sha256: str,
    fold: str = "F6",
    phi: str = "mid",
    hours: float = 8,
    resume: Path | None = None,
    resume_sha256: str | None = None,
) -> dict:
    """One cooperative segment; the user publishes its notebook outputs after successful exit."""
    require_kaggle_environment()
    label = job_slug(fold, phi)
    if not 0 < hours <= MAX_SEGMENT_HOURS:
        raise ValueError(f"use a positive segment target of at most {MAX_SEGMENT_HOURS} hours")
    if digest(workspace / "bundle_manifest.json") != bundle_manifest_sha256:
        raise ValueError("workspace input manifest differs")
    manifest = json.loads((workspace / "bundle_manifest.json").read_text())
    for name, item in manifest["files"].items():
        if digest(workspace / name) != item["sha256"]:
            raise ValueError("workspace payload differs; never resume changed code or data")
    os.environ.update(APEXPINN_REMOTE_RUNTIME="kaggle", CUDA_VISIBLE_DEVICES="0")
    root = working / (RUN_NAME if label == "f6" else f"apexpinn_m2_{label}_kaggle_v1")
    expected = {
        "schema": "apexpinn.kaggle_execution/v1",
        "input_manifest_sha256": bundle_manifest_sha256,
        "method_sha256": digest(workspace / "configs/t13_kaggle_v1.yaml"),
        "selection": f"M2/{fold}/{phi}/main",
        "device_policy": "single T4, Python 3.12, float64",
    }
    import fcntl

    working.mkdir(parents=True, exist_ok=True)
    with (working / f".apexpinn_{label}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        restore_run(root, resume, resume_sha256, expected)
        segment = "segment_" + uuid.uuid4().hex[:12]
        status_path = root / "segments" / f"{segment}.json"
        status = {
            "status": "RUNNING",
            "selection": expected["selection"],
            "started_at": datetime.now(UTC).isoformat(),
            "target_hours": hours,
            "deadline_policy": "cooperative safe points; not a hard timeout guarantee",
            "interruption_overhead": "Unknown for work not committed to a checkpoint",
        }
        write_json(status_path, status)
        prior = os.environ.get("APEXPINN_SESSION_DEADLINE")
        os.environ["APEXPINN_SESSION_DEADLINE"] = str(time.monotonic() + hours * 3600)
        command = model_command(python, root / "run", fold, phi)
        try:
            oracle = root / "restart_oracle"
            if not (oracle / "selftest.json").is_file():
                run_logged(
                    [*command[:4], "--out", str(oracle), "--self-test"],
                    cwd=workspace,
                    logs=root / "logs" / "oracle",
                )
            run_logged(command, cwd=workspace, logs=root / "logs" / segment)
            if not (root / "run/jobs" / f"M2_{fold}_{phi}_main" / "job.json").is_file():
                raise RuntimeError(f"process exited zero without a completed {expected['selection']} record")
            status["status"] = "JOB_COMPLETE"
        except subprocess.CalledProcessError as exc:
            status.update(status="PAUSED" if exc.returncode == 75 else "FAILED", returncode=exc.returncode)
            if exc.returncode != 75:
                raise
        except BaseException as exc:
            status.update(status="INTERRUPTED_OR_FAILED", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if prior is None:
                os.environ.pop("APEXPINN_SESSION_DEADLINE", None)
            else:
                os.environ["APEXPINN_SESSION_DEADLINE"] = prior
            status["ended_at"] = datetime.now(UTC).isoformat()
            write_json(status_path, status)
            receipt = export_segment(root, working / "exports", segment, label=label, status=status)
        return {**status, **receipt}
