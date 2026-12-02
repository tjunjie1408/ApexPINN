"""Execute one user-launched Kaggle segment of the Route A development study."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.kaggle_runner import export_segment, restore_run
from apexpinn.cloud.process import run_logged
from apexpinn.cloud.runtime import require_kaggle_environment
from apexpinn.cloud.transfer import safe_name

MAX_SEGMENT_HOURS = 10
METHOD_PATH = "configs/m2_route_a_v1.yaml"
# The notebook kernel imports this wrapper before using the locked JAX environment.
MODES = ("loco", "h2_2023_to_2024", "all_dev")
FOLDS = tuple(f"F{number}" for number in range(1, 7))


def route_a_slug(mode: str, fold: str | None = None, phi: str = "mid") -> str:
    """Name one supported Route A Kaggle selection."""
    if mode not in MODES or phi != "mid":
        raise ValueError(f"unsupported Route A mode/phi: {mode!r}/{phi!r}")
    if mode == "loco":
        if fold not in FOLDS:
            raise ValueError("Route A LOCO requires a fold from F1 through F6")
        return f"{fold.lower()}_{phi}"
    if fold is not None:
        raise ValueError("--fold applies only to loco")
    return f"{mode}_{phi}"


def route_a_model_command(
    python: Path, output: Path, *, mode: str, fold: str | None = None, phi: str = "mid"
) -> list[str]:
    route_a_slug(mode, fold, phi)
    command = [
        str(python),
        "scripts/run_route_a_models.py",
        "--method",
        METHOD_PATH,
        "--out",
        str(output),
        "--mode",
        mode,
        "--phi",
        phi,
    ]
    if fold is not None:
        command.extend(["--fold", fold])
    return command


def _verify_workspace(workspace: Path, expected_sha256: str) -> str:
    manifest_path = workspace / "bundle_manifest.json"
    if digest(manifest_path) != expected_sha256:
        raise ValueError("workspace input manifest differs")
    files = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    if METHOD_PATH not in files:
        raise ValueError("workspace input manifest lacks the Route A method")
    for name, item in files.items():
        path = workspace / safe_name(name)
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(workspace)
            or not path.is_file()
            or digest(path) != item["sha256"]
        ):
            raise ValueError(f"workspace payload differs: {name}")
    return files[METHOD_PATH]["sha256"]


def run_route_a_segment(
    python: Path,
    workspace: Path,
    working: Path,
    *,
    bundle_manifest_sha256: str,
    mode: str = "loco",
    fold: str | None = "F4",
    phi: str = "mid",
    hours: float = MAX_SEGMENT_HOURS,
    resume: Path | None = None,
    resume_sha256: str | None = None,
) -> dict:
    """Run to a cooperative deadline and export the saved execution state."""
    require_kaggle_environment()
    slug = route_a_slug(mode, fold, phi)
    if not 0 < hours <= MAX_SEGMENT_HOURS:
        raise ValueError(f"use a positive segment target of at most {MAX_SEGMENT_HOURS} hours")
    workspace = workspace.resolve()
    expected = {
        "schema": "apexpinn.route_a_kaggle_execution/v1",
        "input_manifest_sha256": bundle_manifest_sha256,
        "method_sha256": _verify_workspace(workspace, bundle_manifest_sha256),
        "selection": {"mode": mode, "fold": fold, "phi": phi},
        "device_policy": "single T4, Python 3.12, float64",
    }
    os.environ.update(APEXPINN_REMOTE_RUNTIME="kaggle", CUDA_VISIBLE_DEVICES="0")
    root = working.resolve() / f"apexpinn_route_a_{slug}_kaggle_v1"
    output = root / "run"
    command = route_a_model_command(python, output, mode=mode, fold=fold, phi=phi)
    job = output / "jobs" / f"M2_route_a_{fold or mode}_{phi}" / "job.json"

    import fcntl

    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / f".{root.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        restore_run(root, resume, resume_sha256, expected)
        segment = "segment_" + uuid.uuid4().hex[:12]
        status_path = root / "segments" / f"{segment}.json"
        status = {
            "status": "RUNNING",
            "selection": expected["selection"],
            "started_at": datetime.now(UTC).isoformat(),
            "target_hours": hours,
            "deadline_policy": "cooperative safe points",
            "interruption_overhead": "Unknown for work not committed to a checkpoint",
        }
        write_json(status_path, status)
        deadline_key = "APEXPINN_SESSION_DEADLINE"
        previous = os.environ.get(deadline_key)
        os.environ[deadline_key] = str(time.monotonic() + hours * 3600)
        try:
            run_logged(command, cwd=workspace, logs=root / "logs" / segment)
            if not job.is_file():
                raise RuntimeError(f"process exited zero without completed job: {job}")
            status.update(status="JOB_COMPLETE", returncode=0)
        except subprocess.CalledProcessError as exc:
            status.update(status="PAUSED" if exc.returncode == 75 else "FAILED", returncode=exc.returncode)
            if exc.returncode != 75:
                raise
        except BaseException as exc:
            status.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if previous is None:
                os.environ.pop(deadline_key, None)
            else:
                os.environ[deadline_key] = previous
            status["ended_at"] = datetime.now(UTC).isoformat()
            write_json(status_path, status)
            receipt = export_segment(
                root, root.parent / "exports", segment, label=f"route_a_{slug}", status=status
            )
        return {**status, **receipt}
