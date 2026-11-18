"""Package an unsealed circuit-validation preview for Colab."""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from textwrap import dedent

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.transfer import pack, safe_name, unpack

KIND = "h2-planning-input"
METHOD = "configs/h2_validation_proposal_v1.yaml"
GOLD = "data/gold_development_frozen_v1/phi_mid"
INPUT_NAME = "h2_validation_v1_inputs.zip"
READY_NAME = "h2_validation_v1_ready.ipynb"


def _validate_inputs(root: Path) -> dict:
    import yaml

    method = yaml.safe_load((root / METHOD).read_text())
    if (
        method.get("method_id") != "apexpinn.h2_validation/v1"
        or method.get("status") != "proposal_not_sealed"
    ):
        raise ValueError("this handoff prepares the unsealed circuit validation proposal only")
    if digest(root / method["base_training_method"]) != method["base_method_sha256"]:
        raise ValueError("circuit validation base method changed")
    data_acceptance = json.loads((root / "experiments/g0_development_20261103/acceptance.json").read_text())
    baseline_acceptance = json.loads((root / "experiments/g1_real_20261103/acceptance.json").read_text())
    if digest(root / "configs/decisions_v1.yaml") != data_acceptance["instrument"]["current_config_sha256"]:
        raise ValueError("configuration differs from data acceptance record")
    if digest(root / GOLD / "manifest.json") != data_acceptance["phi"]["mid"]["gold_manifest_sha256"]:
        raise ValueError("development manifest differs from data acceptance record")
    manifest = json.loads((root / GOLD / "manifest.json").read_text())
    if digest(root / GOLD / "F1/laps.parquet") != manifest["folds"]["F1"]["files"]["laps.parquet"]["sha256"]:
        raise ValueError("circuit validation development carrier changed")
    if (
        baseline_acceptance["conditions"]["G1"] != "PASS"
        or digest(root / "experiments/g1_real_20261103/review.json")
        != baseline_acceptance["instrument"]["review_sha256"]
    ):
        raise ValueError("baseline acceptance or review changed")
    if "## P1 (status: decided, R2)" not in (root / "experiments/pivots.md").read_text():
        raise ValueError("circuit validation requires recorded P1=R2")
    return method


def verify_workspace(root: Path) -> dict:
    """Check packaged byte identities without importing data/model libraries or estimating anything."""
    manifest = json.loads((root / "bundle_manifest.json").read_text())
    if manifest.get("schema") != "apexpinn.cloud_bundle/v1" or manifest.get("kind") != KIND:
        raise ValueError("not a circuit validation planning workspace")
    required = {
        METHOD,
        "h2_handoff.json",
        "scripts/run_circuit_validation.py",
        "src/apexpinn/cloud/circuit_validation_handoff.py",
    }
    if not required <= set(manifest["files"]):
        raise ValueError("circuit validation manifest omits required payloads")
    for name, record in manifest["files"].items():
        path = root / safe_name(name)
        if path.is_symlink() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"H2 workspace payload changed: {name}")
    expected_code = {n for n in manifest["files"] if n.startswith(("src/", "scripts/")) and n.endswith(".py")}
    actual_code = {
        p.relative_to(root).as_posix() for folder in ("src", "scripts") for p in (root / folder).rglob("*.py")
    }
    if actual_code != expected_code:
        raise ValueError("circuit validation workspace contains unexpected Python payloads")
    metadata = json.loads((root / "h2_handoff.json").read_text())
    if (
        metadata.get("schema") != "apexpinn.h2_planning_handoff/v1"
        or metadata.get("training_enabled") is not False
    ):
        raise ValueError("unsealed circuit validation handoff must keep training disabled")
    if metadata["method_sha256"] != digest(root / METHOD):
        raise ValueError("circuit validation method identity changed")
    return metadata


def inspect_plan(root: Path, *, fold: str, model: str | None) -> dict:
    method = verify_workspace(root)["method"]
    if fold not in method["folds"] or (model is not None and model not in method["models"]):
        raise ValueError("selection is outside the circuit validation proposal")
    models = method["models"] if model is None else [model]
    slots = sum(
        method["tuning_trials"] + method["ensemble_members"] * (2 if m in ("M1", "M2") else 1) for m in models
    )
    return {
        "status": "NOT RUN",
        "declaration_status": method["status"],
        "training_enabled": False,
        "jobs": [[m, fold] for m in models],
        "conditional_fresh_fit_slots": slots,
        "runtime_hours": "Unknown",
        "GPU_required_for_plan": False,
        "pending": [
            "pilot scope/budget",
            "explicit B1 interruption recovery policy",
            "separate execution seal",
            "remote parity checks",
        ],
    }


def command_for_mode(root: Path, mode: str, run_root: Path, *, fold: str, model: str | None) -> list[str]:
    inspect_plan(root, fold=fold, model=model)
    if mode == "execute":
        raise ValueError(
            "circuit validation is unsealed. Prepare a separately approved execution handoff; "
            "this planning bundle cannot fit models."
        )
    command = [str(root / ".venv/bin/python"), "scripts/run_circuit_validation.py"]
    if mode == "plan":
        return [*command, "--plan", "--fold", fold, *(["--model", model] if model else [])]
    if mode == "report":
        declaration = run_root / "declaration.json"
        if (
            not declaration.is_file()
            or json.loads(declaration.read_text()).get("schema") != "apexpinn.h2_execution/v1"
        ):
            raise ValueError("no saved circuit validation execution exists to report")
        return [*command, "--report-only", "--out", str(run_root)]
    raise ValueError("select plan, report or execute explicitly")


def read_status(study_root: Path) -> dict:
    """Read bounded persistent records only; stale process records do not establish liveness."""
    run = study_root / "run"
    result = {
        "run_exists": run.is_dir(),
        "completed_jobs": [],
        "progress": [],
        "latest_processes": [],
        "limitation": "Saved timestamps are not a liveness check or billed-runtime measurement.",
    }
    for path in sorted((run / "jobs").glob("*/job.json"))[:24]:
        job = json.loads(path.read_text())
        if job.get("schema") != "apexpinn.h2_job/v1":
            raise ValueError("unexpected job schema in circuit validation status")
        result["completed_jobs"].append({"model": job["model"], "fold": job["fold"]})
    for path in sorted((run / "jobs").glob("*/progress.json"))[:24]:
        result["progress"].append(
            {
                "path": str(path),
                "record": json.loads(path.read_text()),
                "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
            }
        )
    attempts = sorted(
        (study_root / "logs").glob("**/attempt_*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for path in attempts[:5]:
        result["latest_processes"].append(
            {
                "path": str(path),
                "record": json.loads(path.read_text()),
                "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
            }
        )
    return result


def input_names(root: Path) -> list[str]:
    """List development data and executable sources for the circuit-validation bundle."""
    names = [
        "pyproject.toml",
        "uv.lock",
        "README.md",
        METHOD,
        "configs/t13_cloud_v1.yaml",
        "configs/decisions_v1.yaml",
        "docs/circuit_validation_design_v1.md",
        "docs/circuit_validation_run.md",
        "reports/s1_identifiability.md",
        "experiments/pivots.md",
        "experiments/g0_development_20261103/acceptance.json",
        "experiments/g1_real_20261103/acceptance.json",
        "experiments/g1_real_20261103/review.json",
        GOLD + "/manifest.json",
        GOLD + "/F1/laps.parquet",
    ]
    names += [
        p.relative_to(root).as_posix()
        for folder in ("src", "scripts")
        for p in sorted((root / folder).rglob("*.py"))
    ]
    return names


def prepare(root: Path, output: Path) -> dict:
    """Copy explicit code/development prerequisites, verify ZIP roundtrip and publish a new directory."""
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    method = _validate_inputs(root)
    names = input_names(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        temporary = Path(temporary)
        workspace, product = temporary / "workspace", temporary / "product"
        product.mkdir()
        for name in names:
            source = root / safe_name(name)
            if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(root):
                raise ValueError(f"H2 input is not an ordinary project file: {name}")
            target = workspace / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        write_json(
            workspace / "h2_handoff.json",
            {
                "schema": "apexpinn.h2_planning_handoff/v1",
                "status": "PREPARED_PLAN_ONLY_NOT_SEALED",
                "method": method,
                "method_sha256": digest(root / METHOD),
                "training_enabled": False,
                "data": "One frozen F1 parquet carrier contains all development circuits; "
                "raw metadata/proxies retained. No 2025 carrier or saved models.",
                "B1_interruption": "Explicit stop, no silent fresh retry; "
                "policy unresolved before execution sealing.",
            },
        )
        archive = product / INPUT_NAME
        manifest = pack(workspace, [p for p in workspace.rglob("*") if p.is_file()], archive, kind=KIND)
        sha = digest(archive)
        restored = temporary / "roundtrip"
        unpack(archive, restored, expected_sha256=sha, kind=KIND)
        verify_workspace(restored)
        write_json(product / READY_NAME, notebook(input_name=INPUT_NAME, input_sha256=sha))
        result = {
            "schema": "apexpinn.h2_handoff_preparation/v1",
            "status": "PREPARED_PLAN_ONLY_NOT_SEALED",
            "training_enabled": False,
            "sha256": sha,
            "archive_bytes": archive.stat().st_size,
            "payloads": len(manifest["files"]),
            "notebook_sha256": digest(product / READY_NAME),
            "archive_roundtrip": "PASS",
            "execution": "NOT RUN",
            "upload": "NOT RUN",
        }
        write_json(product / "preparation.json", result)
        product.rename(output)
    return result


def notebook(
    *,
    input_name: str = INPUT_NAME,
    input_sha256: str = "PASTE_SHA256_FROM_RECEIPT",
    profile: str = "planning",
) -> dict:
    """Build an output-free thin notebook; default plan needs neither JAX nor package installation."""
    if profile not in ("planning", "pilot"):
        raise ValueError("unsupported circuit validation notebook profile")
    pilot = profile == "pilot"
    if pilot and input_name == INPUT_NAME:
        input_name = "h2_f1_pilot_v1_inputs.zip"
    helper_module = (
        "apexpinn.cloud.circuit_pilot_handoff" if pilot else "apexpinn.cloud.circuit_validation_handoff"
    )
    default_mode, default_model = ("preflight", "B1") if pilot else ("plan", None)
    run_id = "h2_f1_pilot_v1_run01" if pilot else "h2_validation_v1_run01"
    if Path(input_name).name != input_name or any(c in input_name for c in ("\\", ":", "'", '"', "\n")):
        raise ValueError("input ZIP must be a plain filename")
    if input_sha256 != "PASTE_SHA256_FROM_RECEIPT" and (
        len(input_sha256) != 64 or any(c not in "0123456789abcdef" for c in input_sha256)
    ):
        raise ValueError("invalid pinned input SHA-256")
    cells = []

    def cell(kind: str, source: str):
        result = {
            "id": f"{'h2-pilot-v1' if pilot else 'h2-v1'}-{len(cells):02d}",
            "cell_type": kind,
            "metadata": {},
            "source": dedent(source).strip().splitlines(keepends=True),
        }
        if kind == "code":
            result.update(execution_count=None, outputs=[])
        cells.append(result)

    cell(
        "markdown",
        """
        # H2 F1 pilot: user-launched execution and persistent evidence

        User-declared scope: F1, mid phi, M1/B1/B3 only, 80 total fit slots. No M2 or other folds.
        Default `preflight` checks the seal, development metadata and L4/Python 3.12/float64,
        but starts zero fits. `trial_preflight` processes at most one pending tuning slot already
        inside this budget and never starts final fits. `execute` runs one selected model job.
        Interrupted B1 fits stop and remain preserved; retry requires separate recovery.
        Full H2, original T13, G2 and P2 remain open. No GPU-hour or credit estimate is established.
        """
        if pilot
        else """
        # H2 validation: planning and saved-result handoff

        **Unsealed proposal. H2 training is disabled in this handoff.** Default `plan` verifies inputs
        and prints the selected scope, without installing JAX, checking a GPU or running models.
        Use a CPU runtime for planning. A future user-approved execution bundle will require hosted
        Colab L4, Python 3.12 and float64. No runtime-hour or credit estimate is established here.
        Original H2 compares M1 with B1/B3; M2 is secondary. Existing completed studies stay unchanged.
    """,
    )
    cell(
        "markdown",
        """
        ## 1. Connect persistent storage
        Notebook autosave and runtime access to Drive are separate. Mount once per runtime;
        complete Google's consent yourself.
        """,
    )
    cell(
        "code",
        """
        import os
        import sys
        from pathlib import Path
        from google.colab import drive

        os.environ["APEXPINN_REMOTE_RUNTIME"] = "colab"
        if not Path("/content/drive/MyDrive").is_dir():
            drive.mount("/content/drive")
        DRIVE_ROOT = Path("/content/drive/MyDrive/apexpinn")
    """,
    )
    cell(
        "markdown",
        """
        ## 2. Select one pilot phase and model
        Use hosted Colab L4 for preflight, a budgeted trial or execution. B1 is the initial selection
        so native persistence can be checked before longer jobs. Change MODEL to B3 or M1 explicitly;
        keep the same RUN_ID across the three jobs. The notebook does not loop over models.
        """
        if pilot
        else """
        ## 2. Choose a planning selection
        F1 is the engineering pilot, not a completed H2 result. `MODEL = None` previews all
        four models. No bulk execution loop exists.
        """,
    )
    cell(
        "code",
        f"""
        EXECUTION_MODE = {json.dumps(default_mode)}
        FOLD = "F1"
        MODEL = {default_model!r}
        RUN_ID = {json.dumps(run_id)}
        INPUT_BUNDLE = DRIVE_ROOT / "inputs" / {input_name!r}
        INPUT_SHA256 = {input_sha256!r}
        RUN_ID_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        if not RUN_ID or any(c not in RUN_ID_CHARS for c in RUN_ID):
            raise ValueError("Use a simple, versioned RUN_ID.")
        STUDY_ROOT = DRIVE_ROOT / "h2_runs" / RUN_ID
        RUN_ROOT = STUDY_ROOT / "run"
        LOG_ROOT = STUDY_ROOT / "logs"
    """,
    )
    cell(
        "markdown",
        """
        ## 3. Restore verified project inputs
        The pinned SHA-256 is checked before importing archive code. Resume rechecks every
        packaged file; changed inputs need a new handoff.
        """,
    )
    cell(
        "code",
        f"""
        import hashlib
        import json

        def file_sha(path):
            sha = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    sha.update(chunk)
            return sha.hexdigest()

        if file_sha(INPUT_BUNDLE) != INPUT_SHA256:
            raise ValueError("Input archive SHA-256 mismatch.")
        if "apexpinn" in sys.modules and globals().get("_H2_BOOTSTRAP_SHA") != INPUT_SHA256:
            raise RuntimeError("Restart the kernel before loading a different project handoff.")
        sys.path.insert(0, str(INPUT_BUNDLE) + "/src")
        from apexpinn.cloud.transfer import unpack
        from {helper_module} import (
            KIND, verify_workspace, inspect_plan, command_for_mode, read_status,
        )
        _H2_BOOTSTRAP_SHA = INPUT_SHA256
        WORKSPACE = Path("/content") / ("apexpinn_h2_" + INPUT_SHA256[:12])
        if not WORKSPACE.exists():
            unpack(INPUT_BUNDLE, WORKSPACE, expected_sha256=INPUT_SHA256, kind=KIND)
        verify_workspace(WORKSPACE)
        PLAN = inspect_plan(WORKSPACE, fold=FOLD, model=MODEL)
        print(json.dumps(PLAN, indent=2))
    """,
    )
    cell(
        "markdown",
        """
        ## 4. Validate the selected mode
        The helper checks the sealed method, source, input bytes and approved F1 model selection
        before installation. Preflight checks hardware/metadata without fitting or normalization.
        Only trial_preflight or execute can start model work when you explicitly select that mode.
        """
        if pilot
        else """
        ## 4. Validate the selected mode
        Execution is blocked in this unsealed bundle before dependency installation.
        Report mode is only for an existing H2 run; it does not fit or infer.
        """,
    )
    cell(
        "code",
        """
        if EXECUTION_MODE == "plan":
            COMMAND = None
            print("Plan only. No environment installation, GPU check or model command.")
        else:
            COMMAND = command_for_mode(WORKSPACE, EXECUTION_MODE, RUN_ROOT, fold=FOLD, model=MODEL)
    """,
    )
    cell(
        "markdown",
        """
        ## 5. Install the locked remote environment
        Python 3.12 and CUDA dependencies are installed for preflight, trial_preflight and execute.
        Plan mode skips installation; report mode uses the CPU environment without fitting.
        A hosted L4 and float64 are required before any model step. No local fallback is allowed.
        """
        if pilot
        else """
        ## 5. Prepare the environment only when needed
        Plan mode skips this installation. Report mode uses the locked Python 3.12 environment.
        No local runtime or CPU training fallback is supported.
        """,
    )
    cell(
        "code",
        """
        import shutil
        import subprocess

        if EXECUTION_MODE != "plan":
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv==0.12.1"], check=True)
            UV = shutil.which("uv")
            if not UV:
                raise RuntimeError("uv installation did not expose its executable.")
            sync = [UV, "sync", "--frozen", "--no-dev", "--python", "3.12"]
            if EXECUTION_MODE != "report":
                sync += ["--extra", "cuda"]
            subprocess.run(sync, cwd=WORKSPACE, check=True)
        """
        if pilot
        else """
        import shutil
        import subprocess

        if EXECUTION_MODE != "plan":
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv==0.12.1"], check=True)
            UV = shutil.which("uv")
            if not UV:
                raise RuntimeError("uv installation did not expose its executable.")
            subprocess.run([UV, "sync", "--frozen", "--no-dev", "--python", "3.12"],
                           cwd=WORKSPACE, check=True)
    """,
    )
    cell(
        "markdown",
        """
        ## 6. Launch the explicitly selected phase
        Preflight starts no fits. A trial preflight uses one existing tuning slot, not a smoke fit
        or an additional candidate. After it finishes, export and inspect its recorded time before
        selecting execute. All output is streamed to immutable process logs under Drive.
        """
        if pilot
        else """
        ## 6. Run the selected saved-result command
        Any supported command streams stdout/stderr to timestamped `.log` files and process JSON
        under this study's Drive folder. A log is plain text; no duplicate TXT file is needed.
        """,
    )
    cell(
        "code",
        """
        if COMMAND is not None:
            PYTHON = WORKSPACE / ".venv/bin/python"
            subprocess.run([str(PYTHON), "-m", "apexpinn.cloud.process", "--cwd", str(WORKSPACE),
                            "--logs", str(LOG_ROOT), "--", *COMMAND], cwd=WORKSPACE, check=True)
        else:
            print("NOT RUN: planning selection only.")
    """,
    )
    cell(
        "markdown",
        """
        ## 7. Inspect persistent status
        Compare saved timestamps and steps. A stale `running` record does not establish that
        its process is alive; the cell timer and allocated GPU memory are not completion evidence.
        """,
    )
    cell("code", "print(json.dumps(read_status(STUDY_ROOT), indent=2))")
    cell(
        "markdown",
        """
        ## 8. Export saved checkpoints and logs
        Run after the active command has stopped. Save the archive, receipt and SHA-256 together.
        Plan mode normally has no experiment files to export.
        """,
    )
    cell(
        "code",
        """
        from datetime import datetime, timezone

        if not (RUN_ROOT / "declaration.json").is_file():
            print("No saved H2 execution. Nothing to export.")
        else:
            if not (WORKSPACE / ".venv/bin/python").is_file():
                raise RuntimeError("Select report mode to prepare the verified export environment first.")
            EXPORT_TAG = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            EXPORT = DRIVE_ROOT / "exports" / f"{RUN_ID}_{EXPORT_TAG}.zip"
            subprocess.run([str(WORKSPACE / ".venv/bin/python"), "-m", "apexpinn.cloud.transfer",
                            "pack-results", "--root", str(STUDY_ROOT), "--out", str(EXPORT)],
                           cwd=WORKSPACE, check=True)
            print("Archive:", EXPORT)
            print("Receipt:", str(EXPORT) + ".receipt.json")
            print("SHA-256:", file_sha(EXPORT))
    """,
    )
    cell(
        "markdown",
        """
        ## After the bounded preflight

        Inspect the saved preflight receipt, then choose trial_preflight explicitly to measure one
        already-budgeted B1/B3/M1 candidate. Completed trials/fits are reused; a failed slot remains
        consumed. Use execute only after reviewing timing and checkpoints. It runs the selected
        model, not all 80 fits at once. Keep the same unchanged RUN_ID/input identity to continue.
        B1 native state and B3 checkpoint leaves are checked on save/load within each actual fit,
        without extra models or optimizer updates. These checks have not run merely by opening this
        notebook. Stop allocated compute when finished, after verifying the export.
        """
        if pilot
        else """
        ## Before a training handoff

        Choose pilot scope/budget and explicitly declare the B1 interruption recovery policy.
        Completed B1 models are reusable, but interrupted B1 fits stop rather than silently restart.
        Real B1 save/load and B3 checkpoint parity need bounded remote checks. The later execution
        handoff must be separately sealed; changing this notebook's mode cannot enable training.
        Stop the allocated runtime when finished; closing the notebook does not verify that compute stopped.
    """,
    )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {
                "name": "circuit_validation_pilot_v1.ipynb" if pilot else "circuit_validation_v1.ipynb"
            },
        },
    }
