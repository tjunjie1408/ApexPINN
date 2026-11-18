"""Seal the circuit-validation pilot inputs and package them for Colab."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.cloud.circuit_validation_handoff import (
    GOLD,
    _validate_inputs,
    input_names,
    notebook,
)
from apexpinn.cloud.circuit_validation_handoff import (
    read_status as read_status,
)
from apexpinn.cloud.transfer import pack, safe_name, unpack

KIND = "h2-f1-pilot-input"
METHOD = "configs/h2_f1_pilot_v1.yaml"
DECLARATION = "data/h2_f1_pilot_declaration"
SEAL = DECLARATION + "/execution_seal.json"
PARTITION = DECLARATION + "/partition.json"
INPUT_NAME = "h2_f1_pilot_v1_inputs.zip"
READY_NAME = "h2_f1_pilot_v1_ready.ipynb"


def seal_identity(
    root: Path, method_path: Path, method: dict, config: Path, payload: Path, partition: dict
) -> dict:
    """One canonical identity shared by the local sealer and remote execution validation."""
    source = {
        p.relative_to(root).as_posix(): digest(p)
        for directory in (root / "src/apexpinn", root / "scripts")
        for p in sorted(directory.rglob("*.py"))
    }
    return {
        "schema": "apexpinn.h2_execution_seal/v1",
        "status": "sealed_for_user_execution",
        "execution_id": method["execution_id"],
        "method_sha256": digest(method_path),
        "base_method_sha256": method["base_method_sha256"],
        "config_sha256": digest(config),
        "gold_sha256": digest(payload),
        "partition_sha256": identity(partition),
        "source_sha256": source,
        "execution_scope": {
            "models": method["models"],
            "folds": method["folds"],
            "phi_label": method["phi_label"],
            "fit_budget": method["fit_budget"],
            "B1_interruption_policy": method["B1_interruption_policy"],
        },
        "G0_sha256": digest(root / "experiments/g0_development_20261103/acceptance.json"),
        "G1_sha256": digest(root / "experiments/g1_real_20261103/acceptance.json"),
        "prerequisites_sha256": {
            p: digest(root / p) for p in ("reports/s1_identifiability.md", "experiments/pivots.md")
        },
        "dependencies_sha256": {p: digest(root / p) for p in ("pyproject.toml", "uv.lock")},
    }


def verify_workspace(root: Path) -> dict:
    manifest = json.loads((root / "bundle_manifest.json").read_text())
    if manifest.get("schema") != "apexpinn.cloud_bundle/v1" or manifest.get("kind") != KIND:
        raise ValueError("not a circuit validation F1 pilot workspace")
    required = {METHOD, SEAL, PARTITION, "h2_pilot_handoff.json"}
    if not required <= set(manifest["files"]):
        raise ValueError("pilot manifest omits required sealed payloads")
    for name, record in manifest["files"].items():
        path = root / safe_name(name)
        if path.is_symlink() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"H2 pilot payload changed: {name}")
    metadata = json.loads((root / "h2_pilot_handoff.json").read_text())
    seal = json.loads((root / SEAL).read_text())
    partition = json.loads((root / PARTITION).read_text())
    if (
        metadata.get("schema") != "apexpinn.h2_f1_pilot_handoff/v1"
        or metadata.get("user_launched_execution_enabled") is not True
    ):
        raise ValueError("unsupported pilot handoff")
    expected = seal_identity(
        root,
        root / METHOD,
        metadata["method"],
        root / "configs/decisions_v1.yaml",
        root / GOLD / "F1/laps.parquet",
        partition,
    )
    if seal != expected or metadata["seal_sha256"] != digest(root / SEAL):
        raise ValueError("circuit validation pilot seal/source/data/scope identity differs")
    if seal["execution_scope"] != {
        "models": ["M1", "B1", "B3"],
        "folds": ["F1"],
        "phi_label": "mid",
        "fit_budget": {"M1": 30, "B1": 25, "B3": 25, "total": 80},
        "B1_interruption_policy": "stop_preserve_require_separate_recovery",
    }:
        raise ValueError("circuit validation pilot scope differs from user approval")
    return metadata


def inspect_plan(root: Path, *, fold: str, model: str | None) -> dict:
    method = verify_workspace(root)["method"]
    if fold not in method["folds"] or (model is not None and model not in method["models"]):
        raise ValueError("selection is outside the approved F1 pilot scope")
    models = method["models"] if model is None else [model]
    return {
        "status": "NOT RUN",
        "execution_id": method["execution_id"],
        "approved_models": method["models"],
        "approved_folds": method["folds"],
        "jobs": [[m, fold] for m in models],
        "conditional_fresh_fit_slots": sum(method["fit_budget"][m] for m in models),
        "approved_total_fit_slots": 80,
        "preflight_fits": 0,
        "trial_preflight_pending_slots": 1,
        "runtime_hours": "Unknown",
        "B1_interruption_policy": method["B1_interruption_policy"],
        "full_H2_or_G2_acceptance": False,
    }


def command_for_mode(root: Path, mode: str, run_root: Path, *, fold: str, model: str | None) -> list[str]:
    inspect_plan(root, fold=fold, model=model)
    python = str(root / ".venv/bin/python")
    if mode == "report":
        path = run_root / "declaration.json"
        if not path.exists() or json.loads(path.read_text()).get("schema") != "apexpinn.h2_execution/v1":
            raise ValueError("no saved circuit validation pilot to report")
        return [python, "scripts/run_circuit_validation.py", "--report-only", "--out", str(run_root)]
    command = [python, "scripts/run_circuit_validation.py", "--method", METHOD]
    if mode == "plan":
        return [*command, "--plan", "--fold", fold, *(["--model", model] if model else [])]
    if mode not in ("preflight", "trial_preflight", "execute") or model is None:
        raise ValueError("select a supported pilot mode and exactly one model")
    return [
        *command,
        "--preflight" if mode == "preflight" else "--execute",
        "--seal",
        str(root / SEAL),
        "--out",
        str(run_root),
        "--model",
        model,
        "--fold",
        fold,
        *(["--max-trials-this-call", "1"] if mode == "trial_preflight" else []),
    ]


def prepare(root: Path, output: Path) -> dict:
    """Seal declared metadata/source identities and package without fitting or normalization estimation."""
    import pandas as pd

    from apexpinn.contracts import load_decisions
    from apexpinn.data.circuit_partition import PARTITION_COLUMNS, make_partition
    from apexpinn.train.circuit_validation import read_spec

    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    _validate_inputs(root)
    method = read_spec(root / METHOD, repository=root)
    decisions = load_decisions(root / "configs/decisions_v1.yaml")
    carrier = root / GOLD / "F1/laps.parquet"
    metadata_frame = pd.read_parquet(carrier, columns=list(PARTITION_COLUMNS))
    partition = make_partition(metadata_frame, decisions)
    seal = seal_identity(root, root / METHOD, method, root / "configs/decisions_v1.yaml", carrier, partition)
    names = input_names(root) + [METHOD, "docs/circuit_validation_pilot_v1.md"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        temporary = Path(temporary)
        stage, product = temporary / "workspace", temporary / "product"
        product.mkdir()
        for name in names:
            source = root / safe_name(name)
            if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(root):
                raise ValueError("pilot inputs must be ordinary project files")
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        write_json(stage / SEAL, seal)
        write_json(stage / PARTITION, partition)
        write_json(
            stage / "h2_pilot_handoff.json",
            {
                "schema": "apexpinn.h2_f1_pilot_handoff/v1",
                "method": method,
                "seal_sha256": digest(stage / SEAL),
                "user_launched_execution_enabled": True,
                "execution": "NOT RUN",
                "scope": "F1 engineering pilot only; not full H2/T13/G2",
            },
        )
        archive = product / INPUT_NAME
        manifest = pack(stage, [p for p in stage.rglob("*") if p.is_file()], archive, kind=KIND)
        sha = digest(archive)
        unpack(archive, temporary / "restored", expected_sha256=sha, kind=KIND)
        verify_workspace(temporary / "restored")
        write_json(product / READY_NAME, notebook(profile="pilot", input_name=INPUT_NAME, input_sha256=sha))
        declaration = product / "declaration"
        write_json(declaration / "execution_seal.json", seal)
        write_json(declaration / "partition.json", partition)
        shutil.copyfile(root / METHOD, declaration / "method.yaml")
        write_json(
            declaration / "receipt.json",
            {"files": {p.name: digest(p) for p in declaration.iterdir() if p.is_file()}},
        )
        result = {
            "schema": "apexpinn.h2_f1_pilot_preparation/v1",
            "status": "SEALED_PREPARED_NOT_RUN",
            "sha256": sha,
            "archive_bytes": archive.stat().st_size,
            "payloads": len(manifest["files"]),
            "seal_sha256": digest(stage / SEAL),
            "ready_notebook_sha256": digest(product / READY_NAME),
            "scope": seal["execution_scope"],
            "default_mode": "preflight",
            "default_model": "B1",
            "model_fits_started": 0,
            "normalization_estimation": "NOT RUN",
            "upload": "NOT RUN",
        }
        write_json(product / "preparation.json", result)
        product.rename(output)
    return result
