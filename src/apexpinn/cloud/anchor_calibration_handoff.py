"""Archive-only transport for the separately declared clean F3 anchor calibration."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import yaml

from apexpinn.cloud.artifacts import digest
from apexpinn.cloud.transfer import pack, safe_name
from apexpinn.eval.fold_review import CORE, read_archive

METHOD = "configs/anchor_calibration_f3_v1.yaml"
INPUTS = "data/anchor_calibration_inputs"
DECLARATION = "data/anchor_calibration_declaration"
LOCAL_DECLARATION = "data/method_declarations/anchor_calibration_f3_v1_20261115"
RECEIPT_SHA256 = "24249af7677f8c69f7d463f575f69b337d8f45f85c77e239b62f3bf719b08934"
KIND = "anchor-calibration-input"


def read_declaration(snapshot: Path, method_path: Path) -> tuple[dict, dict]:
    receipt = snapshot / "declaration.receipt.json"
    if digest(receipt) != RECEIPT_SHA256:
        raise ValueError("sealed calibration declaration receipt changed")
    for name, expected in json.loads(receipt.read_text())["files"].items():
        if digest(snapshot / safe_name(name)) != expected:
            raise ValueError("sealed calibration declaration payload changed")
    if method_path.read_bytes() != (snapshot / Path(METHOD).name).read_bytes():
        raise ValueError("method differs from sealed calibration declaration")
    method = yaml.safe_load(method_path.read_text())
    inventory = json.loads((snapshot / "artifact_inventory.json").read_text())
    if inventory["method_sha256"] != digest(method_path):
        raise ValueError("calibration inventory and method differ")
    return method, inventory


def verify_workspace(root: Path) -> dict:
    manifest = json.loads((root / "bundle_manifest.json").read_text())
    if manifest["schema"] != "apexpinn.cloud_bundle/v1" or manifest["kind"] != KIND:
        raise ValueError("not an anchor-calibration input workspace")
    for name, expected in manifest["files"].items():
        path = root / safe_name(name)
        if (
            path.is_symlink()
            or path.stat().st_size != expected["bytes"]
            or digest(path) != expected["sha256"]
        ):
            raise ValueError(f"workspace payload changed: {name}")
    method, inventory = read_declaration(root / DECLARATION, root / METHOD)
    parent = root / INPUTS / "parent"
    declaration = json.loads((parent / "declaration.json").read_text())
    if digest(parent / "declaration.json") != method["parent_declaration_sha256"]:
        raise ValueError("clean parent declaration changed")
    for name in (*CORE, "contracts.py"):
        filename = "src/apexpinn/" + name
        if digest(root / filename) != declaration["identity"]["source_sha256"][filename]:
            raise ValueError(f"parent numerical source changed: {filename}")
    parent_manifest = json.loads((parent / "bundle_manifest.json").read_text())
    if digest(parent / "bundle_manifest.json") != inventory["parent_manifest_archive_sha256"]:
        raise ValueError("parent archive manifest changed")
    for path in parent.rglob("*"):
        if path.is_file() and path.name != "bundle_manifest.json":
            name = path.relative_to(parent).as_posix()
            if digest(path) != parent_manifest["files"][name]["sha256"]:
                raise ValueError(f"clean parent payload changed: {name}")
    if digest(root / INPUTS / "base_gold.parquet") != inventory["gold_carrier"]["sha256"]:
        raise ValueError("parent Gold carrier changed")
    if digest(root / "configs/t13_cloud_v1.yaml") != declaration["identity"]["base_method_sha256"]:
        raise ValueError("parent model architecture specification changed")
    if digest(root / "configs/decisions_v1.yaml") != declaration["identity"]["config_sha256"]:
        raise ValueError("parent frozen decisions changed")
    return manifest


def prepare(
    parent_archive: Path,
    parent_receipt: Path,
    input_archive: Path,
    input_receipt: Path,
    snapshot: Path,
    output: Path,
    *,
    root: Path,
) -> dict:
    """Copy an explicit subset of verified archives; never load models or execute forecasts."""
    method, inventory = read_declaration(snapshot, root / METHOD)
    if output.exists() or output.with_suffix(output.suffix + ".receipt.json").exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    parent, proof = read_archive(parent_archive, parent_receipt)
    with parent, tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        if proof["sha256"] != method["parent_archive_sha256"]:
            raise ValueError("wrong clean-calibration parent archive")
        parent_identity = json.loads(parent.read("declaration.json"))["identity"]
        for name in (*CORE, "contracts.py"):
            filename = "src/apexpinn/" + name
            if digest(root / filename) != parent_identity["source_sha256"][filename]:
                raise ValueError(f"parent numerical source changed before packaging: {filename}")
        stage = Path(temporary)
        sources = [*sorted((root / "src").rglob("*.py"))]
        sources += [
            root / name
            for name in (
                METHOD,
                "configs/decisions_v1.yaml",
                "configs/t13_cloud_v1.yaml",
                "pyproject.toml",
                "uv.lock",
                "README.md",
                "scripts/run_anchor_calibration.py",
                "docs/anchor_calibration_f3_v1.md",
                "docs/anchor_calibration_f3_run.md",
            )
        ]
        for source in sources:
            destination = stage / source.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        for source in snapshot.iterdir():
            if source.is_file():
                destination = stage / DECLARATION / source.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
        names = ["declaration.json", "normalization.json", "selection.json", "bundle_manifest.json"]
        names += [f"members/member_{i}/{name}" for i in range(5) for name in ("fit.json", "model.eqx")]
        names += [
            f"forecasts/{role}/{name}"
            for role in ("calibration_raw", "test_raw")
            for name in ("forecasts.jsonl", "receipt.json")
        ]
        for name in names:
            destination = stage / INPUTS / "parent" / safe_name(name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(parent.read(name))
        original, input_proof = read_archive(input_archive, input_receipt)
        with original:
            if input_proof["sha256"] != inventory["gold_carrier"]["archive_sha256"]:
                raise ValueError("wrong original input archive")
            (stage / INPUTS / "base_gold.parquet").write_bytes(
                original.read(inventory["gold_carrier"]["member"])
            )
        manifest = pack(stage, [p for p in stage.rglob("*") if p.is_file()], output, kind=KIND)
    return {"status": "PREPARED_NOT_RUN", "sha256": digest(output), "payloads": len(manifest["files"])}
