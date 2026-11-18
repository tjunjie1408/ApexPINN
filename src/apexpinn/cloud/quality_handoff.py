"""Prepare an explicit, portable inference-only bundle from verified original archives."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.transfer import pack, safe_name
from apexpinn.contracts import load_decisions
from apexpinn.data.gold import FoldNormalization, build_gold
from apexpinn.eval.fold_review import CORE, pair_rows, read_archive
from apexpinn.eval.quality_anchor import read_method

INPUTS = "data/quality_anchor_inputs"


def verify_workspace(root: Path) -> dict:
    """Recheck the delivered code, input bytes and method before creating/resuming any output."""
    manifest = json.loads((root / "bundle_manifest.json").read_text())
    if manifest["schema"] != "apexpinn.cloud_bundle/v1" or manifest["kind"] != "quality-anchor-input":
        raise ValueError("not a quality-anchor input workspace")
    for name, record in manifest["files"].items():
        path = root / safe_name(name)
        if path.is_symlink() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"workspace changed: {name}")
    return manifest


def prepare(sources_path: Path, review_path: Path, output: Path, *, root: Path) -> dict:
    """Copy only models, development Gold and forecasts needed by the declared pilot; never infer."""
    return _prepare(
        sources_path,
        review_path,
        output,
        root=root,
        method=read_method(root / "configs/quality_anchor_v1.yaml"),
    )


def prepare_extension(
    sources_path: Path,
    review_path: Path,
    output: Path,
    *,
    root: Path,
    snapshot: Path,
    method_version: str = "v1",
) -> dict:
    """Prepare sealed extension sources, including F1 recovery evidence rather than a synthetic job."""
    from apexpinn.eval.quality_anchor_extension import read_declaration

    if method_version not in ("v1", "v2"):
        raise ValueError("only declared extension versions v1 and v2 are supported")
    method, inventory = read_declaration(
        snapshot, root / f"configs/quality_anchor_extension_{method_version}.yaml"
    )
    if digest(review_path) != inventory["original_review_sha256"]:
        raise ValueError("review differs from extension declaration")
    return _prepare(
        sources_path, review_path, output, root=root, method=method, snapshot=snapshot, inventory=inventory
    )


def _prepare(
    sources_path: Path,
    review_path: Path,
    output: Path,
    *,
    root: Path,
    method: dict,
    snapshot: Path | None = None,
    inventory: dict | None = None,
) -> dict:
    if output.exists() or output.with_suffix(output.suffix + ".receipt.json").exists():
        raise FileExistsError(output)
    sources, review = (json.loads(p.read_text()) for p in (sources_path, review_path))
    if digest(Path(sources["baselines"])) != review["provenance"]["baseline_export"]["sha256"]:
        raise ValueError("B0 export differs from reviewed evidence")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "workspace"
        stage.mkdir()
        paths = [
            *sorted((root / "src").rglob("*.py")),
            *[
                root / name
                for name in (
                    "pyproject.toml",
                    "uv.lock",
                    "README.md",
                    "scripts/run_quality_anchor.py",
                    "configs/quality_anchor_v1.yaml",
                    "configs/decisions_v1.yaml",
                    "docs/quality_anchor_v1.md",
                    "notebooks/colab/quality_anchor_v1.ipynb",
                )
            ],
        ]
        if snapshot is not None:
            paths += [
                root / name
                for name in (
                    "scripts/run_quality_anchor_extension.py",
                    "configs/quality_anchor_extension_v1.yaml",
                    "docs/quality_anchor_extension_v1.md",
                    "docs/quality_anchor_extension_run.md",
                    "notebooks/colab/quality_anchor_extension_v1.ipynb",
                )
            ]
            if method["method_id"] == "apexpinn.quality_anchor_extension/v2":
                paths += [
                    root / name
                    for name in (
                        "configs/quality_anchor_extension_v2.yaml",
                        "docs/quality_anchor_extension_v2.md",
                        "docs/quality_anchor_extension_v2_run.md",
                        "notebooks/colab/quality_anchor_extension_v2.ipynb",
                    )
                ]
        for path in paths:
            destination = stage / path.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        if snapshot is not None:
            declared_files = json.loads((snapshot / "declaration.json").read_text())["files"]
            for name in ("declaration.json", "declaration.receipt.json", *declared_files):
                target = stage / "data/quality_anchor_declaration" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(snapshot / name, target)
        inputs = stage / INPUTS
        inputs.mkdir(parents=True)
        shutil.copyfile(root / "configs/decisions_v1.yaml", inputs / "decisions.yaml")
        base, base_proof = read_archive(Path(sources["input_archive"]), Path(sources["input_receipt"]))
        provenance = {
            "review_sha256": digest(review_path),
            "base_archive_sha256": base_proof["sha256"],
            "baseline_export_sha256": digest(Path(sources["baselines"])),
            "folds": {},
        }
        extension_cases = []
        with base:
            gold_manifest = json.loads(base.read("data/gold_development_frozen_v1/phi_mid/manifest.json"))
            carrier = base.read("data/gold_development_frozen_v1/phi_mid/F1/laps.parquet")
            (inputs / "base_gold.parquet").write_bytes(carrier)
            carrier_frame = pq.read_table(io.BytesIO(carrier)).to_pandas()
            decisions = load_decisions(inputs / "decisions.yaml")
            provenance["gold_reconstruction"] = "Original F1 parquet carrier plus archived per-fold transform"
            for fold in method["folds"]:
                entry = next(e for e in sources["folds"] if e["fold"] == fold)
                archive, proof = read_archive(Path(entry["archive"]), Path(entry["receipt"]))
                if proof["sha256"] != review["provenance"]["archives"][fold]["sha256"]:
                    raise ValueError("original fold archive differs from reviewed evidence")
                if inventory is not None and (
                    proof["sha256"] != inventory["folds"][fold]["archive_sha256"]
                    or entry.get("prefix", "") != inventory["folds"][fold]["archive_prefix"]
                ):
                    raise ValueError("extension archive/prefix differs from sealed inventory")
                folder = inputs / fold
                folder.mkdir()
                with archive:
                    prefix = entry.get("prefix", "")
                    declaration = json.loads(archive.read(prefix + "declaration.json"))
                    if digest(root / "configs/decisions_v1.yaml") != declaration["identity"]["config_sha256"]:
                        raise ValueError("original frozen decisions file changed")
                    for name in (*CORE, "contracts.py"):
                        relative = "src/apexpinn/" + name
                        expected = declaration["identity"]["source_sha256"][relative]
                        archived = archive.read(prefix + "source/" + relative)
                        if (
                            hashlib.sha256(archived).hexdigest() != expected
                            or digest(root / relative) != expected
                        ):
                            raise ValueError(f"numerical source differs from original: {relative}")
                    job_prefix = prefix + f"jobs/M2_{fold}_mid_main/"
                    recovered = inventory is not None and not inventory["folds"][fold]["native_job_present"]
                    for name in (
                        "forecasts.jsonl",
                        "origin_audit.jsonl",
                        "selection.json" if recovered else "job.json",
                    ):
                        (folder / name).write_bytes(archive.read(job_prefix + name))
                    if recovered:
                        recovery_path = Path(entry["recovered_review"])
                        if digest(recovery_path) != inventory["folds"][fold]["recovery"]["review_sha256"]:
                            raise ValueError("F1 recovery evidence differs from sealed inventory")
                        shutil.copyfile(recovery_path, folder / "recovered_review.json")
                    (folder / "declaration.json").write_bytes(archive.read(prefix + "declaration.json"))
                    for member in range(5):
                        for name in ("fit.json", "model.eqx", "calibrated_model.eqx"):
                            relative = f"final/member_{member}/{name}"
                            target = folder / relative
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(archive.read(job_prefix + relative))
                if inventory is not None:
                    expected = inventory["folds"][fold]
                    for name, hash_key in (
                        ("declaration.json", "declaration_sha256"),
                        ("forecasts.jsonl", "forecast_sha256"),
                    ):
                        if digest(folder / name) != expected[hash_key]:
                            raise ValueError("extension declaration/forecasts differ from inventory")
                    for record in expected["original_members"]:
                        member = folder / "final" / f"member_{record['member']}"
                        for name, hash_key in (
                            ("fit.json", "fit_sha256"),
                            ("model.eqx", "raw_model_sha256"),
                            ("calibrated_model.eqx", "calibrated_model_sha256"),
                        ):
                            if digest(member / name) != record[hash_key]:
                                raise ValueError("extension member payload differs from inventory")
                if hashlib.sha256(carrier).hexdigest() != declaration["identity"]["gold_sha256"]["mid/F1"]:
                    raise ValueError("original common Gold carrier differs from model provenance")
                normalization = gold_manifest["folds"][fold]["normalization"]
                write_json(folder / "normalization.json", normalization)
                baseline = pq.read_table(
                    Path(sources["baselines"]), filters=[("fold", "=", fold), ("model", "=", "B0")]
                ).to_pylist()
                (folder / "B0.jsonl").write_text(
                    "".join(json.dumps(row, allow_nan=False) + "\n" for row in baseline), encoding="utf-8"
                )
                original = [
                    json.loads(line) for line in (folder / "forecasts.jsonl").read_text().splitlines()
                ]
                h5 = [r for r in original if r["horizon"] == 5]
                stats = FoldNormalization(**{k: v for k, v in normalization.items() if k != "constant_range"})
                rebuilt = build_gold(carrier_frame, stats, decisions)
                frame_hash = hashlib.sha256(
                    pd.util.hash_pandas_object(rebuilt, index=False).to_numpy().tobytes()
                ).hexdigest()
                if any(
                    r["instrument"]["gold_hash"] != frame_hash
                    or r["instrument"]["normalization_hash"] != stats.training_rows_sha256
                    for r in h5
                ):
                    raise ValueError("archived normalization cannot reproduce the original evaluation frame")
                pair_rows(h5, [r for r in baseline if r["horizon"] == 5])
                if inventory is not None:
                    extension_cases.extend({"M2": r} for r in h5)
                if len(h5) != method["expected_origins"][fold]:
                    raise ValueError("pilot count differs; do not change the population")
                provenance["folds"][fold] = {
                    "archive_sha256": proof["sha256"],
                    "expected_h5_origins": len(h5),
                    "reconstructed_gold_hash": frame_hash,
                    "normalization_hash": stats.training_rows_sha256,
                }
                if inventory is not None:
                    # Availability only: the hosted runner still uses guarded past-only compound contexts.
                    compound = rebuilt.groupby("stint_id")["compound_c"].first().to_dict()
                    availability = {}
                    for value in sorted({compound[r["stint_id"]] for r in h5}):
                        available = [r for r in baseline if compound[r["stint_id"]] == value]
                        seed = min(
                            (r for r in available if r["horizon"] == 1),
                            key=lambda r: tuple(
                                r[k] for k in ("fold", "event_id", "stint_id", "t0", "horizon", "phi")
                            ),
                            default=None,
                        )
                        availability[value] = {
                            str(h): sum(
                                r["horizon"] == h
                                and seed is not None
                                and (r["stint_id"], r["t0"]) != (seed["stint_id"], seed["t0"])
                                for r in available
                            )
                            for h in ((3, 5, 10) if method["method_id"].endswith("/v2") else (3, 10))
                        }
                    provenance["folds"][fold]["B0_independent_control_availability"] = availability
        write_json(inputs / "provenance.json", provenance)
        readiness = None
        if inventory is not None:
            from apexpinn.eval.quality_anchor_extension import order_cases, source_readiness

            order_cases(extension_cases, inventory)
            readiness = source_readiness(inputs, method)
        pack(stage, [p for p in stage.rglob("*") if p.is_file()], output, kind="quality-anchor-input")
    return {
        "archive": str(output),
        "sha256": digest(output),
        "bytes": output.stat().st_size,
        "method": method["method_id"],
        "fits": 0,
        "model_execution": "NOT RUN",
        **({"operational_readiness": readiness} if readiness is not None else {}),
    }
