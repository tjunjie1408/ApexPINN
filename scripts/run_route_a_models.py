"""Plan or run the Route A development study on a user-launched remote GPU."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import pandas as pd  # noqa: E402

from apexpinn.cloud.artifacts import digest, write_json  # noqa: E402
from apexpinn.contracts import Decisions, load_decisions  # noqa: E402
from apexpinn.train.cloud_checkpoint import require_remote_gpu  # noqa: E402
from apexpinn.train.route_a_study import MODES, plan_route_a_jobs, read_route_a_method, run_route_a_job  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _verify_development_inputs(
    config: Path, gold_root: Path, decisions: Decisions, label: str
) -> tuple[Path, dict]:
    g0_path = REPO / "experiments/g0_development_20261103/acceptance.json"
    g1_path = REPO / "experiments/g1_real_20261103/acceptance.json"
    g1_review = g1_path.with_name("review.json")
    g0, g1 = (json.loads(path.read_text()) for path in (g0_path, g1_path))
    if (
        decisions.status != "frozen"
        or g0["quantity"]["gate"] != "G0"
        or g0["quantity"]["status"] != "PASS"
        or g1["conditions"]["G0"] != "PASS"
        or g1["conditions"]["G1"] != "PASS"
    ):
        raise ValueError("Route A requires frozen decisions and accepted G0/G1 evidence")
    config_hash = digest(config)
    if config_hash != g0["instrument"]["current_config_sha256"]:
        raise ValueError("decisions config differs from accepted G0")
    review_hash = digest(g1_review)
    if review_hash != g1["instrument"]["review_sha256"]:
        raise ValueError("G1 review hash differs from its acceptance record")

    manifest_path = gold_root / f"phi_{label}" / "manifest.json"
    manifest_hash = digest(manifest_path)
    if manifest_hash != g0["phi"][label]["gold_manifest_sha256"]:
        raise ValueError("Gold manifest differs from accepted G0")
    manifest = json.loads(manifest_path.read_text())
    if set(manifest["folds"]) != decisions.folds.keys():
        raise ValueError("Gold manifest fold set differs from frozen decisions")
    parquet_hashes = {}
    for fold, meta in manifest["folds"].items():
        path = manifest_path.parent / fold / "laps.parquet"
        expected = meta["files"]["laps.parquet"]["sha256"]
        if digest(path) != expected:
            raise ValueError(f"Gold parquet hash differs from accepted G0: {fold}")
        parquet_hashes[fold] = expected
    # Each accepted fold parquet retains all development laps. Job preprocessing is refitted.
    first_fold = next(iter(decisions.folds))
    return manifest_path.parent / first_fold / "laps.parquet", {
        "config_sha256": config_hash,
        "G0_sha256": digest(g0_path),
        "G1_sha256": digest(g1_path),
        "G1_review_sha256": review_hash,
        "gold_manifest_sha256": manifest_hash,
        "gold_sha256": parquet_hashes,
    }


def _verify_device(method: dict) -> tuple[str, list]:
    runtime = os.environ.get("APEXPINN_REMOTE_RUNTIME")
    if runtime not in method["supported_runtimes"]:
        raise RuntimeError("Route A requires a supported remote runtime")
    require_remote_gpu()
    devices = jax.devices()
    if (
        ".".join(platform.python_version_tuple()[:2]) != method["python"]
        or len(devices) != 1
        or devices[0].platform != "gpu"
        or not jax.config.x64_enabled
    ):
        raise RuntimeError("Route A requires Python 3.12 and one visible float64 GPU")
    probe = jax.device_put(jnp.ones(2, dtype=jnp.float64), devices[0])
    total = jnp.sum(probe).block_until_ready()
    if total.dtype != jnp.float64 or total.devices() != {devices[0]} or float(total) != 2.0:
        raise RuntimeError("Route A float64 GPU probe failed")
    return runtime, devices


def _declare(out: Path, method_path: Path, config: Path, method: dict, plan: dict, run_id: dict) -> dict:
    snapshot_files = {
        path.relative_to(REPO).as_posix(): path
        for folder in ("src/apexpinn", "scripts")
        for path in sorted((REPO / folder).rglob("*.py"))
    }
    snapshot_files.update({"m2_route_a_v1.yaml": method_path, "decisions_v1.yaml": config})
    hashes = {name: digest(path) for name, path in snapshot_files.items()}
    expected = {**run_id, "source_sha256": hashes}
    if expected["method_sha256"] != hashes["m2_route_a_v1.yaml"]:
        raise ValueError("Route A method changed after parsing")
    if expected["config_sha256"] != hashes["decisions_v1.yaml"]:
        raise ValueError("decisions config changed after verification")
    declaration = out / "declaration.json"
    snapshot = out / "source"
    if declaration.exists():
        if json.loads(declaration.read_text())["identity"] != expected:
            raise ValueError("Route A code/data/method/backend changed; choose a new output directory")
        for name, sha256 in hashes.items():
            if not (snapshot / name).is_file() or digest(snapshot / name) != sha256:
                raise ValueError(f"Route A snapshot hash mismatch: {name}")
    else:
        if out.exists() and any(path != snapshot for path in out.iterdir()):
            raise ValueError("nonempty output has no Route A declaration")
        for name, path in snapshot_files.items():
            copied = snapshot / name
            copied.parent.mkdir(parents=True, exist_ok=True)
            copied.write_bytes(path.read_bytes())
            if digest(copied) != hashes[name]:
                raise ValueError(f"Route A source changed while snapshotting: {name}")
        write_json(
            declaration,
            {
                "schema": "apexpinn.route_a_declaration/v1",
                "identity": expected,
                "method": method,
                "initial_plan": plan,
                "dataset_split": "development",
                "G2": "NOT RUN",
            },
        )
    return expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", type=Path, default=Path("configs/m2_route_a_v1.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/decisions_v1.yaml"))
    parser.add_argument("--gold-root", type=Path, default=Path("data/gold_development_frozen_v1"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--fold", action="append")
    parser.add_argument("--phi", choices=("mid",), default="mid")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args(argv)
    method_hash = digest(args.method)
    config_hash = digest(args.config)
    method, decisions = read_route_a_method(args.method), load_decisions(args.config)
    plan = plan_route_a_jobs(method, decisions, mode=args.mode, folds=args.fold, phis=(args.phi,))
    if args.plan:
        print(json.dumps(plan, indent=2))
        return 0
    if args.out is None:
        parser.error("--out is required for execution")
    segment_started = time.monotonic()
    runtime, devices = _verify_device(method)
    parquet, inputs = _verify_development_inputs(args.config, args.gold_root, decisions, args.phi)
    if inputs["config_sha256"] != config_hash:
        raise ValueError("decisions config changed after parsing")
    frame = pd.read_parquet(parquet)
    if digest(parquet) != inputs["gold_sha256"][parquet.parent.name]:
        raise ValueError("Gold parquet changed while loading")
    if (
        frame.empty
        or "dataset_split" not in frame
        or not frame.dataset_split.eq(method["dataset_split"]).fillna(False).all()
        or not frame.session_id.isin(decisions.dev_events).all()
        or not frame.season.isin((2023, 2024)).all()
    ):
        raise ValueError("Route A accepts only declared 2023 and 2024 development rows")
    run_id = _declare(
        args.out,
        args.method,
        args.config,
        method,
        plan,
        {
            **inputs,
            "method_sha256": method_hash,
            "runtime": runtime,
            "python": method["python"],
            "float64_device_probe": "PASS",
            "devices": [f"{device}:{device.device_kind}" for device in devices],
            "versions": {
                package: importlib.metadata.version(package)
                for package in ("jax", "jaxlib", "equinox", "optax", "diffrax", "numpy", "pandas")
            },
        },
    )
    deadline_key = "APEXPINN_SESSION_DEADLINE"
    previous = os.environ.get(deadline_key)
    if runtime == "kaggle":
        target = segment_started + 10 * 3600
        os.environ[deadline_key] = str(min(target, float(previous)) if previous is not None else target)
    try:
        for job in plan["jobs"]:
            result = run_route_a_job(frame, decisions, method, args.out, **job, run_id=run_id)
            print(json.dumps({"job": job, "status": result["status"], "metrics": len(result["metrics"])}))
    finally:
        if previous is None:
            os.environ.pop(deadline_key, None)
        else:
            os.environ[deadline_key] = previous
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
