"""Build and verify a Route A Kaggle input ZIP and notebook from a local checkout."""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.kaggle_inputs import stage_inputs
from apexpinn.cloud.route_a_kaggle_runner import (
    FOLDS,
    MAX_SEGMENT_HOURS,
    METHOD_PATH,
    MODES,
    route_a_model_command,
    route_a_slug,
)
from apexpinn.cloud.transfer import PRIVATE_EXPORT_DOCS, pack
from apexpinn.contracts import Decisions, load_decisions
from apexpinn.train.route_a_study import plan_route_a_jobs, read_route_a_method

G0 = "experiments/g0_development_20261103/acceptance.json"
G1 = "experiments/g1_real_20261103/acceptance.json"
G1_REVIEW = "experiments/g1_real_20261103/review.json"
EVIDENCE = (G0, G1, G1_REVIEW, "experiments/pivots.md", "reports/s1_identifiability.md")
CONFIG = "configs/decisions_v1.yaml"
GOLD = Path("data/gold_development_frozen_v1/phi_mid")
BASELINES = Path("data/cloud_baselines/phi_mid")
PLAN_BUDGET = {"tuning_trials": 8, "calibration_fits": 5, "final_fits": 5, "total_fits": 18}


def build_notebook(
    bundle_sha: str,
    manifest_sha: str,
    *,
    mode: str = "loco",
    fold: str | None = "F4",
    phi: str = "mid",
    segment_hours: float = MAX_SEGMENT_HOURS,
) -> dict:
    """Render the verified bootstrap and a launch-disabled training cell."""
    slug = route_a_slug(mode, fold, phi)
    archive_name = f"apexpinn_route_a_{slug}_kaggle_v1.zip"
    budget_checks = "\n".join(f"assert plan[{key!r}] == {count}, plan" for key, count in PLAN_BUDGET.items())
    cells = []

    def cell(kind: str, source: str) -> None:
        item = {
            "id": hashlib.sha256(source.encode()).hexdigest()[:12],
            "cell_type": kind,
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            ast.parse(source)
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell(
        "markdown",
        f"""# ApexPINN Route A / {slug}

Prepared, NOT RUN. Use a private Kaggle notebook and attach `{archive_name}` as a private Dataset.
Select GPU T4 x2 and enable Internet. The runner exposes one T4 and requires Python 3.12 and float64.
Setup verifies the intact ZIP or the expanded Dataset before importing its source.
""",
    )
    cell(
        "code",
        f"""import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

assert sys.platform == 'linux' and os.environ.get('KAGGLE_KERNEL_RUN_TYPE'), 'Hosted Kaggle required'
os.environ.update(APEXPINN_REMOTE_RUNTIME='kaggle', CUDA_VISIBLE_DEVICES='0')
BUNDLE_SHA = {bundle_sha!r}
MANIFEST_SHA = {manifest_sha!r}
INPUT_ROOT = Path('/kaggle/input')
WORKSPACE = Path('/tmp/apexpinn_route_a_{slug}_' + MANIFEST_SHA[:16])
WORKING = Path('/kaggle/working')
MODE, FOLD, PHI = {mode!r}, {fold!r}, {phi!r}

{inspect.getsource(stage_inputs)}
stage_inputs(INPUT_ROOT, WORKSPACE, archive_name={archive_name!r}, archive_sha256=BUNDLE_SHA,
             manifest_sha256=MANIFEST_SHA, kind='input')
sys.path.insert(0, str(WORKSPACE / 'src'))
""",
    )
    cell(
        "code",
        f"""from apexpinn.cloud.runtime import require_kaggle_environment
from apexpinn.cloud.route_a_kaggle_runner import route_a_model_command

require_kaggle_environment()
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', 'uv==0.12.1'], check=True)
UV = shutil.which('uv')
assert UV, 'uv installation did not expose its executable'
subprocess.run([UV, 'sync', '--frozen', '--extra', 'cuda', '--no-dev', '--python', '3.12'],
               cwd=WORKSPACE, check=True)
PYTHON = WORKSPACE / '.venv/bin/python'
subprocess.run([str(PYTHON), '-c',
    "import jax; jax.config.update('jax_enable_x64', True); "
    "import jax.numpy as jnp; "
    "from apexpinn.train.cloud_checkpoint import require_remote_gpu; "
    "require_remote_gpu(); "
    "probe = jnp.ones(2, dtype=jnp.float64).sum().block_until_ready(); "
    "assert probe.dtype == jnp.float64 and probe.devices() == set(jax.devices()) and float(probe) == 2.0; "
    "print(jax.devices(), 'float64:', jax.config.x64_enabled)"],
    cwd=WORKSPACE, check=True)

selected = subprocess.run(
    route_a_model_command(PYTHON, WORKING / 'unused-plan-output', mode=MODE, fold=FOLD, phi=PHI) + ['--plan'],
    cwd=WORKSPACE, check=True, capture_output=True, text=True)
plan = json.loads(selected.stdout)
assert plan['status'] == 'NOT RUN', plan
assert plan['jobs'] == [{{'mode': MODE, 'fold': FOLD, 'phi_label': PHI}}], plan
{budget_checks}
print(json.dumps(plan, indent=2))
""",
    )
    cell(
        "code",
        f"""RUN_TRAINING = False
START_NEW_RUN = True
SEGMENT_HOURS = {segment_hours!r}
RESUME_ARCHIVE = ''
RESUME_SHA256 = ''
""",
    )
    cell(
        "code",
        """if RUN_TRAINING:
    from apexpinn.cloud.kaggle_runner import resolve_resume
    from apexpinn.cloud.route_a_kaggle_runner import route_a_slug, run_route_a_segment

    assert bool(RESUME_ARCHIVE) == bool(RESUME_SHA256), 'Provide both resume values'
    assert bool(RESUME_ARCHIVE) != START_NEW_RUN, 'Choose a new run or an explicit resume'
    if START_NEW_RUN:
        assert not (WORKING / f'apexpinn_route_a_{route_a_slug(MODE, FOLD, PHI)}_kaggle_v1').exists(), (
            'Use a fresh Kaggle session for a new run'
        )
    with tempfile.TemporaryDirectory(dir=WORKSPACE.parent) as temporary:
        resume = None
        if RESUME_ARCHIVE:
            resume = resolve_resume(INPUT_ROOT, RESUME_ARCHIVE, RESUME_SHA256, Path(temporary))
        result = run_route_a_segment(
            PYTHON, WORKSPACE, WORKING, bundle_manifest_sha256=MANIFEST_SHA,
            mode=MODE, fold=FOLD, phi=PHI, hours=SEGMENT_HOURS,
            resume=resume, resume_sha256=RESUME_SHA256 or None,
        )
    print(json.dumps(result, indent=2))
else:
    print('NOT RUN. Setup only; set RUN_TRAINING=True when ready.')
""",
    )
    cell(
        "markdown",
        """## Preserve outputs before ending the session

When you choose to launch training, set `RUN_TRAINING = True` and use Save Version > Save & Run All.
The segment deadline is cooperative and an in-flight operation can extend past it.
Verify the saved version's Output tab. Download and preserve `exports/*.zip`, its receipt, summary,
and ZIP SHA-256. For a paused segment, also keep the matching `.resume.txt`.

For a resume, attach the prior version's outputs or upload the `.resume.txt` copy as a private Dataset.
Keep the original input Dataset attached. Set `START_NEW_RUN = False` and provide the exact ZIP or
`.resume.txt` filename and the original ZIP SHA-256.
""",
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _copy_payload(repo: Path, payload: Path) -> None:
    fixed = (
        *map(Path, (*EVIDENCE, "pyproject.toml", "uv.lock", "README.md", CONFIG, METHOD_PATH)),
        GOLD / "manifest.json",
        *(GOLD / fold / "laps.parquet" for fold in FOLDS),
        BASELINES.with_suffix(".json"),
        BASELINES.with_suffix(".parquet"),
    )

    def reject_link(source: Path) -> None:
        if source.is_symlink() or source.is_junction():
            raise ValueError(f"symlink or junction in input payload: {source}")

    def copy(name: Path) -> None:
        if any(part.startswith(".") or part.casefold() in PRIVATE_EXPORT_DOCS for part in name.parts):
            raise ValueError(f"private or hidden input payload: {name}")
        source = repo / name
        for path in (source, *source.parents[: len(name.parts) - 1]):
            reject_link(path)
        target = payload / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    for name in fixed:
        copy(name)
    for folder, suffix in (("src", ".py"), ("scripts", ".py"), ("configs", ".yaml")):
        source_root = repo / folder
        reject_link(source_root)
        for directory, folders, files in source_root.walk():
            folders[:] = sorted(name for name in folders if not name.startswith("."))
            for name in folders:
                reject_link(directory / name)
            for name in sorted(files):
                if name.startswith("."):
                    continue
                source = directory / name
                reject_link(source)
                relative = source.relative_to(repo)
                if source.suffix == suffix and relative not in fixed:
                    copy(relative)


def _verify_development_inputs(payload: Path, decisions: Decisions) -> None:
    g0, g1 = (json.loads((payload / name).read_text(encoding="utf-8")) for name in (G0, G1))
    if (
        decisions.status != "frozen"
        or g0["quantity"]["gate"] != "G0"
        or g0["quantity"]["status"] != "PASS"
        or g1["conditions"]["G0"] != "PASS"
        or g1["conditions"]["G1"] != "PASS"
    ):
        raise ValueError("Route A requires frozen decisions and accepted G0/G1 evidence")
    for name, expected in (
        (CONFIG, g0["instrument"]["current_config_sha256"]),
        (G1_REVIEW, g1["instrument"]["review_sha256"]),
        (GOLD / "manifest.json", g0["phi"]["mid"]["gold_manifest_sha256"]),
    ):
        if digest(payload / name) != expected:
            raise ValueError(f"accepted input SHA-256 differs: {name}")
    manifest = json.loads((payload / GOLD / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest["folds"]) != set(FOLDS) or set(decisions.folds) != set(FOLDS):
        raise ValueError("Gold and frozen decisions must contain F1 through F6")
    for fold, metadata in manifest["folds"].items():
        parquet = payload / GOLD / fold / "laps.parquet"
        if digest(parquet) != metadata["files"]["laps.parquet"]["sha256"]:
            raise ValueError(f"Gold parquet hash differs from accepted G0: {fold}")
        _verify_development_parquet(parquet)

    baseline = payload / BASELINES.with_suffix(".parquet")
    metadata = json.loads((payload / BASELINES.with_suffix(".json")).read_text(encoding="utf-8"))
    if metadata["schema"] != "apexpinn.baseline_export/v1" or digest(baseline) != metadata["sha256"]:
        raise ValueError("development baseline export SHA-256 or schema differs")
    # The existing baseline schema carries development provenance by event ID.
    _verify_development_parquet(baseline, event_ids=decisions.dev_events)


def _verify_development_parquet(path: Path, *, event_ids: tuple[str, ...] | None = None) -> None:
    parquet = pq.ParquetFile(path)
    with parquet:
        columns = parquet.schema_arrow.names
        if "dataset_split" in columns:
            split = parquet.read(columns=["dataset_split"]).to_pandas()["dataset_split"]
            if split.empty or not split.eq("development").fillna(False).all():
                raise ValueError(f"non-development dataset_split in {path}")
        elif event_ids is None:
            raise ValueError(f"missing dataset_split in {path}")
        if event_ids is not None:
            if "event_id" not in columns:
                raise ValueError(f"missing event_id in {path}")
            events = parquet.read(columns=["event_id"]).to_pandas()["event_id"]
            if events.empty or not events.isin(event_ids).all():
                raise ValueError(f"non-development event_id in {path}")


def _verify_plan(plan: dict, selection: dict) -> None:
    job = {"mode": selection["mode"], "fold": selection["fold"], "phi_label": selection["phi"]}
    if (
        plan["status"] != "NOT RUN"
        or plan["jobs"] != [job]
        or any(plan[key] != expected for key, expected in PLAN_BUDGET.items())
    ):
        raise ValueError(f"unexpected Route A plan: {plan}")


def prepare_handoff(
    output: Path,
    *,
    repo: Path = Path("."),
    mode: str = "loco",
    fold: str | None = "F4",
    phi: str = "mid",
    segment_hours: float = MAX_SEGMENT_HOURS,
) -> dict:
    """Publish a new local handoff only after both staging layouts and the CLI plan pass."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not 0 < segment_hours <= MAX_SEGMENT_HOURS:
        raise ValueError(f"use a positive segment target of at most {MAX_SEGMENT_HOURS} hours")
    slug = route_a_slug(mode, fold, phi)
    selection = {"mode": mode, "fold": fold, "phi": phi}
    repo = repo.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".route_a_") as temporary:
        scratch = Path(temporary).resolve()
        payload, stage = scratch / "payload", scratch / "handoff"
        _copy_payload(repo, payload)
        decisions = load_decisions(payload / CONFIG)
        method = read_route_a_method(payload / METHOD_PATH)
        plan = plan_route_a_jobs(method, decisions, mode=mode, folds=[fold] if fold else None, phis=(phi,))
        _verify_plan(plan, selection)
        _verify_development_inputs(payload, decisions)
        write_json(
            payload / "handoff.json",
            {
                "schema": "apexpinn.route_a_kaggle_input/v1",
                "selection": selection,
                "dataset_split": "development",
                "compute_status": "NOT RUN",
            },
        )
        archive = stage / f"apexpinn_route_a_{slug}_kaggle_v1.zip"
        manifest = pack(payload, [p for p in payload.rglob("*") if p.is_file()], archive, kind="input")
        if any(
            part.startswith(".") or part.casefold() in PRIVATE_EXPORT_DOCS
            for name in manifest["files"]
            for part in Path(name).parts
        ):
            raise ValueError("private or hidden file in input manifest")
        with zipfile.ZipFile(archive) as zipped:
            raw_manifest = zipped.read("bundle_manifest.json")
        (stage / "bundle_manifest.json").write_bytes(raw_manifest)
        spec = {
            "bundle_sha256": digest(archive),
            "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
            "status": "PREPARED_NOT_RUN",
            "selection": selection,
            "segment_hours": segment_hours,
        }
        stage_args = {
            "archive_name": archive.name,
            "archive_sha256": spec["bundle_sha256"],
            "manifest_sha256": spec["manifest_sha256"],
            "kind": "input",
        }
        expanded = stage_inputs(stage, scratch / "zip-check", **stage_args)
        workspace = stage_inputs(expanded, scratch / "expanded-check", **stage_args)
        command = route_a_model_command(Path(sys.executable), scratch / "unused-plan-output", **selection)
        completed = subprocess.run(
            [*command, "--plan"],
            cwd=workspace,
            env={**os.environ, "PYTHONPATH": str(workspace / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
            capture_output=True,
            text=True,
        )
        staged_plan = json.loads(completed.stdout)
        _verify_plan(staged_plan, selection)
        write_json(
            stage / f"train_route_a_{slug}.ipynb",
            build_notebook(
                spec["bundle_sha256"], spec["manifest_sha256"], **selection, segment_hours=segment_hours
            ),
        )
        write_json(stage / "handoff.json", spec)
        write_json(
            stage / "verification.json",
            {
                "status": spec["status"],
                "zip_staging": "PASS",
                "expanded_staging": "PASS",
                "plan_check": "PASS",
                "private_docs_absent": "PASS",
                "plan": staged_plan,
            },
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="loco")
    parser.add_argument("--fold")
    parser.add_argument("--phi", choices=("mid",), default="mid")
    parser.add_argument("--hours", type=float, default=MAX_SEGMENT_HOURS)
    args = parser.parse_args()
    fold = ("F4" if args.fold is None else args.fold) if args.mode == "loco" else args.fold or None
    spec = prepare_handoff(
        args.out, repo=args.repo, mode=args.mode, fold=fold, phi=args.phi, segment_hours=args.hours
    )
    print(json.dumps(spec, indent=2))


if __name__ == "__main__":
    main()
