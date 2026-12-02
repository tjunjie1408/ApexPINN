"""Build a private Kaggle M2 input ZIP and notebook without API calls or fitting."""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import shutil
import tempfile
from pathlib import Path

import yaml

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.handoff import COLAB_BASE_SHA256
from apexpinn.cloud.kaggle_inputs import stage_inputs
from apexpinn.cloud.kaggle_runner import M2_SELECTIONS, MAX_SEGMENT_HOURS, job_slug
from apexpinn.cloud.transfer import PRIVATE_EXPORT_DOCS, pack, unpack

EVIDENCE = (
    "experiments/g0_development_20261103/acceptance.json",
    "experiments/g1_real_20261103/acceptance.json",
    "experiments/g1_real_20261103/review.json",
    "experiments/pivots.md",
    "reports/s1_identifiability.md",
)


def copy_file(source: Path, target: Path) -> None:
    if source.is_symlink() or source.name.casefold() in PRIVATE_EXPORT_DOCS:
        raise ValueError(f"private/link payload forbidden: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def notebook(
    bundle_sha: str, manifest_sha: str, *, fold: str = "F6", phi: str = "mid", segment_hours: float = 8
) -> dict:
    cells = []
    label = job_slug(fold, phi)
    archive_name = f"apexpinn_m2_{label}_kaggle_v1.zip"

    def cell(kind: str, source: str) -> None:
        if kind == "code":
            ast.parse(source)
        item = {
            "id": hashlib.sha256(source.encode()).hexdigest()[:12],
            "cell_type": kind,
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell(
        "markdown",
        f"""# ApexPINN M2/{fold}/{phi} on Kaggle

Prepared, NOT RUN. Private notebook and private input dataset. Select GPU T4 x2 and enable Internet.
Only one T4 is visible to this runner. Python 3.12 and float64 are required. No CPU fallback.
Scientific budget stays 20 tuning trials, five inner calibration fits and five final members total.
This notebook selects only M2/{fold}/{phi}/main. A small restart oracle is separate validation compute.

The {segment_hours:g}-hour segment target is cooperative. An in-flight operation or diagnostic must
return before the process can pause. Check your remaining Kaggle GPU allowance before submitting.
""",
    )
    cell(
        "markdown",
        f"""## 1. Verify and restore the private input
Upload `{archive_name}` as a private Dataset and attach it with Add Input.
Both an intact ZIP and Kaggle's expanded Dataset layout are supported. Verification precedes imports.
Dependencies and temporary inputs stay outside `/kaggle/working`, where only results are saved.
""",
    )
    cell(
        "code",
        f"""import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

assert sys.platform == 'linux' and os.environ.get('KAGGLE_KERNEL_RUN_TYPE'), 'Hosted Kaggle required'
os.environ.update(APEXPINN_REMOTE_RUNTIME='kaggle', CUDA_VISIBLE_DEVICES='0')
BUNDLE_SHA = '{bundle_sha}'
MANIFEST_SHA = '{manifest_sha}'
INPUT_ROOT = Path('/kaggle/input')
WORKSPACE = Path('/tmp/apexpinn_{label}_' + MANIFEST_SHA[:16])
FOLD, PHI = {fold!r}, {phi!r}

{inspect.getsource(stage_inputs)}
stage_inputs(INPUT_ROOT, WORKSPACE, archive_name={archive_name!r}, archive_sha256=BUNDLE_SHA,
             manifest_sha256=MANIFEST_SHA, kind='input')
sys.path.insert(0, str(WORKSPACE / 'src'))
""",
    )
    cell(
        "markdown",
        """## 2. Check the GPU, install dependencies and verify selection
Setup checks the visible GPU and downloads the locked CUDA12 dependencies. Enable Internet first.
The plan prints the selected job and fit budgets without fitting.
Keep the same Kaggle environment image across segments. Do not upgrade source or dependencies mid-run.
""",
    )
    cell(
        "code",
        """import subprocess
from apexpinn.cloud.runtime import require_kaggle_environment
from apexpinn.cloud.kaggle_runner import model_command

require_kaggle_environment()
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'uv==0.12.1'], check=True)
UV = shutil.which('uv')
assert UV, 'uv installation did not expose its executable'
subprocess.run([UV, 'sync', '--frozen', '--extra', 'cuda', '--no-dev', '--python', '3.12'],
               cwd=WORKSPACE, check=True)
PYTHON = WORKSPACE / '.venv/bin/python'
subprocess.run([str(PYTHON), '-c',
    "import jax; jax.config.update('jax_enable_x64', True); "
    "from apexpinn.train.cloud_checkpoint import require_remote_gpu; "
    "require_remote_gpu(); print(jax.devices(), 'float64:', jax.config.x64_enabled)"],
    cwd=WORKSPACE, check=True)
WORKING = Path('/kaggle/working')
selected = subprocess.run(
    model_command(PYTHON, WORKING / 'unused-plan-output', FOLD, PHI) + ['--plan'],
    cwd=WORKSPACE, check=True, stdout=subprocess.PIPE, text=True)
plan = json.loads(selected.stdout)
assert plan['jobs'] == [['M2', FOLD, PHI, 'main']], plan
assert tuple(plan[k] for k in ('tuning_trials', 'calibration_fits', 'final_fits')) == (20, 5, 5), plan
print(json.dumps(plan, indent=2))
""",
    )
    cell(
        "markdown",
        f"""## 3. Select the segment and its previous checkpoint
First segment: set START_NEW_RUN=True and leave RESUME_ARCHIVE/RESUME_SHA256 empty.
Later segments: attach the previous successful notebook's outputs with Add Input, set START_NEW_RUN=False,
and supply its `{label}_segment_....zip` or `{label}_segment_....resume.txt` filename or path.
Use the ZIP SHA-256 from the segment summary for either format.
Use only one execution per run identity.
An intact ZIP and its full-state checkpoint are required; parameters alone are insufficient.
Do not launch the same notebook interactively and in the background at the same time.
""",
    )
    cell(
        "code",
        f"""RUN_TRAINING = False  # Change only when you choose to start this remote segment.
START_NEW_RUN = True
SEGMENT_HOURS = {segment_hours:g}
RESUME_ARCHIVE = ''   # Exact filename or full path in the attached Input.
RESUME_SHA256 = ''    # Copy the previous segment's printed archive SHA-256.
assert bool(RESUME_ARCHIVE) == bool(RESUME_SHA256), 'Provide both resume values'
if RUN_TRAINING:
    assert bool(RESUME_ARCHIVE) != START_NEW_RUN, 'Choose a new run OR an explicit resume'
""",
    )
    cell(
        "markdown",
        f"""## 4. Run one segment and export its saved state
For a browser-independent run, choose Save Version > Save & Run All after completing the parameters.
It starts a fresh session and executes this notebook top to bottom, not the current interactive process.
Training stdout/stderr is streamed and saved as text `.log` files alongside timestamped JSON records.
`PAUSED` means continue from the saved archive next session. `JOB_COMPLETE` certifies the
M2/{fold}/{phi}/main job and report for this shard. The archive contains optimizer, model,
RNG, step and normalizer state alongside ledgers and logs.
""",
    )
    cell(
        "code",
        """if RUN_TRAINING:
    from apexpinn.cloud.kaggle_runner import resolve_resume, run_segment
    with tempfile.TemporaryDirectory(dir=WORKSPACE.parent) as temporary:
        resume = None
        if RESUME_ARCHIVE:
            resume = resolve_resume(INPUT_ROOT, RESUME_ARCHIVE, RESUME_SHA256, Path(temporary))
            print(f'Resume ZIP verified: {resume}', flush=True)
        result = run_segment(PYTHON, WORKSPACE, WORKING, fold=FOLD, phi=PHI,
                             bundle_manifest_sha256=MANIFEST_SHA, hours=SEGMENT_HOURS,
                             resume=resume, resume_sha256=RESUME_SHA256 or None)
    print(json.dumps(result, indent=2))
else:
    print('NOT RUN. Setup only; set RUN_TRAINING=True when ready.')
""",
    )
    cell(
        "markdown",
        f"""## 5. Preserve outputs before the next session
Wait for the background version to finish successfully and verify its Output tab contains the
`exports/{label}_segment_....zip`, receipt and summary. Download these, or attach that exact version's outputs
to the next notebook. Keep them private. Merely writing checkpoints on ephemeral working disk is not
off-session persistence. Do not use Quick Save as proof that the background job completed.
If the segment paused, also save its `.resume.txt` copy. To resume with that copy, upload it as
a private Dataset and attach it alongside the original training Dataset.

The segment target is cooperative, not an infrastructure time guarantee. Abrupt termination may lose
unpublished outputs and uncheckpointed time is Unknown. If the notebook fails, preserve its
logs and inspect them before another attempt. Retain the existing tuning ledger.
Completed outer forecast origins are cached. An interrupted inner evaluation/diagnostic may replay,
and recompilation occurs in a new session. Environment changes must fail closed rather than silently refit.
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


def prepare(
    base: Path,
    output: Path,
    *,
    repo: Path = Path("."),
    fold: str = "F6",
    phi: str = "mid",
    segment_hours: float = 8,
) -> dict:
    if not 0 < segment_hours <= MAX_SEGMENT_HOURS:
        raise ValueError(f"use a positive segment target of at most {MAX_SEGMENT_HOURS} hours")
    label = job_slug(fold, phi)
    selection = f"M2/{fold}/{phi}/main"
    if output.exists():
        raise FileExistsError("choose a new versioned handoff directory")
    original = yaml.safe_load((repo / "configs/t13_cloud_v1.yaml").read_text())
    method = yaml.safe_load((repo / "configs/t13_kaggle_v1.yaml").read_text())
    changed = {key for key in original.keys() | method.keys() if original.get(key) != method.get(key)}
    if changed != {"method_id", "status", "training_location"}:
        raise ValueError("Kaggle declaration must preserve all scientific and numerical values")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        tmp = Path(temporary)
        restored, payload, stage = tmp / "base", tmp / "payload", tmp / "handoff"
        original_manifest = unpack(base, restored, expected_sha256=COLAB_BASE_SHA256, kind="input")
        stage.mkdir()
        names = [
            name
            for name in original_manifest["files"]
            if name.startswith(("data/gold_development_frozen_v1/", "data/cloud_baselines/"))
            and Path(name).suffix in {".parquet", ".json"}
        ]
        for name in [*names, *EVIDENCE]:
            copy_file(restored / name, payload / name)
        for name in ("pyproject.toml", "uv.lock", "README.md"):
            copy_file(repo / name, payload / name)
        for folder, pattern in (("src", "*.py"), ("scripts", "*.py"), ("configs", "*.yaml")):
            for source in sorted((repo / folder).rglob(pattern)):
                copy_file(source, payload / source.relative_to(repo))
        if (
            digest(payload / "configs/decisions_v1.yaml")
            != original_manifest["files"]["configs/decisions_v1.yaml"]["sha256"]
        ):
            raise ValueError("frozen decisions changed")
        write_json(
            payload / "handoff.json",
            {
                "schema": "apexpinn.kaggle_input/v1",
                "base_sha256": COLAB_BASE_SHA256,
                "selection": selection,
                "compute_status": "NOT RUN",
            },
        )
        archive = stage / f"apexpinn_m2_{label}_kaggle_v1.zip"
        manifest = pack(payload, [p for p in payload.rglob("*") if p.is_file()], archive, kind="input")
        spec = {
            "bundle_sha256": digest(archive),
            "manifest_sha256": hashlib.sha256(
                json.dumps(manifest, sort_keys=True, indent=2).encode() + b"\n"
            ).hexdigest(),
            "status": "PREPARED_NOT_RUN",
            "selection": selection,
            "segment_hours": segment_hours,
        }
        write_json(
            stage / f"train_m2_{label}.ipynb",
            notebook(
                spec["bundle_sha256"],
                spec["manifest_sha256"],
                fold=fold,
                phi=phi,
                segment_hours=segment_hours,
            ),
        )
        if (fold, phi) == M2_SELECTIONS[0]:
            copy_file(repo / "notebooks/kaggle/README.md", stage / "README.md")
        write_json(stage / "handoff.json", spec)
        stage.rename(output)
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/colab_exports/apexpinn_t13_input_v1.zip"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", choices=sorted({fold for fold, _ in M2_SELECTIONS}), default="F6")
    parser.add_argument("--phi", choices=sorted({phi for _, phi in M2_SELECTIONS}), default="mid")
    parser.add_argument("--segment-hours", type=float, default=8)
    args = parser.parse_args()
    result = prepare(args.base, args.out, fold=args.fold, phi=args.phi, segment_hours=args.segment_hours)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
