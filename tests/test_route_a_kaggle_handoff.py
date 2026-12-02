"""Verify Route A transport and segment handling with tiny data and no fitting."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from apexpinn.cloud import route_a_kaggle_runner as runner
from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.kaggle_runner import resolve_resume
from apexpinn.cloud.transfer import PRIVATE_EXPORT_DOCS, pack

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prepare(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import prepare_route_a_kaggle

    return prepare_route_a_kaggle


@pytest.mark.parametrize(
    ("mode", "fold", "slug"),
    [
        ("loco", "F4", "f4_mid"),
        ("h2_2023_to_2024", None, "h2_2023_to_2024_mid"),
        ("all_dev", None, "all_dev_mid"),
    ],
)
def test_route_a_selection(mode, fold, slug, tmp_path):
    python = tmp_path / "python"
    output = tmp_path / "output"
    assert runner.route_a_slug(mode, fold) == slug
    command = runner.route_a_model_command(python, output, mode=mode, fold=fold)
    assert command[:10] == [
        str(python),
        "scripts/run_route_a_models.py",
        "--method",
        "configs/m2_route_a_v1.yaml",
        "--out",
        str(output),
        "--mode",
        mode,
        "--phi",
        "mid",
    ]
    assert command[10:] == (["--fold", fold] if fold is not None else [])


@pytest.mark.parametrize(
    ("mode", "fold", "phi"),
    [
        ("unknown", None, "mid"),
        ("loco", None, "mid"),
        ("loco", "F7", "mid"),
        ("loco", "f4", "mid"),
        ("loco", "F4", "low"),
        ("h2_2023_to_2024", "F4", "mid"),
        ("all_dev", "", "mid"),
    ],
)
def test_invalid_selections_fail_before_building_command(mode, fold, phi):
    with pytest.raises(ValueError):
        runner.route_a_slug(mode, fold, phi)
    with pytest.raises(ValueError):
        runner.route_a_model_command(Path("python"), Path("out"), mode=mode, fold=fold, phi=phi)


def test_notebook_launch_is_disabled_and_plan_is_exact(prepare, capsys):
    notebook = prepare.build_notebook("a" * 64, "b" * 64)
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    assert chr(0x2014) not in json.dumps(notebook, ensure_ascii=False)
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code) == 4
    for source in code:
        ast.parse(source)
    assert "stage_inputs(INPUT_ROOT, WORKSPACE" in code[0]
    assert "from apexpinn" not in code[0]
    assert "assert plan['total_fits'] == 18" in code[1]
    assert "assert plan['jobs'] == [{'mode': MODE, 'fold': FOLD, 'phi_label': PHI}]" in code[1]
    assert "RUN_TRAINING = False" in code[2]
    assert "run_route_a_segment(" in code[3]
    parameters = {}
    exec(code[2], parameters)
    exec(code[3], parameters)
    assert capsys.readouterr().out.strip() == "NOT RUN. Setup only; set RUN_TRAINING=True when ready."


@pytest.fixture
def segment_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    method = workspace / runner.METHOD_PATH
    method.parent.mkdir()
    method.write_text("mock method", encoding="utf-8")
    manifest = workspace / "bundle_manifest.json"
    write_json(manifest, {"files": {runner.METHOD_PATH: {"sha256": digest(method)}}})
    monkeypatch.setattr(runner, "require_kaggle_environment", lambda: None)
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None))
    monkeypatch.setenv("APEXPINN_REMOTE_RUNTIME", "previous")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "previous")
    monkeypatch.setenv("APEXPINN_SESSION_DEADLINE", "321")
    return workspace, digest(manifest)


@pytest.mark.parametrize(
    ("mode", "fold", "outcome"),
    [
        ("loco", "F4", "JOB_COMPLETE"),
        ("h2_2023_to_2024", None, "JOB_COMPLETE"),
        ("all_dev", None, "JOB_COMPLETE"),
        ("loco", "F4", "PAUSED"),
        ("loco", "F4", "FAILED"),
        ("loco", "F4", "MISSING_JOB"),
    ],
)
def test_segment_exports_completed_paused_and_failed_attempts(
    tmp_path, monkeypatch, segment_workspace, mode, fold, outcome
):
    workspace, manifest_sha = segment_workspace
    working = tmp_path / "working"
    slug = runner.route_a_slug(mode, fold)
    job_path = Path("jobs") / f"M2_route_a_{fold or mode}_mid"
    checkpoint = job_path / "trial_fits/trial_0/checkpoints/state.eqx"
    monkeypatch.setattr(runner.time, "monotonic", lambda: 100.0)

    def mock_process(command, *, cwd, logs):
        assert cwd == workspace
        assert os.environ["APEXPINN_SESSION_DEADLINE"] == "36100.0"
        assert os.environ["APEXPINN_REMOTE_RUNTIME"] == "kaggle"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        output = Path(command[command.index("--out") + 1])
        state = output / checkpoint
        state.parent.mkdir(parents=True)
        state.write_bytes(b"mock full checkpoint")
        write_json(logs / "attempt.json", {"mocked": True})
        if outcome == "JOB_COMPLETE":
            write_json(output / job_path / "job.json", {"mocked": True})
        elif outcome in {"FAILED", "PAUSED"}:
            raise subprocess.CalledProcessError(75 if outcome == "PAUSED" else 2, command)

    monkeypatch.setattr(runner, "run_logged", mock_process)
    args = {"bundle_manifest_sha256": manifest_sha, "mode": mode, "fold": fold, "hours": 10}
    if outcome == "FAILED":
        with pytest.raises(subprocess.CalledProcessError) as error:
            runner.run_route_a_segment(Path("python"), workspace, working, **args)
        assert error.value.returncode == 2
    elif outcome == "MISSING_JOB":
        with pytest.raises(RuntimeError, match="without completed job"):
            runner.run_route_a_segment(Path("python"), workspace, working, **args)
    else:
        result = runner.run_route_a_segment(Path("python"), workspace, working, **args)
        assert result["status"] == outcome
    assert os.environ["APEXPINN_SESSION_DEADLINE"] == "321"
    (archive,) = (working / "exports").glob(f"route_a_{slug}_segment_*.zip")
    summary = json.loads(archive.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == ("FAILED" if outcome == "MISSING_JOB" else outcome)
    assert summary["sha256"] == digest(archive)
    assert archive.with_suffix(".zip.receipt.json").is_file()
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.read(f"run/{checkpoint.as_posix()}") == b"mock full checkpoint"
        identity = json.loads(zipped.read("execution_identity.json"))
    assert identity == {
        "schema": "apexpinn.route_a_kaggle_execution/v1",
        "input_manifest_sha256": manifest_sha,
        "method_sha256": digest(workspace / runner.METHOD_PATH),
        "selection": {"mode": mode, "fold": fold, "phi": "mid"},
        "device_policy": "single T4, Python 3.12, float64",
    }
    if outcome == "PAUSED":
        resume_text = Path(summary["resume_text"])
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        resume = resolve_resume(archive.parent, resume_text.name, summary["sha256"], scratch)
        assert resume.read_bytes() == archive.read_bytes()
    else:
        assert not list(archive.parent.glob("*.resume.txt"))


def test_resume_rejects_changed_execution_identity(tmp_path, monkeypatch, segment_workspace):
    workspace, manifest_sha = segment_workspace
    prior = tmp_path / "prior"
    identity_path = prior / "execution_identity.json"
    write_json(identity_path, {"input_manifest_sha256": "different"})
    archive = tmp_path / "prior.zip"
    pack(prior, [identity_path], archive, kind="results")

    def must_not_launch(*args, **kwargs):
        pytest.fail("unverified resume launched a process")

    monkeypatch.setattr(runner, "run_logged", must_not_launch)
    working = tmp_path / "new-working"
    with pytest.raises(ValueError, match="changed"):
        runner.run_route_a_segment(
            Path("python"),
            workspace,
            working,
            bundle_manifest_sha256=manifest_sha,
            resume=archive,
            resume_sha256=digest(archive),
        )
    assert not (working / "apexpinn_route_a_f4_mid_kaggle_v1").exists()
    assert not (working / "exports").exists()


def test_segment_rejects_bad_hours_or_hashes_before_creating_run(tmp_path, segment_workspace):
    workspace, manifest_sha = segment_workspace
    working = tmp_path / "working"
    with pytest.raises(ValueError, match="at most 10 hours"):
        runner.run_route_a_segment(
            Path("python"), workspace, working, bundle_manifest_sha256=manifest_sha, hours=11
        )
    with pytest.raises(ValueError, match="manifest differs"):
        runner.run_route_a_segment(Path("python"), workspace, working, bundle_manifest_sha256="wrong")
    (workspace / runner.METHOD_PATH).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="payload differs"):
        runner.run_route_a_segment(Path("python"), workspace, working, bundle_manifest_sha256=manifest_sha)
    assert not working.exists()


@pytest.fixture
def mini_repo(tmp_path, prepare):
    def create(split="development"):
        repo = tmp_path / "repo"
        (repo / "configs").mkdir(parents=True)
        for name in (prepare.CONFIG, runner.METHOD_PATH):
            shutil.copyfile(ROOT / name, repo / name)
        for name in ("pyproject.toml", "uv.lock", "README.md", *prepare.EVIDENCE[3:]):
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture", encoding="utf-8")
        for name in PRIVATE_EXPORT_DOCS:
            (repo / name.upper()).write_text("private", encoding="utf-8")
        (repo / ".agents").mkdir()
        (repo / ".agents/task.py").write_text("private", encoding="utf-8")
        (repo / ".git").mkdir()
        (repo / ".git/config").write_text("private", encoding="utf-8")
        (repo / "src").mkdir()
        (repo / "src/fixture.py").write_text("verified = True", encoding="utf-8")
        plan_cli = repo / "scripts/run_route_a_models.py"
        plan_cli.parent.mkdir()
        plan_cli.write_text(
            """import json
import sys
from pathlib import Path

import fixture

args = sys.argv[1:]
assert fixture.verified and Path('bundle_manifest.json').is_file()
assert args == ['--method', 'configs/m2_route_a_v1.yaml', '--out', args[3],
                '--mode', 'loco', '--phi', 'mid', '--fold', 'F4', '--plan']
print(json.dumps({
    'status': 'NOT RUN', 'jobs': [{'mode': 'loco', 'fold': 'F4', 'phi_label': 'mid'}],
    'tuning_trials': 8, 'calibration_fits': 5, 'final_fits': 5, 'total_fits': 18
}))
""",
            encoding="utf-8",
        )
        manifest = repo / prepare.GOLD / "manifest.json"
        fold_meta = {}
        for fold in runner.FOLDS:
            parquet = manifest.parent / fold / "laps.parquet"
            parquet.parent.mkdir(parents=True)
            pq.write_table(pa.table({"dataset_split": [split if fold == "F6" else "development"]}), parquet)
            fold_meta[fold] = {"files": {"laps.parquet": {"sha256": digest(parquet)}}}
        write_json(manifest, {"folds": fold_meta})
        write_json(
            repo / prepare.G0,
            {
                "quantity": {"gate": "G0", "status": "PASS"},
                "instrument": {"current_config_sha256": digest(repo / prepare.CONFIG)},
                "phi": {"mid": {"gold_manifest_sha256": digest(manifest)}},
            },
        )
        review = repo / prepare.G1_REVIEW
        write_json(review, {"fixture": True})
        write_json(
            repo / prepare.G1,
            {"conditions": {"G0": "PASS", "G1": "PASS"}, "instrument": {"review_sha256": digest(review)}},
        )
        baseline = repo / prepare.BASELINES.with_suffix(".parquet")
        baseline.parent.mkdir()
        pq.write_table(pa.table({"event_id": ["2023_bahrain"]}), baseline)
        write_json(
            baseline.with_suffix(".json"),
            {"schema": "apexpinn.baseline_export/v1", "sha256": digest(baseline)},
        )
        return repo

    return create


def test_prepare_handoff_stages_both_layouts_and_excludes_private_files(tmp_path, prepare, mini_repo):
    repo = mini_repo()
    output = tmp_path / "handoff"
    spec = prepare.prepare_handoff(output, repo=repo)
    assert spec["status"] == "PREPARED_NOT_RUN"
    assert spec["selection"] == {"mode": "loco", "fold": "F4", "phi": "mid"}
    archive = output / "apexpinn_route_a_f4_mid_kaggle_v1.zip"
    manifest = output / "bundle_manifest.json"
    assert digest(archive) == spec["bundle_sha256"]
    assert digest(manifest) == spec["manifest_sha256"]
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.read(manifest.name) == manifest.read_bytes()
        assert not any(Path(name).name.casefold() in PRIVATE_EXPORT_DOCS for name in zipped.namelist())
        assert not any(part.startswith(".") for name in zipped.namelist() for part in Path(name).parts)
        assert {f"{prepare.GOLD.as_posix()}/{fold}/laps.parquet" for fold in runner.FOLDS} <= set(
            zipped.namelist()
        )
    notebook = json.loads((output / "train_route_a_f4_mid.ipynb").read_text(encoding="utf-8"))
    assert notebook == prepare.build_notebook(spec["bundle_sha256"], spec["manifest_sha256"])
    report = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    for key in ("zip_staging", "expanded_staging", "plan_check", "private_docs_absent"):
        assert report[key] == "PASS"
    assert report["plan"]["total_fits"] == 18
    assert json.loads((output / "handoff.json").read_text(encoding="utf-8")) == spec
    with pytest.raises(FileExistsError):
        prepare.prepare_handoff(output, repo=repo)


def test_prepare_rejects_non_development_in_any_fold_even_when_hash_pinned(tmp_path, prepare, mini_repo):
    repo = mini_repo(split="holdout")
    output = tmp_path / "handoff"
    with pytest.raises(ValueError, match="non-development dataset_split"):
        prepare.prepare_handoff(output, repo=repo)
    assert not output.exists()


def test_prepare_rejects_changed_accepted_gold(tmp_path, prepare, mini_repo):
    repo = mini_repo()
    parquet = repo / prepare.GOLD / "F6/laps.parquet"
    pq.write_table(pa.table({"dataset_split": ["development", "development"]}), parquet)
    output = tmp_path / "handoff"
    with pytest.raises(ValueError, match="Gold parquet hash differs from accepted G0: F6"):
        prepare.prepare_handoff(output, repo=repo)
    assert not output.exists()
