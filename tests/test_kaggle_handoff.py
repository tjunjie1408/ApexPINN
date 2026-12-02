"""No fitting, optimizer updates, ODE solves, network calls or real runtime allocation."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from apexpinn.cloud import kaggle_runner as runner
from apexpinn.cloud import runtime, session
from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.transfer import pack


def test_local_and_missing_kaggle_markers_are_rejected(monkeypatch):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Windows")
    monkeypatch.setenv("APEXPINN_REMOTE_RUNTIME", "kaggle")
    with pytest.raises(RuntimeError, match="hosted Kaggle"):
        runtime.require_remote_environment()
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    with pytest.raises(RuntimeError, match="hosted Kaggle"):
        runtime.require_kaggle_environment()
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    monkeypatch.setattr(Path, "is_dir", lambda path: str(path).replace("\\", "/").startswith("/kaggle/"))
    runtime.require_kaggle_environment()
    assert runtime.require_remote_environment() == "kaggle"


def test_one_t4_python312_x64_is_required_without_querying_actual_devices(monkeypatch):
    from apexpinn.train import cloud_checkpoint as checkpoint

    monkeypatch.setenv("APEXPINN_REMOTE_RUNTIME", "kaggle")
    monkeypatch.setattr(runtime, "require_kaggle_environment", lambda: None)
    monkeypatch.setattr(checkpoint.platform, "python_version_tuple", lambda: ("3", "12", "0"))
    fake_jax = SimpleNamespace(
        config=SimpleNamespace(x64_enabled=True),
        default_backend=lambda: "gpu",
        devices=lambda: [SimpleNamespace(device_kind="Tesla T4")],
    )
    monkeypatch.setattr(checkpoint, "jax", fake_jax)
    checkpoint.require_remote_gpu()
    for devices in (
        [SimpleNamespace(device_kind="NVIDIA L4")],
        [SimpleNamespace(device_kind="Tesla T4")] * 2,
    ):
        fake_jax.devices = lambda devices=devices: devices
        with pytest.raises(RuntimeError, match="T4 GPU and float64"):
            checkpoint.require_remote_gpu()


def test_deadline_is_kaggle_only_and_pause_is_not_a_failed_fit(monkeypatch, tmp_path):
    from apexpinn.train import physics_study

    monkeypatch.setenv("APEXPINN_REMOTE_RUNTIME", "colab")
    monkeypatch.setenv("APEXPINN_SESSION_DEADLINE", "1")
    monkeypatch.setattr(session.time, "monotonic", lambda: 2)
    session.check_session()
    monkeypatch.setenv("APEXPINN_REMOTE_RUNTIME", "kaggle")
    with pytest.raises(session.SessionPaused) as error:
        session.check_session()
    assert error.value.code == 75
    monkeypatch.setattr(physics_study, "require_remote_gpu", lambda: None)
    monkeypatch.setattr(physics_study, "check_session", lambda: None)
    monkeypatch.setattr(physics_study, "make_model", lambda *args: object())
    monkeypatch.setattr(physics_study, "tree_digest", lambda tree: "fixture")

    def planned_pause(*args, **kwargs):
        raise session.SessionPaused()

    monkeypatch.setattr(physics_study, "train_remote", planned_pause)
    with pytest.raises(session.SessionPaused):
        physics_study.fit_once(
            {"checkpoint_every": 100}, "M2", {}, "main", 0, object(), tmp_path, {"source": "fixture"}
        )
    assert json.loads((tmp_path / "fit.json").read_text())["status"] == "running"


@pytest.mark.parametrize("outcome", ["PAUSED", "JOB_COMPLETE", "FAILED"])
@pytest.mark.parametrize(
    ("selection", "label", "job_id"),
    [
        ({}, "f6", "M2_F6_mid_main"),
        ({"fold": "F2", "phi": "low"}, "f2_low", "M2_F2_low_main"),
        ({"fold": "F2", "phi": "high"}, "f2_high", "M2_F2_high_main"),
        ({"fold": "F1", "phi": "low"}, "f1_low", "M2_F1_low_main"),
        ({"fold": "F1", "phi": "high"}, "f1_high", "M2_F1_high_main"),
    ],
)
def test_segment_exports_and_restores_full_saved_state_with_mocked_processes(
    monkeypatch, tmp_path, outcome, selection, label, job_id
):
    monkeypatch.setattr(runner, "require_kaggle_environment", lambda: None)
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None))
    monkeypatch.setattr(runner.time, "monotonic", lambda: 100.0)
    hours = 10 if label == "f2_high" else 8
    workspace, working = tmp_path / "workspace", tmp_path / "working"
    method = workspace / "configs/t13_kaggle_v1.yaml"
    method.parent.mkdir(parents=True)
    method.write_text("mock method only")
    write_json(
        workspace / "bundle_manifest.json",
        {"files": {"configs/t13_kaggle_v1.yaml": {"sha256": digest(method)}}},
    )

    def fake_command(command, *, cwd, logs):
        assert float(os.environ["APEXPINN_SESSION_DEADLINE"]) == 100.0 + hours * 3600
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "attempt.log").write_text("mocked timestamped output")
        if "--self-test" in command:
            oracle = Path(command[command.index("--out") + 1])
            write_json(oracle / "selftest.json", {"results": {"M1": "PASS", "M2": "PASS"}})
            return
        run = Path(command[command.index("--out") + 1])
        assert command[-8:] == [
            "--model",
            "M2",
            "--fold",
            selection.get("fold", "F6"),
            "--phi",
            selection.get("phi", "mid"),
            "--variant",
            "main",
        ]
        job = run / "jobs" / job_id
        fit = job / "trial_fits/trial_17"
        write_json(fit / "fit.json", {"status": "running"})
        write_json(fit / "checkpoints/step_00000100_a/state.json", {"step": 100, "normalizers": {"data": 2}})
        (fit / "checkpoints/step_00000100_a/state.eqx").write_bytes(b"mock optimizer/model/RNG bytes")
        write_json(fit / "checkpoints/latest.json", {"generation": "step_00000100_a"})
        if outcome == "JOB_COMPLETE":
            write_json(job / "job.json", {"schema": "mocked-completed-job"})
        else:
            raise subprocess.CalledProcessError(75 if outcome == "PAUSED" else 1, command)

    monkeypatch.setattr(runner, "run_logged", fake_command)
    args = {"bundle_manifest_sha256": digest(workspace / "bundle_manifest.json"), "hours": hours, **selection}
    if outcome == "FAILED":
        with pytest.raises(subprocess.CalledProcessError):
            runner.run_segment(Path("python"), workspace, working, **args)
    else:
        result = runner.run_segment(Path("python"), workspace, working, **args)
        assert result["status"] == outcome
    (archive,) = (working / "exports").glob(f"{label}_segment_*.zip")
    summary = json.loads(archive.with_suffix(".summary.json").read_text())
    assert summary["status"] == outcome and summary["sha256"] == digest(archive)
    assert summary["target_hours"] == hours
    if outcome == "PAUSED":
        text_copy = Path(summary["resume_text"])
        scratch = tmp_path / "resume-scratch"
        scratch.mkdir()
        decoded = runner.resolve_resume(archive.parent, text_copy.name, digest(archive), scratch)
        assert decoded.read_bytes() == archive.read_bytes()
    else:
        assert "resume_text" not in summary
    root = working / f"apexpinn_m2_{label}_kaggle_v1"
    expected = json.loads((root / "execution_identity.json").read_text())
    assert expected["selection"] == job_id.replace("_", "/")
    restored = tmp_path / "new-session"
    with pytest.raises(ValueError, match="changed"):
        runner.restore_run(restored, archive, digest(archive), {**expected, "selection": "wrong"})
    assert not restored.exists()
    runner.restore_run(restored, archive, digest(archive), expected)
    assert (
        restored / "run/jobs" / job_id / "trial_fits/trial_17/checkpoints/step_00000100_a/state.eqx"
    ).read_bytes() == b"mock optimizer/model/RNG bytes"
    assert list((restored / "logs").rglob("*.log"))
    with pytest.raises(ValueError, match="changed"):
        runner.restore_run(restored, None, None, {**expected, "method_sha256": "different"})
    assert "APEXPINN_SESSION_DEADLINE" not in os.environ


def test_segment_above_ten_hours_is_rejected_before_starting(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "require_kaggle_environment", lambda: None)
    with pytest.raises(ValueError, match="at most 10 hours"):
        runner.run_segment(Path("python"), tmp_path, tmp_path, bundle_manifest_sha256="", hours=10.1)


def test_restore_rejects_incomplete_values_wrong_hash_and_live_overlay(tmp_path):
    source = tmp_path / "source"
    write_json(source / "execution_identity.json", {"source": "fixed"})
    archive = tmp_path / "resume.zip"
    pack(source, [source / "execution_identity.json"], archive, kind="results")
    with pytest.raises(ValueError, match="together"):
        runner.restore_run(tmp_path / "new", archive, None, {})
    with pytest.raises(ValueError, match="SHA"):
        runner.restore_run(tmp_path / "new", archive, "0" * 64, {})
    with pytest.raises(FileExistsError):
        runner.restore_run(source, archive, digest(archive), {})


def test_resume_selection_rejects_wrong_hash_and_ambiguous_mount(tmp_path):
    archive = tmp_path / "segment.zip"
    archive.write_bytes(b"fixture archive")
    assert runner.resolve_resume(tmp_path, archive.name, digest(archive), tmp_path) == archive
    with pytest.raises(ValueError, match="SHA-256"):
        runner.resolve_resume(tmp_path, archive.name, "a" * 64, tmp_path)
    duplicate = tmp_path / "other-input"
    duplicate.mkdir()
    (duplicate / archive.name).write_bytes(archive.read_bytes())
    with pytest.raises(ValueError, match="found 2"):
        runner.resolve_resume(tmp_path, archive.name, digest(archive), tmp_path)


def test_planned_pause_is_identified_in_process_monitoring(monkeypatch, tmp_path):
    from apexpinn.cloud import process

    monkeypatch.setenv("APEXPINN_REMOTE_RUNTIME", "kaggle")
    monkeypatch.setattr(process, "require_remote_environment", lambda: "kaggle")

    class FakeProcess:
        pid = 123
        stdout = iter(["checkpoint saved before planned pause\n"])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def wait(self):
            return 75

    monkeypatch.setattr(process.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    with pytest.raises(subprocess.CalledProcessError) as error:
        process.run_logged(["mock-training"], cwd=tmp_path, logs=tmp_path / "logs")
    assert error.value.returncode == 75
    record = json.loads(next((tmp_path / "logs").glob("*.json")).read_text())
    assert record["status"] == "paused" and record["ended_at"]
    assert "checkpoint saved" in Path(record["log"]).read_text()


def test_outer_forecast_cache_resumes_without_recomputing_mock_outputs_and_rejects_corruption(tmp_path):
    from test_eval import ToyForecaster, evaluation_fixture

    from apexpinn.eval.prepared import prepare_evaluation, run_prepared

    folds, config = evaluation_fixture()
    data = folds["F1"]
    plan = prepare_evaluation("F1", data, config)
    cache = tmp_path / "forecasts"
    first_audit, second_audit = [], []
    first = run_prepared(ToyForecaster(), data, config, plan, audit=first_audit, checkpoint_dir=cache)

    class MustNotForecast:
        def forecast(self, *args):
            raise AssertionError("completed origin was recomputed")

    resumed = run_prepared(MustNotForecast(), data, config, plan, audit=second_audit, checkpoint_dir=cache)
    assert json.loads(json.dumps([asdict(r) for r in first])) == json.loads(
        json.dumps([asdict(r) for r in resumed])
    )
    assert first_audit == second_audit
    path = next(cache.glob("*.json"))
    row = json.loads(path.read_text())
    row["record"]["y_pred"] += 1
    write_json(path, row)
    with pytest.raises(ValueError, match="payload mismatch"):
        run_prepared(MustNotForecast(), data, config, plan, audit=[], checkpoint_dir=cache)


def test_outer_evaluation_pause_preserves_completed_origins(monkeypatch, tmp_path):
    from test_eval import ToyForecaster, evaluation_fixture

    from apexpinn.eval.prepared import prepare_evaluation, run_prepared

    folds, config = evaluation_fixture()
    data = folds["F1"]
    plan = prepare_evaluation("F1", data, config)
    checks = []

    def pause_after_one():
        checks.append(1)
        if len(checks) == 2:
            raise session.SessionPaused()

    monkeypatch.setattr(session, "check_session", pause_after_one)
    with pytest.raises(session.SessionPaused):
        run_prepared(ToyForecaster(), data, config, plan, audit=[], checkpoint_dir=tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 1
    monkeypatch.setattr(session, "check_session", lambda: None)
    calls = []

    class CountingToy(ToyForecaster):
        def forecast(self, *args):
            calls.append(1)
            return super().forecast(*args)

    records = run_prepared(CountingToy(), data, config, plan, audit=[], checkpoint_dir=tmp_path)
    assert len(calls) == len(records) - 1


@pytest.mark.parametrize(("fold", "phi"), runner.M2_SELECTIONS)
def test_method_numerical_parity_and_notebook_code_cells_have_safe_defaults(fold, phi):
    sys.path.insert(0, str(Path("scripts").resolve()))
    from prepare_kaggle import notebook

    from apexpinn.train.physics_study import read_method

    original = yaml.safe_load(Path("configs/t13_cloud_v1.yaml").read_text())
    method = read_method(Path("configs/t13_kaggle_v1.yaml"))
    changed = {key for key in original.keys() | method.keys() if original.get(key) != method.get(key)}
    assert changed == {"method_id", "status", "training_location"}
    hours = 10 if (fold, phi) in {("F2", "high"), ("F1", "low"), ("F1", "high")} else 8
    doc = notebook("a" * 64, "b" * 64, fold=fold, phi=phi, segment_hours=hours)
    assert doc["nbformat"] == 4
    for cell in doc["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert not cell["outputs"] and cell["execution_count"] is None
    code = "\n".join("".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code")
    assert "RUN_TRAINING = False" in code and "START_NEW_RUN = True" in code
    assert f"SEGMENT_HOURS = {hours}" in code
    assert "CUDA_VISIBLE_DEVICES='0'" in code
    assert f"FOLD, PHI = {fold!r}, {phi!r}" in code
