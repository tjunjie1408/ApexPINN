"""Fabricated snapshots and mocked remote boundaries only. No fits or optimizer updates."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.checkpoint_archive import pack_snapshot
from apexpinn.cloud.circuit_validation_kaggle import RUN_NAME, notebook, restore, run_segment
from apexpinn.cloud.transfer import unpack

ROOT = Path(__file__).resolve().parents[1]


def test_kaggle_method_only_changes_declared_execution_scope():
    from apexpinn.train.circuit_validation import read_spec

    parent = read_spec(ROOT / "configs/h2_f1_pilot_v1.yaml", repository=ROOT)
    child = read_spec(ROOT / "configs/h2_m1_f1_kaggle_v1.yaml", repository=ROOT)
    allowed = {"execution_id", "declared_on", "scope", "training_location", "models", "fit_budget"}
    assert {key for key in parent if parent[key] != child[key]} == allowed
    assert child["models"] == ["M1"] and child["fit_budget"] == {"M1": 30, "total": 30}
    assert child["parent_pilot_sha256"] == digest(ROOT / child["parent_pilot"])


@pytest.mark.parametrize(
    "key,value", [("seed", 1), ("tuning_trials", 21), ("models", ["B3"]), ("training_location", "local_CPU")]
)
def test_changed_kaggle_contract_rejected(tmp_path, key, value):
    from apexpinn.train.circuit_validation import read_spec

    method = yaml.safe_load((ROOT / "configs/h2_m1_f1_kaggle_v1.yaml").read_text())
    method[key] = value
    path = tmp_path / "method.yaml"
    path.write_text(yaml.safe_dump(method))
    with pytest.raises(ValueError):
        read_spec(path, repository=ROOT)


def test_snapshot_preserves_all_checkpoint_generations_and_is_legacy_readable(tmp_path, capsys):
    root = tmp_path / "saved"
    for name in (
        "run/jobs/M1_F1_mid/fit/checkpoints/step_0/state.eqx",
        "run/jobs/M1_F1_mid/fit/checkpoints/step_100/state.eqx",
        "logs/attempt.log",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    archive = tmp_path / "export.zip"
    manifest = pack_snapshot(root, archive)
    destination = tmp_path / "restored"
    assert unpack(archive, destination, expected_sha256=digest(archive), kind="results") == manifest
    assert len(manifest["files"]) == 3
    assert "Exported 3/3" in capsys.readouterr().out
    assert json.loads(Path(str(archive) + ".receipt.json").read_text())["sha256"] == digest(archive)
    for name in manifest["files"]:
        assert (destination / name).read_bytes() == (root / name).read_bytes()
    with pytest.raises(FileExistsError):
        pack_snapshot(root, archive)
    with pytest.raises(ValueError, match="outside"):
        pack_snapshot(root, root / "nested.zip")


def test_snapshot_rejects_private_case_collisions_and_changed_files(tmp_path, monkeypatch):
    root = tmp_path / "saved"
    root.mkdir()
    (root / "RECORD.md").write_text("private")
    with pytest.raises(ValueError, match="private"):
        pack_snapshot(root, tmp_path / "private.zip")
    (root / "RECORD.md").unlink()
    (root / "foo.json").write_text("original")
    original = Path.open

    class ChangingReader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def read(self, size):
            value = self.stream.read(size)
            if value:
                (root / "foo.json").write_text("changed-size", encoding="utf-8")
            return value

        def __exit__(self, *args):
            self.stream.close()

    def changed(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        return ChangingReader(stream) if path == root / "foo.json" and args == ("rb",) else stream

    monkeypatch.setattr(Path, "open", changed)
    with pytest.raises(ValueError, match="changed during"):
        pack_snapshot(root, tmp_path / "changing.zip")
    assert not (tmp_path / "changing.zip.receipt.json").exists()


def test_restore_requires_identity_and_rejects_overlay(tmp_path):
    source = tmp_path / "source"
    expected = {"source": "unchanged", "device": "T4"}
    restore(source, None, None, expected)
    (source / "state.eqx").write_bytes(b"mock optimizer/RNG/model state")
    archive = tmp_path / "export.zip"
    pack_snapshot(source, archive)
    target = tmp_path / "target"
    restore(target, archive, digest(archive), expected)
    assert (target / "state.eqx").read_bytes() == (source / "state.eqx").read_bytes()
    restore(target, None, None, expected)
    with pytest.raises(FileExistsError):
        restore(target, archive, digest(archive), expected)
    with pytest.raises(ValueError):
        restore(target, None, None, {"device": "L4"})
    with pytest.raises(ValueError):
        restore(tmp_path / "bad", archive, "0" * 64, expected)
    with pytest.raises(ValueError):
        restore(tmp_path / "pair", archive, None, expected)


@pytest.mark.parametrize("returncode,expected", [(0, "COMMAND_FINISHED"), (75, "PAUSED"), (1, "FAILED")])
def test_segment_keeps_logs_exports_on_finish_pause_and_failure(tmp_path, monkeypatch, returncode, expected):
    import apexpinn.cloud.circuit_validation_kaggle as module

    workspace, working = tmp_path / "workspace", tmp_path / "working"
    write_json(workspace / "bundle_manifest.json", {"mock": True})
    write_json(workspace / module.SEAL, {"mock": True})
    monkeypatch.setattr(module, "require_kaggle_environment", lambda: None)
    monkeypatch.setattr(module, "verify_workspace", lambda _: {})
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=lambda *_: None))
    monkeypatch.setenv("APEXPINN_REMOTE_RUNTIME", "kaggle")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("APEXPINN_SESSION_DEADLINE", "prior")
    commands = []

    def logged(command, *, cwd, logs):
        commands.append(command)
        write_json(working / RUN_NAME / "run/progress.json", {"mock": "saved state"})
        logs.mkdir(parents=True)
        (logs / "attempt.log").write_text("mock remote process")
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)

    monkeypatch.setattr(module, "run_logged", logged)
    if returncode == 1:
        with pytest.raises(subprocess.CalledProcessError):
            run_segment(workspace, working, mode="execute")
    else:
        assert run_segment(workspace, working, mode="execute")["status"] == expected
    assert commands[0][commands[0].index("--model") + 1] == "M1"
    assert len(list((working / "exports").glob("*.zip.receipt.json"))) == 1
    status = json.loads(next((working / RUN_NAME / "segments").glob("*.json")).read_text())
    assert status["status"] == expected
    assert module.os.environ["APEXPINN_SESSION_DEADLINE"] == "prior"


def test_local_launch_is_rejected_before_workspace_or_subprocess(tmp_path, monkeypatch):
    import apexpinn.cloud.circuit_validation_kaggle as module

    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(module, "run_logged", lambda *a, **k: pytest.fail("local subprocess launched"))
    with pytest.raises(RuntimeError, match="hosted Kaggle"):
        run_segment(tmp_path / "missing", tmp_path / "working")
    assert not (tmp_path / "working").exists()


def test_export_only_never_calls_a_model_process(tmp_path, monkeypatch):
    import apexpinn.cloud.circuit_validation_kaggle as module

    workspace, working = tmp_path / "workspace", tmp_path / "working"
    write_json(workspace / "bundle_manifest.json", {})
    write_json(workspace / module.SEAL, {})
    expected = {
        "schema": "apexpinn.h2_kaggle_execution/v1",
        "input_manifest_sha256": digest(workspace / "bundle_manifest.json"),
        "seal_sha256": digest(workspace / module.SEAL),
        "selection": "M1/F1/mid",
        "device_policy": "one visible T4; Python 3.12; float64",
    }
    restore(working / RUN_NAME, None, None, expected)
    monkeypatch.setattr(module, "require_kaggle_environment", lambda: None)
    monkeypatch.setattr(module, "verify_workspace", lambda _: {})
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=lambda *_: None))
    monkeypatch.setenv("APEXPINN_REMOTE_RUNTIME", "kaggle")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(module, "run_logged", lambda *a, **k: pytest.fail("export reached model subprocess"))
    assert run_segment(workspace, working, mode="export_only")["status"] == "EXPORTED"


def test_notebook_is_thin_unexecuted_and_defaults_to_no_fit():
    document = notebook("a" * 64)
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            ast.parse(cell["source"])
            assert cell["execution_count"] is None and cell["outputs"] == []
    code = "\n".join(c["source"] for c in document["cells"] if c["cell_type"] == "code")
    assert 'MODE = "preflight"' in code and '"CUDA_VISIBLE_DEVICES"' not in code
    assert 'CUDA_VISIBLE_DEVICES="0"' in code
    assert "scripts/circuit_validation_kaggle.py" in code and "drive.mount" not in code
    assert 'Path("/tmp")' in code and 'RESUME_SHA256 = ""' in code
