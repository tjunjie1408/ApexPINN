"""Crafted arithmetic and fake-backend tests only; no model or optimizer execution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from apexpinn.cloud.artifacts import write_json
from apexpinn.eval import checkpoint_diagnostics as diag


def context():
    import yaml

    method = yaml.safe_load(Path("configs/h2_m1_diagnostic_v1.yaml").read_text())
    controls = [
        {"key": ["F1", "event", f"stint{i}", 3, h, 0.06], "role": role}
        for role in ("id", "ood")
        for i, h in enumerate((1, 3, 5, 10))
    ]
    return {
        "method": method,
        "selection": {"preflight_training_stints": ["s0", "s2", "s4"], "control_origins": controls},
        "binding": {"seal": "fixture"},
    }


class FrozenFixture:
    """Deterministic arrays stand in for every remote boundary."""

    def __init__(self):
        self.loads = []
        self.shapes = []
        self.forecasts = 0

    def training_ids(self, stage):
        return [f"s{i}" for i in range(6)]

    def restore(self, stage, member):
        self.loads.append((stage, member))

    def arrays(self, stage, member, ids):
        self.shapes.append((stage, member, tuple(ids)))
        return {
            "y": np.tile([2.0, 4.0], (len(ids), 1)),
            "shape": np.zeros((len(ids), 2)),
            "mask": np.ones((len(ids), 2), bool),
            "offsets": np.full(len(ids), 2.0),
        }

    def training_noise(self, stage, member):
        return {"noise_s": float(np.sqrt(2.0)), "floor_s2": 1e-12}

    def forecast(self, member, control):
        self.forecasts += 1
        return 3.0 + member, 2.0

    def reference(self, control):
        return {
            "member_means_s": [3.0, 4.0, 5.0, 6.0, 7.0],
            "member_sigma_s": [2.0] * 5,
            "y_pred": 5.0,
            "sigma_s": np.sqrt(6.0),
        }


def test_preflight_then_full_reuses_exact_units_and_separates_stages(tmp_path):
    ctx, fake = context(), FrozenFixture()
    first = diag.diagnose(ctx, fake, tmp_path, "preflight")
    assert first["status"] == "PREFLIGHT_COMPLETE"
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["committed_counts"] == {"shape_batches": 1, "member_controls": 8}
    assert progress["last_completed_unit"].startswith("controls_")
    assert fake.loads == [("final_fits", 0)] and fake.forecasts == 8
    full = diag.diagnose(ctx, fake, tmp_path, "full")
    assert full["status"] == "COMPLETE" and len(full["checkpoints"]) == 10
    assert fake.forecasts == 40
    assert all(r["n_stints"] == 6 and r["n_observed_laps"] == 12 for r in full["checkpoints"])
    assert len([r for r in fake.shapes if r[2] == ("s0", "s2", "s4")]) == 1
    loads = len(fake.loads)
    assert diag.diagnose(ctx, fake, tmp_path, "full") == full
    assert len(fake.loads) == loads


def test_full_requires_matching_successful_preflight(tmp_path):
    with pytest.raises(ValueError, match="preflight"):
        diag.diagnose(context(), FrozenFixture(), tmp_path, "full")


def test_replay_failure_preserves_partial_and_does_not_mark_complete(tmp_path):
    fake = FrozenFixture()
    fake.forecast = lambda member, control: (99.0, 2.0)
    with pytest.raises(ValueError, match="replay"):
        diag.diagnose(context(), fake, tmp_path, "preflight")
    assert list((tmp_path / "units").glob("*.json"))
    assert not (tmp_path / "preflight.json").exists()


def test_interrupted_batch_reuses_committed_work(tmp_path):
    fake, ctx = FrozenFixture(), context()
    original = fake.forecast
    fake.forecast = lambda *args: (_ for _ in ()).throw(InterruptedError("fixture"))
    with pytest.raises(InterruptedError):
        diag.diagnose(ctx, fake, tmp_path, "preflight")
    fake.forecast = original
    diag.diagnose(ctx, fake, tmp_path, "preflight")
    assert len(fake.shapes) == 1


def test_cached_payload_corruption_is_not_recomputed(tmp_path):
    ctx, fake = context(), FrozenFixture()
    diag.diagnose(ctx, fake, tmp_path, "preflight")
    payload = next((tmp_path / "units").glob("*.npz"))
    payload.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload"):
        diag.diagnose(ctx, fake, tmp_path, "preflight")
    assert len(fake.shapes) == 1


def test_output_binding_drift_rejected(tmp_path):
    ctx = context()
    diag.diagnose(ctx, FrozenFixture(), tmp_path, "preflight")
    ctx["binding"] = {"seal": "changed"}
    with pytest.raises(ValueError, match="identity"):
        diag.diagnose(ctx, FrozenFixture(), tmp_path, "preflight")


def test_zero_sse_share_is_null_and_padding_does_not_contribute():
    arrays = {
        "y": np.array([[2.0, 999.0]]),
        "shape": np.array([[0.0, 0.0]]),
        "mask": np.array([[True, False]]),
        "offsets": np.array([2.0]),
    }
    assert diag.decompose(arrays)["offset_share_of_training_sse"] is None


def test_report_only_uses_numerical_receipt_without_backend(tmp_path):
    diag.diagnose(context(), FrozenFixture(), tmp_path, "preflight")
    report = diag.render_report(tmp_path)
    assert report.is_file() and "PREFLIGHT_COMPLETE" in report.read_text()


def test_saved_trace_objective_and_component_weights():
    rows = [
        {
            "step": 0,
            "curriculum": 0.0,
            "raw": {"data": 8.0, "thermal": 100.0},
            "normalized_gradient_norm": {"data": 3.0, "thermal": 99.0},
            "objective_before_update": 2.0,
        }
    ]
    fit = {
        "conditions": {"parameters": {"physics_weight": 1.0}},
        "trace": {"normalizers": {"data": 4.0, "thermal": 10.0}, "trace": rows},
    }
    result = diag.audit_trace(fit, context()["method"])
    assert result[0]["weighted_component_gradient_norm"]["thermal"] == 0.0
    fit["trace"]["trace"][0]["objective_before_update"] = 3.0
    with pytest.raises(ValueError, match="objective"):
        diag.audit_trace(fit, context()["method"])


def test_training_noise_mismatch_does_not_publish_full_receipt(tmp_path):
    ctx, fake = context(), FrozenFixture()
    diag.diagnose(ctx, fake, tmp_path, "preflight")
    fake.training_noise = lambda *args: {"noise_s": 999.0, "floor_s2": 1e-12}
    with pytest.raises(ValueError, match="training noise"):
        diag.diagnose(ctx, fake, tmp_path, "full")
    assert not (tmp_path / "evaluation.json").exists()


def test_receipt_tamper_rejected(tmp_path):
    diag.diagnose(context(), FrozenFixture(), tmp_path, "preflight")
    p = next((tmp_path / "units").glob("*.json"))
    d = json.loads(p.read_text())
    d["summary"] = {}
    write_json(p, d)
    with pytest.raises(ValueError, match="receipt"):
        diag.diagnose(context(), FrozenFixture(), tmp_path, "preflight")


def test_post_input_check_prevents_completion_receipt(tmp_path):
    def changed():
        raise ValueError("input changed during evaluation")

    with pytest.raises(ValueError, match="input changed"):
        diag.diagnose(context(), FrozenFixture(), tmp_path, "preflight", verify_inputs=changed)
    assert not (tmp_path / "preflight.json").exists()
    assert list((tmp_path / "units").glob("*.npz"))


def test_local_runtime_rejected_before_jax_or_process_access(tmp_path, monkeypatch):
    import sys

    from apexpinn.cloud import checkpoint_diagnostics as cloud
    from apexpinn.eval.checkpoint_replay import require_runtime

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError("local JAX access is forbidden")

    monkeypatch.setitem(sys.modules, "jax", Forbidden())
    with pytest.raises(RuntimeError, match="hosted Kaggle"):
        require_runtime({})
    with pytest.raises(RuntimeError, match="hosted Kaggle"):
        cloud.run(tmp_path, tmp_path / "out", "preflight")


def test_controller_timeout_kills_child_and_preserves_status(tmp_path, monkeypatch):
    import io
    import itertools
    import subprocess

    from apexpinn.cloud import checkpoint_diagnostics as cloud

    class Child:
        stdout = io.StringIO("fake progress\n")
        returncode = None
        terminated = False
        killed = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired("fixture", timeout)
            self.returncode = -9

        def kill(self):
            self.killed = True

    child = Child()
    monkeypatch.setattr(cloud.subprocess, "Popen", lambda *args, **kwargs: child)
    ticks = itertools.chain([0.0, 0.0], itertools.repeat(20.0))
    monkeypatch.setattr(cloud.time, "monotonic", lambda: next(ticks))
    result = cloud.bounded_worker(["fake-only"], tmp_path, tmp_path / "out", 10)
    assert result["status"] == "TIMEOUT_PARTIAL" and child.terminated and child.killed
    assert "fake progress" in next((tmp_path / "out_logs").glob("*.log")).read_text()


def test_renderer_failure_still_exports_and_restore_checks_identity(tmp_path, monkeypatch):
    from apexpinn.cloud import checkpoint_diagnostics as cloud
    from apexpinn.cloud import runtime

    ctx, output, workspace = context(), tmp_path / "out", tmp_path / "workspace"
    workspace.mkdir()
    diag.diagnose(ctx, FrozenFixture(), output, "preflight")
    monkeypatch.setattr(runtime, "require_kaggle_environment", lambda: None)
    monkeypatch.setattr(cloud, "verify_workspace", lambda path: ctx)

    def broken_report(path):
        raise RuntimeError("crafted renderer failure")

    monkeypatch.setattr(diag, "render_report", broken_report)
    result = cloud.run(workspace, output, "report")
    assert result["numerical_status"] == "PREFLIGHT_COMPLETE"
    assert Path(result["archive"]).is_file() and list(output.glob("report_failure_*.json"))
    restored = tmp_path / "resumed"
    cloud.restore(workspace, restored, Path(result["archive"]), result["sha256"])
    assert diag.verify_numerical(restored, "preflight.json")["status"] == "PREFLIGHT_COMPLETE"
    with pytest.raises(FileExistsError):
        cloud.restore(workspace, restored, Path(result["archive"]), result["sha256"])
    with pytest.raises(ValueError, match="SHA-256"):
        cloud.restore(workspace, tmp_path / "bad", Path(result["archive"]), "0" * 64)
    ctx["binding"] = {"seal": "other-input"}
    with pytest.raises(ValueError, match="identity differs"):
        cloud.restore(workspace, tmp_path / "wrong_identity", Path(result["archive"]), result["sha256"])


def test_sealed_source_corruption_stops_before_parent_read(tmp_path):
    from apexpinn.cloud import checkpoint_diagnostics as cloud

    (tmp_path / "file.py").write_text("changed")
    write_json(tmp_path / "execution_seal.json", {"files_sha256": {"file.py": "0" * 64}})
    with pytest.raises(ValueError, match="sealed input changed"):
        cloud.verify_workspace(tmp_path)


def test_carrier_requires_readme_for_original_hatch_build(tmp_path):
    from apexpinn.cloud import checkpoint_diagnostics as cloud

    write_json(tmp_path / "execution_seal.json", {"files_sha256": {}})
    with pytest.raises(ValueError, match="build README"):
        cloud.verify_workspace(tmp_path)


def test_notebook_embedded_bootstrap_has_imports_and_verifies_fixture(tmp_path):
    import ast
    import hashlib
    import shutil
    import zipfile

    from apexpinn.cloud import checkpoint_diagnostics as cloud
    from apexpinn.cloud.artifacts import digest
    from apexpinn.cloud.transfer import pack

    source = tmp_path / "source"
    source.mkdir()
    (source / "payload.txt").write_text("fixture")
    archive = tmp_path / cloud.ARCHIVE
    pack(source, [source / "payload.txt"], archive, kind=cloud.KIND)
    with zipfile.ZipFile(archive) as zipped:
        manifest = hashlib.sha256(zipped.read("bundle_manifest.json")).hexdigest()
    notebook = cloud.notebook(digest(archive), manifest)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse(cell["source"])
            assert cell["execution_count"] is None and not cell["outputs"]
    bootstrap = next(c["source"] for c in notebook["cells"] if "def stage_inputs" in c["source"])
    namespace = {"Path": Path, "shutil": shutil}
    exec(bootstrap.split("\nWORKSPACE =")[0], namespace)
    namespace["stage_inputs"](
        tmp_path,
        tmp_path / "workspace",
        archive_name=cloud.ARCHIVE,
        archive_sha256=digest(archive),
        manifest_sha256=manifest,
        kind=cloud.KIND,
    )
    assert (tmp_path / "workspace/payload.txt").read_text() == "fixture"


def test_full_requires_explicit_controller_order(tmp_path, monkeypatch):
    from apexpinn.cloud import checkpoint_diagnostics as cloud
    from apexpinn.cloud import runtime

    monkeypatch.setattr(runtime, "require_kaggle_environment", lambda: None)
    monkeypatch.setattr(cloud, "verify_workspace", lambda path: context())
    with pytest.raises(ValueError, match="explicitly allow"):
        cloud.run(tmp_path / "workspace", tmp_path / "out", "full")


def test_start_failure_records_outcome_without_launching(tmp_path, monkeypatch):
    from apexpinn.cloud import checkpoint_diagnostics as cloud

    def missing(*args, **kwargs):
        raise FileNotFoundError("crafted missing interpreter")

    monkeypatch.setattr(cloud.subprocess, "Popen", missing)
    result = cloud.bounded_worker(["fake"], tmp_path, tmp_path / "out", 10)
    assert result["status"] == "START_FAILED" and result["returncode"] is None
    saved = json.loads(next((tmp_path / "out_logs").glob("*.json")).read_text())
    assert saved["status"] == "START_FAILED"


def test_cli_propagates_failure_after_export(monkeypatch, tmp_path):
    import importlib.util
    import sys

    from apexpinn.cloud import checkpoint_diagnostics as cloud

    spec = importlib.util.spec_from_file_location("h2_diag_cli", "scripts/checkpoint_diagnostics.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cloud, "run", lambda *args, **kwargs: {"process": {"status": "FAILED_PARTIAL"}})
    monkeypatch.setattr(sys, "argv", ["checkpoint_diagnostics.py", "run", "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
