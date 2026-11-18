"""H2 archive/notebook checks with fabricated artifacts. Never install packages or run a notebook."""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import pytest
import yaml

from apexpinn.cloud.artifacts import digest, write_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "repo"
    required = [
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "src/apexpinn/__init__.py",
        "src/apexpinn/cloud/__init__.py",
        "src/apexpinn/cloud/circuit_validation_handoff.py",
        "scripts/run_circuit_validation.py",
        "scripts/prepare_circuit_validation.py",
        "docs/circuit_validation_run.md",
        "docs/circuit_validation_design_v1.md",
        "configs/t13_cloud_v1.yaml",
        "configs/decisions_v1.yaml",
        "reports/s1_identifiability.md",
        "experiments/pivots.md",
    ]
    for name in required:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture, not executable model code\n")
    payload = root / "data/gold_development_frozen_v1/phi_mid/F1/laps.parquet"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"fabricated carrier, never parsed as parquet")
    manifest = payload.parent.parent / "manifest.json"
    write_json(manifest, {"folds": {"F1": {"files": {"laps.parquet": {"sha256": digest(payload)}}}}})
    write_json(
        root / "experiments/g0_development_20261103/acceptance.json",
        {
            "instrument": {"current_config_sha256": digest(root / "configs/decisions_v1.yaml")},
            "phi": {"mid": {"gold_manifest_sha256": digest(manifest)}},
        },
    )
    review = root / "experiments/g1_real_20261103/review.json"
    write_json(review, {"fixture": True})
    write_json(
        root / "experiments/g1_real_20261103/acceptance.json",
        {
            "conditions": {"G1": "PASS"},
            "instrument": {"review_sha256": digest(review)},
        },
    )
    (root / "experiments/pivots.md").write_text("## P1 (status: decided, R2)\n")
    method = yaml.safe_load((ROOT / "configs/h2_validation_proposal_v1.yaml").read_text())
    method["base_method_sha256"] = digest(root / "configs/t13_cloud_v1.yaml")
    (root / "configs/h2_validation_proposal_v1.yaml").write_text(yaml.safe_dump(method))
    for name in ("AGENTS.md", "RECORD.md", "PLAN.md", "credentials.json", ".env"):
        (root / name).write_text("PRIVATE_SENTINEL_DO_NOT_PACKAGE")
    return root


def test_preparation_is_roundtrip_verified_and_private_files_are_absent(repository, tmp_path):
    from apexpinn.cloud.circuit_validation_handoff import KIND, prepare, verify_workspace
    from apexpinn.cloud.transfer import unpack

    out = tmp_path / "handoff"
    result = prepare(repository, out)
    archive = out / "h2_validation_v1_inputs.zip"
    receipt = json.loads(archive.with_suffix(".zip.receipt.json").read_text())
    assert result["training_enabled"] is False and result["status"] == "PREPARED_PLAN_ONLY_NOT_SEALED"
    assert receipt["sha256"] == digest(archive) == result["sha256"]
    with zipfile.ZipFile(archive) as zipped:
        assert not any(
            n in zipped.namelist() for n in ("AGENTS.md", "RECORD.md", "PLAN.md", "credentials.json", ".env")
        )
        assert not any("seal" in Path(n).name for n in zipped.namelist())
        assert not any(b"PRIVATE_SENTINEL_DO_NOT_PACKAGE" in zipped.read(n) for n in zipped.namelist())
    restored = tmp_path / "restored"
    unpack(archive, restored, expected_sha256=result["sha256"], kind=KIND)
    verify_workspace(restored)
    extra = restored / "src/apexpinn/unlisted.py"
    extra.write_text("# unlisted module")
    with pytest.raises(ValueError, match="unexpected Python"):
        verify_workspace(restored)
    extra.unlink()
    (restored / "scripts/run_circuit_validation.py").write_text("changed")
    with pytest.raises(ValueError, match="payload"):
        verify_workspace(restored)
    with pytest.raises(FileExistsError):
        prepare(repository, out)


@pytest.mark.parametrize("target", ["config", "carrier", "manifest", "G1", "P1", "status"])
def test_changed_prerequisites_fail_before_publishing(repository, tmp_path, target):
    from apexpinn.cloud.circuit_validation_handoff import prepare

    mapping = {
        "config": "configs/decisions_v1.yaml",
        "carrier": "data/gold_development_frozen_v1/phi_mid/F1/laps.parquet",
        "manifest": "data/gold_development_frozen_v1/phi_mid/manifest.json",
        "G1": "experiments/g1_real_20261103/review.json",
        "P1": "experiments/pivots.md",
    }
    if target == "status":
        p = repository / "configs/h2_validation_proposal_v1.yaml"
        method = yaml.safe_load(p.read_text())
        method["status"] = "declared_before_h2_execution"
        p.write_text(yaml.safe_dump(method))
    elif target == "P1":
        (repository / mapping[target]).write_text("## P1 pending\n")
    else:
        p = repository / mapping[target]
        p.write_bytes(p.read_bytes() + b"\nchanged")
    out = tmp_path / "must_not_publish"
    with pytest.raises(ValueError):
        prepare(repository, out)
    assert not out.exists()


def test_plan_requires_no_jax_or_dependency_install_and_execute_is_blocked(repository, tmp_path, monkeypatch):
    import builtins

    from apexpinn.cloud.circuit_validation_handoff import KIND, command_for_mode, inspect_plan, prepare
    from apexpinn.cloud.transfer import unpack

    result = prepare(repository, tmp_path / "handoff")
    workspace = tmp_path / "workspace"
    unpack(
        tmp_path / "handoff/h2_validation_v1_inputs.zip",
        workspace,
        expected_sha256=result["sha256"],
        kind=KIND,
    )
    original_import = builtins.__import__

    def import_without_models(name, *args, **kwargs):
        if name.split(".")[0] in ("jax", "numpy", "pandas", "pyarrow", "yaml"):
            pytest.fail("plan mode imported a data/model dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_models)
    assert inspect_plan(workspace, fold="F1", model=None)["conditional_fresh_fit_slots"] == 110
    assert inspect_plan(workspace, fold="F1", model="M2")["conditional_fresh_fit_slots"] == 30
    with pytest.raises(ValueError, match="unsealed"):
        command_for_mode(workspace, "execute", tmp_path / "run", fold="F1", model="M1")
    with pytest.raises(ValueError):
        inspect_plan(workspace, fold="F9", model="M2")
    with pytest.raises(ValueError):
        command_for_mode(workspace, "typo", tmp_path / "run", fold="F1", model=None)
    assert not (workspace / ".venv").exists() and not (tmp_path / "run").exists()


def test_notebook_format_defaults_and_all_code_cells_parse_without_execution():
    from apexpinn.cloud.circuit_validation_handoff import notebook

    document = notebook(input_name="input.zip", input_sha256="a" * 64)
    assert document["nbformat"] == 4 and document["nbformat_minor"] == 5
    ids = [c["id"] for c in document["cells"]]
    assert len(set(ids)) == len(ids)
    code = []
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source)
            assert cell["execution_count"] is None and cell["outputs"] == []
            code.append(source)
    assert any('EXECUTION_MODE = "plan"' in s for s in code)
    assert any('if EXECUTION_MODE != "plan"' in s for s in code)
    assert not any("drive.mount" in s and "force_remount=True" in s for s in code)
    assert any("apexpinn.cloud.process" in s for s in code)
    assert any("pack-results" in s for s in code)
    assert "a" * 64 in "\n".join(code)
    assert json.loads((ROOT / "notebooks/colab/circuit_validation_v1.ipynb").read_text()) == notebook()


def test_status_reads_records_without_creating_jobs_or_processes(tmp_path):
    from apexpinn.cloud.circuit_validation_handoff import read_status

    absent = tmp_path / "missing"
    assert read_status(absent)["run_exists"] is False
    assert not absent.exists()
    write_json(tmp_path / "study/run/jobs/M1_F1_mid/progress.json", {"completed_trials": 17})
    write_json(tmp_path / "study/logs/attempt_a.json", {"status": "running", "started_at": "2000-01-01Z"})
    result = read_status(tmp_path / "study")
    assert result["run_exists"] is True and result["completed_jobs"] == []
    assert result["progress"][0]["record"]["completed_trials"] == 17
    assert result["latest_processes"][0]["record"]["status"] == "running"
    assert "not a liveness" in result["limitation"]
