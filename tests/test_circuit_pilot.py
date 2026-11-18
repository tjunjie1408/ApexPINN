"""User-selected F1 scope, sealed identities and remote preflight wiring. No real model operations."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import yaml
from test_circuit_validation import DECISIONS
from test_circuit_validation import laps as laps
from test_circuit_validation_handoff import repository as repository

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "configs/h2_f1_pilot_v1.yaml"


def test_declared_pilot_limits_scope_and_keeps_parent_unchanged():
    from apexpinn.train.circuit_validation import read_spec

    method = read_spec(METHOD)
    assert method["models"] == ["M1", "B1", "B3"] and method["folds"] == ["F1"]
    assert method["fit_budget"] == {"M1": 30, "B1": 25, "B3": 25, "total": 80}
    assert method["B1_interruption_policy"] == "stop_preserve_require_separate_recovery"
    assert read_spec(ROOT / "configs/h2_validation_proposal_v1.yaml")["status"] == "proposal_not_sealed"


@pytest.mark.parametrize("model,fold", [("M2", "F1"), ("M1", "F2")])
def test_other_models_or_folds_stop_before_runtime(model, fold, monkeypatch, tmp_path):
    from apexpinn.train import circuit_validation

    monkeypatch.setattr(
        circuit_validation, "remote_guard", lambda: pytest.fail("unapproved selection reached runtime")
    )
    with pytest.raises(ValueError, match="scope"):
        circuit_validation.execute(
            METHOD,
            ROOT / "configs/decisions_v1.yaml",
            tmp_path,
            tmp_path / "run",
            model,
            fold,
            tmp_path / "seal.json",
        )
    assert not (tmp_path / "run").exists()


def test_pilot_notebook_defaults_to_zero_fit_preflight():
    from apexpinn.cloud.circuit_validation_handoff import notebook

    document = notebook(profile="pilot", input_name="pilot.zip", input_sha256="a" * 64)
    sources = ["".join(c["source"]) for c in document["cells"] if c["cell_type"] == "code"]
    for source in sources:
        ast.parse(source)
    assert any('EXECUTION_MODE = "preflight"' in s for s in sources)
    assert any("MODEL = 'B1'" in s for s in sources)
    assert any("circuit_pilot_handoff" in s for s in sources)
    assert any('"--extra", "cuda"' in s for s in sources)
    assert all(c.get("execution_count") is None and not c.get("outputs") for c in document["cells"])


def test_pilot_template_matches_builder():
    from apexpinn.cloud.circuit_validation_handoff import notebook

    assert json.loads((ROOT / "notebooks/colab/circuit_validation_pilot_v1.ipynb").read_text()) == notebook(
        profile="pilot"
    )


@pytest.fixture
def pilot_repository(repository, laps):
    from apexpinn.cloud.artifacts import digest, write_json

    for name in (
        "configs/decisions_v1.yaml",
        "configs/t13_cloud_v1.yaml",
        "configs/h2_validation_proposal_v1.yaml",
        "configs/h2_f1_pilot_v1.yaml",
    ):
        (repository / name).write_bytes((ROOT / name).read_bytes())
    for name in (
        "docs/circuit_validation_pilot_v1.md",
        "src/apexpinn/cloud/circuit_pilot_handoff.py",
        "scripts/prepare_circuit_validation.py",
    ):
        path = repository / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# crafted artifact; notebook is not executed\n")
    payload = repository / "data/gold_development_frozen_v1/phi_mid/F1/laps.parquet"
    laps.to_parquet(payload, index=False)
    manifest = payload.parent.parent / "manifest.json"
    write_json(manifest, {"folds": {"F1": {"files": {"laps.parquet": {"sha256": digest(payload)}}}}})
    write_json(
        repository / "experiments/g0_development_20261103/acceptance.json",
        {
            "instrument": {"current_config_sha256": digest(repository / "configs/decisions_v1.yaml")},
            "phi": {"mid": {"gold_manifest_sha256": digest(manifest)}},
        },
    )
    return repository


def test_pilot_package_seal_and_approved_modes(pilot_repository, tmp_path):
    from apexpinn.cloud.circuit_pilot_handoff import (
        KIND,
        SEAL,
        command_for_mode,
        inspect_plan,
        prepare,
        verify_workspace,
    )
    from apexpinn.cloud.transfer import unpack

    out, restored = tmp_path / "handoff", tmp_path / "restored"
    result = prepare(pilot_repository, out)
    assert result["scope"]["fit_budget"]["total"] == 80 and result["model_fits_started"] == 0
    unpack(out / "h2_f1_pilot_v1_inputs.zip", restored, expected_sha256=result["sha256"], kind=KIND)
    verify_workspace(restored)
    assert inspect_plan(restored, fold="F1", model=None)["approved_total_fit_slots"] == 80
    run = tmp_path / "run"
    preflight = command_for_mode(restored, "preflight", run, fold="F1", model="B1")
    assert "--preflight" in preflight and "--execute" not in preflight
    trial = command_for_mode(restored, "trial_preflight", run, fold="F1", model="B1")
    assert "--execute" in trial and trial[-2:] == ["--max-trials-this-call", "1"]
    assert "--seal" in trial and not run.exists()
    for model, fold in (("M2", "F1"), ("M1", "F6")):
        with pytest.raises(ValueError, match="scope"):
            command_for_mode(restored, "execute", run, fold=fold, model=model)
    seal_path = restored / SEAL
    seal = json.loads(seal_path.read_text())
    seal["execution_scope"]["folds"] = ["F2"]
    seal_path.write_text(json.dumps(seal))
    with pytest.raises(ValueError):
        verify_workspace(restored)
    with pytest.raises(FileExistsError):
        prepare(pilot_repository, out)


def test_remote_preflight_wiring_reads_only_metadata_and_never_fits(pilot_repository, tmp_path, monkeypatch):
    monkeypatch.setenv("APEXPINN_REMOTE_RUNTIME", "colab")
    from types import SimpleNamespace

    import jax
    import pandas as pd

    from apexpinn.cloud.circuit_pilot_handoff import KIND, METHOD, SEAL, prepare
    from apexpinn.cloud.transfer import unpack
    from apexpinn.data.circuit_partition import PARTITION_COLUMNS
    from apexpinn.train import circuit_validation

    out, workspace, run = tmp_path / "bundle", tmp_path / "workspace", tmp_path / "run"
    result = prepare(pilot_repository, out)
    unpack(out / "h2_f1_pilot_v1_inputs.zip", workspace, expected_sha256=result["sha256"], kind=KIND)
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(circuit_validation, "remote_guard", lambda: None)
    monkeypatch.setattr(
        circuit_validation, "run_model", lambda *a, **kw: pytest.fail("no-fit preflight reached fitting")
    )
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(device_kind="L4-mocked")])
    read = pd.read_parquet
    selected = []

    def metadata_only(path, **kwargs):
        selected.append(kwargs.get("columns"))
        assert kwargs.get("columns") == list(PARTITION_COLUMNS)
        return read(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", metadata_only)
    result = circuit_validation.execute(
        Path(METHOD),
        Path("configs/decisions_v1.yaml"),
        Path("data/gold_development_frozen_v1"),
        run,
        "B1",
        "F1",
        Path(SEAL),
        preflight=True,
    )
    assert result["model_fits_started"] == 0 and result["normalization_estimation"] == "NOT RUN"
    assert result["status"] == "PREFLIGHT_ONLY_NO_FITS" and selected
    assert (run / "preflight.json").is_file() and not (run / "jobs").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("models", ["M1", "M2", "B1", "B3"]),
        ("folds", ["F1", "F2"]),
        ("B1_interruption_policy", "silently_retry"),
        ("tuning_trials", 21),
    ],
)
def test_pilot_cannot_expand_or_change_recovery_policy(field, value, tmp_path):
    from apexpinn.train.circuit_validation import read_spec

    method = yaml.safe_load(METHOD.read_text())
    method[field] = value
    target = tmp_path / "changed.yaml"
    target.write_text(yaml.safe_dump(method))
    with pytest.raises(ValueError):
        read_spec(target)


def test_roundtrip_guard_rejects_changed_checkpoint_leaves(tmp_path, monkeypatch):
    import numpy as np

    from apexpinn.train import cloud_checkpoint
    from apexpinn.train.circuit_baselines import _checked_checkpoint

    monkeypatch.setattr(cloud_checkpoint, "save_state", lambda *a: None)
    monkeypatch.setattr(cloud_checkpoint, "load_state", lambda *a: (np.array([99.0]), {}))
    with pytest.raises(cloud_checkpoint.CheckpointError, match="roundtrip"):
        _checked_checkpoint(tmp_path, np.array([1.0]), {"step": 0, "identity": {}}, {})


def test_bounded_tuning_never_starts_final_fits_after_twenty_failed_slots(laps, tmp_path, monkeypatch):
    from apexpinn.data.circuit_partition import make_partition
    from apexpinn.train import circuit_validation
    from apexpinn.train.physics_study import read_method

    monkeypatch.setattr(circuit_validation, "remote_guard", lambda: None)

    def fail(*args):
        raise ValueError("fabricated numerical failure, no fit")

    monkeypatch.setattr(circuit_validation, "_fit_model", fail)
    result = circuit_validation.run_model(
        laps,
        DECISIONS,
        make_partition(laps, DECISIONS),
        read_method(ROOT / "configs/t13_cloud_v1.yaml"),
        tmp_path,
        {"test": True},
        "M1",
        "F1",
        max_trials_this_call=20,
    )
    assert result["status"] == "TUNING_FAILED_NO_SUCCESSFUL_CANDIDATES"
    assert result["attempted_trials"] == result["failed_trials"] == 20
    assert not (tmp_path / "jobs/M1_F1_mid/final_fits").exists()
