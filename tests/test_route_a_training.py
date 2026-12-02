"""Route A training contracts exercised without optimizer updates."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import yaml

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.contracts import PredictionOutput, load_decisions
from apexpinn.data.gold import build_gold, fit_normalization
from apexpinn.data.route_a_batch import route_a_batch_from_gold
from apexpinn.models.ode_route_a import CircuitSeverityODEModel, center_stint_offsets
from apexpinn.train import route_a_study, route_a_trainer
from apexpinn.train.cloud_checkpoint import CheckpointError, tree_digest
from apexpinn.train.trainer import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
METHOD_PATH = ROOT / "configs/m2_route_a_v1.yaml"
DECISIONS = load_decisions(ROOT / "configs/decisions_v1.yaml")


@pytest.fixture(autouse=True)
def x64() -> Iterator[None]:
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.fixture
def method():
    return route_a_study.read_route_a_method(METHOD_PATH)


@pytest.fixture
def silver() -> pd.DataFrame:
    circuits = ("bahrain", "baku", "barcelona", "budapest", "suzuka", "yas_marina")
    rows = []
    for event in DECISIONS.dev_events:
        season, circuit = event.split("_", 1)
        if circuit not in circuits and event != "2024_shanghai":
            continue
        for lap in range(1, 14):
            rows.append(
                {
                    "session_id": event,
                    "season": int(season),
                    "circuit_id": circuit,
                    "driver_id": "1",
                    "stint_id": event + ":1:1",
                    "lap_number": lap,
                    "race_lap": lap,
                    "stint_lap": lap,
                    "split_fold": DECISIONS.circuit_to_fold[circuit],
                    "dataset_split": "development",
                    "event_is_dry": True,
                    "is_scored_lap": True,
                    "exclusion_reason": "",
                    "compound_c": "C3",
                    "phi": DECISIONS.phi_mid,
                    "obs_tyre_life": float(lap),
                    "obs_fresh_tyre": True,
                    "obs_track_temp_c": 30.0,
                    "obs_speed_st_kmh": 300.0,
                    "proxy_y": 90.0 + 0.09 * lap,
                    "proxy_energy_index": float(10 * (int(season) - 2023) + lap),
                    "proxy_telemetry_missing": False,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def mocked_remote(monkeypatch):
    runs = []

    def unstepped(model, batch, key, folder, run_identity, *, checkpoint_every):
        runs.append(
            {
                "circuits": model.train_circuit_ids,
                "groups": batch.group_keys,
                "state": tree_digest(model),
                "seed": run_identity["seed"],
                "folder": folder,
            }
        )
        return model, {"complete": True, "recorded_elapsed_s": 0.0}

    def deterministic_forecast(self, history, horizon, scenario, *, circuit_id=None, circuit_severity=None):
        known = circuit_id in self.train_circuit_ids and circuit_severity is None
        # Distinguish forwarding the learned and forced-unit arms without changing any model weight.
        slope = 0.09 if known else float(self.physics.rho[history.ctx.compound_idx])
        mean = history.y[-1] + slope * np.arange(1, horizon + 1)
        return PredictionOutput(
            mean, mean[None, :], np.full(horizon, float(self.noise_s)), np.zeros(horizon), np.zeros(horizon)
        )

    monkeypatch.setattr(route_a_study, "require_remote_gpu", lambda: None)
    monkeypatch.setattr(route_a_study, "check_session", lambda: None)
    monkeypatch.setattr(route_a_study, "train_route_a_remote", unstepped)
    monkeypatch.setattr(CircuitSeverityODEModel, "forecast", deterministic_forecast)
    return runs


def test_centering_is_jittable_and_zero_for_singletons():
    raw = jnp.array([0.25, 0.5, 1.0, 0.75, -0.25, 1.25])
    compounds = jnp.array([0, 1, 4, 0, 1, 0])
    centered = jax.jit(center_stint_offsets)(raw, compounds)
    np.testing.assert_array_equal(centered, [-0.5, 0.375, 0.0, 0.0, -0.375, 0.5])
    for compound in (0, 1, 4):
        assert np.asarray(centered)[np.asarray(compounds) == compound].mean() == 0.0


def test_method_reads_declared_grid(method):
    configurations = route_a_study.route_a_configurations(method)
    assert len(configurations) == len({p["learning_rate"] for p in configurations}) == 8
    assert [configurations[i]["learning_rate"] for i in (0, -1)] == [0.0001, 0.1]
    for configuration in configurations:
        assert method["regularization"].items() <= configuration.items()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("unexpected", False),
        ("tuning_trials", 9),
        ("float64", False),
        ("dataset_split", "holdout"),
        ("horizons", [True, 3, 5, 10]),
    ],
)
def test_method_rejects_invalid_keys_and_values(method, tmp_path, key, value):
    path = tmp_path / "method.yaml"
    path.write_text(yaml.safe_dump({**method, key: value}), encoding="utf-8")
    with pytest.raises(ValueError):
        route_a_study.read_route_a_method(path)


def test_method_rejects_unknown_nested_and_duplicate_keys(method, tmp_path):
    path = tmp_path / "method.yaml"
    method["regularization"]["unexpected"] = 0.1
    path.write_text(yaml.safe_dump(method), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown or missing"):
        route_a_study.read_route_a_method(path)
    path.write_text(METHOD_PATH.read_text() + "\nfloat64: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique string keys"):
        route_a_study.read_route_a_method(path)


def test_trainer_and_study_refuse_local_execution(method, tmp_path, monkeypatch):
    monkeypatch.delenv("APEXPINN_REMOTE_RUNTIME", raising=False)
    with pytest.raises(RuntimeError):
        route_a_trainer.train_route_a_remote(None, None, None, tmp_path / "fit", {})
    with pytest.raises(RuntimeError):
        route_a_study.run_route_a_job(
            pd.DataFrame(), DECISIONS, method, tmp_path, mode="loco", fold="F4", phi_label="mid", run_id={}
        )
    assert not list(tmp_path.iterdir())


def test_trainer_resume_serializes_full_state_without_adam(silver, tmp_path, monkeypatch):
    rows = silver.loc[silver.session_id.eq("2023_bahrain")]
    stats = fit_normalization(rows, DECISIONS, test_fold="F4")
    batch = route_a_batch_from_gold(build_gold(rows, stats, DECISIONS), stats)
    model = CircuitSeverityODEModel.init(
        batch.circuit_ids,
        train_cfg=TrainConfig(n_steps=2, n_warm=0, n_ramp=0, float64=True),
    )

    class UnsteppedOptimizer:
        def init(self, params):
            return jnp.array(0, dtype=jnp.int32)

    def unchanged_update(params, static, opt_state, batch, optimizer):
        assert batch.stints.y.dtype == jnp.float64
        objective = route_a_trainer._objective(params, static, batch)
        assert int(opt_state) == len(cursors)
        cursors.append(int(opt_state))
        return objective, jnp.asarray(0.0), params, opt_state + 1

    cursors = []
    monkeypatch.setattr(route_a_trainer, "require_remote_gpu", lambda: None)
    monkeypatch.setattr(route_a_trainer, "check_session", lambda: None)
    monkeypatch.setattr(route_a_trainer, "pause_due", lambda: False)
    monkeypatch.setattr(route_a_trainer, "_optimizer", lambda *args: UnsteppedOptimizer())
    monkeypatch.setattr(route_a_trainer, "_update", unchanged_update)
    args = (model, batch, jax.random.key(7), tmp_path, {"source": "fixture"})
    unchanged, partial = route_a_trainer.train_route_a_remote(*args, stop_after=1)
    assert not partial["complete"]
    assert tree_digest(unchanged) == tree_digest(model)
    assert json.loads((tmp_path / "progress.json").read_text())["step"] == 1
    with pytest.raises(CheckpointError, match="identity/payload differs"):
        route_a_trainer.train_route_a_remote(*args[:-1], {"source": "changed"})
    calibrated, final = route_a_trainer.train_route_a_remote(*args)
    assert final["resumed"] and final["complete"]
    assert cursors == [0, 1]
    assert [row["step"] for row in final["trace"]] == [0, 1]
    for row in final["trace"]:
        assert row["objective_before_update"] == pytest.approx(sum(row["weighted"].values()))
        assert row["raw_gradient_norm"] == row["normalized_gradient_norm"]
    assert float(calibrated.noise_s) == pytest.approx(np.sqrt(final["trace"][-1]["raw"]["data"]))
    assert tree_digest(calibrated.physics) == tree_digest(model.physics)
    assert json.loads((tmp_path / "progress.json").read_text())["step"] == 2


@pytest.mark.parametrize("mode", route_a_study.MODES)
def test_plan_cli_keeps_gold_and_gpu_untouched(mode, tmp_path):
    command = [
        sys.executable,
        "scripts/run_route_a_models.py",
        "--plan",
        "--mode",
        mode,
        "--gold-root",
        str(tmp_path / "absent"),
    ]
    if mode == "loco":
        command += ["--fold", "F4"]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True, timeout=90)
    plan = json.loads(proc.stdout)
    assert plan["status"] == "NOT RUN"
    assert plan["jobs"] == [{"mode": mode, "fold": "F4" if mode == "loco" else None, "phi_label": "mid"}]
    assert [plan[key] for key in ("tuning_trials", "calibration_fits", "final_fits", "total_fits")] == [
        8,
        5,
        5,
        18,
    ]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", route_a_study.MODES)
def test_mocked_job_preserves_splits_and_hashes(method, silver, tmp_path, mocked_remote, mode):
    fold = "F4" if mode == "loco" else None
    args = {"mode": mode, "fold": fold, "phi_label": "mid", "run_id": {"source": "fixture"}}
    result = route_a_study.run_route_a_job(silver, DECISIONS, method, tmp_path, **args)
    job = next((tmp_path / "jobs").iterdir())
    assert json.loads((job / "job.json").read_text()) == result
    assert result["schema"] == "apexpinn.route_a_job/v1"
    assert len(mocked_remote) == 18
    assert len(result["trials"]) == 8
    assert len(result["calibration_fits"]) == len(result["final_fits"]) == 5
    assert (job / "selection.json").is_file()
    assert len({row["seed"] for row in result["final_fits"]}) == 5
    assert len({row["calibrated_model_sha256"] for row in result["final_fits"]}) == 5
    for filename, sha256 in result["files"].items():
        assert digest(job / filename) == sha256
    for member in result["final_fits"]:
        key = f"final/member_{member['member']}/calibrated_model.eqx"
        assert result["files"][key] == member["calibrated_model_sha256"]

    split = json.loads((job / "splits.json").read_text())
    if mode == "loco":
        assert split["inner_validation_fold"] == "F5"
        assert set(split["final_train_circuits"]).isdisjoint(DECISIONS.folds["F4"])
        assert set(split["inner_train_circuits"]).isdisjoint(DECISIONS.folds["F5"])
    else:
        assert split["inner_validation_fold"] == "F6"
        assert set(split["inner_train_circuits"]).isdisjoint(DECISIONS.folds["F6"])
        assert set(split["final_train_circuits"]) & set(DECISIONS.folds["F6"])
    if mode == "h2_2023_to_2024":
        assert all(group[0].startswith("2023_") for row in mocked_remote for group in row["groups"])
        assert split["final_normalization"]["upper"] == 13
        forecasts, unit = (
            [json.loads(line) for line in (job / path).read_text().splitlines()]
            for path in ("forecasts.jsonl", "forecasts_unit_severity.jsonl")
        )
        assert forecasts and len(forecasts) == len(unit)
        for learned, overridden in zip(forecasts, unit, strict=True):
            assert learned["event_id"].startswith("2024_")
            assert learned["event_id"].split("_", 1)[1] in split["final_train_circuits"]
            assert all(
                learned[name] == overridden[name]
                for name in ("event_id", "stint_id", "t0", "horizon", "y_true")
            )
        assert any(a["y_pred"] != b["y_pred"] for a, b in zip(forecasts, unit, strict=True))
        assert result["unit_severity_metrics"]
    elif mode == "all_dev":
        assert result["outer_evaluation"] == "2025_holdout_locked_not_run"
        assert result["metrics"] == []
        assert not (job / "forecasts.jsonl").exists()

    assert route_a_study.run_route_a_job(silver, DECISIONS, method, tmp_path, **args) == result
    assert len(mocked_remote) == 18
    (job / "final/member_0/calibrated_model.eqx").write_bytes(b"changed")
    with pytest.raises(CheckpointError, match="payload changed"):
        route_a_study.run_route_a_job(silver, DECISIONS, method, tmp_path, **args)


def test_study_rejects_missing_or_non_development_split(method, silver, tmp_path, mocked_remote):
    args = {"mode": "loco", "fold": "F4", "phi_label": "mid", "run_id": {}}
    for frame in (silver.drop(columns=["dataset_split"]), silver.assign(dataset_split="holdout")):
        with pytest.raises(ValueError, match="development rows"):
            route_a_study.run_route_a_job(frame, DECISIONS, method, tmp_path, **args)
    assert mocked_remote == []


def test_fit_slot_rejects_changed_identity_failed_slot_and_corrupt_model(
    method, silver, tmp_path, mocked_remote
):
    stats = fit_normalization(silver, DECISIONS, test_fold="F4")
    batch = route_a_batch_from_gold(build_gold(silver, stats, DECISIONS), stats)
    parameters = route_a_study.route_a_configurations(method)[0]
    slot = (method, batch.circuit_ids, parameters, 1, batch, tmp_path)
    fitted, fit = route_a_study.fit_route_a_once(*slot, {"test": 1})
    restored, restored_fit = route_a_study.fit_route_a_once(*slot, {"test": 1})
    assert restored_fit == fit
    assert tree_digest(restored) == tree_digest(fitted)
    with pytest.raises(CheckpointError, match="identity changed"):
        route_a_study.fit_route_a_once(*slot, {"test": 2})
    (tmp_path / "model.eqx").write_bytes(b"corrupt test model")
    with pytest.raises(CheckpointError, match="fitted-model hash"):
        route_a_study.fit_route_a_once(*slot, {"test": 1})
    write_json(tmp_path / "fit.json", {**fit, "status": "failed"})
    with pytest.raises(RuntimeError, match="previously failed"):
        route_a_study.fit_route_a_once(*slot, {"test": 1})
    assert len(mocked_remote) == 1
