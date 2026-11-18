"""H2 contracts on fabricated laps and mocked fit boundaries. No optimizer updates or real inference."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apexpinn.contracts import PredictionOutput, load_decisions
from apexpinn.train.baseline_study import fixture_silver

ROOT = Path(__file__).resolve().parents[1]
DECISIONS = load_decisions(ROOT / "configs/decisions_v1.yaml")


@pytest.fixture
def laps():
    original = fixture_silver(DECISIONS)
    copies = []
    for driver in range(10):
        frame = original.copy()
        frame["driver_id"] = str(driver)
        frame["stint_id"] = frame.session_id + ":" + str(driver) + ":1"
        frame["proxy_energy_index"] += driver / 10
        copies.append(frame)
    return pd.concat(copies, ignore_index=True)


def test_partition_is_whole_stint_target_independent_and_order_stable(laps):
    from apexpinn.data.circuit_partition import make_partition, role_stints

    partition = make_partition(laps, DECISIONS)
    changed = laps.iloc[::-1].copy()
    changed["proxy_y"] = -1e8
    assert make_partition(changed, DECISIONS) == partition
    assert sum(r["reserved"] for r in partition["stints"]) == 12
    for fold in DECISIONS.folds:
        groups = [set(role_stints(partition, fold, r)) for r in ("id", "ood", "final_fit")]
        assert not any(groups[i] & groups[j] for i in range(3) for j in range(i))
        assert set.union(*groups) == set(laps.stint_id)
        inner_fit = set(role_stints(partition, fold, "inner_fit"))
        inner_val = set(role_stints(partition, fold, "inner_validation"))
        assert not inner_fit & inner_val
        assert inner_fit | inner_val == groups[2]


def test_partition_rejects_duplicate_holdout_and_forged_roles(laps):
    from apexpinn.data.circuit_partition import make_partition, validate_partition

    with pytest.raises(ValueError):
        make_partition(pd.concat([laps, laps.iloc[:1]]), DECISIONS)
    wrong = laps.copy()
    wrong["dataset_split"] = "holdout"
    with pytest.raises(ValueError, match="development"):
        make_partition(wrong, DECISIONS)
    partition = make_partition(laps, DECISIONS)
    partition["stints"][0]["reserved"] = not partition["stints"][0]["reserved"]
    with pytest.raises(ValueError, match="partition"):
        validate_partition(laps, DECISIONS, partition)


def test_id_labels_and_proxy_extremes_cannot_enter_training_statistics(laps):
    from apexpinn.data.circuit_partition import make_partition, prepare_fit, role_stints

    partition = make_partition(laps, DECISIONS)
    before = prepare_fit(laps, DECISIONS, partition, "F1", "final_fit")
    changed = laps.copy()
    reserved = changed.stint_id.isin(role_stints(partition, "F1", "id"))
    changed.loc[reserved, "proxy_energy_index"] = 1e8
    changed.loc[reserved, "proxy_y"] = -1e8
    after = prepare_fit(changed, DECISIONS, partition, "F1", "final_fit")
    assert before.normalization == after.normalization
    assert before.fit_rows_sha256 == after.fit_rows_sha256
    pd.testing.assert_frame_equal(before.training_frame(), after.training_frame())
    assert not set(after.training_frame().stint_id) & set(changed.loc[reserved].stint_id)


def test_event_gate_keeps_original_lap_denominator(laps):
    from apexpinn.data.circuit_partition import make_partition, prepare_fit
    from apexpinn.data.gold import event_eligibility

    # Exactly 20% telemetry-missing laps. Dropping one reserved driver can change this denominator.
    event = laps.loc[laps.split_fold.eq("F3"), "session_id"].iloc[0]
    laps.loc[laps.session_id.eq(event) & laps.driver_id.isin(["0", "1"]), "proxy_telemetry_missing"] = True
    partition = make_partition(laps, DECISIONS)
    result = prepare_fit(laps, DECISIONS, partition, "F1", "final_fit")
    pd.testing.assert_frame_equal(event_eligibility(laps), event_eligibility(result.gold))
    assert event in result.normalization.training_events


def test_id_and_ood_preparation_preserve_fold_and_correct_context(laps):
    from apexpinn.data.circuit_partition import make_partition, prepare_fit
    from apexpinn.eval.circuit_evaluation import prepare_role

    partition = make_partition(laps, DECISIONS)
    fitted = prepare_fit(laps, DECISIONS, partition, "F1", "final_fit")
    known = prepare_role(fitted, DECISIONS, partition, "F1", "id", "M1", horizons=(5,))
    unseen = prepare_role(fitted, DECISIONS, partition, "F1", "ood", "M1", horizons=(5,))
    assert known.prepared.identity != unseen.prepared.identity
    assert known.prepared.inputs and unseen.prepared.inputs
    for plan, role in ((known, "id"), (unseen, "ood")):
        for record, history, _ in plan.prepared.inputs.values():
            assert record.fold == "F1" and record.conditions["h2_role"] == role
            assert history.tau.max() <= history.t0
            circuit = record.event_id.split("_", 1)[1]
            expected = fitted.normalization.context_q_mean(circuit)
            assert history.ctx.circuit_q_mean == expected
            assert record.instrument["h2_partition_sha256"]
    assert not known.data.gold.split_fold.eq("F1").any()
    assert unseen.data.gold.split_fold.eq("F1").all()
    with pytest.raises(ValueError, match="final"):
        prepare_role(fitted, DECISIONS, partition, "F1", "inner_validation", "M1", horizons=(5,))


def test_future_label_and_heat_changes_cannot_change_id_history(laps):
    from apexpinn.data.circuit_partition import make_partition, prepare_fit
    from apexpinn.eval.circuit_evaluation import prepare_role

    partition = make_partition(laps, DECISIONS)
    fitted = prepare_fit(laps, DECISIONS, partition, "F1", "final_fit")
    before = prepare_role(fitted, DECISIONS, partition, "F1", "id", "M1", horizons=(5,))
    key = next(iter(before.prepared.inputs))
    record, history, scenario = before.prepared.inputs[key]
    changed = laps.copy()
    future = changed.stint_id.eq(record.stint_id) & changed.stint_lap.gt(record.t0)
    changed.loc[future, "proxy_y"] += 999
    changed.loc[future, "proxy_energy_index"] += 999
    after = prepare_role(
        prepare_fit(changed, DECISIONS, partition, "F1", "final_fit"),
        DECISIONS,
        partition,
        "F1",
        "id",
        "M1",
        horizons=(5,),
    )
    new_record, new_history, new_scenario = after.prepared.inputs[key]
    np.testing.assert_array_equal(history.y, new_history.y)
    np.testing.assert_array_equal(history.q, new_history.q)
    assert scenario == new_scenario and new_record.y_true != record.y_true


class FakeMember:
    """Fabricated forecast boundary, not a project ML model."""

    def state_digest(self):
        return "unchanged-fake-member"

    def forecast(self, history, horizon, scenario):
        means = np.full(horizon, float(history.y.mean()))
        return PredictionOutput(means, means[None, :], np.ones(horizon), None, None)


def test_role_cache_binds_model_and_partition_and_reuses_saved_outputs(laps, tmp_path):
    from apexpinn.data.circuit_partition import make_partition, prepare_fit
    from apexpinn.eval.circuit_evaluation import evaluate_role, prepare_role

    partition = make_partition(laps, DECISIONS)
    fitted = prepare_fit(laps, DECISIONS, partition, "F1", "final_fit")
    plan = prepare_role(fitted, DECISIONS, partition, "F1", "id", "M1", horizons=(5,))
    model = FakeMember()
    records, _ = evaluate_role(model, plan, tmp_path / "id")
    assert records and {r.instrument["model_hash"] for r in records} == {model.state_digest()}
    model.forecast = lambda *args: pytest.fail("completed forecast must not replay")
    assert evaluate_role(model, plan, tmp_path / "id")[0] == records
    changed = replace(plan, data=replace(plan.data, gold_hash="forged-frame"))
    with pytest.raises(ValueError, match="identity"):
        evaluate_role(model, changed, tmp_path / "id")


def test_unsealed_method_blocks_before_remote_or_fit_boundary(tmp_path, monkeypatch):
    from apexpinn.train import circuit_validation

    monkeypatch.setattr(
        circuit_validation, "remote_guard", lambda: pytest.fail("unsealed method reached runtime")
    )
    with pytest.raises(ValueError, match="sealed"):
        circuit_validation.execute(
            ROOT / "configs/h2_validation_proposal_v1.yaml",
            ROOT / "configs/decisions_v1.yaml",
            tmp_path,
            tmp_path / "out",
            "M1",
            "F1",
            None,
        )
    assert not (tmp_path / "out").exists()


def test_report_pairs_exact_keys_and_preserves_role_multiplicity():
    from apexpinn.eval.circuit_validation_report import summarize

    records = []
    for model, multiplier in (("M1", 1), ("B1", 2), ("B3", 3)):
        for role in ("id", "ood"):
            for event in ("a", "b"):
                for fold in ("F1", "F2"):
                    records.append(
                        {
                            "model": model,
                            "fold": fold,
                            "event_id": event,
                            "stint_id": event + role,
                            "t0": 3,
                            "horizon": 5,
                            "phi": 0.06,
                            "y_true": 1.0,
                            "y_pred": 1.0 + multiplier * (2 if role == "ood" else 1),
                            "conditions": {"h2_role": role},
                            "instrument": {"model_hash": model + fold, "h2_partition_sha256": "split"},
                        }
                    )
    result = summarize(records, models=("M1", "B1", "B3"))
    assert all(r["ratio"] == pytest.approx(2) for r in result["ratios"])
    assert all(r["log_ratio_contrast"] == pytest.approx(0) for r in result["contrasts"])
    assert result["unique_original_stints"] == 4 and result["fold_role_forecasts_per_model"] == 8
    with pytest.raises(ValueError, match="keys"):
        summarize(records[:-1], models=("M1", "B1", "B3"))
    changed = [dict(r) for r in records]
    changed[-1]["y_true"] = -100
    with pytest.raises(ValueError, match="target"):
        summarize(changed, models=("M1", "B1", "B3"))


def test_checkpoint_identity_rejects_another_study_payload(tmp_path):
    from apexpinn.cloud.artifacts import write_json
    from apexpinn.train.circuit_validation import bind_execution

    write_json(tmp_path / "declaration.json", {"schema": "apexpinn.t13_declaration/v1", "identity": {}})
    with pytest.raises(ValueError, match="identity"):
        bind_execution(tmp_path, {"method_id": "apexpinn.h2_validation/v1"}, {}, {})


def test_tiny_cluster_fixture_shares_weights_across_models_and_fold_copies():
    from apexpinn.eval.circuit_validation_report import cluster_weights

    rows = [{"event_id": e, "stint_id": e + str(s)} for e in ("a", "b") for s in (1, 2)]
    weights = cluster_weights(rows * 5, np.random.default_rng(2))
    assert set(weights) <= {(r["event_id"], r["stint_id"]) for r in rows}
    assert sum(weights.values()) == 4
    assert weights == cluster_weights(rows, np.random.default_rng(2))


@pytest.mark.parametrize("fail_first", [False, True])
def test_mocked_runner_keeps_twenty_slots_and_reuses_completed_job(laps, tmp_path, monkeypatch, fail_first):
    import json

    import equinox as eqx

    from apexpinn.cloud.artifacts import digest, identity, write_json
    from apexpinn.data.circuit_partition import make_partition, role_stints
    from apexpinn.train import circuit_validation
    from apexpinn.train.physics_study import read_method

    class FakeFit(eqx.Module):
        seed: int
        noise_s: float = 1.0

        def state_digest(self):
            return identity([self.seed, float(self.noise_s)])

    created, seen_ensembles = [], {}
    partition = make_partition(laps, DECISIONS)
    id_keys = set(role_stints(partition, "F1", "id"))

    def fit(base, name, parameters, seed, population, folder, run_id):
        assert not set(population.training_frame().stint_id) & id_keys
        if fail_first and seed == 100:
            raise ValueError("crafted failed candidate still consumes its trial slot")
        path = folder / "fit.json"
        if not path.exists():
            created.append((population.stage, seed))
            folder.mkdir(parents=True)
            (folder / "model.eqx").write_bytes(str(seed).encode())
            write_json(
                path,
                {
                    "status": "finished",
                    "state_sha256": str(seed),
                    "elapsed_s": 0.1,
                    "model_sha256": digest(folder / "model.eqx"),
                },
            )
        return FakeFit(seed), json.loads(path.read_text())

    def forecast(model, plan, checkpoint_dir=None):
        if plan.role in ("id", "ood"):
            seen_ensembles[plan.role] = model
        row = next(iter(plan.prepared.inputs.values()))[0]
        return [
            replace(
                row,
                y_pred=row.y_true + 1.0,
                instrument={
                    **row.instrument,
                    "model_hash": model.state_digest(),
                },
            )
        ], []

    monkeypatch.setattr(circuit_validation, "remote_guard", lambda: None)
    monkeypatch.setattr(circuit_validation, "_fit_model", fit)
    monkeypatch.setattr(circuit_validation, "_forecaster", lambda name, model: model)
    monkeypatch.setattr(circuit_validation, "evaluate_role", forecast)
    base = read_method(ROOT / "configs/t13_cloud_v1.yaml")
    bounded = circuit_validation.run_model(
        laps,
        DECISIONS,
        partition,
        base,
        tmp_path,
        {"method": "mock-H2"},
        "M1",
        "F1",
        max_trials_this_call=1,
    )
    assert bounded["status"] == "PARTIAL_TUNING" and bounded["attempted_trials"] == 1
    assert len(created) == (0 if fail_first else 1)
    assert not (tmp_path / "jobs/M1_F1_mid/job.json").exists()
    assert not (tmp_path / "jobs/M1_F1_mid/final_fits").exists()
    result = circuit_validation.run_model(
        laps, DECISIONS, partition, base, tmp_path, {"method": "mock-H2"}, "M1", "F1"
    )
    assert len(created) == (29 if fail_first else 30) and len(result["trials"]) == 20
    assert sum(r["status"] == "failed" for r in result["trials"]) == int(fail_first)
    assert len(result["scale_fits"]) == len(result["final_fits"]) == 5
    assert seen_ensembles["id"] is seen_ensembles["ood"]
    before = list(created)
    assert (
        circuit_validation.run_model(
            laps, DECISIONS, partition, base, tmp_path, {"method": "mock-H2"}, "M1", "F1"
        )["ensemble_sha256"]
        == result["ensemble_sha256"]
    )
    assert created == before
    (tmp_path / "jobs/M1_F1_mid/id.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="file changed"):
        circuit_validation.run_model(
            laps, DECISIONS, partition, base, tmp_path, {"method": "mock-H2"}, "M1", "F1"
        )


def test_tiny_bootstrap_returns_paired_ratio_contrast_without_refitting():
    from apexpinn.eval.circuit_validation_report import bootstrap_contrasts

    records = []
    for model, m in (("M1", 1), ("B1", 2)):
        for role in ("id", "ood"):
            for event in ("a", "b"):
                records.append(
                    {
                        "model": model,
                        "fold": "F1",
                        "event_id": event,
                        "stint_id": event,
                        "t0": 3,
                        "horizon": 5,
                        "phi": 0.06,
                        "y_true": 1,
                        "y_pred": 1 + m * (2 if role == "ood" else 1),
                        "conditions": {"h2_role": role},
                        "instrument": {"model_hash": model, "h2_partition_sha256": "fixed"},
                    }
                )
    result = bootstrap_contrasts(records, models=("M1", "B1"), n_resamples=8)
    assert len(result) == 1 and result[0]["valid_replicates"] == 8
    np.testing.assert_allclose(result[0]["ci95_per_comparison"], [0, 0], atol=1e-14)


def test_b1_interruption_never_silently_restarts_a_fit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from apexpinn.cloud.artifacts import write_json
    from apexpinn.train import baseline_study, cloud_checkpoint
    from apexpinn.train.circuit_baselines import fit_baseline

    monkeypatch.setattr(cloud_checkpoint, "require_colab_gpu", lambda: None)
    monkeypatch.setattr(cloud_checkpoint, "tree_digest", lambda _: "batch")
    monkeypatch.setattr(
        baseline_study,
        "make_baseline",
        lambda *a, **kw: SimpleNamespace(
            fit=lambda *a: pytest.fail("interrupted B1 must not restart"),
        ),
    )
    expected = {"model": "B1", "parameters": {}, "seed": 0, "batch_sha256": "batch", "h2": True}
    write_json(tmp_path / "fit.json", {"identity": expected, "status": "running"})
    with pytest.raises(cloud_checkpoint.CheckpointError, match="explicit separately recorded recovery"):
        fit_baseline("B1", {}, 0, None, tmp_path, {"h2": True}, checkpoint_every=100)


def test_mock_b3_counter_state_resumes_without_real_optimizer_updates(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import optax

    from apexpinn.models import baselines
    from apexpinn.train.circuit_baselines import _train_b3
    from apexpinn.train.cloud_checkpoint import CheckpointError

    class CounterNet(eqx.Module):
        counter: object

        def __call__(self, x):
            return jnp.reshape(self.counter, (1,))

    class CounterModel(eqx.Module):
        net: CounterNet
        noise_s: float = 1.0
        learning_rate: float = eqx.field(static=True, default=0.1)
        n_steps: int = eqx.field(static=True, default=4)

    counter = {"calls": 0, "interrupt": True}

    def fake_step(net, state, *args):
        counter["calls"] += 1
        if counter["interrupt"] and counter["calls"] == 3:
            raise KeyboardInterrupt
        return CounterNet(net.counter + state + 1), state + 1, jnp.array(1.0)

    monkeypatch.setattr(optax, "adam", lambda *a: SimpleNamespace(init=lambda _: jnp.array(0)))
    monkeypatch.setattr(baselines, "_mlp_step", fake_step)
    monkeypatch.setattr(
        baselines,
        "_rows",
        lambda _: (
            np.array([1.0, 2.0]),
            np.array([2.0, 3.0]),
            np.array([0, 0]),
            np.zeros((2, 1)),
            None,
            None,
        ),
    )
    monkeypatch.setattr(baselines, "_mlp_features", lambda tau, ctx: tau[:, None])
    monkeypatch.setattr(baselines, "_noise", lambda *a: 0.25)
    model = CounterModel(CounterNet(jnp.array(0.0)))
    key, expected = jax.random.key(0), {"h2_role": "inner", "split": "fixed"}
    with pytest.raises(KeyboardInterrupt):
        _train_b3(model, None, key, tmp_path / "resume", expected, 1)
    counter["interrupt"] = False
    restored, trace = _train_b3(model, None, key, tmp_path / "resume", expected, 1)
    direct, _ = _train_b3(model, None, key, tmp_path / "direct", expected, 1)
    assert float(restored.net.counter) == float(direct.net.counter) == 10.0 and trace["step"] == 4
    with pytest.raises(CheckpointError):
        _train_b3(model, None, key, tmp_path / "resume", {"split": "changed"}, 1)


def test_cli_plan_is_read_only_and_explicit_execution_is_required(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("h2_cli", ROOT / "scripts/run_circuit_validation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--plan", "--fold", "F1", "--out", str(tmp_path / "unused")]) == 0
    assert not (tmp_path / "unused").exists()
    with pytest.raises(SystemExit):
        module.main(["--out", str(tmp_path)])


def test_changed_normalization_or_ensemble_cannot_cross_roles(laps):
    from apexpinn.data.circuit_partition import make_partition, prepare_fit
    from apexpinn.eval.circuit_evaluation import prepare_role
    from apexpinn.eval.circuit_validation_report import summarize

    partition = make_partition(laps, DECISIONS)
    fitted = prepare_fit(laps, DECISIONS, partition, "F1", "final_fit")
    with pytest.raises(ValueError, match="fit-stint identity"):
        prepare_role(replace(fitted, fit_stints=()), DECISIONS, partition, "F1", "id", "M1")
    rows = []
    for role in ("id", "ood"):
        rows.append(
            {
                "model": "M1",
                "fold": "F1",
                "event_id": role,
                "stint_id": role,
                "t0": 3,
                "horizon": 5,
                "phi": 0.06,
                "y_true": 1.0,
                "y_pred": 2.0,
                "conditions": {"h2_role": role},
                "instrument": {"model_hash": role, "h2_partition_sha256": "same"},
            }
        )
    with pytest.raises(ValueError, match="ensemble"):
        summarize(rows, models=("M1",))


def test_bootstrap_keeps_undefined_replicates_instead_of_redrawing():
    from apexpinn.eval.circuit_validation_report import bootstrap_contrasts

    rows = []
    for model in ("M1", "B1"):
        for role in ("id", "ood"):
            rows.append(
                {
                    "model": model,
                    "fold": "F1",
                    "event_id": role,
                    "stint_id": role,
                    "t0": 3,
                    "horizon": 5,
                    "phi": 0.06,
                    "y_true": 1.0,
                    "y_pred": 2.0,
                    "conditions": {"h2_role": role},
                    "instrument": {"model_hash": model, "h2_partition_sha256": "same"},
                }
            )
    result = bootstrap_contrasts(rows, models=("M1", "B1"), n_resamples=8, seed=0)[0]
    assert result["n_resamples"] == 8 and result["valid_replicates"] < 8
    assert result["status"] == "INCOMPLETE" and result["ci95_per_comparison"] is None


def test_collector_versions_reviews_and_rejects_tampered_job_payloads(tmp_path):
    import json

    from apexpinn.cloud.artifacts import digest, write_json
    from apexpinn.eval.circuit_validation_report import collect

    method = {"models": ["M1", "B1", "B3"], "folds": ["F1"]}
    write_json(
        tmp_path / "declaration.json",
        {
            "schema": "apexpinn.h2_execution/v1",
            "identity": {"fixture": True},
            "method": method,
        },
    )
    first = collect(tmp_path)
    assert first["conditions"]["status"] == "PARTIAL_COLLECTION"
    initial = list((tmp_path / "reviews").glob("*/review.json"))[0]
    initial_bytes = initial.read_bytes()
    for model in method["models"]:
        folder = tmp_path / "jobs" / f"{model}_F1_mid"
        folder.mkdir(parents=True)
        for role in ("id", "ood"):
            row = {
                "model": model,
                "fold": "F1",
                "event_id": role,
                "stint_id": role,
                "t0": 3,
                "horizon": 5,
                "phi": 0.06,
                "y_true": 1.0,
                "y_pred": 2.0,
                "conditions": {"h2_role": role},
                "instrument": {"model_hash": model, "h2_partition_sha256": "same"},
            }
            (folder / f"{role}.jsonl").write_text(json.dumps(row) + "\n")
            (folder / f"{role}_audit.jsonl").write_text("")
        write_json(
            folder / "job.json",
            {
                "schema": "apexpinn.h2_job/v1",
                "run_identity": {"fixture": True},
                "model": model,
                "fold": "F1",
                "role_counts": {"id": 1, "ood": 1},
                "ensemble_sha256": model,
                "partition_sha256": "same",
                "files": {p.name: digest(p) for p in folder.glob("*.jsonl")},
            },
        )
    assert collect(tmp_path)["conditions"]["status"] == "COMPLETE_COLLECTION"
    assert len(list((tmp_path / "reviews").glob("*/review.json"))) == 2
    assert initial.read_bytes() == initial_bytes
    before = (tmp_path / "latest_review.json").read_bytes()
    collect(tmp_path)
    assert before == (tmp_path / "latest_review.json").read_bytes()
    (tmp_path / "jobs/M1_F1_mid/id.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="payload changed"):
        collect(tmp_path)


def test_fit_identity_is_json_roundtrip_stable(laps, tmp_path, monkeypatch):
    import json

    from apexpinn.data.circuit_partition import make_partition, prepare_fit
    from apexpinn.train import circuit_validation, physics_study

    partition = make_partition(laps, DECISIONS)
    population = prepare_fit(laps, DECISIONS, partition, "F1", "inner_fit")
    stamps = []

    def fake_fit(method, name, params, variant, seed, batch, folder, expected):
        stamps.append(expected)
        assert expected == json.loads(json.dumps(expected))
        raise RuntimeError("mock stops before optimizer")

    monkeypatch.setattr(physics_study, "fit_once", fake_fit)
    with pytest.raises(RuntimeError, match="mock stops"):
        circuit_validation._fit_model({}, "M1", {}, 0, population, tmp_path, {"test": "identity"})
    assert len(stamps) == 1 and stamps[0]["h2_fit_stage"] == "inner_fit"


def test_bootstrap_cluster_aggregation_matches_independent_two_event_formula():
    import math

    from apexpinn.eval.circuit_validation_report import bootstrap_contrasts, cluster_weights

    rows = []
    for model, shift in (("M1", 0), ("B1", 1)):
        for role, base in (("id", 1), ("ood", 3)):
            for event, increment in (("a", 0), ("b", 1)):
                fold = "F1" if role == "ood" else "F2"
                rows.append(
                    {
                        "model": model,
                        "fold": fold,
                        "event_id": event,
                        "stint_id": event,
                        "t0": 3,
                        "horizon": 5,
                        "phi": 0.06,
                        "y_true": 0.0,
                        "y_pred": float(base + increment + shift),
                        "conditions": {"h2_role": role},
                        "instrument": {"model_hash": model + fold, "h2_partition_sha256": "same"},
                    }
                )
    rng, oracle = np.random.default_rng(3), []
    for _ in range(8):
        w = cluster_weights(rows, rng)
        a, b = w["a", "a"], w["b", "b"]
        physics_ratio = math.sqrt((9 * a + 16 * b) / (a + 4 * b))
        baseline_ratio = math.sqrt((16 * a + 25 * b) / (4 * a + 9 * b))
        oracle.append(math.log(physics_ratio) - math.log(baseline_ratio))
    result = bootstrap_contrasts(rows, models=("M1", "B1"), n_resamples=8, seed=3)[0]
    np.testing.assert_allclose(result["ci95_per_comparison"], np.quantile(oracle, [0.025, 0.975]), atol=1e-14)


def test_b1_completed_native_boundary_reloads_without_refitting(tmp_path, monkeypatch):
    import sys
    from dataclasses import dataclass
    from dataclasses import replace as dataclass_replace
    from types import SimpleNamespace

    from apexpinn.cloud.artifacts import identity
    from apexpinn.train import baseline_study, cloud_checkpoint
    from apexpinn.train.circuit_baselines import fit_baseline

    calls = []

    class FakeBooster:
        def __init__(self, model_file=None):
            self.text = Path(model_file).read_text() if model_file else "native-fixture"

        def save_model(self, filename):
            Path(filename).write_text(self.text)

    @dataclass
    class FakeB1:
        booster: object = None
        noise_s: float = 1.0

        def fit(self, batch, key):
            calls.append(1)
            return dataclass_replace(self, booster=FakeBooster(), noise_s=0.25)

        def state_digest(self):
            return identity([self.booster.text, self.noise_s])

    monkeypatch.setattr(cloud_checkpoint, "require_colab_gpu", lambda: None)
    monkeypatch.setattr(cloud_checkpoint, "tree_digest", lambda _: "batch")
    monkeypatch.setattr(baseline_study, "make_baseline", lambda *a, **kw: FakeB1())
    monkeypatch.setitem(sys.modules, "lightgbm", SimpleNamespace(Booster=FakeBooster))
    args = ("B1", {}, 0, None, tmp_path, {"method": "fakeH2"})
    original, record = fit_baseline(*args, checkpoint_every=100)
    restored, reused = fit_baseline(*args, checkpoint_every=100)
    assert restored.state_digest() == original.state_digest() and reused == record and calls == [1]
    assert record["trace"]["native_model_state_roundtrip"] == "PASS"
    (tmp_path / "model.txt").write_text("tampered")
    with pytest.raises(cloud_checkpoint.CheckpointError):
        fit_baseline(*args, checkpoint_every=100)
