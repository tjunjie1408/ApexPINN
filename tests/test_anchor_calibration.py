"""No-fit tests. Shapes are fabricated and the scale estimator is always mocked."""

from __future__ import annotations

import ast
import copy
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.eval import anchor_calibration as study
from apexpinn.eval.fold_review import key
from apexpinn.eval.quality_anchor import anchor_predictions

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source():
    method = yaml.safe_load((ROOT / "configs/anchor_calibration_f3_v1.yaml").read_text())
    cases, supplied, calls = {}, {}, []
    for role, fold, circuits in (
        ("calibration", "F5", ("austin", "baku")),
        ("outer_test", "F3", ("barcelona", "spielberg")),
    ):
        cases[role] = []
        for i in range(10):
            t0 = 4 + i
            tau = np.arange(1, t0 + 1, dtype=float)
            y = 90 + 0.1 * tau + 0.03 * tau**2
            shape = {
                "tau": tau.tolist(),
                "y": y.tolist(),
                "historical": [(0.1 * tau + e * 0.02).tolist() for e in range(5)],
                "future": [0.1 * (t0 + 5) + e * 0.02 for e in range(5)],
                "noise": [1.0] * 5,
            }
            pred = anchor_predictions(**shape, t0=t0)
            means, scales = np.array(pred["means"]["mean_all"]), np.array(pred["control_scales"])
            event = "2023_" + circuits[i % 2]
            row = {
                "fold": fold,
                "event_id": event,
                "stint_id": event + ":1:1",
                "t0": t0,
                "target_stint_lap": t0 + 5,
                "horizon": 5,
                "phi": 0.06,
                "compound": "C3",
                "model": "M2/raw",
                "member_means_s": means.tolist(),
                "member_sigma_s": scales.tolist(),
                "y_pred": float(means.mean()),
                "sigma_s": float(np.sqrt(np.mean(scales**2) + np.var(means))),
                "y_true": float(means.mean() + 0.2 * (i + 1)),
                "conditions": {"model": "M2/raw", "data_role": role, "outer_fold": "F3"},
                "instrument": {
                    "model_hash": method["parent_ensemble_sha256"],
                    "normalization_numeric_sha256": method["parent_normalization_numeric_sha256"],
                },
            }
            cases[role].append(row)
            supplied[key(row)] = {"shape": shape, "input_audit": {"fixture": True}}
    plan = {
        "outer_fold": "F3",
        "calibration_fold": "F5",
        "outer_circuits": ["barcelona", "spielberg", "montreal"],
        "calibration_circuits": ["austin", "baku"],
    }

    class FixtureSource:
        def __init__(self):
            self.cases, self.plan = cases, plan
            self.verified = 0

        def __call__(self, row):
            calls.append(key(row))
            return copy.deepcopy(supplied[key(row)])

        def verify_immutable(self):
            self.verified += 1

    return FixtureSource(), {"method": method, "fixture": "NO_MODEL_EXECUTION"}, supplied, calls


@pytest.fixture
def fake_estimator(monkeypatch):
    calls = []

    def estimate(rows, plan, method):
        calls.append(copy.deepcopy(rows))
        assert len(rows) == 10 and {r["fold"] for r in rows} == {"F5"}
        assert {r["conditions"]["data_role"] for r in rows} == {"calibration"}
        assert method["calibrator"]["minimum_events_per_horizon"] == 2
        return {
            "schema": "apexpinn.mixture_recalibrator/v1",
            "method_id": method["method_id"],
            "plan": plan,
            "model_hash": rows[0]["instrument"]["model_hash"],
            "factors": {"5": 0.8},
            "phi": 0.06,
            "normalization_numeric_sha256": rows[0]["instrument"]["normalization_numeric_sha256"],
        }

    monkeypatch.setattr(study, "fit_calibrator", estimate)
    return calls


def test_preflight_is_bounded_and_estimates_nothing(source, fake_estimator, tmp_path):
    provider, binding, _, calls = source
    result = study.run_experiment(provider, tmp_path, binding, preflight=True)
    assert result["status"] == "PASS_PREFLIGHT_ONLY"
    assert len(calls) == 16 and {k[0] for k in calls} == {"F3", "F5"}
    assert len(result["keys"]["calibration"]) == len(result["keys"]["outer_test"]) == 8
    assert fake_estimator == []
    assert not (tmp_path / "evaluation.json").exists() and not (tmp_path / "calibrator.json").exists()
    before = {p.name: p.read_bytes() for p in (tmp_path / "origins").glob("*.json")}
    study.run_experiment(provider, tmp_path, binding, preflight=True)
    assert len(calls) == 16 and before == {
        p.name: p.read_bytes() for p in (tmp_path / "origins").glob("*.json")
    }


def test_resume_preserves_models_and_freezes_scale_before_outer_scores(
    source, fake_estimator, tmp_path, monkeypatch
):
    provider, binding, _, calls = source
    study.run_experiment(provider, tmp_path, binding, preflight=True)
    partial = study.run_experiment(provider, tmp_path, binding, preflight=False, max_new=1)
    assert partial["status"] == "PARTIAL" and len(calls) == 17 and fake_estimator == []
    assert not (tmp_path / "evaluation.json").exists()
    original_apply = study.apply_calibrator

    def check_frozen(rows, recipe):
        assert (tmp_path / "calibrator.json").is_file()
        assert {r["fold"] for r in rows} == {"F3"}
        return original_apply(rows, recipe)

    monkeypatch.setattr(study, "apply_calibrator", check_frozen)
    done = study.run_experiment(provider, tmp_path, binding, preflight=False)
    assert done["status"] == "COMPLETE_EXPLORATORY" and len(calls) == 20 and len(fake_estimator) == 1
    recipe = (tmp_path / "calibrator.json").read_bytes()
    rows = json.loads((tmp_path / "forecasts.json").read_text())
    raw, scaled = rows[:10], rows[10:]
    for a, b in zip(raw, scaled, strict=True):
        assert a["y_pred"] == b["y_pred"]
        assert b["sigma_s"] ** 2 == pytest.approx(0.8**2 * a["sigma_s"] ** 2)
    evaluation = study.verify_evaluation(tmp_path)
    assert any(
        r.get("status") == "NO_ELIGIBLE_H5_ORIGINS" and r["group"] == "montreal"
        for r in evaluation["metrics"]
    )
    study.run_experiment(provider, tmp_path, binding, preflight=False)
    assert len(calls) == 20 and len(fake_estimator) == 1
    assert (tmp_path / "calibrator.json").read_bytes() == recipe
    (tmp_path / "report.md").unlink()
    study.render_report(tmp_path)
    assert len(calls) == 20 and len(fake_estimator) == 1


def test_interrupted_calibration_reuses_all_saved_shapes(source, fake_estimator, tmp_path, monkeypatch):
    provider, binding, _, calls = source
    study.run_experiment(provider, tmp_path, binding, preflight=True)
    estimate = study.fit_calibrator

    def fail(*_):
        raise RuntimeError("fixture interruption before scalar commit")

    monkeypatch.setattr(study, "fit_calibrator", fail)
    with pytest.raises(RuntimeError, match="fixture interruption"):
        study.run_experiment(provider, tmp_path, binding, preflight=False)
    assert len(calls) == 18 and not (tmp_path / "calibrator.json").exists()
    monkeypatch.setattr(study, "fit_calibrator", estimate)
    study.run_experiment(provider, tmp_path, binding, preflight=False)
    assert len(calls) == 20 and len(fake_estimator) == 1


@pytest.mark.parametrize("mutation", ["fold", "role", "holdout", "model", "duplicate"])
def test_population_substitution_fails_before_inference(source, tmp_path, mutation):
    provider, binding, _, calls = source
    row = provider.cases["calibration"][0]
    if mutation == "fold":
        row["fold"] = "F3"
    elif mutation == "role":
        row["conditions"]["data_role"] = "outer_test"
    elif mutation == "holdout":
        row["event_id"] = "2025_austin"
    elif mutation == "model":
        row["instrument"]["model_hash"] = "another ensemble"
    else:
        provider.cases["calibration"].append(copy.deepcopy(row))
    with pytest.raises(ValueError):
        study.run_experiment(provider, tmp_path, binding, preflight=True)
    assert not calls


def test_replay_error_commits_no_bad_origin(source, tmp_path):
    provider, binding, shapes, _ = source
    first = sorted(provider.cases["calibration"], key=key)[0]
    shapes[key(first)]["shape"]["future"][0] += 0.1
    with pytest.raises(ValueError, match="replay mismatch"):
        study.run_experiment(provider, tmp_path, binding, preflight=True)
    assert not list((tmp_path / "origins").glob("*.json"))


def test_tampered_preflight_and_changed_identity_are_not_resumed(source, tmp_path):
    provider, binding, _, calls = source
    study.run_experiment(provider, tmp_path, binding, preflight=True)
    changed = {**binding, "different_source": True}
    with pytest.raises(ValueError, match="identity changed"):
        study.run_experiment(provider, tmp_path, changed, preflight=True)
    origin = next((tmp_path / "origins").glob("*.json"))
    origin.write_bytes(origin.read_bytes() + b" ")
    with pytest.raises(ValueError, match="preflight origin changed"):
        study.run_experiment(provider, tmp_path, binding, preflight=False)
    assert len(calls) == 16


def test_requires_preflight_and_rejects_unknown_checkpoints(source, tmp_path):
    provider, binding, _, calls = source
    with pytest.raises(ValueError, match="bounded preflight"):
        study.run_experiment(provider, tmp_path, binding, preflight=False)
    assert not calls
    write_json(tmp_path / "origins/unknown.json", {})
    with pytest.raises(ValueError, match="unexpected origin"):
        study.run_experiment(provider, tmp_path, binding, preflight=True)


def test_event_weighted_metrics_do_not_average_fold_rmse(source):
    provider, binding, shapes, _ = source
    rows = [study._anchored(r, shapes[key(r)], binding["method"])[0] for r in provider.cases["outer_test"]]
    metrics = study._metrics(rows)
    event = [r for r in metrics if r["dimension"] == "event"]
    equal = next(r for r in metrics if r["dimension"] == "equal_event")
    assert equal["rmse"] == pytest.approx(np.sqrt(np.mean([r["rmse"] ** 2 for r in event])))
    assert equal["coverage_90"] == pytest.approx(np.mean([r["coverage_90"] for r in event]))


def test_declaration_and_plan_are_model_free(tmp_path, monkeypatch, capsys):
    from apexpinn.cloud import anchor_calibration_handoff as handoff

    snapshot = tmp_path / "declaration"
    snapshot.mkdir()
    method = ROOT / handoff.METHOD
    (snapshot / method.name).write_bytes(method.read_bytes())
    write_json(
        snapshot / "artifact_inventory.json", {"method_sha256": digest(method), "roles": {"fixture": True}}
    )
    receipt = {"files": {p.name: digest(p) for p in snapshot.iterdir()}}
    write_json(snapshot / "declaration.receipt.json", receipt)
    monkeypatch.setattr(handoff, "RECEIPT_SHA256", digest(snapshot / "declaration.receipt.json"))
    monkeypatch.setitem(sys.modules, "apexpinn.eval.anchor_calibration_remote", SimpleNamespace())
    main = runpy.run_path(str(ROOT / "scripts/run_anchor_calibration.py"))["main"]
    assert main(["--declaration", str(snapshot), "plan"]) == 0
    assert json.loads(capsys.readouterr().out)["execution"] == "NOT RUN"
    changed = tmp_path / method.name
    changed.write_bytes(method.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sealed calibration declaration"):
        handoff.read_declaration(snapshot, changed)


def test_report_tampering_is_visible_and_never_requests_inference(source, fake_estimator, tmp_path):
    provider, binding, _, calls = source
    study.run_experiment(provider, tmp_path, binding, preflight=True)
    study.run_experiment(provider, tmp_path, binding, preflight=False)
    (tmp_path / "forecasts.json").write_text("[]")
    with pytest.raises(ValueError, match="evaluation source changed"):
        study.render_report(tmp_path)
    assert len(calls) == 20 and len(fake_estimator) == 1


def test_preflight_after_completion_preserves_complete_status(source, fake_estimator, tmp_path):
    provider, binding, _, calls = source
    study.run_experiment(provider, tmp_path, binding, preflight=True)
    study.run_experiment(provider, tmp_path, binding, preflight=False)
    study.run_experiment(provider, tmp_path, binding, preflight=True)
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "COMPLETE_EXPLORATORY"
    assert len(calls) == 20 and len(fake_estimator) == 1


def test_notebook_defaults_to_preflight_and_sets_remote_guard():
    notebook = json.loads((ROOT / "notebooks/colab/anchor_calibration_f3_v1.ipynb").read_text())
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in code:
        ast.parse(cell)
    settings = ast.parse(code[1])
    literals = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in settings.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and isinstance(n.value, ast.Constant)
    }
    assert literals["EXECUTION_MODE"] == "preflight"
    assert "os.environ['APEXPINN_REMOTE_RUNTIME'] = 'colab'" in code[0]
    assert all(c.get("execution_count") is None and not c.get("outputs") for c in notebook["cells"])
    assert "scripts/run_anchor_calibration.py" in "".join(code)
    assert "run_clean(" not in "".join(code) and "fit_once(" not in "".join(code)
