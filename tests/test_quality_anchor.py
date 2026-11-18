"""No-fit/no-inference fixture tests for the separate anchor experiment and its handoff."""

from __future__ import annotations

import ast
import copy
import json
import runpy
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from apexpinn.cloud.artifacts import digest
from apexpinn.eval.fold_review import key
from apexpinn.eval.quality_anchor import (
    ARMS,
    anchor_predictions,
    check_replay,
    evaluate,
    read_method,
    recover_linear_member,
    render_report,
    run_cases,
)

ROOT = Path(__file__).resolve().parents[1]


def fixture_cases():
    """Crafted arithmetic shapes and forecasts; these are not fitted research predictions."""
    cases, supplied = [], {}
    for index in range(6):
        references, shapes = {}, {}
        for model in ("M2", "B0"):
            tau = np.arange(1, 5, dtype=float)
            y = np.array([120.0, 80.0, 81.0, 82.0]) + index / 10
            slope = np.arange(1, 6) / (50 if model == "M2" else 40)
            hist = slope[:, None] * tau
            future = slope * 9
            noise = np.arange(1, 6) / 10
            residuals = y - hist
            means = future + residuals.mean(axis=1)
            scales = np.sqrt(noise**2 + np.maximum(np.var(residuals, axis=1), noise**2) / len(y))
            reference = {
                "model": model,
                "fold": "F2" if index < 3 else "F5",
                "phi": 0.06,
                "event_id": f"2024_circuit_{index // 2}",
                "stint_id": f"stint_{index}",
                "t0": 4,
                "horizon": 5,
                "target_stint_lap": 9,
                "y_true": 83 + index / 10,
                "y_pred": float(means.mean()),
                "sigma_s": float(np.sqrt(np.mean(scales**2) + np.var(means))),
                "member_means_s": means.tolist(),
                "member_sigma_s": scales.tolist(),
                "compound": "C3",
                "quantity": {"target": "fixture", "unit": "s"},
                "population": {"fixture": index},
                "conditions": {"model": model, "k_min": 3},
                "instrument": {
                    "gold_hash": "fixture_gold",
                    "normalization_hash": "fixture_norm",
                    "evaluated_fold": "F2" if index < 3 else "F5",
                },
            }
            references[model] = reference
            shapes[model] = {
                "tau": tau.tolist(),
                "y": y.tolist(),
                "historical": hist.tolist(),
                "future": future.tolist(),
                "noise": noise.tolist(),
            }
        cases.append(references)
        supplied[key(references["M2"])] = {"shapes": shapes, "input_audit": {"fixture": True}}
    return cases, supplied


def test_factorial_anchors_act_on_member_residuals():
    historical = np.tile([1, 4, 9, 16], (5, 1))
    actual = anchor_predictions([1, 2, 3, 4], [121, 84, 90, 98], historical, [25] * 5, [1] * 5, 4)
    assert actual["means"] == {
        "mean_all": [115.75] * 5,
        "median_all": [106.5] * 5,
        "mean_last3": [106.0] * 5,
        "median_last3": [106.0] * 5,
    }


@pytest.mark.parametrize("tau", ([1, 2, 3, 5], [1, 2, 4, 3], [1, 2, 3, 4.5], [1, 3, 4, 6]))
def test_nonconsecutive_or_future_history_is_rejected(tau):
    with pytest.raises(ValueError, match="past-only history"):
        anchor_predictions(tau, [80] * 4, np.zeros((5, 4)), [0] * 5, [1] * 5, 4)


@pytest.mark.parametrize("y", ([80, 80.5, 81, 81.5], [125, 80, 81, 82]))
def test_frozen_b0_inversion_replays_an_independent_origin(y):
    tau, slopes, noise = np.arange(1, 5), np.arange(1, 6) / 10, np.arange(1, 6) / 4
    first = anchor_predictions(tau, y, slopes[:, None] * tau, slopes * 5, noise, 4)
    recovered, recovered_noise = recover_linear_member(
        tau, y, first["means"]["mean_all"], first["control_scales"], 5
    )
    np.testing.assert_allclose(recovered, slopes, atol=1e-13)
    np.testing.assert_allclose(recovered_noise, noise, atol=1e-12)
    independent = anchor_predictions(
        np.arange(1, 7),
        [90, 85, 81, 84, 83, 82],
        recovered[:, None] * np.arange(1, 7),
        recovered * 16,
        recovered_noise,
        6,
    )
    expected = anchor_predictions(
        np.arange(1, 7), [90, 85, 81, 84, 83, 82], slopes[:, None] * np.arange(1, 7), slopes * 16, noise, 6
    )
    np.testing.assert_allclose(independent["means"]["mean_all"], expected["means"]["mean_all"], atol=1e-12)
    np.testing.assert_allclose(independent["control_scales"], expected["control_scales"], atol=1e-12)


def test_pause_resume_skips_committed_origins_and_never_scores_a_partial_run(tmp_path):
    cases, shapes = fixture_cases()
    calls = []

    def provider(case_key):
        calls.append(case_key)
        return shapes[case_key]

    binding = {"fixture": "no model execution"}
    status = run_cases(cases, provider, tmp_path, binding, max_new=2)
    assert status["status"] == "PARTIAL" and len(calls) == 2
    assert not (tmp_path / "evaluation.json").exists()
    with pytest.raises(FileNotFoundError):
        evaluate(tmp_path, n_resamples=16)
    previous = {p.name: digest(p) for p in (tmp_path / "origins").glob("*.json")}
    assert run_cases(cases, provider, tmp_path, binding)["status"] == "REPLAY_COMPLETE"
    assert len(calls) == len(cases) and len(set(calls)) == len(cases)
    assert all(digest(tmp_path / "origins" / name) == sha for name, sha in previous.items())
    result = evaluate(tmp_path, n_resamples=16)
    assert result["status"] == "COMPLETE_EXPLORATORY"
    assert result["primary"] == {"model": "M2", "arm": "median_last3", "control": "mean_all"}
    assert len(result["contrasts"]) == 6
    rows = json.loads((tmp_path / "forecasts.json").read_text())
    assert len(rows) == len(cases) * len(ARMS) * 2
    originals = {(model, key(c[model])): c[model] for c in cases for model in ("M2", "B0")}
    for row in rows:
        assert row["member_sigma_s"] == originals[row["model"], key(row)]["member_sigma_s"]
    report = render_report(tmp_path)
    assert "Conditional results" in report.read_text() and "G2/P2 remain open" in report.read_text()
    frozen = {
        name: digest(tmp_path / name)
        for name in (
            "forecasts.json",
            "evaluation.json",
            "evaluation.receipt.json",
            "report.md",
            "report_receipt.json",
        )
    }

    def no_repeated_bootstrap(*_args, **_kwargs):
        pytest.fail("completed evaluation must be reused")

    monkeypatch = pytest.MonkeyPatch()
    with monkeypatch.context() as patch:
        patch.setattr("apexpinn.eval.quality_anchor.bootstrap_reductions", no_repeated_bootstrap)
        assert evaluate(tmp_path, n_resamples=16) == result
        render_report(tmp_path)
    assert all(digest(tmp_path / name) == sha for name, sha in frozen.items())


def test_cache_corruption_and_changed_binding_fail_before_new_inference(tmp_path):
    cases, shapes = fixture_cases()
    binding = {"fixture": 1}
    run_cases(cases, shapes.__getitem__, tmp_path, binding, max_new=1)

    def forbidden_provider(_):
        pytest.fail("must reject incompatible state before any new shape evaluation")

    with pytest.raises(ValueError, match="identity changed"):
        run_cases(cases, forbidden_provider, tmp_path, {"fixture": 2})
    path = next((tmp_path / "origins").glob("*.json"))
    cache = json.loads(path.read_text())
    cache["shapes"]["M2"]["future"][0] += 0.1
    path.write_text(json.dumps(cache))
    with pytest.raises(ValueError, match="checkpoint identity/payload"):
        run_cases(cases, forbidden_provider, tmp_path, binding)
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "FAILED_OR_INTERRUPTED"


def test_crossed_pairs_are_rejected_even_when_global_key_sets_match(tmp_path):
    cases, _ = fixture_cases()
    cases[0]["B0"], cases[1]["B0"] = cases[1]["B0"], cases[0]["B0"]
    with pytest.raises(ValueError, match="unique paired origins"):
        run_cases(cases, lambda _: pytest.fail("no inference on crossed pairs"), tmp_path, {"fixture": True})


def test_control_mismatch_and_nonfinite_shapes_never_commit_or_score(tmp_path):
    cases, shapes = fixture_cases()
    altered = copy.deepcopy(shapes[key(cases[0]["M2"])])
    altered["shapes"]["M2"]["future"][0] += 1e-5
    with pytest.raises(ValueError, match="forecast replay mismatch"):
        run_cases(cases, lambda _: altered, tmp_path, {"fixture": True})
    assert not list((tmp_path / "origins").glob("*.json"))
    assert not (tmp_path / "replay_audit.json").exists()
    altered["shapes"]["M2"]["future"][0] = float("nan")
    with pytest.raises(ValueError):
        run_cases(cases, lambda _: altered, tmp_path, {"fixture": True})


def test_saved_report_repair_does_not_replay_shapes_and_rejects_modified_evaluation(tmp_path, monkeypatch):
    cases, shapes = fixture_cases()
    run_cases(cases, shapes.__getitem__, tmp_path, {"fixture": True})
    evaluate(tmp_path, n_resamples=16)
    original_write = Path.write_text

    def broken_render(path, *args, **kwargs):
        if path.name == "report.md":
            raise OSError("fixture render failure")
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", broken_render)
    with pytest.raises(OSError, match="render failure"):
        render_report(tmp_path)
    assert (tmp_path / "evaluation.receipt.json").is_file()
    monkeypatch.setattr(Path, "write_text", original_write)
    assert render_report(tmp_path).is_file()
    path = tmp_path / "evaluation.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="receipt mismatch"):
        render_report(tmp_path)


def test_plan_and_notebook_are_prepared_without_real_execution(monkeypatch, capsys):
    method = read_method(ROOT / "configs/quality_anchor_v1.yaml")
    assert method["new_fits"] == method["optimizer_updates"] == 0
    assert sum(method["expected_origins"].values()) == 4807
    main = runpy.run_path(str(ROOT / "scripts/run_quality_anchor.py"))["main"]
    assert main(["plan"]) == 0
    assert json.loads(capsys.readouterr().out)["real_replay"] == "NOT RUN"
    from apexpinn.eval import quality_anchor_remote

    def reject_local():
        raise RuntimeError("fixture: no local model execution")

    monkeypatch.setattr(quality_anchor_remote, "require_runtime", reject_local)
    with pytest.raises(RuntimeError, match="no local model execution"):
        main(["run", "--out", "never_created"])
    notebook = json.loads((ROOT / "notebooks/colab/quality_anchor_v1.ipynb").read_text())
    assert notebook["nbformat"] == 4 and notebook["nbformat_minor"] == 5
    assert len({c["id"] for c in notebook["cells"]}) == len(notebook["cells"])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            ast.parse("".join(cell["source"]))
    assert "MAX_NEW_ORIGINS = 20" in json.dumps(notebook)


def test_replay_rejects_member_scale_changes_even_with_equal_ensemble_mean():
    cases, _ = fixture_cases()
    row = cases[0]["M2"]
    scales = np.asarray(row["member_sigma_s"]) + 1e-6
    with pytest.raises(ValueError, match="replay mismatch"):
        check_replay(row, row["member_means_s"], scales)


def test_m2_loader_checks_saved_states_without_constructing_an_optimizer(tmp_path, monkeypatch):
    """Mock serialization and numerical modules. No JAX/Equinox model is created or evaluated."""
    from apexpinn.eval.quality_anchor_remote import _load_models

    @dataclass
    class Saved:
        member: int
        noise_s: float

    def tree_digest(model):
        return f"fixture-state-{model.member}-{model.noise_s}"

    def deserialize(path, _template):
        return Saved(**json.loads(path.read_text()))

    fake_jax = ModuleType("jax")
    fake_jax.__path__ = []
    fake_numpy = ModuleType("jax.numpy")
    fake_numpy.asarray = float
    fake_jax.numpy = fake_numpy
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_numpy)
    monkeypatch.setitem(
        sys.modules,
        "equinox",
        SimpleNamespace(
            tree_deserialise_leaves=deserialize,
            tree_at=lambda _selector, model, value: replace(model, noise_s=value),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "apexpinn.models.ode_model",
        SimpleNamespace(
            ODEModel=SimpleNamespace(init=lambda **_: "fixture-template"),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "apexpinn.train.cloud_checkpoint", SimpleNamespace(tree_digest=tree_digest)
    )
    monkeypatch.setitem(
        sys.modules,
        "apexpinn.train.trainer",
        SimpleNamespace(
            TrainConfig=lambda **kwargs: kwargs,
            LossWeights=lambda: "fixture-weights",
        ),
    )
    declaration = {
        "identity": {"gold": "frozen"},
        "method": {
            "M2": {
                "steps": 1000,
                "warm_steps": 200,
                "ramp_steps": 500,
                "rtol": 1e-6,
                "atol": 1e-6,
            }
        },
    }
    job = {
        "run_identity": declaration["identity"],
        "conditions": {"model": "M2", "variant": "main"},
        "selection": {"learning_rate": 0.01},
        "final_fits": [],
        "calibration_fits": [],
        "files": {},
    }
    for member in range(5):
        folder = tmp_path / "final" / f"member_{member}"
        folder.mkdir(parents=True)
        (folder / "model.eqx").write_text(json.dumps({"member": member, "noise_s": 0.1}))
        (folder / "calibrated_model.eqx").write_text(json.dumps({"member": member, "noise_s": 0.7}))
        conditions = {"model": "M2", "variant": "main", "parameters": job["selection"], "seed": member}
        fit = {
            "conditions": conditions,
            "status": "finished",
            "identity": {**declaration["identity"], **conditions, "batch_sha256": "frozen-batch"},
            "model_sha256": digest(folder / "model.eqx"),
            "state_sha256": tree_digest(Saved(member, 0.1)),
        }
        (folder / "fit.json").write_text(json.dumps(fit))
        for path in folder.iterdir():
            job["files"][path.relative_to(tmp_path).as_posix()] = digest(path)
        job["final_fits"].append(
            {"member": member, "seed": member, "state_sha256": tree_digest(Saved(member, 0.7))}
        )
        job["calibration_fits"].append({"member": member, "validation_scale_s": 0.7})
    assert _load_models(tmp_path, declaration, job) == [Saved(i, 0.7) for i in range(5)]
    (tmp_path / "final/member_0/calibrated_model.eqx").write_text('{"member": 99, "noise_s": 0.7}')
    with pytest.raises(ValueError, match="payload differs"):
        _load_models(tmp_path, declaration, job)
