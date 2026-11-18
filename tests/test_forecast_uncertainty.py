"""Tiny crafted forecasts and mocked boundaries only. No study resampling or model execution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from apexpinn.eval import forecast_uncertainty as analysis
from apexpinn.eval.circuit_validation_report import bootstrap_contrasts


def rows():
    result = []
    for mi, model in enumerate(("M1", "B1", "B3")):
        for ei, event in enumerate(("a", "b")):
            for ri, role in enumerate(("id", "ood")):
                for horizon in (1, 3, 5, 10):
                    error = (1 + 0.2 * mi + 0.3 * ei) * (1 + 0.1 * ri * (mi + ei + 1))
                    result.append(
                        {
                            "model": model,
                            "fold": "F1",
                            "phi": 0.06,
                            "event_id": event,
                            "stint_id": event + role,
                            "t0": 3,
                            "horizon": horizon,
                            "y_true": 100.0,
                            "y_pred": 100.0 + error,
                            "conditions": {"h2_role": role},
                            "instrument": {"model_hash": model, "h2_partition_sha256": "partition"},
                        }
                    )
    return result


def method():
    return {
        "method_id": "fixture-only",
        "models": ["M1", "B1", "B3"],
        "bootstrap": {"resamples": 20, "seed": 0, "preflight_resamples": 5, "checkpoint_every": 5},
    }


def test_incremental_sampling_matches_unchanged_original_algorithm(tmp_path):
    records = rows()
    population = analysis.make_population(records)
    result = analysis.execute(population, method(), {"seal": "fixture"}, tmp_path, "preflight")
    assert result["status"] == "PREFLIGHT_COMPLETE" and result["completed_resamples"] == 5
    assert result["contrasts"] is None
    full = analysis.execute(population, method(), {"seal": "fixture"}, tmp_path, "full")
    expected = bootstrap_contrasts(records, models=("M1", "B1", "B3"), n_resamples=20, seed=0)
    assert full["contrasts"] == expected and full["completed_resamples"] == 20
    expected_status = (
        "COMPLETE" if all(c["status"] == "COMPLETE" for c in expected) else "INCOMPLETE_REPLICATES"
    )
    assert full["interval_status"] == expected_status


def test_interruption_resumes_rng_and_keeps_budget(tmp_path):
    pop, spec, binding = analysis.make_population(rows()), method(), {"seal": "fixture"}
    calls = 0
    original = analysis.draw

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 8:
            raise InterruptedError("crafted boundary")
        return original(*args)

    analysis.execute(pop, spec, binding, tmp_path, "preflight")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(analysis, "draw", interrupted)
        with pytest.raises(InterruptedError):
            analysis.execute(pop, spec, binding, tmp_path, "full")
    result = analysis.execute(pop, spec, binding, tmp_path, "full")
    expected = bootstrap_contrasts(rows(), models=("M1", "B1", "B3"), n_resamples=20, seed=0)
    assert result["contrasts"] == expected and result["completed_resamples"] == 20


def test_full_requires_matching_preflight(tmp_path):
    with pytest.raises(ValueError, match="preflight"):
        analysis.execute(analysis.make_population(rows()), method(), {"seal": "fixture"}, tmp_path, "full")


def test_identity_change_rejected_without_sampling(tmp_path, monkeypatch):
    pop = analysis.make_population(rows())
    analysis.execute(pop, method(), {"seal": "fixture"}, tmp_path, "preflight")
    monkeypatch.setattr(analysis, "draw", lambda *args: pytest.fail("must not draw"))
    with pytest.raises(ValueError, match="identity"):
        analysis.execute(pop, method(), {"seal": "changed"}, tmp_path, "full")


def test_checkpoint_corruption_is_not_reset(tmp_path):
    pop = analysis.make_population(rows())
    analysis.execute(pop, method(), {"seal": "fixture"}, tmp_path, "preflight")
    pointer = json.loads((tmp_path / "latest.json").read_text())
    (tmp_path / "checkpoints" / pointer["file"]).write_text("corrupt")
    with pytest.raises(ValueError, match="checkpoint"):
        analysis.execute(pop, method(), {"seal": "fixture"}, tmp_path, "full")


def test_undefined_draws_are_kept_without_redrawing(tmp_path):
    records = [
        r for r in rows() if (r["event_id"], r["conditions"]["h2_role"]) in (("a", "id"), ("b", "ood"))
    ]
    pop = analysis.make_population(records)
    analysis.execute(pop, method(), {"seal": "fixture"}, tmp_path, "preflight")
    full = analysis.execute(pop, method(), {"seal": "fixture"}, tmp_path, "full")
    assert full["interval_status"] == "INCOMPLETE_REPLICATES"
    assert full["contrasts"] == bootstrap_contrasts(
        records, models=("M1", "B1", "B3"), n_resamples=20, seed=0
    )
    assert all(r["ci95_per_comparison"] is None for r in full["contrasts"])


def test_duplicate_or_missing_forecasts_cannot_be_intersected():
    with pytest.raises(ValueError, match="duplicate"):
        analysis.make_population(rows() + rows()[:1])
    with pytest.raises(ValueError, match="keys differ"):
        analysis.make_population(rows()[:-1])


def test_post_compute_identity_failure_prevents_numerical_completion(tmp_path):
    def fail():
        raise ValueError("source changed")

    with pytest.raises(ValueError, match="source changed"):
        analysis.execute(
            analysis.make_population(rows()),
            method(),
            {"seal": "fixture"},
            tmp_path,
            "preflight",
            verify_inputs=fail,
        )
    assert not (tmp_path / "preflight.json").exists()


def test_report_only_never_draws(tmp_path, monkeypatch):
    analysis.execute(analysis.make_population(rows()), method(), {"seal": "fixture"}, tmp_path, "preflight")
    monkeypatch.setattr(analysis, "draw", lambda *args: pytest.fail("report must not draw"))
    assert analysis.render_report(tmp_path).is_file()


def test_complete_intervals_under_mocked_balanced_cluster_weights(tmp_path, monkeypatch):
    from collections import Counter

    import apexpinn.eval.circuit_validation_report as original

    def balanced(records, rng):
        return Counter({(r["event_id"], r["stint_id"]): 1 for r in records})

    monkeypatch.setattr(analysis, "cluster_weights", balanced)
    monkeypatch.setattr(original, "cluster_weights", balanced)
    records, spec, binding = rows(), method(), {"seal": "fixture"}
    pop = analysis.make_population(records)
    analysis.execute(pop, spec, binding, tmp_path, "preflight")
    result = analysis.execute(pop, spec, binding, tmp_path, "full")
    assert result["interval_status"] == "COMPLETE"
    assert result["contrasts"] == original.bootstrap_contrasts(
        records, models=("M1", "B1", "B3"), n_resamples=20, seed=0
    )


def test_public_controller_rejects_local_before_input_or_sampling(tmp_path, monkeypatch):
    from apexpinn.cloud import forecast_uncertainty as cloud

    monkeypatch.setattr(cloud, "verify_workspace", lambda *args: pytest.fail("must not read cohort"))
    with pytest.raises(RuntimeError, match="hosted Kaggle"):
        cloud.run(tmp_path / "workspace", tmp_path / "out", "full", allow_full=True)


def test_point_replay_checks_counts_exactly_and_bounds_float_roundoff():
    from apexpinn.cloud.forecast_uncertainty import same_statistics

    assert same_statistics({"n": 10, "rmse": 1.0}, {"n": 10, "rmse": 1.0 + 1e-15}, atol=1e-12, rtol=1e-12)
    assert not same_statistics({"n": 9}, {"n": 10}, atol=1e-12, rtol=1e-12)
    assert not same_statistics({"rmse": 1.0}, {"rmse": 2.0}, atol=1e-12, rtol=1e-12)


def test_renderer_failure_still_exports_and_restores_state(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from apexpinn.cloud import forecast_uncertainty as cloud
    from apexpinn.cloud.artifacts import digest

    output, workspace = tmp_path / "run", tmp_path / "workspace"
    workspace.mkdir()
    pop, spec, binding = analysis.make_population(rows()), method(), {"seal": "fixture"}
    analysis.execute(pop, spec, binding, output, "preflight")
    monkeypatch.setattr(cloud, "verify_workspace", lambda *args: {"method": spec, "binding": binding})

    def broken(*args):
        raise RuntimeError("crafted renderer error")

    monkeypatch.setattr(analysis, "render_report", broken)
    result = cloud._run_locked(workspace, output, "report", allow_full=False)
    assert result["numerical_status"] == "PREFLIGHT_COMPLETE"
    assert result["report_status"] == "FAILED_NUMBERS_PRESERVED"
    archive = Path(result["archive"])
    assert digest(archive) == result["sha256"]
    monkeypatch.setattr(cloud, "require_kaggle_environment", lambda: None)
    monkeypatch.setattr(cloud, "exclusive_output", lambda *args: nullcontext())
    target = tmp_path / "restored"
    cloud.restore(workspace, target, archive, result["sha256"])
    complete = analysis.execute(pop, spec, binding, target, "full")
    assert complete["contrasts"] == bootstrap_contrasts(
        rows(), models=("M1", "B1", "B3"), n_resamples=20, seed=0
    )
    with pytest.raises(FileExistsError):
        cloud.restore(workspace, target, archive, result["sha256"])
    with pytest.raises(ValueError, match="SHA-256"):
        cloud.restore(workspace, tmp_path / "wrong", archive, "0" * 64)


def test_notebook_code_is_unexecuted_and_bootstrap_imports_exist():
    import ast

    from apexpinn.cloud.forecast_uncertainty import notebook

    n = notebook()
    for cell in n["cells"]:
        if cell["cell_type"] == "code":
            ast.parse(cell["source"])
            assert cell["execution_count"] is None and cell["outputs"] == []
    source = "\n".join(c["source"] for c in n["cells"])
    assert "PHASE = 'preflight'" in source and "ALLOW_FULL = False" in source
    assert "import hashlib, json, stat, tempfile, zipfile" in source
    assert "analysis-requirements.txt" in source and "uv', 'sync" not in source


def test_scope_guard_rejects_changed_resample_budget():
    import yaml

    from apexpinn.cloud.forecast_uncertainty import validate_method

    spec = yaml.safe_load(Path("configs/h2_f1_uncertainty_v1.yaml").read_text())
    validate_method(spec)
    spec["bootstrap"]["resamples"] = 2100
    with pytest.raises(ValueError, match="declared v1"):
        validate_method(spec)


def test_numerical_corruption_is_rejected_before_further_draws(tmp_path, monkeypatch):
    pop, spec, binding = analysis.make_population(rows()), method(), {"seal": "fixture"}
    analysis.execute(pop, spec, binding, tmp_path, "preflight")
    (tmp_path / "preflight.json").write_text("{}")
    monkeypatch.setattr(analysis, "draw", lambda *args: pytest.fail("must not draw"))
    with pytest.raises(ValueError, match="receipt"):
        analysis.execute(pop, spec, binding, tmp_path, "full")


def test_cpu_seal_detects_changed_file_before_cohort_use(tmp_path):
    from apexpinn.cloud.artifacts import write_json
    from apexpinn.cloud.forecast_uncertainty import verify_workspace

    (tmp_path / "source.py").write_text("changed")
    write_json(
        tmp_path / "execution_seal.json",
        {"schema": "apexpinn.h2_f1_uncertainty_seal/v1", "files_sha256": {"source.py": "0" * 64}},
    )
    with pytest.raises(ValueError, match="sealed input changed"):
        verify_workspace(tmp_path)


def test_controller_checks_preflight_before_child_launch(tmp_path, monkeypatch):
    from apexpinn.cloud import forecast_uncertainty as cloud

    monkeypatch.setattr(cloud, "verify_workspace", lambda *args: {})
    monkeypatch.setattr(cloud, "bounded_worker", lambda *args: pytest.fail("no child permitted"))
    with pytest.raises(ValueError, match="preflight"):
        cloud._run_locked(tmp_path / "workspace", tmp_path / "output", "full", allow_full=True)


def test_scope_cannot_silently_switch_to_redrawing():
    import yaml

    from apexpinn.cloud.forecast_uncertainty import validate_method

    spec = yaml.safe_load(Path("configs/h2_f1_uncertainty_v1.yaml").read_text())
    spec["bootstrap"]["undefined_replicates"] = "redraw_until_valid"
    with pytest.raises(ValueError, match="resampling policy"):
        validate_method(spec)


def test_forecast_runner_imports_no_neural_libraries():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import apexpinn.cloud.forecast_uncertainty; "
            'assert not set(("jax","equinox","diffrax","optax","lightgbm")) & sys.modules.keys()',
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0
