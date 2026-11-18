"""Crafted saved forecasts only: no model loading, inference or optimizer updates."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_quality_anchor import fixture_cases

from apexpinn.cloud.artifacts import digest
from apexpinn.eval.anchor_review import build_review, consolidate, load_study, render_saved_review
from apexpinn.eval.fold_review import key
from apexpinn.eval.quality_anchor import evaluate, render_report, run_cases

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def saved_sources(tmp_path):
    studies, folders = [], {}
    fixture_root = tmp_path / "code"
    (fixture_root / "configs").mkdir(parents=True)
    for role, name, folds in (
        ("pilot", "quality_anchor_v1.yaml", ["F2", "F2", "F5"]),
        ("extension", "quality_anchor_extension_v2.yaml", ["F1", "F3", "F4", "F6"]),
    ):
        method = yaml.safe_load((ROOT / "configs" / name).read_text())
        method["expected_origins"] = {f: folds.count(f) for f in set(folds)}
        method["bootstrap"]["n_resamples"] = 8
        (fixture_root / "configs" / name).write_text(yaml.safe_dump(method))
        cases, shapes = fixture_cases()
        selected, supplied = [], {}
        for index, fold in enumerate(folds):
            case = cases[index]
            shape = shapes[key(case["M2"])]
            for model, row in case.items():
                event = f"2024_{role}_{index}"
                row.update(fold=fold, event_id=event, stint_id=f"{event}:1", y_true=row["y_true"] + index * 4)
                row["instrument"].update(evaluated_fold=fold, model_hash=f"fixture_{model}_{fold}")
                row["quantity"] = {"target": "race-lap-trend-corrected lap time", "unit": "s"}
                row["population"] = {
                    "event_id": event,
                    "fold": fold,
                    "stint_id": row["stint_id"],
                    "horizon_actual_laps": 5,
                    "t0_original_lap": row["t0"],
                }
                row["conditions"].update(
                    config_status="frozen", evaluation_stage="outer_test", validation_only=False, phi=0.06
                )
            selected.append(case)
            supplied[key(case["M2"])] = shape
        folder = tmp_path / role
        run_cases(selected, supplied.__getitem__, folder, {"method": method, "fixture": True})
        evaluate(folder, n_resamples=8)
        render_report(folder)
        studies.append(load_study(folder, role, method))
        folders[role] = folder
    return studies, folders, fixture_root


def test_sixfold_point_metrics_use_total_squared_error_not_mean_fold_rmse(saved_sources):
    studies, _, _ = saved_sources
    result = consolidate(studies)
    assert result["population"]["origins"] == 7
    assert result["population"]["arm_forecasts"] == 56
    records = [r for s in studies for r in s["rows"] if r["model"] == "M2" and r["arm"] == "mean_all"]
    expected = np.sqrt(np.mean([(r["y_pred"] - r["y_true"]) ** 2 for r in records]))
    metric = next(
        r
        for r in result["metrics"]
        if r["dimension"] == "combined_descriptive" and r["model"] == "M2" and r["arm"] == "mean_all"
    )
    macro = next(r for r in result["equal_fold_summary"] if r["model"] == "M2" and r["arm"] == "mean_all")
    assert metric["rmse"] == pytest.approx(expected)
    assert metric["rmse"] != pytest.approx(macro["mean_fold_rmse"])
    assert result["source_metrics_checked"] == sum(len(s["evaluation"]["metrics"]) for s in studies)


def test_original_studies_and_intervals_remain_separate_and_no_calibrator_is_selected(saved_sources):
    studies, _, _ = saved_sources
    result = consolidate(studies)
    assert {r["study"] for r in result["original_study_contrasts"]} == {"pilot", "extension"}
    assert all(c["confidence_interval"] is None for c in result["descriptive_contrasts"])
    assert (
        result["calibration_fit"] == result["bootstrap_resampling"] == result["model_execution"] == "NOT RUN"
    )
    assert result["new_fits"] == 0
    folds = [r for r in result["metrics"] if r["dimension"] == "fold"]
    assert all(r["studies"] == (["pilot"] if r["group"] in ("F2", "F5") else ["extension"]) for r in folds)
    assert all(r["coverage_gap_90_pp"] == pytest.approx(100 * (r["coverage_90"] - 0.9)) for r in folds)
    assert all(r["covered_90"] / r["n"] == pytest.approx(r["coverage_90"]) for r in folds)


def test_shared_protocol_drift_and_fold_overlap_are_rejected(saved_sources):
    studies, _, _ = saved_sources
    altered = copy.deepcopy(studies)
    altered[1]["method"]["phi"] = 0.09
    with pytest.raises(ValueError, match="contracts differ"):
        consolidate(altered)
    altered = copy.deepcopy(studies)
    altered[0]["method"]["folds"] = ["F1", "F5"]
    with pytest.raises(ValueError, match="overlap"):
        consolidate(altered)


def test_duplicate_rows_changed_scales_and_holdout_rows_are_rejected(saved_sources):
    studies, _, _ = saved_sources
    altered = copy.deepcopy(studies)
    altered[0]["rows"].append(copy.deepcopy(altered[0]["rows"][0]))
    with pytest.raises(ValueError):
        consolidate(altered)
    altered = copy.deepcopy(studies)
    row = next(r for r in altered[0]["rows"] if r["arm"] == "median_last3")
    row["member_sigma_s"][0] += 0.1
    with pytest.raises(ValueError, match="component scales"):
        consolidate(altered)
    altered = copy.deepcopy(studies)
    altered[0]["rows"][0]["event_id"] = "2025_holdout"
    with pytest.raises(ValueError, match="holdout"):
        consolidate(altered)


def test_saved_source_metric_corruption_cannot_survive_recalculation(saved_sources):
    studies, _, _ = saved_sources
    studies[0]["evaluation"]["metrics"][0]["rmse"] += 1
    with pytest.raises(ValueError, match="source metric differs"):
        consolidate(studies)


def test_bootstrap_metadata_drift_and_duplicate_metrics_are_rejected(saved_sources):
    studies, _, _ = saved_sources
    altered = copy.deepcopy(studies)
    altered[0]["evaluation"]["contrasts"][0]["seed"] = 999
    with pytest.raises(ValueError, match="contrast metadata"):
        consolidate(altered)
    altered = copy.deepcopy(studies)
    altered[0]["evaluation"]["metrics"].append(copy.deepcopy(altered[0]["evaluation"]["metrics"][0]))
    with pytest.raises(ValueError, match="duplicate source metric"):
        consolidate(altered)


def test_source_reader_rejects_changed_forecasts_and_partial_completion(saved_sources):
    studies, folders, _ = saved_sources
    folder = folders["pilot"]
    path = folder / "forecasts.json"
    saved = path.read_bytes()
    path.write_bytes(saved + b" ")
    with pytest.raises(ValueError, match="chain changed"):
        load_study(folder, "pilot", studies[0]["method"])
    path.write_bytes(saved)
    progress = json.loads((folder / "progress.json").read_text())
    progress["status"] = "PARTIAL"
    (folder / "progress.json").write_text(json.dumps(progress))
    with pytest.raises(ValueError, match="only completed"):
        load_study(folder, "pilot", studies[0]["method"])


def test_build_and_saved_render_preserve_sources_and_do_not_rescore(saved_sources, tmp_path, monkeypatch):
    _, folders, fixture_root = saved_sources
    original = {role: digest(folder / "forecasts.json") for role, folder in folders.items()}
    output = tmp_path / "review"
    build_review(folders["pilot"], folders["extension"], output, root=fixture_root)
    saved_review = digest(output / "review.json")
    report = output / "review.md"
    content = report.read_text()
    report.unlink()
    import apexpinn.eval.anchor_review as module

    monkeypatch.setattr(module, "consolidate", lambda _: pytest.fail("saved rendering must not rescore"))
    assert render_saved_review(output).read_text() == content
    assert digest(output / "review.json") == saved_review
    assert original == {role: digest(folder / "forecasts.json") for role, folder in folders.items()}
    report.write_text("edited report")
    with pytest.raises(ValueError, match="use a new version"):
        render_saved_review(output)
    with pytest.raises(ValueError, match="separate from source"):
        build_review(folders["pilot"], folders["extension"], folders["pilot"] / "review", root=fixture_root)
