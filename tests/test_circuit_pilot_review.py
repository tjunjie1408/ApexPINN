"""Saved-error arithmetic and provenance failures on fabricated records. No model execution."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from apexpinn.eval.circuit_pilot_review import (
    _function,
    _validate_rows,
    analyze_records,
    build_review,
    render,
)


@pytest.fixture
def records():
    rows = []
    for model, errors in (("M1", (10, 9)), ("B1", (1, 2)), ("B3", (1, 3))):
        for role, error in zip(("id", "ood"), errors, strict=True):
            for horizon in (1, 3, 5, 10):
                rows.append(
                    {
                        "model": model,
                        "fold": "F1",
                        "phi": 0.06,
                        "horizon": horizon,
                        "event_id": role + "_event",
                        "stint_id": role + "_stint",
                        "t0": 3,
                        "y_true": 80.0,
                        "y_pred": 80.0 + error,
                        "conditions": {"h2_role": role},
                        "instrument": {"model_hash": model + "_hash", "h2_partition_sha256": "same"},
                    }
                )
    return rows


def test_ratio_advantage_does_not_hide_bad_absolute_accuracy(records):
    result = analyze_records(records)
    assert result["h5_M1_OOD_RMSE_over_baseline"] == {"B1": 4.5, "B3": 3.0}
    assert result["interpretation"]["absolute_h5_error_worse_than_both_baselines"]
    assert result["metrics"]["bootstrap"] == "NOT RUN"
    assert all(c["log_ratio_contrast"] < 0 for c in result["metrics"]["contrasts"])
    assert all(r["bias_s"] == r["mae_s"] for r in result["event_diagnostics"])
    report = render({**result, "baseline_integrity_scope": "saved forecasts only"})
    assert "does not establish accuracy" in report
    assert "NOT RUN" in report and "not full H2/G2" in report


@pytest.mark.parametrize("change", ["target", "partition", "missing", "duplicate", "ensemble"])
def test_comparison_refuses_unmatched_or_changed_records(records, change):
    rows = copy.deepcopy(records)
    if change == "target":
        rows[-1]["y_true"] += 1
    elif change == "partition":
        rows[-1]["instrument"]["h2_partition_sha256"] = "changed"
    elif change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(rows[-1])
    else:
        rows[-1]["instrument"]["model_hash"] = "changed"
    with pytest.raises(ValueError):
        analyze_records(rows)


def test_requires_complete_declared_horizons(records):
    with pytest.raises(ValueError, match="four declared"):
        analyze_records([r for r in records if r["horizon"] != 10])


def test_identity_validation_precedes_metric_reading(records):
    rows = [r for r in records if r["model"] == "M1" and r["conditions"]["h2_role"] == "id"]
    job = {
        "model": "M1",
        "fold": "F1",
        "role_counts": {"id": 4},
        "ensemble_sha256": "M1_hash",
        "partition_sha256": "same",
    }
    _validate_rows(rows, job, "id")
    job["ensemble_sha256"] = "other"
    with pytest.raises(ValueError, match="identity"):
        _validate_rows(rows, job, "id")


def test_source_ast_detects_numerical_change_but_ignores_comments():
    original = b"def forecast(x):\n    return x + 1\n"
    assert _function(original, "forecast") == _function(b"# comment\n" + original, "forecast")
    assert _function(original, "forecast") != _function(original.replace(b"+ 1", b"+ 2"), "forecast")


def test_output_refusal_precedes_artifact_access(tmp_path):
    missing = Path("missing")
    with pytest.raises(FileExistsError):
        build_review(missing, missing, missing, missing, missing, tmp_path)
