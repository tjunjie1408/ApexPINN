"""No fitting, model loading or forecast execution in these report checks."""

from __future__ import annotations

import copy
import hashlib
import json
import zipfile

import numpy as np
import pytest

from apexpinn.eval.bootstrap import paired_bootstrap_rel_rmse
from apexpinn.eval.fold_review import bootstrap_reductions, distribution_scores, pair_rows, read_archive
from apexpinn.eval.metrics import central_interval, crps_gaussian_mixture
from apexpinn.eval.saved_diagnostic import anchor_components


def rows():
    return [
        {
            "fold": "F1",
            "event_id": "2024_a",
            "stint_id": "s",
            "t0": i,
            "horizon": 5,
            "phi": 0.06,
            "y_true": y,
            "y_pred": float(np.mean(means)),
            "member_means_s": means,
            "member_sigma_s": scales,
            "sigma_s": float(np.sqrt(np.mean(np.array(scales) ** 2) + np.var(means))),
            "population": {"t0": i},
            "quantity": {"unit": "s"},
            "target_stint_lap": i + 5,
            "conditions": {"model": "M2", "evaluation_stage": "outer_test"},
            "instrument": {"gold_hash": "g", "normalization_hash": "n", "evaluated_fold": "F1"},
        }
        for i, (y, means, scales) in enumerate(
            [(1.0, [0.0, 2.0], [0.2, 2.0]), (2.0, [2.0, 4.0], [0.1, 0.3]), (-1.0, [0.0, 0.0], [1.0, 1.0])]
        )
    ]


def test_vector_scores_match_exact_scalar_mixtures():
    records = rows()
    scores = distribution_scores(records)
    for i, row in enumerate(records):
        assert scores["crps"][i] == pytest.approx(
            crps_gaussian_mixture(row["y_true"], row["member_means_s"], row["member_sigma_s"]), abs=1e-12
        )
        for level in (50, 90):
            low, high = central_interval(row["member_means_s"], row["member_sigma_s"], level=level / 100)
            assert scores[f"width_{level}"][i] == pytest.approx(high - low, abs=1e-12)
            assert scores[f"coverage_{level}"][i] == (low <= row["y_true"] <= high)


def test_pairing_never_intersects_or_accepts_changed_provenance():
    original = rows()
    assert pair_rows(original, list(reversed(original))) == original
    with pytest.raises(ValueError, match="identical unique keys"):
        pair_rows(original, original[:-1])
    for name in ("gold_hash", "normalization_hash"):
        changed = copy.deepcopy(original)
        changed[0]["instrument"][name] = "changed"
        with pytest.raises(ValueError, match="provenance"):
            pair_rows(original, changed)
    changed = copy.deepcopy(original)
    changed[0]["y_true"] += 0.1
    with pytest.raises(ValueError, match="target/population"):
        pair_rows(original, changed)


def test_preaggregated_bootstrap_matches_declared_row_resampling():
    target = np.arange(13, dtype=float)
    errors = np.column_stack(
        [np.linspace(0.1, 2.0, 13), np.linspace(1.0, 3.0, 13), np.linspace(0.5, 2.5, 13)]
    )
    races = ["r1"] * 5 + ["r2"] * 4 + ["r3"] * 4
    stints = ["a"] * 3 + ["b"] * 2 + ["a"] * 4 + ["a"] * 2 + ["b"] * 2
    actual = bootstrap_reductions(errors, races, stints, n_resamples=80, seed=7)
    for j in (1, 2):
        expected = paired_bootstrap_rel_rmse(
            target,
            target + errors[:, 0],
            target + errors[:, j],
            race_ids=races,
            stint_ids=stints,
            n_resamples=80,
            seed=7,
        )
        for name in ("estimate", "ci_low", "ci_high"):
            assert actual[name][j - 1] == pytest.approx(getattr(expected, name), abs=1e-12)
    errors[:, 1] = 0
    with pytest.raises(ValueError, match="denominator"):
        bootstrap_reductions(errors, races, stints, n_resamples=10)


def test_corrupt_mixture_moments_are_rejected():
    records = rows()
    records[0]["sigma_s"] *= 2
    with pytest.raises(ValueError, match="exact mixture variance"):
        distribution_scores(records)


def test_mismatched_bootstrap_rows_and_mixture_shapes_are_rejected():
    with pytest.raises(ValueError, match="aligned"):
        bootstrap_reductions(np.ones((3, 2)), ["a", "b"], ["s", "s"])
    records = rows()
    for record in records:
        record["member_sigma_s"] = [1.0]
    with pytest.raises(ValueError, match="shapes"):
        distribution_scores(records)


def test_archive_payload_hash_is_checked_even_when_outer_receipt_matches(tmp_path):
    archive_path, receipt_path = tmp_path / "input.zip", tmp_path / "receipt.json"
    files = {"data.json": {"bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}}
    for content, valid in ((b"xx", False), (b"{}", True)):
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("data.json", content)
            archive.writestr("bundle_manifest.json", json.dumps({"files": files}))
        receipt_path.write_text(
            json.dumps({"files": files, "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()})
        )
        if valid:
            archive, proof = read_archive(archive_path, receipt_path)
            archive.close()
            assert proof["payloads"] == 1
        else:
            with pytest.raises(ValueError, match="payload mismatch"):
                read_archive(archive_path, receipt_path)


def test_saved_anchor_decomposition_uses_only_scored_past_history():
    forecast = {"stint_id": "s", "t0": 4, "y_true": 81.149, "y_pred": 104.08948848466616}
    history = [
        {"stint_id": "s", "stint_lap": lap, "proxy_y": value, "is_scored_lap": scored}
        for lap, value, scored in [
            (1, None, False),
            (2, 150.014, True),
            (3, 81.526, True),
            (4, 80.749, True),
            (5, 999.0, True),
        ]
    ]
    actual = anchor_components(forecast, history)
    assert actual["n_history"] == 3
    assert actual["past_mean_s"] == pytest.approx(104.09633333333333)
    assert actual["saved_net_adjustment_s"] == pytest.approx(-0.00684484866717)
    assert actual["error_s"] == pytest.approx(
        actual["past_mean_minus_target_s"] + actual["saved_net_adjustment_s"]
    )
    history[2]["is_scored_lap"] = False
    with pytest.raises(ValueError, match="consecutive"):
        anchor_components(forecast, history)
