"""Saved-data consolidation only. Neural providers and calibration estimation are mocked."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import pytest
from test_anchor_calibration import fake_estimator as fixture_estimator
from test_anchor_calibration import source as fixture_source
from test_anchor_review import saved_sources as fixture_sources

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.transfer import pack
from apexpinn.eval import evidence_summary
from apexpinn.eval.anchor_calibration import run_experiment
from apexpinn.eval.anchor_review import build_review

ROOT = Path(__file__).resolve().parents[1]
fake_estimator, source, saved_sources = fixture_estimator, fixture_source, fixture_sources


@pytest.fixture
def completed_inputs(tmp_path, saved_sources, source, fake_estimator):
    _, folders, fixture_root = saved_sources
    anchor = tmp_path / "anchor_review"
    build_review(folders["pilot"], folders["extension"], anchor, root=fixture_root)
    provider, binding, _, _ = source
    provider.plan.update(
        final_circuits=["imola", "monza"], tuning_circuits=["imola"], validation_circuits=["monza"]
    )
    calibration = tmp_path / "calibration"
    run = calibration / "payload/run"
    run_experiment(provider, run, binding, preflight=True)
    run_experiment(provider, run, binding, preflight=False)
    archive = calibration / "export.zip"
    pack(
        calibration / "payload",
        [p for p in (calibration / "payload").rglob("*") if p.is_file()],
        archive,
        kind="results",
    )
    evaluation = json.loads((run / "evaluation.json").read_text())
    write_json(
        calibration / "import_verification.json",
        {
            "status": "VERIFIED_COMPLETE_EXPLORATORY",
            "archive_sha256": digest(archive),
            "binding": evaluation["binding"],
            "verified_origins": 20,
            "population": evaluation["population"],
            "recorded_command_seconds_sum": 3.0,
            "final_successful_resume_seconds": 2.0,
            "processes": [
                {"status": "interrupted", "returncode": None, "elapsed_s": 1.0},
                {"status": "finished", "returncode": 0, "elapsed_s": 2.0},
            ],
        },
    )
    (calibration / "verified_review.md").write_text(
        "Crafted artifact verification fixture, not research evidence.\n"
    )
    write_json(
        calibration / "review_receipt.json",
        {
            "archive_sha256": digest(archive),
            "files_sha256": {
                n: digest(calibration / n) for n in ("import_verification.json", "verified_review.md")
            },
            "remote_evaluation_sha256": digest(run / "evaluation.json"),
            "remote_report_sha256": digest(run / "report.md"),
        },
    )
    return anchor, calibration


def test_consolidation_keeps_populations_and_original_intervals_separate(completed_inputs, tmp_path):
    anchor, calibration = completed_inputs
    original = json.loads((anchor / "review.json").read_text())
    hashes = {p: digest(p) for folder in completed_inputs for p in folder.rglob("*") if p.is_file()}
    output = tmp_path / "result"
    result = evidence_summary.build_summary(anchor, calibration, output, root=tmp_path)
    assert result["status"] == "COMPLETE_LOCAL_CONSOLIDATION"
    assert result["anchor"]["population"] == original["population"]
    assert result["calibration"]["population"] == {"calibration": 10, "outer_test": 10}
    assert result["anchor"]["original_study_contrasts"] == original["original_study_contrasts"]
    assert result["scope"] == "separate_exploratory_study_families_no_cross_family_pooling"
    assert "combined_population" not in result and "combined_rmse" not in result
    assert result["checks"]["calibration_estimation"] == "NOT RUN"
    assert result["runtime"]["processes"][0]["returncode"] is None
    assert result["gates"]["G2"] == "NOT ESTABLISHED" and result["gates"]["P2"] == "USER DECISION"
    assert hashes == {p: digest(p) for p in hashes}
    text = (output / "summary.md").read_text()
    assert "never pooled" in text and "not an H1 comparison" in text
    assert "montreal" in text and "unavailable" in text


@pytest.mark.parametrize("source_file", ["anchor", "calibration", "archive", "report"])
def test_changed_source_fails_before_output(completed_inputs, tmp_path, source_file):
    anchor, calibration = completed_inputs
    path = {
        "anchor": anchor / "review.json",
        "calibration": calibration / "import_verification.json",
        "archive": calibration / "export.zip",
        "report": calibration / "payload/run/report.md",
    }[source_file]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        evidence_summary.build_summary(anchor, calibration, tmp_path / "rejected", root=tmp_path)
    assert not (tmp_path / "rejected").exists()


def test_partial_import_is_not_accepted_as_complete(completed_inputs, tmp_path):
    anchor, calibration = completed_inputs
    path = calibration / "import_verification.json"
    verification = json.loads(path.read_text())
    verification["status"] = "PARTIAL"
    write_json(path, verification)
    receipt = json.loads((calibration / "review_receipt.json").read_text())
    receipt["files_sha256"][path.name] = digest(path)
    write_json(calibration / "review_receipt.json", receipt)
    with pytest.raises(ValueError, match="complete hash-bound"):
        evidence_summary.build_summary(anchor, calibration, tmp_path / "rejected", root=tmp_path)


def test_missing_or_duplicate_summary_metrics_are_not_silently_selected(completed_inputs):
    anchor, calibration = completed_inputs
    a, _ = evidence_summary.load_anchor(anchor)
    c, v, _ = evidence_summary.load_calibration(calibration)
    changed = copy.deepcopy(a)
    selected = next(x for x in changed["metrics"] if x["dimension"] == "combined_descriptive")
    changed["metrics"].append(copy.deepcopy(selected))
    with pytest.raises(ValueError, match="unique metric"):
        evidence_summary.consolidate(changed, c, v)
    changed = copy.deepcopy(c)
    changed["metrics"] = [
        x for x in changed["metrics"] if not (x["arm"] == "median_last3_raw" and x["dimension"] == "pooled")
    ]
    with pytest.raises(ValueError, match="unique metric"):
        evidence_summary.consolidate(a, changed, v)


def test_render_only_uses_saved_summary_and_preserves_versions(completed_inputs, tmp_path, monkeypatch):
    anchor, calibration = completed_inputs
    output = tmp_path / "result"
    evidence_summary.build_summary(anchor, calibration, output, root=tmp_path)
    original = (output / "summary.md").read_bytes()
    (output / "summary.md").unlink()
    monkeypatch.setattr(
        evidence_summary, "load_calibration", lambda *_: pytest.fail("report repair read models/data")
    )
    assert evidence_summary.render_saved(output).read_bytes() == original
    (output / "summary.md").write_text("Altered report")
    with pytest.raises(ValueError, match="existing summary changed"):
        evidence_summary.render_saved(output)
    with pytest.raises(FileExistsError):
        evidence_summary.build_summary(anchor, calibration, output, root=tmp_path)
    with pytest.raises(ValueError, match="separate from source"):
        evidence_summary.build_summary(anchor, calibration, calibration / "nested", root=tmp_path)


def test_cli_preserves_existing_local_report(completed_inputs, tmp_path):
    anchor, calibration = completed_inputs
    output = tmp_path / "result"
    target = tmp_path / "public.md"
    main = runpy.run_path(str(ROOT / "scripts/report_forecast_evidence.py"))["main"]
    assert (
        main(
            [
                "--anchor",
                str(anchor),
                "--calibration",
                str(calibration),
                "--out",
                str(output),
                "--report-path",
                str(target),
            ]
        )
        == 0
    )
    assert target.read_bytes() == (output / "summary.md").read_bytes()
    target.write_text("Preserve this existing file")
    with pytest.raises(ValueError, match="existing local report differs"):
        main(["--out", str(output), "--report-only", "--report-path", str(target)])
    assert target.read_text() == "Preserve this existing file"


def test_other_confidence_level_cannot_be_printed_as_95_percent(completed_inputs):
    anchor, _ = completed_inputs
    review = json.loads((anchor / "review.json").read_text())
    review["shared_contract"]["bootstrap"]["level"] = 0.8
    write_json(anchor / "review.json", review)
    write_json(anchor / "review.receipt.json", {"sha256": digest(anchor / "review.json")})
    report = json.loads((anchor / "report.receipt.json").read_text())
    report["review_sha256"] = digest(anchor / "review.json")
    write_json(anchor / "report.receipt.json", report)
    with pytest.raises(ValueError, match="six-fold anchor review"):
        evidence_summary.load_anchor(anchor)
