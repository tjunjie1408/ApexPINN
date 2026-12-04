"""No-fit verification tests for NeurIPS artifact generation and release allowlist guards."""

from __future__ import annotations

import json
from pathlib import Path

from apexpinn.eval.paper_artifacts import (
    export_paper_artifacts,
    load_release_manifest,
    validate_release_candidate_paths,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_release_allowlist_blocks_raw_f1_data_and_private_docs() -> None:
    manifest = load_release_manifest(REPO_ROOT / "configs/release_manifest_v1.yaml")
    assert manifest["license"] == "MIT"
    assert manifest["huggingface_dataset"]["allow_raw_f1_data_anywhere"] is False

    bad_paths = [
        "data/bronze/2023_bahrain/laps.parquet",
        "data/gold_development_frozen_v1/phi_mid/F1/laps.parquet",
        "data/holdout_2025/silver/rows.parquet",
        "PLAN.md",
        "RECORD.md",
        ".agents/skills/foo/SKILL.md",
        "data/cloud_handoffs/route_a_m2_f4_mid_kaggle_10h_20261123/bundle.zip",
        "checkpoints/member_0.opt_state.eqx",
        "run.resume.txt",
        ".env",
    ]
    violations = validate_release_candidate_paths(bad_paths, manifest)
    assert len(violations) == len(bad_paths), violations

    safe_paths = [
        "src/apexpinn/eval/paper_artifacts.py",
        "experiments/s1/main_fit_M2_well_specified_noise0.05_seed0.json",
        "experiments/g1_real_20261103/review.json",
        "data/reviews/simulator_route_a_v2_20261123/route_a_eval.json",
        "paper/main.tex",
        "LICENSE",
        "CITATION.cff",
    ]
    assert validate_release_candidate_paths(safe_paths, manifest) == []


def test_export_paper_artifacts_deterministic_in_tmp(tmp_path: Path) -> None:
    first = export_paper_artifacts(REPO_ROOT, tmp_path / "run1")
    second = export_paper_artifacts(REPO_ROOT, tmp_path / "run2")

    first_out = first["outputs"]
    second_out = second["outputs"]
    assert first_out["metrics_macros_tex"]["sha256"] == second_out["metrics_macros_tex"]["sha256"]
    assert first_out["tables_tex"]["sha256"] == second_out["tables_tex"]["sha256"]
    assert first["sources"] == second["sources"]

    prov1 = json.loads((tmp_path / "run1" / "provenance.json").read_text(encoding="utf-8"))
    assert prov1["metrics"]["g0"]["eligible_events"] == 40
    macros_text = (tmp_path / "run1" / "metrics_macros.tex").read_text(encoding="utf-8")
    tables_text = (tmp_path / "run1" / "tables.tex").read_text(encoding="utf-8")
    assert "\\newcommand{\\ApexGOneBZeroMidHFiveRMSE}{0.953}" in macros_text
    assert "\\newcommand{\\ApexStageOneHFiveRMSE}{0.766}" in macros_text
    assert "\\newcommand{\\ApexStageOneBHFiveLearnedRMSE}{0.741}" in macros_text
    assert "\\newcommand{\\ApexStageOneBTwoStopLearnedMatchPct}{60.0\\%}" in macros_text
    assert "\\newcommand{\\ApexTableStageOneBTransfer}" in tables_text
    assert "\\newcommand{\\ApexStageTwoHFiveN}{13,960}" in macros_text
    assert "\\newcommand{\\ApexStageTwoGroupAPassFolds}{4}" in macros_text
    assert "\\newcommand{\\ApexStageTwoRawHardPct}{100.0\\%}" in macros_text
    assert "\\newcommand{\\ApexTableStageTwoPooledForecasts}" in tables_text
    assert "\\newcommand{\\ApexTableStageTwoFoldAudit}" in tables_text
    assert "\\newcommand{\\ApexTSixteenGlobalSpeedupWarm}{510.7x}" in macros_text
    assert "\\newcommand{\\ApexTSixteenLocalSpeedupWarm}{617.7x}" in macros_text
    assert "\\newcommand{\\ApexTSixteenGpuGlobalWarmMs}{2.288}" in macros_text
    assert "\\newcommand{\\ApexTSixteenGpuGlobalSpeedupWarm}{3856.1x}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPreCommitShort}{e00147b6}" in macros_text
    assert "\\newcommand{\\ApexHoldoutEligibleDryN}{20}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitRMSE}{0.736}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratRtwoUnitStopMatchPct}{75.0\\%}" in macros_text
    assert "\\newcommand{\\ApexRouteAAssumedPavaHardPct}{31.0\\%}" in macros_text
    assert "\\newcommand{\\ApexRouteAEmpRawHardPct}{65.5\\%}" in macros_text
    assert "\\newcommand{\\ApexHTwoBaseTwoStopPct}{28.6\\%}" in macros_text
    assert "\\newcommand{\\ApexHTwoSevTwoStopPct}{42.9\\%}" in macros_text
    assert "\\newcommand{\\ApexStageTwoExFFourN}{11,192}" in macros_text
    assert "\\newcommand{\\ApexStageTwoExFFourVsMTwoVOnePct}{+0.51\\%}" in macros_text
    assert "\\newcommand{\\ApexStageTwoExFFourVsBZeroPct}{+0.36\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutCandHFiveN}{18,469}" in macros_text
    assert "\\newcommand{\\ApexHoldoutCsixEventsOriginHFiveN}{1,238}" in macros_text
    assert "\\newcommand{\\ApexHoldoutNonCsixEventsHFiveN}{5,848}" in macros_text
    assert "\\newcommand{\\ApexHoldoutEqualWeightHtwoVsUnitPct}{-1.19\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratObjDiffWinnerN}{14}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratObjDiffStopsN}{2}" in macros_text
    assert "\\newcommand{\\ApexTableBenchmarkTSixteen}" in tables_text
    assert "\\newcommand{\\ApexTableHoldoutTwentyFive}" in tables_text


def test_build_paper_figures_writes_factorial_figure_and_provenance(tmp_path: Path) -> None:
    import importlib.util

    script_path = REPO_ROOT / "scripts/make_paper_figures.py"
    spec = importlib.util.spec_from_file_location("make_paper_figures_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    manifest = mod.build_paper_figures(REPO_ROOT, tmp_path)
    assert manifest["design_reference"]["commit"] == "daa2833f03878454cb9b6ad3f9ecb68acad36ade"
    for stem in ("fig_overview_pipeline", "fig4_route_a_factorial"):
        assert stem in manifest["figures"]
        for ext in ("pdf", "png", "svg"):
            fig_file = tmp_path / f"{stem}.{ext}"
            assert fig_file.is_file() and fig_file.stat().st_size > 0
    overview_svg = (tmp_path / "fig_overview_pipeline.svg").read_text(encoding="utf-8")
    assert "0.736" in overview_svg
    assert "0.420" in overview_svg
    assert "86.2%" in overview_svg
    assert "14/16" in overview_svg
    svg_text = (tmp_path / "fig4_route_a_factorial.svg").read_text(encoding="utf-8")
    assert "86.2%" in svg_text
    assert "10.00" in svg_text


def test_zero_unicode_em_dash_in_release_and_paper_sources() -> None:
    targets = [
        REPO_ROOT / "configs/release_manifest_v1.yaml",
        REPO_ROOT / "docs/publication.md",
        REPO_ROOT / "docs/status.md",
        REPO_ROOT / "reports/benchmark.md",
        REPO_ROOT / "reports/holdout_2025.md",
        REPO_ROOT / "paper/main.tex",
        REPO_ROOT / "paper/appendix.tex",
        *sorted((REPO_ROOT / "paper/sections").glob("*.tex")),
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Unicode em dash found in {path}"
