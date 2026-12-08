"""No-fit verification tests for NeurIPS artifact generation and release allowlist guards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from apexpinn.eval.paper_artifacts import (
    INPUT_RELATIVE_PATHS,
    export_paper_artifacts,
    load_release_manifest,
    validate_release_candidate_paths,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_MISSING_LOCAL_INPUTS = [
    rel.as_posix() for rel in INPUT_RELATIVE_PATHS.values() if not (REPO_ROOT / rel).is_file()
]
_R2_BUNDLE_PRESENT = (
    REPO_ROOT / "data/frozen_predictors/r2_m2_v1_route_a_20261202/static_spec.json"
).is_file()
_POSTHOC_DIAG_PRESENT = (
    REPO_ROOT / "data/reviews/paper_posthoc_diagnostics_20261204/diagnostics.json"
).is_file()
_PAPER_SOURCES_PRESENT = (REPO_ROOT / "paper/extra_pkgs.tex").is_file()


def test_release_allowlist_blocks_raw_f1_data_and_private_docs() -> None:
    manifest = load_release_manifest(REPO_ROOT / "configs/release_manifest_v1.yaml")
    assert manifest["license"] == "MIT"
    assert manifest["huggingface_dataset"]["allow_raw_f1_data_anywhere"] is False

    bad_paths = [
        "data/bronze/2023_bahrain/laps.parquet",
        "data/gold_development_frozen_v1/phi_mid/F1/laps.parquet",
        "data/holdout_2025/silver/rows.parquet",
        "data/reviews/holdout_2025_r2_20261202/forecasts_primary.jsonl",
        "data/reviews/holdout_2025_r2_20261202/forecasts_sensitivity_c6.jsonl",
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
    hf_jsonl_violations = validate_release_candidate_paths(
        [
            "data/reviews/holdout_2025_r2_20261202/forecasts_primary.jsonl",
            "data/reviews/holdout_2025_r2_20261202/forecasts_sensitivity_c6.jsonl",
        ],
        manifest,
        target="huggingface_dataset",
    )
    assert len(hf_jsonl_violations) == 2

    assert (
        validate_release_candidate_paths(
            [
                "src/apexpinn/eval/paper_artifacts.py",
                "experiments/s1/main_fit_M2_well_specified_noise0.05_seed0.json",
                "experiments/g1_real_20261103/review.json",
                "data/reviews/simulator_route_a_v2_20261123/route_a_eval.json",
                "data/reviews/holdout_2025_r2_20261202/review.json",
                "data/reviews/holdout_2025_r2_20261202/verification.json",
                "data/reviews/holdout_2025_r2_20261202/eligibility_2025.json",
                "data/reviews/paper_posthoc_diagnostics_20261204/diagnostics.json",
                "paper/figures/fig1_s1_identifiability.svg",
                "LICENSE",
                "CITATION.cff",
            ],
            manifest,
        )
        == []
    )
    assert len(validate_release_candidate_paths(["paper/main.tex"], manifest)) == 1
    assert len(validate_release_candidate_paths(["paper/main.tex"], manifest, target="github_code")) == 1
    assert (
        len(
            validate_release_candidate_paths(
                ["paper/figures/fig1_s1_identifiability.svg"],
                manifest,
                target="github_code",
            )
        )
        == 1
    )
    assert (
        validate_release_candidate_paths(
            [
                "paper/figures/fig1_s1_identifiability.png",
                "paper/figures/fig1_s1_identifiability.svg",
                "paper/figures/fig1_s1_identifiability.pdf",
                "paper/generated/provenance.json",
            ],
            manifest,
            target="huggingface_dataset",
        )
        == []
    )
    unlisted = validate_release_candidate_paths(
        ["random/unknown.txt", "data/reviews/unapproved_dump/foo.json"],
        manifest,
    )
    assert len(unlisted) == 2
    assert (
        validate_release_candidate_paths(
            ["data/reviews/paper_posthoc_diagnostics_20261204/diagnostics.json"],
            manifest,
            target="huggingface_dataset",
        )
        == []
    )
    assert (
        len(
            validate_release_candidate_paths(
                ["data/reviews/paper_posthoc_diagnostics_20261204/diagnostics.json"],
                manifest,
                target="github_code",
            )
        )
        == 1
    )
    assert (
        validate_release_candidate_paths(
            ["src/apexpinn/eval/paper_artifacts.py"],
            manifest,
            target="github_code",
        )
        == []
    )
    assert (
        len(
            validate_release_candidate_paths(
                ["src/apexpinn/eval/paper_artifacts.py"],
                manifest,
                target="huggingface_dataset",
            )
        )
        == 1
    )

    leak_and_ephemera_paths = [
        "experiments/baselines_development_exec_v3_phi_mid/study.json",
        "experiments/colab_runs_20261104/launch.json",
        "experiments/s1/opt_state/weights.bin",
        "experiments/g0_development_20261103/acceptance.json/evil.parquet",
        "experiments/g1_real_20261103/phi_mid.parquet",
        "experiments/g1_real_20261103/origin_audit.jsonl",
        "reports/forecasts.jsonl.gz",
        "reports/summary.csv",
        "reports/summary.tsv",
        "experiments/s1/cache.npz",
        "experiments/s1/table.feather",
        "experiments/s1/model.pkl",
        "experiments/s1/state.h5",
        ".env.local",
        "configs/.env.prod",
        "infra/terraform.tfstate",
        "infra/prod.tfvars",
        "notebooks/.ipynb_checkpoints/train.ipynb",
        "docs/RECORD.md",
        "scripts/AGENTS.md",
        "paper/supplement.pdf",
        "paper/sections/draft.pdf",
        "paper/generated/build_receipt.json",
        "paper/main.pdf",
        "paper/main.log",
        "models/x.eqx",
        "checkpoints/m.ckpt",
        "weights/a.pt",
        "weights/b.pth",
        "weights/c.safetensors",
        "archive/out.zip",
        "archive/out.tar.gz",
        "archive/out.tgz",
        "archive/out.7z",
        "archive/out.rar",
        "configs/id_rsa",
        "configs/id_ed25519",
        "configs/credentials.json",
        "configs/token.json",
        "configs/client_secret_123.json",
        "configs/.envrc",
    ]
    leak_violations = validate_release_candidate_paths(leak_and_ephemera_paths, manifest)
    assert len(leak_violations) == len(leak_and_ephemera_paths), leak_violations

    assert validate_release_candidate_paths([".gitattributes"], manifest, target="github_code") == []
    assert (
        len(
            validate_release_candidate_paths(
                [
                    "experiments/g0_development_20261103/acceptance.json",
                    "experiments/g1_real_20261103/review.json",
                    "data/reviews/m2_mid_sixfold_20261112_final_v1/review.json",
                ],
                manifest,
                target="github_code",
            )
        )
        == 3
    )
    assert (
        validate_release_candidate_paths(
            [
                "experiments/g0_development_20261103/acceptance.json",
                "experiments/g1_real_20261103/review.json",
                "data/reviews/m2_mid_sixfold_20261112_final_v1/review.json",
            ],
            manifest,
            target="huggingface_dataset",
        )
        == []
    )

    import subprocess

    if (REPO_ROOT / ".git").exists():
        tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
        assert validate_release_candidate_paths(tracked, manifest, target="github_code") == []
    hf_inputs = [rel.as_posix() for rel in INPUT_RELATIVE_PATHS.values()]
    assert validate_release_candidate_paths(hf_inputs, manifest, target="huggingface_dataset") == []


@pytest.mark.skipif(not _PAPER_SOURCES_PRESENT, reason="local excluded paper/ sources unavailable")
def test_double_blind_guards_present_in_extra_pkgs() -> None:
    extra = (REPO_ROOT / "paper/extra_pkgs.tex").read_text(encoding="utf-8")
    assert "\\if@submission" in extra
    assert "pdfauthor={Anonymous Author(s)}" in extra
    assert "\\textbf{Anonymous Author(s)}" in extra


@pytest.mark.skipif(not _R2_BUNDLE_PRESENT, reason="local frozen R2 bundle unavailable")
def test_r2_unit_vs_h2_table_config_hash_isolation() -> None:
    import jax

    jax.config.update("jax_enable_x64", True)

    from apexpinn.models.r2_freeze import (
        DEFAULT_R2_BUNDLE_DIR,
        build_r2_race_tables,
        load_r2_frozen_bundle,
    )
    from apexpinn.sim.simulator import RaceConfig, simulate
    from apexpinn.sim.strategies import generate_global_candidate_strategies
    from apexpinn.sim.tables import build_race_tables_from_b0

    bundle_dir = REPO_ROOT / DEFAULT_R2_BUNDLE_DIR
    bundle = load_r2_frozen_bundle(bundle_dir)
    alloc = {"HARD": "C1", "MEDIUM": "C3", "SOFT": "C4"}
    tbl_unit = build_r2_race_tables(
        bundle,
        event_id="2025_austin",
        allocation=alloc,
        race_length=56,
        severity_arm="unit",
        raw_energy_index=0.65,
    )
    tbl_unit_57 = build_r2_race_tables(
        bundle,
        event_id="2025_austin",
        allocation=alloc,
        race_length=57,
        severity_arm="unit",
        raw_energy_index=0.65,
    )
    tbl_h2 = build_r2_race_tables(
        bundle,
        event_id="2025_austin",
        allocation=alloc,
        race_length=56,
        severity_arm="h2_causal_2023_2024",
        raw_energy_index=0.65,
    )
    assert tbl_unit is not None and tbl_unit_57 is not None and tbl_h2 is not None
    assert tbl_unit.model_hash == tbl_unit_57.model_hash == tbl_h2.model_hash
    assert tbl_unit.table_config_hash is not None and tbl_h2.table_config_hash is not None
    assert tbl_unit.table_config_hash != tbl_h2.table_config_hash
    assert tbl_unit.table_config_hash != tbl_unit_57.table_config_hash

    b0_params = {
        "slopes_by_compound": {"C1": 0.04, "C3": 0.055, "C4": 0.07},
        "noise_s": 0.5,
        "model_hashes": ["b0_test_hash"],
    }
    b0_56 = build_race_tables_from_b0(b0_params, alloc, race_length=56, severity_scale=1.0)
    b0_57 = build_race_tables_from_b0(b0_params, alloc, race_length=57, severity_scale=1.0)
    b0_h2 = build_race_tables_from_b0(b0_params, alloc, race_length=56, severity_scale=1.25)
    assert b0_56 is not None and b0_57 is not None and b0_h2 is not None
    assert b0_56.table_config_hash is not None
    assert b0_56.table_config_hash != b0_57.table_config_hash
    assert b0_56.table_config_hash != b0_h2.table_config_hash

    batch = generate_global_candidate_strategies(56, n_compounds=3, max_stops=1, step_1stop=10)
    race_unit = RaceConfig(
        race_length=56,
        base_pace_s=98.0,
        phi=0.06,
        pit_loss_samples_s=(21.0,),
        expected_model_hash=tbl_unit.model_hash,
        expected_table_config_hash=tbl_unit.table_config_hash,
    )
    out = simulate(tbl_unit, batch, race_unit, n_rollouts=1, key=jax.random.key(0))
    assert out.mean_s.shape[0] == len(batch.strategy_ids)
    with pytest.raises(ValueError, match="table_config_hash"):
        simulate(tbl_h2, batch, race_unit, n_rollouts=1, key=jax.random.key(0))


@pytest.mark.skipif(not _R2_BUNDLE_PRESENT, reason="local frozen R2 bundle unavailable")
def test_holdout_strategy_enforces_table_config_hash(monkeypatch) -> None:
    import jax
    import numpy as np

    jax.config.update("jax_enable_x64", True)
    from apexpinn.contracts import SimulationOutput
    from apexpinn.eval import holdout_2025
    from apexpinn.eval.strategy_eval import EventReference
    from apexpinn.models.r2_freeze import DEFAULT_R2_BUNDLE_DIR, load_r2_frozen_bundle
    from apexpinn.sim.pit_loss import PitLossEstimate

    bundle = load_r2_frozen_bundle(REPO_ROOT / DEFAULT_R2_BUNDLE_DIR)
    ev = EventReference(
        event_id="2025_austin",
        fold="F5",
        circuit_id="austin",
        race_length=30,
        base_pace_s=98.0,
        n_finishers=18,
        n_clean_green_12_finishers=16,
        median_finisher_stops=1.0,
        modal_clean_stops=1,
        actual_first_stop_median=15,
        actual_stops=(15,),
        stratum="primary",
        pit_loss_status="supported",
        circuit_q_mean_scenario=0.5,
    )
    pit = PitLossEstimate(
        circuit_id="austin",
        n_dry_events=2,
        n_total_pit_in=40,
        n_green_pairs=30,
        n_usable_bracket=25,
        missing_in_lap_time=0,
        missing_out_lap_time=0,
        median_s=21.0,
        iqr_s=1.0,
        q25_s=20.5,
        q75_s=21.5,
        mean_s=21.0,
        min_s=19.5,
        max_s=23.0,
        samples_s=(20.5, 21.0, 21.5),
        status="supported",
    )
    b0_comp = holdout_2025.PooledB0Comparator(
        slopes_by_compound={"C1": 0.04, "C2": 0.05, "C3": 0.06, "C4": 0.07, "C5": 0.08},
        noise_s=0.5,
        fold_count_by_compound={"C1": 5, "C2": 6, "C3": 6, "C4": 6, "C5": 5},
        model_hash="b0_pooled_test_hash",
        parquet_sha256="0" * 64,
    )

    recorded_hashes: list[tuple[str | None, str | None]] = []
    recorded_np_hashes: list[tuple[str | None, str | None]] = []

    def _fake_output(strategies) -> SimulationOutput:
        n = len(strategies.strategy_ids)
        vals = np.arange(1.0, n + 1.0, dtype=np.float64)
        return SimulationOutput(
            strategy_ids=strategies.strategy_ids,
            finish_times_s=vals[:, None],
            mean_s=vals,
            std_s=np.zeros(n, dtype=np.float64),
            p10_s=vals,
            p50_s=vals,
            p90_s=vals,
            rank=np.arange(1, n + 1, dtype=np.int64),
        )

    def _stub_sim(tables, strategies, race, n_rollouts, key):
        del n_rollouts, key
        recorded_hashes.append((tables.table_config_hash, race.expected_table_config_hash))
        assert tables.metadata.get("table_config_hash") == tables.table_config_hash
        tables.verify_table_config_hash(str(race.expected_table_config_hash))
        return _fake_output(strategies)

    def _stub_sim_np(tables, strategies, race, **kwargs):
        del kwargs
        assert race.expected_table_config_hash is not None
        recorded_np_hashes.append((tables.table_config_hash, race.expected_table_config_hash))
        assert tables.metadata.get("table_config_hash") == tables.table_config_hash
        tables.verify_table_config_hash(str(race.expected_table_config_hash))
        return _fake_output(strategies)

    monkeypatch.setattr(holdout_2025, "simulate", _stub_sim)
    monkeypatch.setattr(holdout_2025, "simulate_numpy", _stub_sim_np)

    result = holdout_2025._evaluate_strategy_event(
        ev,
        pit,
        bundle,
        b0_comp,
        {"HARD": "C1", "MEDIUM": "C3", "SOFT": "C4"},
        c6_mode="primary_c1_c5",
        phi=0.06,
        n_rollouts=2,
        key=jax.random.key(0),
        boot_indices=np.vstack([np.zeros(30, dtype=np.int64), np.arange(1, 31, dtype=np.int64) % 30]),
    )
    assert len(recorded_hashes) == 8
    assert all(tbl_h is not None and tbl_h == exp_h for tbl_h, exp_h in recorded_hashes)
    assert len({exp_h for _, exp_h in recorded_hashes[:4]}) == 4
    assert len({exp_h for _, exp_h in recorded_hashes[6:]}) == 2
    assert recorded_hashes[6][1] != recorded_hashes[1][1]
    assert len(recorded_np_hashes) == 5
    assert all(tbl_h is not None and tbl_h == exp_h for tbl_h, exp_h in recorded_np_hashes)
    assert recorded_np_hashes[0][1] != recorded_hashes[1][1]
    assert len({exp_h for _, exp_h in recorded_np_hashes[3:]}) == 2
    assert result["event_id"] == "2025_austin"


@pytest.mark.skipif(not _POSTHOC_DIAG_PRESENT, reason="local posthoc diagnostics JSON unavailable")
def test_posthoc_diagnostics_zero_raw_rows_and_schema() -> None:
    diag_path = REPO_ROOT / "data/reviews/paper_posthoc_diagnostics_20261204/diagnostics.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["schema"] == "apexpinn.paper_posthoc_diagnostics/v1"
    assert diag["zero_fit"] is True
    assert diag["stage2_circuit_bootstrap"]["max_reconcile_diff"] <= 1e-12
    assert diag["holdout_2025_uncertainty"]["max_reconcile_diff"] <= 1e-12
    calibration = diag["sources"]["holdout_2025_r2_calibration_sigma"]
    calibration_path = REPO_ROOT / calibration["path"]
    fixed_noise_var: float | None = None
    if calibration_path.is_file():
        calibration_bytes = calibration_path.read_bytes()
        assert hashlib.sha256(calibration_bytes).hexdigest() == calibration["sha256"]
        member_noise = json.loads(calibration_bytes)["member_noise_s"]
        fixed_noise_var = sum(noise**2 for noise in member_noise) / len(member_noise)
    models = diag["holdout_2025_uncertainty"]["models"]
    for model in ("R2_unit", "R2_h2"):
        variance = models[model]["variance_decomposition"]
        if fixed_noise_var is not None:
            assert abs(variance["fixed_noise_var_mean"] - fixed_noise_var) <= 1e-12
        assert variance["min_anchor_var"] >= 0.0
        assert variance["within_split_reconcile_diff"] <= 1e-12
        assert (
            abs(variance["fixed_noise_var_mean"] + variance["anchor_var_mean"] - variance["within_var_mean"])
            <= 1e-12
        )
        assert (
            abs(variance["fixed_noise_share"] + variance["anchor_share"] - variance["within_share"]) <= 1e-12
        )
    r2_unit = models["R2_unit"]
    assert r2_unit["gaussian"]["crps"] > r2_unit["mixture"]["crps"] > models["B0_unit"]["mixture"]["crps"]
    assert diag["stage2_circuit_bootstrap"]["ex_f4"]["n_circuits"] == 19
    assert diag["stage2_circuit_bootstrap"]["pooled_6fold"]["n_circuits"] == 23
    r2u_vd = diag["holdout_2025_uncertainty"]["models"]["R2_unit"]["variance_decomposition"]
    assert r2u_vd["min_anchor_var"] >= 0.0
    assert r2u_vd["within_split_reconcile_diff"] <= 1e-12
    assert r2u_vd["sigma_to_rmse_ratio"] > 1.5
    swap = diag["holdout_2025_uncertainty"]["swapped_scale_sensitivity"]
    assert swap["r2_unit_mean_with_b0_sigma"]["crps"] < swap["b0_unit_mean_with_r2_unit_sigma"]["crps"]
    pava = diag["pava_alteration_audit"]
    assert pava["n_races"] == 16 and pava["n_members"] == 30 and pava["total_cells"] == 87480
    assert 0 < pava["altered_cells"] < pava["total_cells"]
    assert pava["max_reconcile_diff"] <= 1e-12
    assert set(pava["by_role"].keys()) == {"HARD", "MEDIUM", "SOFT"}
    diag_text = diag_path.read_text(encoding="utf-8")
    for raw_col in ("obs_lap_time_s", "proxy_y", "driver_id", "stint_id"):
        assert raw_col not in diag_text, f"raw F1 column leaked into diagnostics.json: {raw_col}"


@pytest.mark.skipif(
    bool(_MISSING_LOCAL_INPUTS),
    reason=f"local excluded paper inputs unavailable: {', '.join(_MISSING_LOCAL_INPUTS)}",
)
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
    assert "\\newcommand{\\ApexTSixteenGlobalSpeedupWarm}{510.7\\ensuremath{\\times}}" in macros_text
    assert "\\newcommand{\\ApexTSixteenLocalSpeedupWarm}{617.7\\ensuremath{\\times}}" in macros_text
    assert "\\newcommand{\\ApexTSixteenGpuGlobalWarmMs}{2.288}" in macros_text
    assert "\\newcommand{\\ApexTSixteenGpuGlobalSpeedupWarm}{3,856.1\\ensuremath{\\times}}" in macros_text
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
    assert "\\newcommand{\\ApexHoldoutEqualWeightHtwoVsUnitPct}{\\ensuremath{-}1.19\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratAllGapDiff}{\\ensuremath{-}2.50}" in macros_text
    assert (
        "\\newcommand{\\ApexHoldoutStratAllGapDiffCI}{[\\ensuremath{-}5.25, \\ensuremath{-}0.12]}"
        in macros_text
    )
    assert "$1.0\\times 10^{-4}$" in tables_text
    assert "$2.7\\times 10^{-4}$" in tables_text
    assert "\\newcommand{\\ApexHoldoutStratObjDiffWinnerN}{14}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratObjDiffStopsN}{2}" in macros_text
    assert "\\newcommand{\\ApexStageTwoExFFourCircuitsN}{19}" in macros_text
    assert "\\newcommand{\\ApexStageTwoPooledCircuitsN}{23}" in macros_text
    assert (
        "\\newcommand{\\ApexStageTwoExFFourCircuitCIvsMTwoVOne}"
        "{[\\ensuremath{-}5.03\\%, +5.74\\%]}" in macros_text
    )
    assert (
        "\\newcommand{\\ApexStageTwoExFFourCircuitCIvsBZero}"
        "{[\\ensuremath{-}4.52\\%, +3.56\\%]}" in macros_text
    )
    assert (
        "\\newcommand{\\ApexStageTwoPooledCircuitCIvsMTwoVOne}"
        "{[\\ensuremath{-}2.79\\%, +6.43\\%]}" in macros_text
    )
    assert (
        "\\newcommand{\\ApexStageTwoPooledCircuitCIvsBZero}"
        "{[\\ensuremath{-}2.52\\%, +4.78\\%]}" in macros_text
    )
    for suffix, interval in (
        ("ExFFourCircuitBlockCIvsMTwoVOne", r"[\ensuremath{-}4.70\%, +5.58\%]"),
        ("ExFFourCircuitBlockCIvsBZero", r"[\ensuremath{-}4.02\%, +3.22\%]"),
        ("PooledCircuitBlockCIvsMTwoVOne", r"[\ensuremath{-}2.82\%, +5.92\%]"),
        ("PooledCircuitBlockCIvsBZero", r"[\ensuremath{-}2.34\%, +4.49\%]"),
    ):
        assert f"\\newcommand{{\\ApexStageTwo{suffix}}}{{{interval}}}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitMAE}{0.533}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveBzeroUnitMAE}{0.523}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitGaussCRPS}{0.434}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitGaussWidthNinety}{3.94}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitGaussCovNinetyPct}{97.91\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitWithinRMS}{1.127}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitBetweenRMS}{0.410}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitWithinSharePct}{88.3\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitBetweenSharePct}{11.7\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitFixedNoiseSharePct}{78.6\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitAnchorSharePct}{9.7\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitFixedNoiseRMS}{1.064}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitAnchorRMS}{0.374}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitCovNinetyAbsErrPP}{7.84}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveBzeroUnitCovNinetyAbsErrPP}{5.40}" in macros_text
    assert "\\newcommand{\\ApexDevObsDriverHardMeanPct}{89.5\\%}" in macros_text
    assert "\\newcommand{\\ApexDevObsDriverHardMedPct}{95.0\\%}" in macros_text
    assert "\\newcommand{\\ApexDevObsMajHardRacesN}{27}" in macros_text
    assert "\\newcommand{\\ApexDevObsMajHardPct}{93.1\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutObsDriverHardMeanPct}{69.3\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutObsDriverHardMedPct}{84.7\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutObsMajHardRacesN}{12}" in macros_text
    assert "\\newcommand{\\ApexHoldoutObsMajHardPct}{75.0\\%}" in macros_text
    assert "\\newcommand{\\ApexRouteAFixedDbZeroOneHardPct}{93.1\\%}" in macros_text
    assert "\\newcommand{\\ApexRouteAFixedDbZeroOneGapMean}{9.83}" in macros_text
    assert "\\newcommand{\\ApexRouteALocalMTwoHardPct}{82.8\\%}" in macros_text
    assert "\\newcommand{\\ApexRouteALocalMTwoGapMean}{6.41}" in macros_text
    assert "\\newcommand{\\ApexRouteALocalMTwoStopMatchPct}{72.4\\%}" in macros_text
    assert "\\newcommand{\\ApexRouteAMatchedExcludedEvent}{2024\\_melbourne}" in macros_text
    assert "\\newcommand{\\ApexRouteAMatchedMTwoGapMean}{9.54}" in macros_text
    assert "\\newcommand{\\ApexRouteAMatchedMTwoStopMatchPct}{64.3\\%}" in macros_text
    assert "\\newcommand{\\ApexRouteABZeroTwoStopRecallPct}{0.0\\%}" in macros_text
    assert "\\newcommand{\\ApexRouteABZeroKappa}{0.00}" in macros_text
    assert "\\newcommand{\\ApexRouteAMTwoEmpPavaKappa}{0.22}" in macros_text
    assert "\\newcommand{\\ApexRouteAMTwoTwoStopRecallPct}{21.4\\%}" in macros_text
    assert "\\newcommand{\\ApexRouteAAssumedRawTwoStopRecallPct}{42.9\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratNaiveGapMed}{10.00}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratNaiveGapMean}{9.88}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratNaiveMatchPct}{62.5\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratRtwoUnitTwoStopRecallPct}{50.0\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratRtwoUnitKappa}{0.43}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratRtwoHtwoTwoStopRecallPct}{66.7\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratRtwoHtwoKappa}{0.47}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratBzeroUnitTwoStopRecallPct}{0.0\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratBzeroUnitKappa}{0.00}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratHfourEnsPNinetyTau}{0.8545}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratHfourEnsPNinetyMinTau}{0.7903}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratHfourPitPNinetyTau}{0.9939}" in macros_text
    assert "\\newcommand{\\ApexHoldoutSwapRtwoMeanBzeroSigCRPS}{0.402}" in macros_text
    assert "\\newcommand{\\ApexHoldoutSwapBzeroMeanRtwoSigCRPS}{0.433}" in macros_text
    assert "\\newcommand{\\ApexPavaAlteredPct}{61.3\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitFixedNoiseSharePct}{78.6\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPrimaryHfiveRtwoUnitAnchorSharePct}{9.7\\%}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratBzeroUnitTwoStopMatches}{0}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratBzeroHtwoTwoStopMatches}{1}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratHtwoVsBzeroHtwoGapDiff}{\\ensuremath{-}0.69}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratHtwoVsBzeroHtwoGapCI}{[\\ensuremath{-}3.94, +2.25]}" in macros_text
    assert "\\newcommand{\\ApexHoldoutPublicCommitShort}{d5a8deb}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratExLusailTwoStopN}{5}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratExLusailRtwoUnitTwoStopMatches}{3}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratExLusailRtwoHtwoTwoStopMatches}{4}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratAllGapSignFlipP}{0.125}" in macros_text
    assert "\\newcommand{\\ApexHoldoutStratObjFlipCostMed}{0.51}" in macros_text
    assert "\\newcommand{\\ApexTableBenchmarkTSixteen}" in tables_text
    assert "\\newcommand{\\ApexTableHoldoutTwentyFive}" in tables_text
    assert "\\newcommand{\\ApexTableHoldoutUncertainty}" in tables_text
    assert "\\texttt{B0-scaled} (mean)" in tables_text
    assert "ex-Lus.\\ ($N=15$)" in tables_text
    assert "\\texttt{M2} (pooled 6-fold)" in tables_text
    assert "\\texttt{M2-unit} (Mixture)" in tables_text
    assert "\\texttt{M2-scaled} (Mixture)" in tables_text
    for forbidden in (
        "R2\\_unit",
        "R2\\_h2",
        "B0\\_unit",
        "B0\\_h2",
        "M2\\_v1",
        "m2\\_route\\_a",
        "tab:terminology",
        "Stage~2",
        "Route~A",
    ):
        assert forbidden not in tables_text
    assert "M2 (assumed $\\Delta b=0.3$ + PAVA)" in tables_text
    assert "M2 (emp.\\ offsets, raw)" in tables_text
    assert "+1.39\\% [n/a, 2 races]" in tables_text
    assert "Naive midpoint" in tables_text
    assert "Model & $H$" in tables_text
    assert tables_text.count(r"& $\kappa_{\mathrm{C}}$") == 3
    assert r"$\kappa$" not in tables_text
    assert r"\shortstack{RMSE\\(s)}" in tables_text
    assert r"\shortstack{$\sigma_{\mathrm{ens}}$\\(s)}" in tables_text
    assert r"\shortstack{$\sigma_{\mathrm{within}}$\\(s)}" in tables_text
    assert r"\shortstack{$\sigma_{\mathrm{betw.}}$\\(s)}" in tables_text
    assert r"$\sigma$ columns report RMS across origins" in tables_text
    assert "observed-stop-conditioned sensitivity check" in tables_text


@pytest.mark.skipif(
    bool(_MISSING_LOCAL_INPUTS),
    reason=f"local excluded paper inputs unavailable: {', '.join(_MISSING_LOCAL_INPUTS)}",
)
def test_build_paper_figures_writes_factorial_figure_and_provenance(tmp_path: Path) -> None:
    import importlib.util

    script_path = REPO_ROOT / "scripts/make_paper_figures.py"
    spec = importlib.util.spec_from_file_location("make_paper_figures_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    manifest = mod.build_paper_figures(REPO_ROOT, out1)
    manifest2 = mod.build_paper_figures(REPO_ROOT, out2)
    assert manifest["design_reference"]["commit"] == "daa2833f03878454cb9b6ad3f9ecb68acad36ade"
    assert manifest["figures"] == manifest2["figures"]
    for stem in (
        "fig_overview_pipeline",
        "fig1_s1_identifiability",
        "fig2_strategy_route_a",
        "fig3_stage2_loco_pooled",
        "fig4_route_a_factorial",
    ):
        assert stem in manifest["figures"]
        for ext in ("pdf", "png", "svg"):
            fig_file = out1 / f"{stem}.{ext}"
            assert fig_file.is_file() and fig_file.stat().st_size > 0
            assert fig_file.read_bytes() == (out2 / f"{stem}.{ext}").read_bytes()
    overview_svg = (out1 / "fig_overview_pipeline.svg").read_text(encoding="utf-8")
    assert "M2-unit vs B0-unit" in overview_svg
    assert "M2-scaled" in overview_svg
    for forbidden in ("R2_unit", "R2_h2", "B0_unit", "B0_h2", "M2_v1", "Stage 2", "Route A"):
        assert forbidden not in overview_svg
    assert "0.736" in overview_svg
    assert "0.420" in overview_svg
    assert "86.2%" in overview_svg
    assert "0.855" in overview_svg
    assert "14/16" in overview_svg
    assert "Obs. maj. HARD: 93.1%" in overview_svg
    assert "Dev: 6-fold CV" in overview_svg
    assert "Det." in overview_svg
    fig1_svg = (out1 / "fig1_s1_identifiability.svg").read_text(encoding="utf-8")
    assert "Forecast horizon H (laps)" in fig1_svg
    fig3_svg = (out1 / "fig3_stage2_loco_pooled.svg").read_text(encoding="utf-8")
    assert "Ex-F4" in fig3_svg
    assert "Hier. M2" in fig3_svg
    assert "Hier. ODE" not in fig3_svg
    assert "H=5 RMSE reduction" in fig3_svg
    svg_text = (out1 / "fig4_route_a_factorial.svg").read_text(encoding="utf-8")
    assert "86.2%" in svg_text
    assert "10.00" in svg_text
    assert "Obs. maj. HARD: 93.1%" in svg_text


def test_derive_table_variant_and_build_receipt_git_unknown(tmp_path: Path, monkeypatch) -> None:
    import importlib.util
    import subprocess

    from apexpinn.sim.tables import derive_table_variant, make_linear_tables

    base = make_linear_tables([0.04, 0.055, 0.07], offsets_s=[0.0, -0.3, -0.6], max_laps=20)
    src_vals = base.values_s.mean(axis=0, keepdims=True) * 1.1
    src_noise = np.zeros(1, dtype=np.float64)
    extra_meta: dict[str, object] = {"nested": {"k": 1}}
    mean_v = derive_table_variant(
        base,
        variant="point_mean",
        values_s=src_vals,
        member_noise_s=src_noise,
        extra_metadata=extra_meta,
    )
    orig_val = float(mean_v.values_s[0, 0, 0])
    src_vals[0, 0, 0] = 999.0
    src_noise[0] = 999.0
    extra_meta["nested"] = {"k": 999}
    assert float(mean_v.values_s[0, 0, 0]) == orig_val
    assert float(mean_v.member_noise_s[0]) == 0.0
    assert mean_v.metadata["nested"] == {"k": 1}
    with pytest.raises(ValueError):
        mean_v.values_s[0, 0, 0] = 99.0
    with pytest.raises(ValueError):
        mean_v.member_noise_s[0] = 99.0
    assert mean_v.table_config_hash is not None
    assert mean_v.table_config_hash != base.table_config_hash
    assert mean_v.metadata["table_config_hash"] == mean_v.table_config_hash
    assert mean_v.metadata["variant"] == "point_mean"
    with pytest.raises(ValueError, match="table_config_hash"):
        mean_v.verify_table_config_hash(str(base.table_config_hash))

    paper_dir = tmp_path / "paper"
    (paper_dir / "sections").mkdir(parents=True)
    (paper_dir / "figures").mkdir(parents=True)
    (paper_dir / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
    (paper_dir / "neurips.sty").write_text("% style\n", encoding="utf-8")
    (paper_dir / "main.log").write_text("Output written on main.pdf\n", encoding="utf-8")
    (paper_dir / "main.blg").write_text("You've used 1 entry\n", encoding="utf-8")
    (paper_dir / "main.pdf").write_bytes(b"%PDF-1.5\n")
    (paper_dir / "main.synctex.gz").write_bytes(b"synctex")
    fig_pdf = paper_dir / "figures" / "fig_test.pdf"
    fig_pdf.write_bytes(b"%PDF-1.4\n%fig\n")
    fig_sha = hashlib.sha256(fig_pdf.read_bytes()).hexdigest()
    (paper_dir / "figures" / "sources.json").write_text(
        json.dumps({"figures": {"fig_test": {"pdf": fig_sha}}}, indent=2) + "\n",
        encoding="utf-8",
    )

    script_path = REPO_ROOT / "scripts/build_paper.py"
    spec = importlib.util.spec_from_file_location("build_paper_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _fake_run(cmd, cwd=None, capture_output=False, text=False, timeout=None, check=False):
        del cwd, capture_output, text, timeout, check
        if cmd[:2] == ["pdflatex", "--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="MiKTeX-pdfTeX 4.0\n", stderr="")
        if cmd[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="not a git repo")
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="not a git repo")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", _fake_run)
    receipt = mod.build_paper(paper_dir)
    assert receipt["source_git_commit"] == "unknown"
    assert receipt["source_git_status_known"] is False
    assert receipt["source_git_dirty"] is None
    assert receipt["figures_sources_verified"] is True
    assert "paper/main.tex" in receipt["paper_inputs_sha256"]
    assert "paper/neurips.sty" in receipt["paper_inputs_sha256"]
    assert "paper/figures/fig_test.pdf" in receipt["paper_inputs_sha256"]
    assert len(str(receipt["paper_inputs_digest"])) == 64

    fig_pdf.write_bytes(b"%PDF-1.4\n%tampered\n")
    with pytest.raises(RuntimeError, match="figure PDF SHA-256 mismatch"):
        mod.build_paper(paper_dir)


def test_version_alignment_and_pack_paper_summaries(tmp_path: Path) -> None:
    import importlib.util
    import shutil
    import tomllib
    import zipfile

    import yaml

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    citation = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    manifest = load_release_manifest(REPO_ROOT / "configs/release_manifest_v1.yaml")
    assert pyproject["project"]["version"] == "1.0.0"
    assert citation["version"] == "1.0.0"
    assert citation["date-released"] == "2026-12-08"
    assert manifest["status"] == "staged_for_v1_release"

    script_path = REPO_ROOT / "scripts/pack_paper_summaries.py"
    spec = importlib.util.spec_from_file_location("pack_paper_summaries_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    syn_repo = tmp_path / "syn_repo"
    (syn_repo / "configs").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "configs/release_manifest_v1.yaml",
        syn_repo / "configs/release_manifest_v1.yaml",
    )
    for key, rel in mod.SUMMARY_RELATIVE_PATHS.items():
        dst = syn_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object]
        if key == "g1_review":
            payload = {
                "schema": "apexpinn.g1_review/v1",
                "posthoc_source_flag_diagnostic": {
                    "cases": [
                        {"historical_rows": [{"obs_lap_time_s": 152.1, "proxy_y": 151.0}]},
                        {"historical_rows": [{"obs_lap_time_s": 132.6, "proxy_y": 130.6}]},
                    ]
                },
                "studies": {"mid": {"scores": []}},
            }
        else:
            payload = {"key": key, "value": 1}
        raw_text = json.dumps(payload, indent=2) + "\n"
        if key == "g0_acceptance":
            dst.write_bytes(raw_text.replace("\n", "\r\n").encode("utf-8"))
        else:
            dst.write_bytes(raw_text.encode("utf-8"))

    zip1 = tmp_path / "out1.zip"
    zip2 = tmp_path / "out2.zip"
    rec1 = mod.pack_paper_summaries(syn_repo, zip1)
    rec2 = mod.pack_paper_summaries(syn_repo, zip2)
    assert rec1["zip_sha256"] == rec2["zip_sha256"]
    assert rec1["file_count"] == 10
    assert Path(rec1["sidecar_path"]).is_file()
    with zipfile.ZipFile(zip1, "r") as zf:
        g0_arc = mod.SUMMARY_RELATIVE_PATHS["g0_acceptance"].as_posix()
        g0_bytes = zf.read(g0_arc)
        assert b"\r\n" not in g0_bytes
        sums_txt = zf.read("SHA256SUMS.txt").decode("utf-8")
        assert f"{hashlib.sha256(g0_bytes).hexdigest()}  {g0_arc}" in sums_txt

    with pytest.raises(ValueError, match="forbidden raw F1 token"):
        mod.validate_summary_payload("g0_acceptance", '{"LapTime": 80.1}', {"LapTime": 80.1})
    with pytest.raises(ValueError, match="disallowed lap-row keys outside g1_review"):
        mod.validate_summary_payload("g0_acceptance", '{"obs_lap_time_s": 80.1}', {"obs_lap_time_s": 80.1})
    with pytest.raises(ValueError, match="disallowed lap-row keys outside slow-lap diagnostic"):
        mod.validate_summary_payload(
            "g1_review",
            '{"studies": {"obs_lap_time_s": 80.1}}',
            {"studies": {"obs_lap_time_s": 80.1}},
        )
    with pytest.raises(ValueError, match="exceeds 8 historical rows"):
        mod.validate_summary_payload(
            "g1_review",
            '{"posthoc_source_flag_diagnostic": {}}',
            {"posthoc_source_flag_diagnostic": {"cases": [{"historical_rows": list(range(9))}]}},
        )
    with pytest.raises(ValueError, match="personal workstation path"):
        mod.validate_summary_payload(
            "g0_acceptance",
            '{"path": "C:\\\\Users\\\\Alice\\\\repo"}',
            {"path": "C:\\Users\\Alice\\repo"},
        )

    prov_path = REPO_ROOT / "paper/generated/provenance.json"
    if not _MISSING_LOCAL_INPUTS and prov_path.is_file():
        real_rec = mod.pack_paper_summaries(
            REPO_ROOT, tmp_path / "real_bundle.zip", provenance_path=prov_path
        )
        assert real_rec["provenance_verified"] is True
        assert real_rec["file_count"] == 10


def test_zero_unicode_em_dash_in_release_and_paper_sources() -> None:
    tracked_targets = [
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / "README.md",
        REPO_ROOT / "configs/release_manifest_v1.yaml",
        REPO_ROOT / "docs/publication.md",
        REPO_ROOT / "docs/status.md",
        REPO_ROOT / "reports/benchmark.md",
        REPO_ROOT / "reports/holdout_2025.md",
        REPO_ROOT / "scripts/build_paper.py",
        REPO_ROOT / "scripts/pack_paper_summaries.py",
        REPO_ROOT / "scripts/compute_paper_posthoc_diagnostics.py",
        REPO_ROOT / "src/apexpinn/eval/holdout_2025.py",
        REPO_ROOT / "src/apexpinn/eval/paper_artifacts.py",
        REPO_ROOT / "src/apexpinn/models/r2_freeze.py",
        REPO_ROOT / "src/apexpinn/sim/tables.py",
        REPO_ROOT / "scripts/make_paper_figures.py",
        REPO_ROOT / "tests/test_paper_pipeline.py",
    ]
    local_section_paths = (
        sorted((REPO_ROOT / "paper/sections").glob("*.tex"))
        if (REPO_ROOT / "paper/sections").is_dir()
        else []
    )
    local_paper_targets = [
        REPO_ROOT / "paper/extra_pkgs.tex",
        REPO_ROOT / "paper/main.tex",
        REPO_ROOT / "paper/appendix.tex",
        REPO_ROOT / "paper/references.bib",
        *local_section_paths,
    ]
    for path in tracked_targets:
        assert path.is_file(), f"missing tracked target: {path}"
        assert "\u2014" not in path.read_text(encoding="utf-8"), f"Unicode em dash found in {path}"
    for path in local_paper_targets:
        if path.is_file():
            assert "\u2014" not in path.read_text(encoding="utf-8"), f"Unicode em dash found in {path}"
