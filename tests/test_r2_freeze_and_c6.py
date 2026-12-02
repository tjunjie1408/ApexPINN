"""Zero-fit unit tests for 2025 C6 compound policy and R2 (T14) 30-member frozen bundle."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import pytest

from apexpinn.cloud.artifacts import digest
from apexpinn.models.frozen import FrozenPredictor
from apexpinn.models.ode_model import ODEModel
from apexpinn.models.r2_freeze import (
    REQUIRED_RELEASE_FILES,
    SOURCE_FOLDS,
    build_r2_frozen_bundle,
    build_r2_race_tables,
    load_r2_frozen_bundle,
    predict_r2_stint_members,
)
from apexpinn.physics.residuals import PhysicsParams
from apexpinn.sim.c6_policy import (
    PRIMARY_STRATUM,
    SENSITIVITY_STRATUM,
    is_nonconsecutive_allocation,
    load_holdout_r2_policy,
    resolve_allocation_for_strategy,
    resolve_compound_for_forecast,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _make_dev_gold_df() -> pd.DataFrame:
    rows: list[dict] = []
    # Two seasons across bahrain and baku; omit montreal so unseen-circuit fallback is tested.
    for season, circuit in ((2023, "bahrain"), (2024, "bahrain"), (2023, "baku"), (2024, "baku")):
        eid = f"{season}_{circuit}"
        # 5 drivers per event so baku and bahrain reach min_stints=5 with 12-lap stints.
        for d_idx in range(5):
            driver = f"D{d_idx}"
            # Stint 1: HARD (laps 1..12, pit-in lap 12), Stint 2: MEDIUM (laps 13..24, pit-out lap 13),
            # Stint 3: SOFT (laps 25..36)
            stints = [(1, "HARD", 1, 12, 0.05), (2, "MEDIUM", 13, 24, 0.08), (3, "SOFT", 25, 36, 0.11)]
            base_pace = 90.0 if circuit == "bahrain" else 95.0
            slope_scale = 1.4 if circuit == "baku" else 1.0
            for s_num, comp, l_start, l_end, slope in stints:
                stint_id = f"{eid}:{driver}:{s_num}"
                comp_off = {"HARD": 0.0, "MEDIUM": -0.25, "SOFT": -0.55}[comp]
                for lap in range(l_start, l_end + 1):
                    stint_lap = lap - l_start + 1
                    pit_in = 100.0 if (s_num == 1 and lap == 12) else np.nan
                    pit_out = 101.0 if (s_num == 2 and lap == 13) else np.nan
                    lap_time = base_pace + comp_off + 0.06 * lap + (slope * slope_scale) * stint_lap
                    if np.isfinite(pit_in):
                        lap_time += 10.0
                    if np.isfinite(pit_out):
                        lap_time += 11.0
                    rows.append(
                        {
                            "session_id": eid,
                            "season": season,
                            "circuit_id": circuit,
                            "driver_id": driver,
                            "stint_id": stint_id,
                            "lap_number": lap,
                            "race_lap": lap,
                            "stint_lap": stint_lap,
                            "dataset_split": "development",
                            "event_is_dry": True,
                            "is_scored_lap": not (np.isfinite(pit_in) or np.isfinite(pit_out)),
                            "proxy_telemetry_missing": False,
                            "obs_lap_time_s": lap_time,
                            "obs_pit_in_s": pit_in,
                            "obs_pit_out_s": pit_out,
                            "obs_track_status": "1",
                            "obs_is_accurate": True,
                            "obs_deleted": False,
                            "obs_compound": comp,
                            "proxy_y": lap_time - 0.06 * lap,
                            "proxy_energy_index": 20.0 if circuit == "bahrain" else 16.0,
                        }
                    )
    return pd.DataFrame(rows)


def _setup_synthetic_repo(tmp_path: Path) -> tuple[Path, Path]:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "decisions_v1.yaml",
        "compound_allocation.yaml",
        "holdout_2025_r2_policy_v1.yaml",
        "t13_cloud_v1.yaml",
    ):
        shutil.copy2(REPO_ROOT / "configs" / name, cfg_dir / name)

    gold_root = tmp_path / "gold" / "phi_mid"
    df = _make_dev_gold_df()
    for fold in SOURCE_FOLDS:
        f_dir = gold_root / fold
        f_dir.mkdir(parents=True, exist_ok=True)
        # Deliberately set distinct F4 normalizer bounds to verify fold-specific clipping.
        lower, upper = (15.5, 27.0) if fold == "F4" else (10.0, 30.0)
        manifest = {
            "normalization": {
                "lower": lower,
                "upper": upper,
                "training_q_mean": 0.5,
                "n_train": int(len(df)),
                "training_circuits": ["bahrain", "baku"],
            }
        }
        (f_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    df.to_parquet(gold_root / "F1" / "laps.parquet", index=False)
    return tmp_path, gold_root


def _fake_fold_loader(fold: str, *, phi_label: str, zero_anchor: bool, repo_root: Path):
    del phi_label, repo_root
    idx = SOURCE_FOLDS.index(fold)
    models = [
        ODEModel.init(
            physics=PhysicsParams.from_constrained(
                k=0.35 + 0.02 * idx,
                rho=0.04 + 0.005 * m,
                gamma=1.8,
                h_opt=0.55,
                kappa=1.0,
            )
        )
        for m in range(5)
    ]
    hashes = [f"{fold}_{m}_{'0' * 56}"[:64] for m in range(5)]
    pred = FrozenPredictor.from_models(models, zero_anchor=zero_anchor, model_hash=f"hash_{fold}")
    return pred, {
        "fold": fold,
        "job_dir": f"fake/{fold}",
        "learning_rate": 0.0001 * (idx + 1),
        "member_eqx_sha256": hashes,
        "max_param_diff": 0.0,
    }


def test_real_c6_policy_validates_against_compound_allocations() -> None:
    policy = load_holdout_r2_policy(repo_root=REPO_ROOT)
    assert policy["p2_rung"] == "R2"
    assert policy["holdout_execution_status"] == "SEALED_NOT_RUN"
    assert policy["c6_policy"]["c6_events_2025"] == [
        "2025_baku",
        "2025_imola",
        "2025_monaco",
        "2025_montreal",
    ]
    assert policy["c6_policy"]["nonconsecutive_in_domain_events_2025"] == [
        "2025_austin",
        "2025_mexico_city",
        "2025_spa",
    ]


def test_c6_admissibility_and_nonconsecutive_resolution() -> None:
    assert resolve_compound_for_forecast("C5", mode=PRIMARY_STRATUM) == ("C5", "in_domain")
    assert resolve_compound_for_forecast("C6", mode=PRIMARY_STRATUM) == (None, "excluded_ood_c6_primary")
    assert resolve_compound_for_forecast("C6", mode=SENSITIVITY_STRATUM) == ("C5", "proxy_c6_to_c5")
    assert resolve_compound_for_forecast("C5", mode=SENSITIVITY_STRATUM) == (None, "not_c6_stint")
    with pytest.raises(ValueError, match="unsupported compound label"):
        resolve_compound_for_forecast("C7", mode=PRIMARY_STRATUM)

    baku_alloc = {"HARD": "C4", "MEDIUM": "C5", "SOFT": "C6"}
    assert resolve_allocation_for_strategy("2025_baku", baku_alloc, mode=PRIMARY_STRATUM) is None
    baku_sens = resolve_allocation_for_strategy("2025_baku", baku_alloc, mode=SENSITIVITY_STRATUM)
    assert baku_sens is not None
    assert baku_sens.model_compounds == {"HARD": "C4", "MEDIUM": "C5", "SOFT": "C5"}
    assert baku_sens.remapped_roles == {"SOFT": ("C6", "C5")}

    austin_alloc = {"HARD": "C1", "MEDIUM": "C3", "SOFT": "C4"}
    assert is_nonconsecutive_allocation(austin_alloc) is True
    austin_prim = resolve_allocation_for_strategy("2025_austin", austin_alloc, mode=PRIMARY_STRATUM)
    assert austin_prim is not None
    assert austin_prim.is_nonconsecutive is True
    assert austin_prim.remapped_roles == {}
    assert resolve_allocation_for_strategy("2025_austin", austin_alloc, mode=SENSITIVITY_STRATUM) is None


def test_r2_frozen_bundle_roundtrip_tamper_c6_and_normalizer_isolation(tmp_path: Path, x64) -> None:
    fake_repo, gold_root = _setup_synthetic_repo(tmp_path)
    out_dir = tmp_path / "frozen_out"
    receipt = build_r2_frozen_bundle(
        repo_root=fake_repo,
        out_dir=out_dir,
        gold_root=gold_root,
        fold_loader=_fake_fold_loader,
    )
    assert receipt["status"] == "FROZEN_PRE_HOLDOUT"
    assert receipt["holdout_execution_status"] == "SEALED_NOT_RUN"
    assert receipt["n_members"] == 30
    assert receipt["bitwise_roundtrip"] is True
    assert receipt["n_2025_events"] == 24
    assert receipt["n_primary_strategy_runnable"] == 1
    assert receipt["n_c6_events"] == 4
    assert receipt["n_c6_strategy_runnable"] == 1

    for name in REQUIRED_RELEASE_FILES:
        assert (out_dir / name).is_file()
    report_txt = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "\u2014" not in report_txt

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        build_r2_frozen_bundle(
            repo_root=fake_repo,
            out_dir=out_dir,
            gold_root=gold_root,
            fold_loader=_fake_fold_loader,
        )

    bundle = load_r2_frozen_bundle(out_dir)
    assert not hasattr(bundle.predictor, "fit")
    assert not hasattr(bundle.predictor, "update")

    # C6 stratum separation + monotone PAVA + unit vs H2 severity + unseen Montreal fallback
    assert (
        build_r2_race_tables(
            bundle,
            event_id="2025_baku",
            allocation={"HARD": "C4", "MEDIUM": "C5", "SOFT": "C6"},
            race_length=20,
            mode=PRIMARY_STRATUM,
        )
        is None
    )
    baku_unit = build_r2_race_tables(
        bundle,
        event_id="2025_baku",
        allocation={"HARD": "C4", "MEDIUM": "C5", "SOFT": "C6"},
        race_length=20,
        mode=SENSITIVITY_STRATUM,
        severity_arm="unit",
    )
    baku_h2 = build_r2_race_tables(
        bundle,
        event_id="2025_baku",
        allocation={"HARD": "C4", "MEDIUM": "C5", "SOFT": "C6"},
        race_length=20,
        mode=SENSITIVITY_STRATUM,
        severity_arm="h2_causal_2023_2024",
    )
    assert baku_unit is not None and baku_h2 is not None
    assert baku_unit.values_s.shape == (30, 3, 20)
    assert baku_unit.metadata["remapped_roles"] == {"SOFT": ("C6", "C5")}
    assert baku_unit.metadata["q_by_fold"]["F4"] != baku_unit.metadata["q_by_fold"]["F1"]
    offsets_arr = np.asarray(baku_unit.compound_offsets_s, dtype=np.float64)[None, :, None]
    wear_shapes = baku_unit.values_s - offsets_arr
    assert np.all(np.diff(wear_shapes, axis=1) >= -1e-12)
    assert baku_h2.metadata["severity_scale"] != 1.0

    montreal_h2 = build_r2_race_tables(
        bundle,
        event_id="2025_montreal",
        allocation={"HARD": "C4", "MEDIUM": "C5", "SOFT": "C6"},
        race_length=20,
        mode=SENSITIVITY_STRATUM,
        severity_arm="h2_causal_2023_2024",
    )
    assert montreal_h2 is not None and montreal_h2.metadata["severity_scale"] == 1.0

    # Stint-level C6 resolution
    tau = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    knots = np.array([18.0, 18.0, 18.0, 18.0, 18.0], dtype=np.float64)
    assert (
        predict_r2_stint_members(
            bundle, compound_c="C6", tau_grid=tau, raw_energy_knots=knots, mode=PRIMARY_STRATUM
        )
        is None
    )
    sens_pred = predict_r2_stint_members(
        bundle,
        compound_c="C6",
        tau_grid=tau,
        raw_energy_knots=knots,
        mode=SENSITIVITY_STRATUM,
        severity_arm="unit",
    )
    assert sens_pred is not None and sens_pred[0].shape == (30, 4) and sens_pred[1].shape == (30,)

    # Tamper detection on normalizer.json
    norm_path = out_dir / "normalizer.json"
    tampered = json.loads(norm_path.read_text(encoding="utf-8"))
    tampered["all_dev"]["median_raw_energy"] = -999.0
    norm_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert digest(norm_path) != bundle.sha256_manifest["files"]["normalizer.json"]["sha256"]
    with pytest.raises(ValueError, match="SHA-256"):
        load_r2_frozen_bundle(out_dir)
