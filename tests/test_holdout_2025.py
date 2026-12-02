"""No-fit synthetic tests for PLAN T18 one-shot 2025 holdout evaluation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import pytest

from apexpinn.contracts import load_decisions
from apexpinn.data import manifest as mf
from apexpinn.eval.holdout_2025 import (
    PooledB0Comparator,
    _summarize_forecast_dict,
    build_r2_forecast_engine,
    evaluate_holdout_forecasts,
    prepare_holdout_2025_datasets,
    run_holdout_2025_evaluation,
)
from apexpinn.models.frozen import FrozenPredictor
from apexpinn.models.ode_model import ODEModel
from apexpinn.models.r2_freeze import (
    SOURCE_FOLDS,
    build_r2_frozen_bundle,
    load_r2_frozen_bundle,
    predict_r2_stint_members,
)
from apexpinn.physics.residuals import PhysicsParams

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_COMMIT = "407915e9fc58ab7747e94edd854b8edc7a0cb70c"


@pytest.fixture
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _make_dev_gold_df() -> pd.DataFrame:
    rows: list[dict] = []
    for season, circuit in ((2023, "bahrain"), (2024, "bahrain"), (2023, "baku"), (2024, "baku")):
        eid = f"{season}_{circuit}"
        for d_idx in range(5):
            driver = f"D{d_idx}"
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


def _write_synthetic_bronze_event(
    bronze_root: Path,
    event_id: str,
    *,
    is_wet: bool = False,
    n_drivers: int = 5,
    energy_shift: float = 0.0,
    pit_duration_shift: float = 0.0,
) -> None:
    race_length = 20
    ev_dir = bronze_root / event_id
    lap_rows: list[dict] = []
    tel_rows: list[dict] = []
    for d_idx in range(n_drivers):
        drv = str(d_idx + 1)
        for lap in range(1, race_length + 1):
            stint = 1 if lap <= 10 else 2
            comp = "INTERMEDIATE" if (is_wet and lap == 15) else ("HARD" if stint == 1 else "SOFT")
            pit_in = 100.0 if lap == 10 else np.nan
            pit_out = 101.0 + pit_duration_shift if lap == 11 else np.nan
            base = 90.0 + (22.0 + pit_duration_shift if lap in (10, 11) else 0.0)
            lap_time = base + 0.06 * lap + 0.05 * (lap if stint == 1 else lap - 10)
            lap_rows.append(
                {
                    "DriverNumber": drv,
                    "LapNumber": lap,
                    "Stint": stint,
                    "LapTime_s": lap_time,
                    "LapStartTime_s": float(lap * 90),
                    "Time_s": float((lap + 1) * 90),
                    "PitInTime_s": pit_in,
                    "PitOutTime_s": pit_out,
                    "TrackStatus": "1",
                    "IsAccurate": True,
                    "Deleted": False,
                    "Compound": comp,
                    "TyreLife": float(lap if stint == 1 else lap - 10),
                    "FreshTyre": True,
                }
            )
            tel_rows.append(
                {
                    "DriverNumber": drv,
                    "LapNumber": lap,
                    "energy_index": 20.0 + 0.1 * (lap % 4) + energy_shift,
                    "brake_fraction": 0.2,
                    "brake_fraction_weighted": 0.2,
                    "telemetry_missing": False,
                }
            )
    weather_df = pd.DataFrame({"Time_s": [0.0, 5000.0], "TrackTemp": [35.0, 35.0]})
    files = {
        "laps.parquet": mf.write_parquet(pd.DataFrame(lap_rows), ev_dir / "laps.parquet"),
        "weather.parquet": mf.write_parquet(weather_df, ev_dir / "weather.parquet"),
        "lap_telemetry.parquet": mf.write_parquet(pd.DataFrame(tel_rows), ev_dir / "lap_telemetry.parquet"),
    }
    mf.write_manifest(
        ev_dir,
        {
            "schema": mf.MANIFEST_SCHEMA,
            "event_id": event_id,
            "season": 2025,
            "circuit": event_id.split("_", 1)[1],
            "event_name": event_id,
            "files": files,
        },
    )


def _setup_synthetic_holdout_workspace(
    tmp_path: Path,
    *,
    energy_shift: float = 0.0,
    pit_duration_shift: float = 0.0,
) -> tuple[Path, Path, Path]:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "decisions_v1.yaml",
        "compound_allocation.yaml",
        "holdout_2025_r2_policy_v1.yaml",
        "t13_cloud_v1.yaml",
    ):
        shutil.copy2(REPO_ROOT / "configs" / name, cfg_dir / name)

    gold_dev = tmp_path / "gold_dev" / "phi_mid"
    dev_df = _make_dev_gold_df()
    for fold in SOURCE_FOLDS:
        f_dir = gold_dev / fold
        f_dir.mkdir(parents=True, exist_ok=True)
        lo, hi = (15.5, 27.0) if fold == "F4" else (10.0, 30.0)
        (f_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "normalization": {
                        "lower": lo,
                        "upper": hi,
                        "training_q_mean": 0.5,
                        "n_train": len(dev_df),
                        "training_circuits": ["bahrain", "baku"],
                    }
                }
            ),
            encoding="utf-8",
        )
    dev_df.to_parquet(gold_dev / "F1" / "laps.parquet", index=False)

    bundle_dir = tmp_path / "r2_bundle"
    build_r2_frozen_bundle(
        repo_root=tmp_path,
        out_dir=bundle_dir,
        gold_root=gold_dev,
        fold_loader=_fake_fold_loader,
    )

    decisions = load_decisions(cfg_dir / "decisions_v1.yaml")
    bronze_2025 = tmp_path / "bronze_2025"
    for eid in decisions.holdout_events:
        # Mark one race wet (spielberg) so eligibility exclusion is exercised; keep C6 & Bahrain dry.
        _write_synthetic_bronze_event(
            bronze_2025,
            eid,
            is_wet=(eid == "2025_spielberg"),
            energy_shift=energy_shift,
            pit_duration_shift=pit_duration_shift,
        )
    return tmp_path, bundle_dir, bronze_2025


def _fake_b0() -> PooledB0Comparator:
    return PooledB0Comparator(
        slopes_by_compound={"C1": 0.05, "C2": 0.06, "C3": 0.07, "C4": 0.08, "C5": 0.09},
        noise_s=0.4,
        fold_count_by_compound={"C1": 4, "C2": 6, "C3": 6, "C4": 6, "C5": 5},
        model_hash="b0_fake_hash",
        parquet_sha256="parquet_fake_sha",
    )


def test_holdout_vectorized_engine_matches_predict_r2_stint_members(tmp_path: Path, x64) -> None:
    repo, bundle_dir, bronze_2025 = _setup_synthetic_holdout_workspace(tmp_path)
    decisions = load_decisions(repo / "configs" / "decisions_v1.yaml")
    allocs = json.loads(
        json.dumps(
            __import__("yaml").safe_load((repo / "configs" / "compound_allocation.yaml").read_text("utf-8"))[
                "events"
            ]
        )
    )
    bundle = load_r2_frozen_bundle(bundle_dir)
    _, gold, gold_receipt = prepare_holdout_2025_datasets(
        bronze_root=bronze_2025,
        silver_root=repo / "silver_2025",
        gold_root=repo / "gold_2025",
        decisions=decisions,
        allocations=allocs,
        bundle=bundle,
        decisions_path=repo / "configs" / "decisions_v1.yaml",
        allocations_path=repo / "configs" / "compound_allocation.yaml",
    )
    elig_by_event = {r["event_id"]: r for r in gold_receipt["eligibility"]}
    engine = build_r2_forecast_engine(bundle)

    # Evaluate on a single dry primary event stint and verify exact match against predict_r2_stint_members.
    sub_gold = gold.loc[gold["session_id"].eq("2025_bahrain")].copy()
    sub_fc = evaluate_holdout_forecasts(
        sub_gold,
        engine=engine,
        b0_comp=_fake_b0(),
        decisions=decisions,
        eligibility_by_event=elig_by_event,
        mode="primary_c1_c5",
        gold_hash=gold_receipt["files"]["laps.parquet"]["sha256"],
        policy_sha256="policy_sha",
        pre_holdout_git_commit=FAKE_COMMIT,
        horizons=(5,),
    )
    rec = sub_fc["records"]["R2_h2"][0]
    stint = sub_gold.loc[sub_gold["stint_id"].eq(rec.stint_id)].sort_values("stint_lap")
    past = stint.loc[stint["stint_lap"] <= rec.t0]
    clean = past.loc[past["is_scored_lap"].eq(True)]
    tau_hist = clean["stint_lap"].to_numpy(dtype=np.float64)
    y_hist = clean["proxy_y"].to_numpy(dtype=np.float64)
    raw_e = clean["proxy_energy_index"].to_numpy(dtype=np.float64)
    q_bar_raw = float(np.mean(raw_e[tau_hist > rec.t0 - 3]))
    knots_raw = np.concatenate(
        [np.interp(np.arange(rec.t0 + 1, dtype=np.float64), tau_hist, raw_e), np.full(5, q_bar_raw)]
    )
    tau_eval = np.concatenate([tau_hist, np.arange(rec.t0 + 1, rec.t0 + 6, dtype=np.float64)])
    ref_shapes, _, _ = predict_r2_stint_members(
        bundle,
        compound_c=rec.instrument["resolved_compound"],
        tau_grid=tau_eval,
        raw_energy_knots=knots_raw,
        mode="primary_c1_c5",
        severity_arm="h2_causal_2023_2024",
        circuit_id="bahrain",
    )
    from apexpinn.models.stints import anchor_offset

    n_hist = len(tau_hist)
    ref_means = np.array(
        [anchor_offset(y_hist, ref_shapes[m, :n_hist])[0] + ref_shapes[m, -1] for m in range(30)]
    )
    assert np.max(np.abs(np.asarray(rec.member_means_s) - ref_means)) < 1e-10


def test_holdout_future_perturbation_zero_leakage_c6_isolation_and_oneshot_guard(
    tmp_path: Path, x64, monkeypatch
) -> None:
    repo_a, bundle_a, bronze_a = _setup_synthetic_holdout_workspace(
        tmp_path / "run_a", energy_shift=0.0, pit_duration_shift=0.0
    )
    repo_b, bundle_b, bronze_b = _setup_synthetic_holdout_workspace(
        tmp_path / "run_b", energy_shift=15.0, pit_duration_shift=8.0
    )

    monkeypatch.setattr(
        "apexpinn.eval.holdout_2025.build_pooled_b0_comparator",
        lambda **_kwargs: _fake_b0(),
    )

    out_a = repo_a / "out_holdout"
    rep_a = repo_a / "holdout_2025.md"
    rev_a = run_holdout_2025_evaluation(
        pre_holdout_git_commit=FAKE_COMMIT,
        repo_root=repo_a,
        bronze_root=bronze_a,
        silver_root=repo_a / "silver_2025",
        gold_root=repo_a / "gold_2025",
        bundle_dir=bundle_a,
        out_dir=out_a,
        report_path=rep_a,
        n_rollouts=8,
        n_bootstrap=4,
    )

    # 1. One-shot guard refuses second execution unless superseded flag + reason are supplied.
    with pytest.raises(FileExistsError, match="One-shot holdout guard"):
        run_holdout_2025_evaluation(
            pre_holdout_git_commit=FAKE_COMMIT,
            repo_root=repo_a,
            bronze_root=bronze_a,
            silver_root=repo_a / "silver_2025",
            gold_root=repo_a / "gold_2025",
            bundle_dir=bundle_a,
            out_dir=out_a,
            report_path=rep_a,
            n_rollouts=8,
            n_bootstrap=4,
        )

    # 2. C6 strict separation + verification manifest checks.
    ver_a = json.loads((out_a / "verification.json").read_text(encoding="utf-8"))
    assert ver_a["zero_c6_in_primary_forecasts"] is True
    assert ver_a["zero_c6_events_in_primary_strategy"] is True
    assert ver_a["key_alignment_primary"] is True
    assert ver_a["key_alignment_c6_sensitivity"] is True
    assert rev_a["eligibility_summary"]["n_configured"] == 24
    assert rev_a["eligibility_summary"]["excluded_events"] == ["2025_spielberg"]
    assert rev_a["strategy"]["primary_c1_c5"]["summary"]["n_total"] == 1  # bahrain only
    assert (
        rev_a["strategy"]["sensitivity_c6_to_c5"]["summary"]["n_total"] == 1
    )  # baku only (montreal excluded)

    # 3. Markdown check: clean headings, provenance SHA, zero Unicode em dash.
    md_text = rep_a.read_text(encoding="utf-8")
    assert "\u2014" not in md_text
    assert FAKE_COMMIT in md_text
    assert "configs/holdout_2025_r2_policy_v1.yaml" in md_text
    assert "Primary In-Domain C1..C5" in md_text
    assert "C6->C5 sensitivity only" in md_text
    assert (
        rev_a["forecasts"]["primary_c1_c5"]["summary"]["paired"]["5"]["R2_h2_vs_B0_unit"]["ci_status"]
        == "bootstrap_95"
    )

    # 4. Zero 2025 leakage into normalizer/pit loss/severity/offsets: compare run_a vs perturbed run_b.
    rev_b = run_holdout_2025_evaluation(
        pre_holdout_git_commit=FAKE_COMMIT,
        repo_root=repo_b,
        bronze_root=bronze_b,
        silver_root=repo_b / "silver_2025",
        gold_root=repo_b / "gold_2025",
        bundle_dir=bundle_b,
        out_dir=repo_b / "out_holdout",
        report_path=repo_b / "holdout_2025.md",
        n_rollouts=8,
        n_bootstrap=4,
    )
    bahrain_a = rev_a["strategy"]["primary_c1_c5"]["events"][0]
    bahrain_b = rev_b["strategy"]["primary_c1_c5"]["events"][0]
    assert bahrain_a["arms"]["r2_h2_mean"]["strategy_id"] == bahrain_b["arms"]["r2_h2_mean"]["strategy_id"]
    assert bahrain_a["pit_loss_median_s"] == bahrain_b["pit_loss_median_s"]
    assert bahrain_a["severity_scale"] == bahrain_b["severity_scale"]

    # 5. Future-perturbation invariance for rolling forecasts: perturb stint_lap > t0.
    decisions = load_decisions(repo_a / "configs" / "decisions_v1.yaml")
    bundle = load_r2_frozen_bundle(bundle_a)
    engine = build_r2_forecast_engine(bundle)
    gold_a = pd.read_parquet(repo_a / "gold_2025" / "laps.parquet")
    sub_orig = gold_a.loc[gold_a["session_id"].eq("2025_bahrain")].copy()
    sub_pert = sub_orig.copy(deep=True)
    future_mask = sub_pert["stint_lap"] > 4
    sub_pert.loc[future_mask, "proxy_energy_index"] = 999.0
    sub_pert.loc[future_mask, "obs_track_temp_c"] = 88.0
    sub_pert.loc[future_mask, "proxy_y"] += 50.0
    elig_map = {r["event_id"]: r for r in rev_a["eligibility"]}

    fc_orig = evaluate_holdout_forecasts(
        sub_orig,
        engine=engine,
        b0_comp=_fake_b0(),
        decisions=decisions,
        eligibility_by_event=elig_map,
        mode="primary_c1_c5",
        gold_hash="g",
        policy_sha256="p",
        pre_holdout_git_commit=FAKE_COMMIT,
        horizons=(5,),
    )
    fc_pert = evaluate_holdout_forecasts(
        sub_pert,
        engine=engine,
        b0_comp=_fake_b0(),
        decisions=decisions,
        eligibility_by_event=elig_map,
        mode="primary_c1_c5",
        gold_hash="g",
        policy_sha256="p",
        pre_holdout_git_commit=FAKE_COMMIT,
        horizons=(5,),
    )
    orig_t4 = [r for r in fc_orig["records"]["R2_h2"] if r.t0 == 4]
    pert_t4 = [r for r in fc_pert["records"]["R2_h2"] if r.t0 == 4]
    assert orig_t4 and len(orig_t4) == len(pert_t4)
    for r1, r2 in zip(orig_t4, pert_t4, strict=True):
        assert r1.y_pred == r2.y_pred
        assert r1.sigma_s == r2.sigma_s
        assert r1.member_means_s == r2.member_means_s
        assert r1.member_sigma_s == r2.member_sigma_s

    # 6. Single-race sparse stratum fallback (n_races == 1 must not raise ValueError).
    single_summary = _summarize_forecast_dict(fc_orig["records"], phi=decisions.phi_mid)
    pair_single = single_summary["paired"]["5"]["R2_h2_vs_B0_unit"]
    assert pair_single["n_races"] == 1
    assert pair_single["ci_status"] == "insufficient_races_lt_2"
    assert pair_single["ci95_low"] is None and pair_single["ci95_high"] is None
