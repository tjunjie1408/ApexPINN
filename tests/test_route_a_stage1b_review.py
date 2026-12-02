"""No-fit unit and end-to-end tests for the Branch 2 Stage 1B H2 Go/No-Go gate evaluator."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.transfer import pack
from apexpinn.eval.protocol import ForecastRecord
from apexpinn.eval.route_a_eval import PRIMARY, SECONDARY
from apexpinn.eval.route_a_stage1_review import build_raw_route_a_race_tables
from apexpinn.eval.route_a_stage1b_review import (
    DEFAULT_HANDOFF_SPEC,
    LEARNED_ARM,
    STAGE1B_JOB_NAME,
    STAGE1B_MODE,
    UNIT_ARM,
    evaluate_stage1b_forecast_transfer,
    evaluate_stage1b_strategy_transfer,
)
from apexpinn.models.ode_route_a import CircuitSeverityODEModel, sample_route_a_prior_physics
from apexpinn.physics.monotone_residuals import MonotonePhysicsParams
from apexpinn.train.cloud_checkpoint import tree_digest
from apexpinn.train.route_a_study import REGULARIZERS, read_route_a_method
from apexpinn.train.trainer import TrainConfig


@pytest.fixture
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def test_raw_tables_unit_severity_override(x64) -> None:
    physics = MonotonePhysicsParams.from_constrained(
        k=0.3,
        rho=[0.02, 0.03, 0.04, 0.05, 0.06],
        gamma=1.0,
        h_opt=0.5,
        kappa=1.0,
        compound_delta_b=[-0.2, -0.1, 0.0, 0.08, 0.15],
    )
    base = CircuitSeverityODEModel.init(["spa", "baku"], physics=physics)
    raw_log = jnp.asarray([0.6, -0.6], dtype=jnp.float64)
    model = eqx.tree_at(lambda m: m.raw_log_severity, base, raw_log)
    allocation = {"HARD": "C2", "MEDIUM": "C3", "SOFT": "C4"}

    learned_tables, learned_audit = build_raw_route_a_race_tables(
        [model],
        allocation,
        circuit_id="spa",
        race_length=20,
        q_value=0.5,
        model_hash="h_learned",
        force_unit_severity=False,
    )
    unit_tables, unit_audit = build_raw_route_a_race_tables(
        [model],
        allocation,
        circuit_id="spa",
        race_length=20,
        q_value=0.5,
        model_hash="h_unit",
        force_unit_severity=True,
    )
    assert learned_audit["force_unit_severity"] is False
    assert unit_audit["force_unit_severity"] is True
    assert learned_audit["pava_applied"] is False
    assert unit_audit["pava_applied"] is False
    assert learned_audit["severities_used"][0] > 1.5
    assert unit_audit["severities_used"] == [pytest.approx(1.0)]
    assert float(learned_tables.values_s[0, 1, -1]) > float(unit_tables.values_s[0, 1, -1])
    for j in range(3):
        assert float(np.min(unit_tables.values_s[0, j])) == pytest.approx(
            unit_tables.compound_offsets_s[j], abs=1e-12
        )


def _h2_rec(model: str, event: str, stint: str, t0: int, y_true: float, y_pred: float) -> ForecastRecord:
    return ForecastRecord(
        model=model,
        fold=STAGE1B_MODE,
        event_id=event,
        stint_id=stint,
        t0=t0,
        horizon=5,
        target_stint_lap=t0 + 5,
        phi=0.06,
        y_true=y_true,
        y_pred=y_pred,
        sigma_s=1.0,
        member_means_s=(y_pred,),
        member_sigma_s=(1.0,),
        quantity={"target": "lap", "unit": "s"},
        population={"fold": STAGE1B_MODE, "event_id": event, "stint_id": stint, "t0_original_lap": t0},
        conditions={
            "phi": 0.06,
            "model": model,
            "validation_only": False,
            "evaluation_stage": "known_circuit_2024",
        },
        instrument={"gold_hash": "g", "normalization_hash": "n"},
    )


def test_stage1b_forecast_transfer_pass_fail_and_key_mismatch() -> None:
    learned = [
        _h2_rec("M2_route_a", "2024_spa", "s1", 5, 100.0, 100.5),
        _h2_rec("M2_route_a", "2024_bahrain", "s2", 6, 100.0, 100.5),
    ]
    unit_worse = [
        _h2_rec("M2_route_a/unit_severity", "2024_spa", "s1", 5, 100.0, 101.5),
        _h2_rec("M2_route_a/unit_severity", "2024_bahrain", "s2", 6, 100.0, 101.0),
    ]
    unit_better = [
        _h2_rec("M2_route_a/unit_severity", "2024_spa", "s1", 5, 100.0, 100.1),
        _h2_rec("M2_route_a/unit_severity", "2024_bahrain", "s2", 6, 100.0, 100.1),
    ]
    res_pass = evaluate_stage1b_forecast_transfer(
        learned,
        unit_worse,
        job_metrics=[
            {"conditions": {"horizon_actual_laps": 5}, "quantity": {"metric": "rmse"}, "value": 0.5}
        ],
        unit_job_metrics=[
            {
                "conditions": {"horizon_actual_laps": 5},
                "quantity": {"metric": "rmse"},
                "value": 1.2747548783981961,
            }
        ],
        bootstrap_draws=20,
    )
    assert res_pass["passed"] is True
    assert res_pass["max_job_metric_reconcile_diff"] < 1e-12
    assert [row["circuit_id"] for row in res_pass["primary_circuit_breakdown"]] == ["bahrain", "spa"]

    res_fail = evaluate_stage1b_forecast_transfer(learned, unit_better, bootstrap_draws=20)
    assert res_fail["passed"] is False

    with pytest.raises(ValueError, match="identical nonempty forecast keys"):
        evaluate_stage1b_forecast_transfer(learned, unit_worse[:1], bootstrap_draws=20)


def test_stage1b_strategy_transfer_checks_primary_2stop_cohort() -> None:
    def _arm(lap: int, n_stops: int, compounds: list[int]):
        return {
            "strategy_id": "test",
            "first_stop_lap": lap,
            "n_stops": n_stops,
            "compounds": compounds,
            "is_extreme_boundary": False,
            "is_min_stint_boundary": False,
        }

    def _ev(
        event_id: str,
        stratum: str,
        modal: int,
        act_lap: int,
        l_lap: int,
        l_st: int,
        u_lap: int,
        u_st: int,
    ):
        return {
            "event_id": event_id,
            "circuit_id": event_id.split("_", 1)[1],
            "stratum": stratum,
            "modal_clean_stops": modal,
            "actual_first_stop_median": act_lap,
            "arms": {
                f"{LEARNED_ARM}_mean": _arm(l_lap, l_st, [0, 1] if l_st == 1 else [0, 1, 1]),
                f"{LEARNED_ARM}_p90": _arm(l_lap, l_st, [0, 1]),
                f"{UNIT_ARM}_mean": _arm(u_lap, u_st, [0, 1]),
                f"{UNIT_ARM}_p90": _arm(u_lap, u_st, [0, 1]),
            },
            "h4": {
                "learned::global_boot_m2_ens5_mean": 0.90,
                "learned::global_pit_shift_m2_ens_mean": 0.99,
                "unit::global_boot_m2_ens5_mean": 0.91,
                "unit::global_pit_shift_m2_ens_mean": 0.99,
            },
        }

    base_other = [
        # 1-stop: learned gap worse (10 vs 5), must NOT fail 2-stop gate.
        _ev("2024_monza", PRIMARY, 1, 15, 25, 1, 20, 1),
        # secondary: ignored by 2-stop gate.
        _ev("2024_baku", SECONDARY, 2, 12, 24, 2, 13, 1),
    ]
    good = evaluate_stage1b_strategy_transfer([_ev("2024_spa", PRIMARY, 2, 11, 14, 2, 24, 1), *base_other])
    assert good["passed"] is True

    bad_stop = evaluate_stage1b_strategy_transfer(
        [_ev("2024_spa", PRIMARY, 2, 11, 14, 1, 14, 2), *base_other]
    )
    assert bad_stop["passed"] is False
    assert bad_stop["sub_gates"]["primary_2stop_stop_match_non_worse"]["passed"] is False

    bad_gap = evaluate_stage1b_strategy_transfer([_ev("2024_spa", PRIMARY, 2, 11, 24, 2, 14, 2), *base_other])
    assert bad_gap["passed"] is False
    assert bad_gap["sub_gates"]["primary_2stop_mean_gap_non_worse"]["passed"] is False


def _build_synthetic_stage1b_bundle(
    work_dir: Path,
    *,
    repo_root: Path,
    include_job_json: bool = True,
) -> tuple[Path, Path]:
    method_path = repo_root / "configs" / "m2_route_a_v1.yaml"
    method = read_route_a_method(method_path)
    handoff = json.loads((repo_root / DEFAULT_HANDOFF_SPEC).read_text(encoding="utf-8"))
    gold_path = repo_root / "data" / "gold_development_frozen_v1" / "phi_mid" / "F1" / "laps.parquet"
    gold_f1 = pd.read_parquet(gold_path)
    g2023 = gold_f1.loc[
        gold_f1["season"].eq(2023) & gold_f1["event_is_dry"].eq(True) & gold_f1["is_model_input_lap"].eq(True)
    ].copy()
    train_circuits = sorted(g2023["circuit_id"].astype(str).unique())
    train_events = sorted(g2023["session_id"].astype(str).unique())

    root = work_dir / "apexpinn_route_a_h2_2023_to_2024_mid_kaggle_v1"
    job_dir = root / "run" / "jobs" / STAGE1B_JOB_NAME
    job_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        root / "execution_identity.json",
        {
            "schema": "apexpinn.route_a_kaggle_execution/v1",
            "input_manifest_sha256": handoff["manifest_sha256"],
            "method_sha256": digest(method_path),
            "selection": {"mode": STAGE1B_MODE, "fold": None, "phi": "mid"},
            "device_policy": "single T4, Python 3.12, float64",
        },
    )
    write_json(
        root / "segments" / "segment_test000001.json",
        {
            "status": "JOB_COMPLETE" if include_job_json else "PAUSED",
            "selection": {"mode": STAGE1B_MODE, "fold": None, "phi": "mid"},
            "started_at": "2026-11-26T00:00:00+00:00",
            "ended_at": "2026-11-26T01:00:00+00:00",
            "target_hours": 10.0,
            "returncode": 0 if include_job_json else 75,
        },
    )

    if not include_job_json:
        for idx in range(6):
            write_json(job_dir / "trials" / f"trial_{idx:02d}" / "fit.json", {"status": "finished"})
        write_json(job_dir / "trials" / "trial_06" / "fit.json", {"status": "running"})
        out_dir = work_dir / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / "route_a_h2_2023_to_2024_mid_segment_paused01.zip"
        pack(root, [p for p in root.rglob("*") if p.is_file()], zip_path, kind="results")
        return zip_path, zip_path.with_name(zip_path.name + ".receipt.json")

    spec = method["M2_route_a"]
    params = {"learning_rate": 0.0001, **method["regularization"]}
    train_cfg = TrainConfig(
        n_steps=int(spec["steps"]),
        n_warm=int(spec["warm_steps"]),
        n_ramp=int(spec["ramp_steps"]),
        learning_rate=float(params["learning_rate"]),
        grad_clip=float(spec["grad_clip"]),
        log_every=int(spec["log_every"]),
        float64=True,
    )

    slopes = {cid: 0.04 + 0.01 * i for i, cid in enumerate(train_circuits)}
    emp_slopes = {cid: {"median_s_per_lap": slopes[cid], "n_stints": 20} for cid in train_circuits}
    log_sev_vals = jnp.linspace(-0.3, 0.3, len(train_circuits), dtype=jnp.float64)
    log_sev_vals = log_sev_vals - jnp.mean(log_sev_vals)
    slope_vec = [slopes[c] for c in train_circuits]
    sev_vec = [float(v) for v in np.exp(np.asarray(log_sev_vals, dtype=np.float64))]
    actual_r = float(np.corrcoef(sev_vec, slope_vec)[0, 1])

    members_diag = []
    final_fits = []
    for idx in range(5):
        seed = 20261123 + 10_000 * 7 + 1_000_000 + idx
        key = jax.random.key(seed)
        base_model = CircuitSeverityODEModel.init(
            train_circuits,
            physics=sample_route_a_prior_physics(jax.random.fold_in(key, 101)),
            train_cfg=train_cfg,
            rtol=float(spec["rtol"]),
            atol=float(spec["atol"]),
            **{name: float(params[name]) for name in REGULARIZERS},
        )
        # Ensure non-saturation interior values & strict monotone rho above 2x floor
        phys = MonotonePhysicsParams.from_constrained(
            k=0.25 + 0.02 * idx,
            rho=[0.02 + 0.01 * c + 0.001 * idx for c in range(5)],
            gamma=1.2,
            h_opt=0.5,
            kappa=0.8,
            compound_delta_b=[-0.15, -0.05, 0.0, 0.05, 0.12],
        )
        model = eqx.tree_at(lambda m: m.physics, base_model, phys)
        model = eqx.tree_at(lambda m: m.raw_log_severity, model, log_sev_vals)
        noise_scale = 0.75 + 0.01 * idx
        model = eqx.tree_at(lambda m: m.noise_s, model, jnp.asarray(noise_scale, dtype=jnp.float64))
        model = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf,
            model,
        )
        cal_path = job_dir / "final" / f"member_{idx}" / "calibrated_model.eqx"
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        eqx.tree_serialise_leaves(cal_path, model)
        write_json(
            job_dir / "calibration" / f"member_{idx}" / "calibration.json",
            {"member": idx, "seed": seed, "validation_scale_s": noise_scale},
        )
        sev_map = dict(zip(train_circuits, np.asarray(model.circuit_severity).tolist(), strict=True))
        rho = np.asarray(model.physics.rho, dtype=float)
        inc = np.diff(rho, prepend=0.0)
        delta_b = np.asarray(model.physics.compound_delta_b, dtype=float)
        members_diag.append(
            {
                "k": np.asarray(model.physics.k, dtype=float).tolist(),
                "rho": rho.tolist(),
                "rho_increments": inc.tolist(),
                "min_rho_margin_over_2x_floor": float(inc.min() - 2 * 1e-6),
                "gamma": np.asarray(model.physics.gamma, dtype=float).tolist(),
                "h_opt": np.asarray(model.physics.h_opt, dtype=float).tolist(),
                "kappa": float(model.physics.kappa),
                "compound_delta_b": delta_b.tolist(),
                "adjacent_delta_b_steps": np.diff(delta_b).tolist(),
                "circuit_severity": sev_map,
                "log_severity_sum": float(jnp.sum(model.log_severity)),
                "collapsed": False,
                "severity_slope_pearson_r": actual_r,
            }
        )
        final_fits.append(
            {
                "member": idx,
                "seed": seed,
                "calibrated_model_sha256": digest(cal_path),
                "state_sha256": tree_digest(model),
                "centered_stint_offset_means": {c: 0.0 for c in ("C1", "C2", "C3", "C4", "C5")},
            }
        )

    mean_sev = {c: float(np.mean([m["circuit_severity"][c] for m in members_diag])) for c in train_circuits}
    mean_sev_vec = [mean_sev[c] for c in train_circuits]
    ensemble_r = float(np.corrcoef(mean_sev_vec, slope_vec)[0, 1])
    by_circuit_compound = {}
    scored_stints = g2023.loc[g2023["is_scored_lap"].eq(True)].drop_duplicates("stint_id")
    for cid, grp in scored_stints.groupby("circuit_id"):
        by_circuit_compound[str(cid)] = grp["compound_c"].astype(str).value_counts().sort_index().to_dict()

    diagnostics = {
        "members": members_diag,
        "collapsed_members": 0,
        "ensemble_mean_severity": mean_sev,
        "empirical_circuit_slopes": emp_slopes,
        "paired_circuits": train_circuits,
        "severity_slope_pearson_r": ensemble_r,
        "support": {
            "stints_by_circuit_compound": by_circuit_compound,
            "compounds_connected_to_c3_by_circuit": ["C1", "C2", "C3", "C4", "C5"],
            "compounds_connected_to_c3_by_session_driver": ["C1", "C2", "C3", "C4", "C5"],
            "session_driver_groups": 365,
        },
    }
    write_json(job_dir / "diagnostics.json", diagnostics)
    write_json(
        job_dir / "selection.json",
        {"trial": 0, "parameters": params, "rmse_primary_s": 0.8},
    )
    write_json(
        job_dir / "splits.json",
        {
            "final_train_circuits": train_circuits,
            "final_normalization": {
                "training_events": train_events,
                "circuit_q_means": [[c, 0.5] for c in train_circuits],
            },
        },
    )

    sample_events = ("2024_spa", "2024_bahrain", "2024_monza")
    learned_rows = [
        _h2_rec("M2_route_a", ev_id, f"st_{i}", 5 + i, 90.0, 90.4) for i, ev_id in enumerate(sample_events)
    ]
    unit_rows = [
        _h2_rec("M2_route_a/unit_severity", ev_id, f"st_{i}", 5 + i, 90.0, 91.2)
        for i, ev_id in enumerate(sample_events)
    ]
    (job_dir / "forecasts.jsonl").write_text(
        "\n".join(json.dumps(asdict(r), sort_keys=True) for r in learned_rows) + "\n", encoding="utf-8"
    )
    (job_dir / "forecasts_unit_severity.jsonl").write_text(
        "\n".join(json.dumps(asdict(r), sort_keys=True) for r in unit_rows) + "\n", encoding="utf-8"
    )

    files_map = {
        path.relative_to(job_dir).as_posix(): digest(path)
        for path in sorted(job_dir.rglob("*"))
        if path.is_file()
    }
    job_payload = {
        "schema": "apexpinn.route_a_job/v1",
        "status": "finished",
        "population": {"dataset_split": "development", "mode": STAGE1B_MODE, "fold": None},
        "selection": {"trial": 0, "parameters": params},
        "trials": [{"trial": i, "status": "finished"} for i in range(8)],
        "calibration_fits": [{"member": i} for i in range(5)],
        "final_fits": final_fits,
        "diagnostics": diagnostics,
        "files": files_map,
        "metrics": [],
        "unit_severity_metrics": [],
    }
    write_json(job_dir / "job.json", job_payload)

    out_dir = work_dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "route_a_h2_2023_to_2024_mid_segment_abcd1234.zip"
    pack(root, [p for p in root.rglob("*") if p.is_file()], zip_path, kind="results")
    return zip_path, zip_path.with_name(zip_path.name + ".receipt.json")


def test_stage1b_end_to_end_export_zip_cli_and_fail_closed(x64, tmp_path: Path, capsys) -> None:
    repo_root = Path(".").resolve()
    zip_path, receipt_path = _build_synthetic_stage1b_bundle(tmp_path / "src_bundle", repo_root=repo_root)

    script_path = repo_root / "scripts" / "review_route_a_stage1b.py"
    spec = importlib.util.spec_from_file_location("review_route_a_stage1b", script_path)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    import_root = tmp_path / "imports" / zip_path.stem
    out_dir = tmp_path / "reviews" / "stage1b_out"
    rc = cli.main(
        [
            "--repo-root",
            str(repo_root),
            "--export-zip",
            str(zip_path),
            "--import-root",
            str(import_root),
            "--out",
            str(out_dir),
            "--n-rollouts",
            "8",
            "--n-bootstrap",
            "2",
            "--forecast-bootstrap-draws",
            "20",
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    stdout_json = json.loads(capsys.readouterr().out)
    assert stdout_json["out_dir"] == str(out_dir.resolve())

    assert (import_root / "import_verification.json").is_file()
    assert (out_dir / "review.json").is_file()
    assert (out_dir / "verification.json").is_file()
    report_path = out_dir / "report.md"
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "\u2014" not in report_text

    review = json.loads((out_dir / "review.json").read_text(encoding="utf-8"))
    verif = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
    sup = review["gates"]["strategy_transfer"]["support_disclosure"]
    assert len(review["sources"]["import_verification"]["job_checks"]["train_circuits"]) == 19
    assert sup["n_known_2024_circuits"] == 17
    assert verif["n_known_2024_events_included"] == 17
    assert verif["n_primary_events"] == 10
    assert verif["n_primary_2stop_events"] == 5
    assert verif["n_primary_1stop_events"] == 5
    assert verif["n_secondary_events"] == 7
    assert verif["excluded_unsupported_known_events"] == 0
    assert review["gates"]["physics_identifiability"]["passed"] is True, review["gates"][
        "physics_identifiability"
    ]["sub_gates"]
    assert review["gates"]["forecast_transfer"]["passed"] is True

    # Re-running with --export-zip into the same import_root must refuse overwrite.
    with pytest.raises(FileExistsError, match="already exists"):
        cli.main(
            [
                "--repo-root",
                str(repo_root),
                "--export-zip",
                str(zip_path),
                "--import-root",
                str(import_root),
                "--out",
                str(tmp_path / "reviews" / "dup"),
            ]
        )

    # Re-running cleanly via --import-dir succeeds without touching the archive again.
    out_dir_2 = tmp_path / "reviews" / "stage1b_recheck"
    rc2 = cli.main(
        [
            "--repo-root",
            str(repo_root),
            "--import-dir",
            str(import_root / "verified"),
            "--out",
            str(out_dir_2),
            "--n-rollouts",
            "8",
            "--n-bootstrap",
            "2",
            "--forecast-bootstrap-draws",
            "20",
            "--skip-h4",
        ]
    )
    assert rc2 == 0
    assert (out_dir_2 / "review.json").is_file()

    # Tampered SHA-256 fails closed.
    with pytest.raises(ValueError, match="differs from receipt"):
        cli.main(
            [
                "--repo-root",
                str(repo_root),
                "--export-zip",
                str(zip_path),
                "--import-root",
                str(tmp_path / "imports" / "bad_sha"),
                "--expected-sha256",
                "0" * 64,
            ]
        )

    # Paused segment without job.json reports exact 6/18 fit progress clearly.
    paused_zip, _ = _build_synthetic_stage1b_bundle(
        tmp_path / "paused_bundle", repo_root=repo_root, include_job_json=False
    )
    with pytest.raises(RuntimeError, match="6/18 finished"):
        cli.main(
            [
                "--repo-root",
                str(repo_root),
                "--export-zip",
                str(paused_zip),
                "--import-root",
                str(tmp_path / "imports" / "paused"),
            ]
        )
