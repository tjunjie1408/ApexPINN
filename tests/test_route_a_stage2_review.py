"""No-fit unit tests for the Branch 2 Stage 2 LOCO Go/No-Go gate evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.transfer import pack
from apexpinn.eval.route_a_eval import PRIMARY, SECONDARY
from apexpinn.eval.route_a_stage1_review import M2_V1_GLOBAL_ARM, RAW_ROUTE_A_ARM
from apexpinn.eval.route_a_stage2_review import (
    _check_safe_stage2_out_dir,
    _verify_and_locate_frozen_m2_v1_forecasts,
    default_handoff_spec_path,
    import_and_verify_stage2_export,
    render_stage2_fold_report,
    verify_stage2_import_dir,
)
from apexpinn.models.ode_route_a import CircuitSeverityODEModel, sample_route_a_prior_physics
from apexpinn.physics.monotone_residuals import MonotonePhysicsParams
from apexpinn.train.cloud_checkpoint import tree_digest
from apexpinn.train.route_a_study import REGULARIZERS, read_route_a_method
from apexpinn.train.trainer import TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _build_synthetic_stage2_bundle(
    work_dir: Path,
    *,
    fold: str = "F1",
    include_job_json: bool = True,
    selection_override: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    method_path = REPO_ROOT / "configs" / "m2_route_a_v1.yaml"
    method = read_route_a_method(method_path)
    handoff = json.loads(default_handoff_spec_path(fold, REPO_ROOT).read_text(encoding="utf-8"))
    train_circuits = ["austin", "baku", "barcelona", "budapest", "spa"]

    root = work_dir / f"apexpinn_route_a_{fold.lower()}_mid_kaggle_v1"
    job_dir = root / "run" / "jobs" / f"M2_route_a_{fold}_mid"
    job_dir.mkdir(parents=True, exist_ok=True)
    selection = selection_override or {"mode": "loco", "fold": fold, "phi": "mid"}
    write_json(
        root / "execution_identity.json",
        {
            "schema": "apexpinn.route_a_kaggle_execution/v1",
            "input_manifest_sha256": handoff["manifest_sha256"],
            "method_sha256": digest(method_path),
            "selection": selection,
            "device_policy": "single T4, Python 3.12, float64",
        },
    )
    write_json(
        root / "segments" / "segment_test000001.json",
        {
            "status": "JOB_COMPLETE" if include_job_json else "PAUSED",
            "selection": selection,
            "started_at": "2026-11-27T01:00:00+00:00",
            "ended_at": "2026-11-27T07:00:00+00:00",
            "target_hours": 10.0,
            "returncode": 0 if include_job_json else 75,
        },
    )

    if not include_job_json:
        for idx in range(5):
            write_json(job_dir / "trials" / f"trial_{idx:02d}" / "fit.json", {"status": "finished"})
        write_json(job_dir / "trials" / "trial_05" / "fit.json", {"status": "running"})
        out_dir = work_dir / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / f"route_a_{fold.lower()}_mid_segment_paused01.zip"
        pack(root, [p for p in root.rglob("*") if p.is_file()], zip_path, kind="results")
        return zip_path, zip_path.with_name(zip_path.name + ".receipt.json")

    spec = method["M2_route_a"]
    params = {"learning_rate": 0.0005, **method["regularization"]}
    train_cfg = TrainConfig(
        n_steps=int(spec["steps"]),
        n_warm=int(spec["warm_steps"]),
        n_ramp=int(spec["ramp_steps"]),
        learning_rate=float(params["learning_rate"]),
        grad_clip=float(spec["grad_clip"]),
        log_every=int(spec["log_every"]),
        float64=True,
    )
    log_sev = jnp.linspace(-0.2, 0.2, len(train_circuits), dtype=jnp.float64)
    log_sev = log_sev - jnp.mean(log_sev)

    members_diag = []
    final_fits = []
    for idx in range(5):
        seed = 100 + idx
        key = jax.random.key(seed)
        base = CircuitSeverityODEModel.init(
            train_circuits,
            physics=sample_route_a_prior_physics(jax.random.fold_in(key, 101)),
            train_cfg=train_cfg,
            rtol=float(spec["rtol"]),
            atol=float(spec["atol"]),
            **{name: float(params[name]) for name in REGULARIZERS},
        )
        phys = MonotonePhysicsParams.from_constrained(
            k=0.25,
            rho=[0.02 + 0.01 * c for c in range(5)],
            gamma=1.1,
            h_opt=0.5,
            kappa=0.8,
            compound_delta_b=[-0.1, -0.05, 0.0, 0.05, 0.1],
        )
        model = eqx.tree_at(lambda m: m.physics, base, phys)
        model = eqx.tree_at(lambda m: m.raw_log_severity, model, log_sev)
        model = eqx.tree_at(lambda m: m.noise_s, model, jnp.asarray(0.75, dtype=jnp.float64))
        model = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf,
            model,
        )
        cal_path = job_dir / "final" / f"member_{idx}" / "calibrated_model.eqx"
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        eqx.tree_serialise_leaves(cal_path, model)
        sev_map = dict(zip(train_circuits, np.asarray(model.circuit_severity).tolist(), strict=True))
        rho = np.asarray(model.physics.rho, dtype=float)
        delta_b = np.asarray(model.physics.compound_delta_b, dtype=float)
        members_diag.append(
            {
                "k": np.asarray(model.physics.k, dtype=float).tolist(),
                "rho": rho.tolist(),
                "rho_increments": np.diff(rho, prepend=0.0).tolist(),
                "min_rho_margin_over_2x_floor": 0.005,
                "gamma": np.asarray(model.physics.gamma, dtype=float).tolist(),
                "h_opt": np.asarray(model.physics.h_opt, dtype=float).tolist(),
                "kappa": float(model.physics.kappa),
                "compound_delta_b": delta_b.tolist(),
                "adjacent_delta_b_steps": np.diff(delta_b).tolist(),
                "circuit_severity": sev_map,
                "log_severity_sum": float(jnp.sum(model.log_severity)),
                "collapsed": False,
                "severity_slope_pearson_r": 0.9,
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

    diagnostics = {
        "members": members_diag,
        "collapsed_members": 0,
        "paired_circuits": train_circuits,
        "empirical_circuit_slopes": {c: {"median_s_per_lap": 0.05, "n_stints": 10} for c in train_circuits},
        "ensemble_mean_severity": members_diag[0]["circuit_severity"],
        "severity_slope_pearson_r": 0.9,
        "support": {
            "compounds_connected_to_c3_by_circuit": ["C1", "C2", "C3", "C4", "C5"],
            "compounds_connected_to_c3_by_session_driver": ["C1", "C2", "C3", "C4", "C5"],
        },
    }
    write_json(job_dir / "diagnostics.json", diagnostics)
    write_json(job_dir / "selection.json", {"trial": 0, "parameters": params, "rmse_primary_s": 0.8})
    write_json(
        job_dir / "splits.json",
        {
            "final_train_circuits": train_circuits,
            "final_normalization": {
                "test_fold": fold,
                "training_circuits": train_circuits,
                "training_events": [f"2023_{c}" for c in train_circuits],
                "training_q_mean": 0.35,
            },
        },
    )
    (job_dir / "forecasts.jsonl").write_text('{"event_id":"2023_bahrain"}\n', encoding="utf-8")

    files_map = {
        p.relative_to(job_dir).as_posix(): digest(p) for p in sorted(job_dir.rglob("*")) if p.is_file()
    }
    write_json(
        job_dir / "job.json",
        {
            "schema": "apexpinn.route_a_job/v1",
            "status": "finished",
            "population": {"dataset_split": "development", "mode": "loco", "fold": fold},
            "selection": {"trial": 0, "parameters": params},
            "trials": [{"trial": i, "status": "finished"} for i in range(8)],
            "calibration_fits": [{"member": i} for i in range(5)],
            "final_fits": final_fits,
            "diagnostics": diagnostics,
            "files": files_map,
            "metrics": [],
        },
    )
    out_dir = work_dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"route_a_{fold.lower()}_mid_segment_abcd1234.zip"
    pack(root, [p for p in root.rglob("*") if p.is_file()], zip_path, kind="results")
    return zip_path, zip_path.with_name(zip_path.name + ".receipt.json")


def test_stage2_import_verification_happy_and_fail_closed(x64, tmp_path: Path) -> None:
    zip_path, _ = _build_synthetic_stage2_bundle(tmp_path / "good", fold="F1")
    import_root = tmp_path / "imports" / "f1_good"
    verified_dir, verif = import_and_verify_stage2_export(
        zip_path, fold="F1", import_root=import_root, repo_root=REPO_ROOT
    )
    assert verif["archive"]["sha256"] == digest(zip_path)
    assert verif["job_checks"]["fold"] == "F1"
    assert verif["job_checks"]["fit_slots_finished"] == 18

    with pytest.raises(FileExistsError, match="already exists"):
        import_and_verify_stage2_export(zip_path, fold="F1", import_root=import_root, repo_root=REPO_ROOT)

    # Wrong fold fails closed.
    with pytest.raises(ValueError, match="Expected Stage 2 selection"):
        verify_stage2_import_dir(verified_dir, fold="F2", repo_root=REPO_ROOT)

    # Tampered payload fails closed.
    (verified_dir / "run" / "jobs" / "M2_route_a_F1_mid" / "forecasts.jsonl").write_text(
        "tampered\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_stage2_import_dir(verified_dir, fold="F1", repo_root=REPO_ROOT)

    # Incomplete paused archive without job.json fails closed with slot progress.
    paused_zip, _ = _build_synthetic_stage2_bundle(tmp_path / "paused", fold="F1", include_job_json=False)
    with pytest.raises(RuntimeError, match="5/18 finished"):
        import_and_verify_stage2_export(
            paused_zip, fold="F1", import_root=tmp_path / "imports" / "paused", repo_root=REPO_ROOT
        )


def test_verify_frozen_m2_v1_forecasts_supports_bundle_and_job_layouts() -> None:
    p_f1, m_f1 = _verify_and_locate_frozen_m2_v1_forecasts("F1", REPO_ROOT)
    assert p_f1.is_file()
    assert m_f1["manifest_kind"] == "bundle"
    assert m_f1["cell_key"] == "M2/F1/mid"

    p_f2, m_f2 = _verify_and_locate_frozen_m2_v1_forecasts("F2", REPO_ROOT)
    assert p_f2.is_file()
    assert m_f2["manifest_kind"] == "job"
    assert m_f2["cell_key"] == "M2/F2/mid"


def test_stage2_report_and_protected_path_guards(tmp_path: Path) -> None:
    for rel in (
        "experiments/s1",
        "data/reviews/route_a_stage1_f4_review_20261125",
        "data/reviews/route_a_stage1b_h2_review_20261127",
        "configs",
    ):
        with pytest.raises(ValueError, match="refusing to write"):
            _check_safe_stage2_out_dir(REPO_ROOT / rel / "sub", REPO_ROOT)

    sample_arm = {
        "n_events": 1,
        "hard_usage_rate": 1.0,
        "gap_median_laps": 4.0,
        "gap_mean_laps": 4.0,
        "modal_stop_agreement_rate": 1.0,
        "two_stop_rate": 0.0,
    }
    review = {
        "fold": "F1",
        "verdict": "PASS",
        "failed_gates": [],
        "wall_time_s": 12.34,
        "conditions": {
            "n_rollouts": 256,
            "seed": 0,
            "selection": {"trial": 0, "parameters": {"learning_rate": 1e-3}},
        },
        "gates": {
            "physics_identifiability": {
                "sub_gates": {
                    "zero_collapsed_members": {
                        "passed": True,
                        "collapsed_members_count": 0,
                        "all_parameters_finite": True,
                    },
                    "non_saturation_at_bounds": {
                        "passed": True,
                        "min_k": 0.1,
                        "max_k": 1.0,
                        "min_kappa": 0.5,
                        "min_h_opt": 0.3,
                        "max_h_opt": 0.8,
                    },
                    "strict_wear_ordering_above_2x_floor": {
                        "passed": True,
                        "min_rho_margin_over_2x_floor": 0.01,
                    },
                    "gauges_and_centered_stint_residuals": {
                        "passed": True,
                        "max_abs_log_severity_sum": 0.0,
                        "max_abs_centered_stint_offset_mean": 0.0,
                    },
                    "severity_slope_pearson_r_gt_0p5": {
                        "passed": True,
                        "ensemble_pearson_r": 0.85,
                        "n_paired_circuits": 19,
                    },
                    "adjacent_compound_delta_b_bounds": {
                        "passed": True,
                        "min_step_s": -0.1,
                        "max_step_s": 0.1,
                    },
                }
            },
            "forecast_parity": {
                "passed": True,
                "primary_horizon": 5,
                "primary_m2_v1_rmse_ratio_minus_one": -0.05,
                "primary_rmse_route_a_s": 0.90,
                "primary_rmse_m2_v1_s": 0.95,
                "primary_rmse_b0_s": 0.90,
                "horizons": {
                    "5": {
                        "n_forecasts": 2292,
                        "M2_route_a": {"rmse": 0.90, "crps": 0.50, "coverage_90": 0.95},
                        "references": {
                            "M2_v1": {
                                "rmse": 0.95,
                                "rel_rmse_reduction": 0.05,
                                "ci95_low": 0.01,
                                "ci95_high": 0.09,
                            },
                            "B0": {
                                "rmse": 0.90,
                                "rel_rmse_reduction": 0.0,
                                "ci95_low": -0.02,
                                "ci95_high": 0.02,
                            },
                        },
                    }
                },
            },
            "raw_strategy_sanity": {
                "n_primary_events": 1,
                "n_secondary_events": 1,
                "primary_arms": {f"{RAW_ROUTE_A_ARM}_mean": sample_arm},
                "secondary_arms": {f"{RAW_ROUTE_A_ARM}_mean": sample_arm},
                "all_events_arms": {f"{RAW_ROUTE_A_ARM}_mean": {**sample_arm, "n_events": 2}},
                "sub_gates": {
                    "hard_usage_at_least_40pct": {"passed": True, "route_a_raw_hard_usage_rate": 1.0},
                    "s5b_alignment_vs_m2_v1": {"passed": True},
                    "h4_tau_vs_m2_v1": {
                        "passed": True,
                        "route_a_raw": {
                            "global_boot_m2_ens5_mean": {"mean_tau": 0.95, "min_tau": 0.90},
                            "global_pit_shift_m2_ens_mean": {"mean_tau": 0.99, "min_tau": 0.98},
                        },
                        "m2_v1_db_0.3": {
                            "global_boot_m2_ens5_mean": {"mean_tau": 0.92, "min_tau": 0.88},
                            "global_pit_shift_m2_ens_mean": {"mean_tau": 0.99, "min_tau": 0.98},
                        },
                    },
                },
            },
        },
        "fold_events": [
            {
                "event_id": "2023_bahrain",
                "stratum": PRIMARY,
                "modal_clean_stops": 2,
                "actual_first_stop_median": 15,
                "arms": {
                    f"{RAW_ROUTE_A_ARM}_mean": {"strategy_id": "2S_HSM_L15_35"},
                    f"{M2_V1_GLOBAL_ARM}_mean": {"strategy_id": "1S_SM_L25"},
                    "global_m2_emp_pava_mean": {"strategy_id": "2S_HMM_L15_40"},
                },
                "h4": {
                    "route_a_raw::global_boot_m2_ens5_mean": 0.95,
                    "m2_v1_db_0.3::global_boot_m2_ens5_mean": 0.92,
                },
            },
            {
                "event_id": "2024_suzuka",
                "stratum": SECONDARY,
                "modal_clean_stops": 2,
                "actual_first_stop_median": 16,
                "arms": {
                    f"{RAW_ROUTE_A_ARM}_mean": {"strategy_id": "1S_HM_L20"},
                    f"{M2_V1_GLOBAL_ARM}_mean": {"strategy_id": "1S_MH_L20"},
                    "global_m2_emp_pava_mean": {"strategy_id": "1S_HM_L20"},
                },
                "h4": {},
            },
        ],
    }
    report = render_stage2_fold_report(review)
    assert "\u2014" not in report
    assert "loco / F1 / mid" in report
    assert "secondary" in report
