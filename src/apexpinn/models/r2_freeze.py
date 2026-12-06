"""Zero-fit R2 (T14) 30-member frozen predictor packaging and 2025 pre-holdout interface."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import yaml

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.contracts import load_decisions
from apexpinn.data.gold import _decisions_hash
from apexpinn.models.frozen import FrozenPredictor, load_frozen_predictor, save_frozen_predictor
from apexpinn.models.ode_model import ODEModel
from apexpinn.physics.residuals import COMPOUNDS
from apexpinn.sim.c6_policy import (
    DEFAULT_HOLD_R2_POLICY_PATH,
    PRIMARY_STRATUM,
    VALID_MODES,
    load_holdout_r2_policy,
    resolve_allocation_for_strategy,
    resolve_compound_for_forecast,
)
from apexpinn.sim.calibration import (
    estimate_empirical_compound_offsets,
    estimate_past_season_circuit_severity,
    project_tables_monotone_pava,
)
from apexpinn.sim.pit_loss import estimate_circuit_pit_loss
from apexpinn.sim.tables import (
    DRY_NOMINATION_KEYS,
    DegTables,
    _m2_template,
    load_saved_m2_fold_ensemble,
)

SOURCE_FOLDS = ("F1", "F2", "F3", "F4", "F5", "F6")
DEFAULT_R2_BUNDLE_DIR = Path("data/frozen_predictors/r2_m2_v1_route_a_20261202")
DEFAULT_GOLD_MID_ROOT = Path("data/gold_development_frozen_v1/phi_mid")
DEFAULT_ROUTE_A_EVAL_PATH = Path("data/reviews/simulator_route_a_v2_20261123/route_a_eval.json")
DEFAULT_STAGE2_POOLED_PATH = Path("data/reviews/route_a_stage2_pooled_6fold_20261202/review.json")
PROTECTED_DIRS = ("configs", "experiments", "reports", "src", "scripts", "tests", "paper")
REQUIRED_RELEASE_FILES = (
    "static_spec.json",
    "normalizer.json",
    "calibration_sigma.json",
    "metrics_summary.json",
    "sha256_manifest.json",
)
SEVERITY_ARMS = ("unit", "h2_causal_2023_2024")


@dataclass(frozen=True)
class LoadedR2Bundle:
    """Verified, read-only R2 (T14) 30-member frozen bundle ready for evaluation."""

    bundle_dir: Path
    predictor: FrozenPredictor
    static_spec: dict[str, Any]
    normalizer: dict[str, Any]
    calibration_sigma: dict[str, Any]
    calibration_bundle: dict[str, Any]
    metrics_summary: dict[str, Any]
    sha256_manifest: dict[str, Any]


def _resolve_repo_path(path: str | Path, repo_root: Path) -> Path:
    p = Path(path)
    return p.resolve() if p.is_absolute() else (repo_root / p).resolve()


def _check_safe_out_dir(out_dir: Path, repo_root: Path) -> None:
    resolved_repo = repo_root.resolve()
    resolved_out = out_dir.resolve()
    for name in PROTECTED_DIRS:
        protected = (resolved_repo / name).resolve()
        if resolved_out == protected or resolved_out.is_relative_to(protected):
            raise ValueError(f"Refusing to write frozen R2 bundle inside protected directory: {resolved_out}")


def _clip_normalize(raw_values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    lo = float(lower)
    hi = float(upper)
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        raise ValueError(f"invalid normalization bounds: lower={lo!r}, upper={hi!r}")
    arr = np.asarray(raw_values, dtype=np.float64)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _require_x64() -> None:
    if not jax.config.x64_enabled:
        raise RuntimeError("R2 frozen predictor requires jax.config.update('jax_enable_x64', True)")


def _build_template_from_static_spec(static_spec: Mapping[str, Any]) -> FrozenPredictor:
    members = static_spec.get("members") or []
    if len(members) != 30:
        raise ValueError(f"expected 30 members in static_spec, got {len(members)}")
    templates: list[ODEModel] = []
    for item in members:
        method = {
            "M2": {
                "steps": int(item["steps"]),
                "warm_steps": int(item["warm_steps"]),
                "ramp_steps": int(item["ramp_steps"]),
                "rtol": float(item["rtol"]),
                "atol": float(item["atol"]),
            }
        }
        templates.append(_m2_template(method, float(item["learning_rate"])))
    return FrozenPredictor(
        models=tuple(templates),
        model_hash=str(static_spec["model_hash"]),
        zero_anchor=bool(static_spec["zero_anchor"]),
    )


def _summarize_development_sources(repo_root: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema": "apexpinn.r2_metrics_summary/v1",
        "holdout_2025_status": "SEALED_NOT_RUN",
        "evidence": "Observed",
    }
    ra_path = repo_root / DEFAULT_ROUTE_A_EVAL_PATH
    if ra_path.is_file():
        ra = json.loads(ra_path.read_text(encoding="utf-8"))
        summary["route_a_eval_v2"] = {
            "path": DEFAULT_ROUTE_A_EVAL_PATH.as_posix(),
            "sha256": digest(ra_path),
            "primary_global_m2_emp_pava_mean": ra.get("cohorts", {})
            .get("primary", {})
            .get("global_m2_emp_pava_mean"),
            "primary_global_m2_v1_db_0.3_mean": ra.get("cohorts", {})
            .get("primary", {})
            .get("global_m2_v1_db_0.3_mean"),
        }
    else:
        summary["route_a_eval_v2"] = {"status": "source_summary_absent"}

    pooled_path = repo_root / DEFAULT_STAGE2_POOLED_PATH
    if pooled_path.is_file():
        pooled = json.loads(pooled_path.read_text(encoding="utf-8"))
        summary["stage2_pooled_6fold"] = {
            "path": DEFAULT_STAGE2_POOLED_PATH.as_posix(),
            "sha256": digest(pooled_path),
            "verdict": pooled.get("verdict"),
            "failed_gates": pooled.get("failed_gates"),
            "primary_rmse_route_a_s": pooled.get("gates", {})
            .get("forecast_parity", {})
            .get("primary_rmse_route_a_s"),
            "primary_rmse_m2_v1_s": pooled.get("gates", {})
            .get("forecast_parity", {})
            .get("primary_rmse_m2_v1_s"),
        }
    else:
        summary["stage2_pooled_6fold"] = {"status": "source_summary_absent"}
    return summary


def _render_bundle_report(
    *,
    static_spec: Mapping[str, Any],
    normalizer: Mapping[str, Any],
    calibration_bundle: Mapping[str, Any],
    calibration_sigma: Mapping[str, Any],
    events_2025: Mapping[str, Any],
) -> str:
    offs = calibration_bundle["empirical_offsets"]
    all_dev = normalizer["all_dev"]
    n_primary_strat = sum(1 for row in events_2025.values() if row["strategy_runnable_primary"])
    n_sens_c6_forecast = sum(1 for row in events_2025.values() if row["has_c6"])
    n_sens_c6_strat = sum(1 for row in events_2025.values() if row["strategy_runnable_sensitivity"])
    lines = [
        "# R2 (T14) 30-Member Zero-Fit Frozen Predictor Bundle",
        "",
        f"- **Predictor ID**: `{static_spec['predictor_id']}` (`P2 = {static_spec['p2_rung']}`)",
        f"- **Holdout Execution Status**: `{static_spec['holdout_execution_status']}`",
        f"- **Model Hash**: `{static_spec['model_hash']}`",
        f"- **Ensemble**: `{static_spec['n_members']}` saved `M2_v1/mid` members "
        f"(`6` folds x `5` members, `zero_anchor={static_spec['zero_anchor']}`, PAVA enabled)",
        f"- **C6 Policy**: `{static_spec['c6_policy_id']}` "
        f"(`{24 - n_sens_c6_forecast}` non-C6 primary events, `{n_sens_c6_forecast}` C6 events)",
        f"- **Empirical Offsets (all 2023-2024 dev)**: `offsets_hms_s = {offs['offsets_hms_s']}` "
        f"(pairs HM/MH `{offs['n_pairs_hm']}/{offs['n_pairs_mh']}`, "
        f"MS/SM `{offs['n_pairs_ms']}/{offs['n_pairs_sm']}`)",
        f"- **All-Dev Raw Energy**: range `[{all_dev['lower']:.6f}, {all_dev['upper']:.6f}]`, "
        f"median `{all_dev['median_raw_energy']:.6f}`, dry scored laps `{all_dev['n_scored_dry_laps']}`",
        f"- **2025 Strategy Pre-Classification**: `{n_primary_strat}` runnable primary events, "
        f"`{n_sens_c6_strat}` runnable C6-to-C5 sensitivity events (`2025_montreal` pit loss `unsupported`)",
        f"- **Noise Scales Range**: `[{min(calibration_sigma['member_noise_s']):.6f}, "
        f"{max(calibration_sigma['member_noise_s']):.6f}] s` across `30` members",
        "",
        "| Event | Circuit | Raw (H/M/S) | C6 | Nonconsec. | Pit Status "
        "| H2 Scale | Strat. Prim. | Strat. C6->C5 |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for eid in sorted(events_2025):
        row = events_2025[eid]
        raw = row["raw_compounds"]
        comp_str = f"{raw['HARD']}/{raw['MEDIUM']}/{raw['SOFT']}"
        h2_scale = float(row["severity_arm_scales"]["h2_causal_2023_2024"])
        lines.append(
            f"| `{eid}` | `{row['circuit_id']}` | `{comp_str}` | `{row['has_c6']}` | "
            f"`{row['is_nonconsecutive']}` | `{row['pit_loss_status']}` | `{h2_scale:.4f}` | "
            f"`{row['strategy_runnable_primary']}` | `{row['strategy_runnable_sensitivity']}` |"
        )
    text = "\n".join(lines) + "\n"
    if "\u2014" in text:
        raise ValueError("Generated R2 bundle report contains forbidden Unicode em dash")
    return text


def build_r2_frozen_bundle(
    *,
    repo_root: str | Path = ".",
    out_dir: str | Path = DEFAULT_R2_BUNDLE_DIR,
    policy_path: str | Path = DEFAULT_HOLD_R2_POLICY_PATH,
    gold_root: str | Path = DEFAULT_GOLD_MID_ROOT,
    overwrite: bool = False,
    fold_loader: Callable[..., tuple[FrozenPredictor, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Assemble and verify the zero-fit R2 (T14) 30-member frozen predictor bundle."""
    _require_x64()
    resolved_repo = Path(repo_root).resolve()
    resolved_out = _resolve_repo_path(out_dir, resolved_repo)
    _check_safe_out_dir(resolved_out, resolved_repo)
    if (
        (resolved_out / "sha256_manifest.json").exists() or (resolved_out / "frozen_predictor.eqx").exists()
    ) and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing R2 bundle in {resolved_out}; pass --overwrite explicitly."
        )

    policy = load_holdout_r2_policy(policy_path, repo_root=resolved_repo)
    decisions_rel = Path(str(policy["decisions_path"]))
    decisions_path = decisions_rel if decisions_rel.is_absolute() else resolved_repo / decisions_rel
    decisions = load_decisions(decisions_path)
    if decisions.status != "frozen":
        raise ValueError(f"decisions must have status='frozen', got {decisions.status!r}")
    if _decisions_hash(decisions) != str(policy["decisions_sha256"]):
        raise ValueError("decisions SHA-256 mismatch against holdout policy")

    alloc_rel = Path(str(policy["compound_allocation_path"]))
    alloc_path = alloc_rel if alloc_rel.is_absolute() else resolved_repo / alloc_rel
    alloc_yaml = yaml.safe_load(alloc_path.read_text(encoding="utf-8"))
    allocations = dict((alloc_yaml or {}).get("events") or {})

    method_yaml = yaml.safe_load((resolved_repo / "configs" / "t13_cloud_v1.yaml").read_text("utf-8"))
    m2_spec = dict(method_yaml["M2"])

    loader = fold_loader or load_saved_m2_fold_ensemble
    models: list[ODEModel] = []
    members_meta: list[dict[str, Any]] = []
    folds_meta: dict[str, Any] = {}
    resolved_gold = _resolve_repo_path(gold_root, resolved_repo)

    fold_norms: dict[str, Any] = {}
    for fold in SOURCE_FOLDS:
        fold_pred, fold_meta = loader(fold, phi_label="mid", zero_anchor=True, repo_root=resolved_repo)
        if len(fold_pred.models) != 5:
            raise ValueError(f"{fold}: expected 5 members, got {len(fold_pred.models)}")
        eqx_hashes = list(fold_meta["member_eqx_sha256"])
        start_idx = len(models)
        for m_idx, model in enumerate(fold_pred.models):
            global_idx = start_idx + m_idx
            models.append(model)
            members_meta.append(
                {
                    "global_member_idx": global_idx,
                    "fold": fold,
                    "fold_member_idx": m_idx,
                    "learning_rate": float(fold_meta["learning_rate"]),
                    "noise_s": float(model.noise_s),
                    "eqx_sha256": str(eqx_hashes[m_idx]),
                    "steps": int(m2_spec["steps"]),
                    "warm_steps": int(m2_spec["warm_steps"]),
                    "ramp_steps": int(m2_spec["ramp_steps"]),
                    "rtol": float(m2_spec["rtol"]),
                    "atol": float(m2_spec["atol"]),
                }
            )
        folds_meta[fold] = {
            "job_dir": str(fold_meta["job_dir"]),
            "learning_rate": float(fold_meta["learning_rate"]),
            "member_slice": [start_idx, start_idx + 5],
            "member_eqx_sha256": eqx_hashes,
            "max_param_diff": float(fold_meta["max_param_diff"]),
        }

        man_path = resolved_gold / fold / "manifest.json"
        if not man_path.is_file():
            raise FileNotFoundError(f"Missing fold normalizer manifest: {man_path}")
        fold_manifest = json.loads(man_path.read_text(encoding="utf-8"))
        norm = fold_manifest["normalization"]
        fold_norms[fold] = {
            "lower": float(norm["lower"]),
            "upper": float(norm["upper"]),
            "training_q_mean": float(norm["training_q_mean"]),
            "n_train": int(norm["n_train"]),
            "training_circuits": list(norm["training_circuits"]),
            "manifest_sha256": digest(man_path),
        }

    gold_f1_path = resolved_gold / "F1" / "laps.parquet"
    if not gold_f1_path.is_file():
        raise FileNotFoundError(f"Missing development Gold parquet: {gold_f1_path}")
    gold_df = pd.read_parquet(gold_f1_path)
    if gold_df.empty or not gold_df["dataset_split"].eq("development").fillna(False).all():
        raise ValueError("R2 bundle calibration input must contain only development rows")

    dry_scored = gold_df.loc[
        gold_df["event_is_dry"].eq(True)
        & gold_df["is_scored_lap"].eq(True)
        & (~gold_df["proxy_telemetry_missing"].eq(True).fillna(False))
    ].copy()
    raw_e = dry_scored["proxy_energy_index"].to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(raw_e)
    dry_scored = dry_scored.loc[finite_mask].copy()
    if dry_scored.empty:
        raise ValueError("no finite dry scored rows in development Gold for normalizer summary")

    raw_vals = dry_scored["proxy_energy_index"].to_numpy(dtype=np.float64)
    all_dev_med = float(np.median(raw_vals))
    circuit_meds = {
        str(c): float(np.median(grp["proxy_energy_index"].to_numpy(dtype=np.float64)))
        for c, grp in dry_scored.groupby("circuit_id", sort=True)
    }

    offsets = estimate_empirical_compound_offsets(gold_df, exclude_fold=None, enforce_nonpositive=True)
    h2_cfg = policy["r2_predictor"]["severity_arms"]["h2_causal_2023_2024"]
    severity_est = estimate_past_season_circuit_severity(
        gold_df,
        target_season=int(h2_cfg["target_season"]),
        min_stint_laps=int(h2_cfg["min_stint_laps"]),
        min_stints=int(h2_cfg["min_stints"]),
        clip_bounds=(float(h2_cfg["clip_bounds"][0]), float(h2_cfg["clip_bounds"][1])),
    )

    holdout_events = sorted(decisions.holdout_events)
    holdout_circuits = sorted({eid.split("_", 1)[1] for eid in holdout_events})
    pit_estimates = estimate_circuit_pit_loss(gold_df, circuits=holdout_circuits)

    events_2025: dict[str, Any] = {}
    for eid in holdout_events:
        if eid not in allocations:
            raise ValueError(f"missing 2025 compound allocation for {eid}")
        alloc = allocations[eid]
        circuit_id = eid.split("_", 1)[1]
        prim_res = resolve_allocation_for_strategy(eid, alloc, mode=PRIMARY_STRATUM)
        sens_res = resolve_allocation_for_strategy(eid, alloc, mode="sensitivity_c6_to_c5")
        has_c6 = prim_res is None
        res_ref = sens_res if has_c6 else prim_res
        assert res_ref is not None
        pit = pit_estimates[circuit_id]
        sev = severity_est.get(circuit_id)
        h2_scale = float(sev.severity_scale) if sev is not None else 1.0
        sev_source = "known_2023_2024_circuit" if sev is not None else "unseen_fallback_1.0"
        pit_ok = pit.median_s is not None
        events_2025[eid] = {
            "event_id": eid,
            "circuit_id": circuit_id,
            "raw_compounds": dict(res_ref.raw_compounds),
            "has_c6": bool(has_c6),
            "is_nonconsecutive": bool(res_ref.is_nonconsecutive),
            "primary_resolution": None if prim_res is None else asdict(prim_res),
            "sensitivity_resolution": None if sens_res is None else asdict(sens_res),
            "pit_loss_status": str(pit.status),
            "pit_loss_n_usable": int(pit.n_usable_bracket),
            "pit_loss_median_s": pit.median_s,
            "severity_source": sev_source,
            "severity_arm_scales": {"unit": 1.0, "h2_causal_2023_2024": h2_scale},
            "strategy_runnable_primary": bool((not has_c6) and pit_ok),
            "strategy_runnable_sensitivity": bool(has_c6 and pit_ok),
        }

    bundle_model_hash = identity(
        {
            "predictor_id": str(policy["r2_predictor"]["predictor_id"]),
            "p2_rung": str(policy["p2_rung"]),
            "folds": {f: folds_meta[f]["member_eqx_sha256"] for f in SOURCE_FOLDS},
            "zero_anchor": True,
        }
    )
    predictor = FrozenPredictor.from_models(models, zero_anchor=True, model_hash=bundle_model_hash)

    resolved_out.mkdir(parents=True, exist_ok=True)
    frozen_eqx_path = resolved_out / "frozen_predictor.eqx"
    frozen_man_path = resolved_out / "frozen_predictor_manifest.json"
    save_frozen_predictor(
        predictor,
        frozen_eqx_path,
        frozen_man_path,
        metadata={
            "schema": "apexpinn.r2_frozen_bundle_eqx/v1",
            "predictor_id": str(policy["r2_predictor"]["predictor_id"]),
            "source_folds": list(SOURCE_FOLDS),
            "holdout_execution_status": str(policy["holdout_execution_status"]),
        },
    )

    static_spec = {
        "schema": "apexpinn.r2_static_spec/v1",
        "predictor_id": str(policy["r2_predictor"]["predictor_id"]),
        "p2_rung": str(policy["p2_rung"]),
        "phi_label": str(policy["phi_label"]),
        "phi": float(policy["phi"]),
        "holdout_execution_status": str(policy["holdout_execution_status"]),
        "c6_policy_id": str(policy["c6_policy"]["policy_id"]),
        "model_hash": bundle_model_hash,
        "zero_anchor": True,
        "monotone_project": "pava",
        "n_members": len(models),
        "compounds": list(COMPOUNDS),
        "folds": folds_meta,
        "members": members_meta,
        "policy_path": str(policy_path),
        "policy_sha256": digest(_resolve_repo_path(policy_path, resolved_repo)),
        "decisions_sha256": str(policy["decisions_sha256"]),
    }

    normalizer = {
        "schema": "apexpinn.r2_normalizer/v1",
        "proxy": "energy_index",
        "rule": str(policy["r2_predictor"]["normalizer_rule"]),
        "folds": fold_norms,
        "all_dev": {
            "lower": float(np.min(raw_vals)),
            "upper": float(np.max(raw_vals)),
            "median_raw_energy": all_dev_med,
            "n_scored_dry_laps": int(len(dry_scored)),
            "gold_f1_sha256": digest(gold_f1_path),
        },
        "circuit_raw_energy_median_s": circuit_meds,
        "unseen_circuit_fallback_raw_energy": all_dev_med,
    }

    calibration_sigma = {
        "schema": "apexpinn.r2_calibration_sigma/v1",
        "uncertainty_rule": "exact_equal_weight_gaussian_mixture_no_floor",
        "n_members": len(models),
        "member_noise_s": [float(m.noise_s) for m in models],
        "folds": [item["fold"] for item in members_meta],
    }

    calibration_bundle = {
        "schema": "apexpinn.r2_calibration_bundle/v1",
        "holdout_execution_status": str(policy["holdout_execution_status"]),
        "empirical_offsets": asdict(offsets),
        "circuit_severity": {k: asdict(v) for k, v in sorted(severity_est.items())},
        "unseen_circuit_severity_scale": 1.0,
        "pit_loss": {k: asdict(v) for k, v in sorted(pit_estimates.items())},
        "events_2025": events_2025,
    }

    metrics_summary = _summarize_development_sources(resolved_repo)
    report_text = _render_bundle_report(
        static_spec=static_spec,
        normalizer=normalizer,
        calibration_bundle=calibration_bundle,
        calibration_sigma=calibration_sigma,
        events_2025=events_2025,
    )

    write_json(resolved_out / "static_spec.json", static_spec)
    write_json(resolved_out / "normalizer.json", normalizer)
    write_json(resolved_out / "calibration_sigma.json", calibration_sigma)
    write_json(resolved_out / "calibration_bundle.json", calibration_bundle)
    write_json(resolved_out / "metrics_summary.json", metrics_summary)
    (resolved_out / "report.md").write_text(report_text, encoding="utf-8")

    payload_names = (
        "frozen_predictor.eqx",
        "frozen_predictor_manifest.json",
        "static_spec.json",
        "normalizer.json",
        "calibration_sigma.json",
        "calibration_bundle.json",
        "metrics_summary.json",
        "report.md",
    )
    manifest = {
        "schema": "apexpinn.r2_bundle_manifest/v1",
        "predictor_id": static_spec["predictor_id"],
        "model_hash": bundle_model_hash,
        "holdout_execution_status": str(policy["holdout_execution_status"]),
        "files": {
            name: {
                "bytes": int((resolved_out / name).stat().st_size),
                "sha256": digest(resolved_out / name),
            }
            for name in payload_names
        },
    }
    write_json(resolved_out / "sha256_manifest.json", manifest)

    reloaded = load_r2_frozen_bundle(resolved_out)
    grid = np.arange(1, 61, dtype=np.float64)
    for c_idx in range(len(COMPOUNDS)):
        t_orig = np.asarray(predictor.degradation_table(c_idx, grid, q_value=0.5))
        t_rest = np.asarray(reloaded.predictor.degradation_table(c_idx, grid, q_value=0.5))
        if not np.array_equal(t_orig, t_rest):
            raise RuntimeError(f"bitwise round-trip mismatch on compound index {c_idx}")

    manifest_sha = digest(resolved_out / "sha256_manifest.json")
    return {
        "schema": "apexpinn.r2_freeze_receipt/v1",
        "status": "FROZEN_PRE_HOLDOUT",
        "holdout_execution_status": str(policy["holdout_execution_status"]),
        "bundle_dir": str(resolved_out),
        "model_hash": bundle_model_hash,
        "n_members": len(models),
        "bitwise_roundtrip": True,
        "manifest_sha256": manifest_sha,
        "eqx_sha256": manifest["files"]["frozen_predictor.eqx"]["sha256"],
        "offsets_hms_s": list(offsets.offsets_hms_s),
        "n_2025_events": len(events_2025),
        "n_primary_strategy_runnable": sum(1 for r in events_2025.values() if r["strategy_runnable_primary"]),
        "n_c6_events": sum(1 for r in events_2025.values() if r["has_c6"]),
        "n_c6_strategy_runnable": sum(1 for r in events_2025.values() if r["strategy_runnable_sensitivity"]),
        "file_count": len(payload_names) + 1,
    }


def load_r2_frozen_bundle(bundle_dir: str | Path) -> LoadedR2Bundle:
    """Verify SHA-256 manifest and deserialize the 30-member R2 frozen bundle."""
    _require_x64()
    resolved = Path(bundle_dir).resolve()
    manifest_path = resolved / "sha256_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing sha256_manifest.json in {resolved}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "apexpinn.r2_bundle_manifest/v1":
        raise ValueError(f"unsupported R2 bundle manifest schema: {manifest.get('schema')!r}")

    files_map = manifest.get("files") or {}
    for req in (f for f in REQUIRED_RELEASE_FILES if f != "sha256_manifest.json"):
        if req not in files_map:
            raise ValueError(f"missing required release file {req!r} in R2 manifest")
    for name, item in files_map.items():
        path = resolved / name
        if not path.is_file():
            raise ValueError(f"missing R2 bundle payload: {name}")
        if path.stat().st_size != int(item["bytes"]) or digest(path) != str(item["sha256"]):
            raise ValueError(f"R2 bundle payload SHA-256/size mismatch: {name}")

    static_spec = json.loads((resolved / "static_spec.json").read_text(encoding="utf-8"))
    template = _build_template_from_static_spec(static_spec)
    predictor = load_frozen_predictor(
        resolved / "frozen_predictor.eqx",
        resolved / "frozen_predictor_manifest.json",
        template,
        expected_model_hash=str(manifest["model_hash"]),
    )
    return LoadedR2Bundle(
        bundle_dir=resolved,
        predictor=predictor,
        static_spec=static_spec,
        normalizer=json.loads((resolved / "normalizer.json").read_text(encoding="utf-8")),
        calibration_sigma=json.loads((resolved / "calibration_sigma.json").read_text(encoding="utf-8")),
        calibration_bundle=json.loads((resolved / "calibration_bundle.json").read_text(encoding="utf-8")),
        metrics_summary=json.loads((resolved / "metrics_summary.json").read_text(encoding="utf-8")),
        sha256_manifest=manifest,
    )


def _resolve_severity_scale(bundle: LoadedR2Bundle, circuit_id: str | None, severity_arm: str) -> float:
    if severity_arm not in SEVERITY_ARMS:
        raise ValueError(f"severity_arm must be one of {SEVERITY_ARMS}, got {severity_arm!r}")
    if severity_arm == "unit":
        return 1.0
    if circuit_id is None:
        return float(bundle.calibration_bundle.get("unseen_circuit_severity_scale", 1.0))
    sev_map = bundle.calibration_bundle["circuit_severity"]
    if circuit_id in sev_map:
        return float(sev_map[circuit_id]["severity_scale"])
    return float(bundle.calibration_bundle.get("unseen_circuit_severity_scale", 1.0))


def extract_r2_raw_race_values(
    bundle: LoadedR2Bundle,
    *,
    event_id: str,
    allocation: Mapping[str, str],
    race_length: int,
    mode: str = PRIMARY_STRATUM,
    raw_energy_index: float | None = None,
) -> tuple[np.ndarray, Any, tuple[str, ...], float, dict[str, float]] | None:
    """Evaluate uncalibrated pre-PAVA [30, 3, L] R2 shapes for one event."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    resolved_alloc = resolve_allocation_for_strategy(event_id, allocation, mode=mode)
    if resolved_alloc is None:
        return None

    circuit_id = str(event_id).split("_", 1)[1] if "_" in str(event_id) else None
    norm_cfg = bundle.normalizer
    raw_q = (
        float(raw_energy_index)
        if raw_energy_index is not None
        else float(
            norm_cfg["circuit_raw_energy_median_s"].get(
                circuit_id, norm_cfg["unseen_circuit_fallback_raw_energy"]
            )
        )
    )
    tau_grid = np.arange(1, int(race_length) + 1, dtype=np.float64)
    c_names = tuple(resolved_alloc.model_compounds[role] for role in DRY_NOMINATION_KEYS)
    c_indices = [COMPOUNDS.index(name) for name in c_names]

    fold_blocks: list[np.ndarray] = []
    q_by_fold: dict[str, float] = {}
    folds_spec = bundle.static_spec["folds"]
    folds_norm = norm_cfg["folds"]
    for fold in SOURCE_FOLDS:
        start_idx, end_idx = (int(x) for x in folds_spec[fold]["member_slice"])
        f_norm = folds_norm[fold]
        q_fold = float(_clip_normalize(np.array([raw_q]), f_norm["lower"], f_norm["upper"])[0])
        q_by_fold[fold] = q_fold
        slice_pred = FrozenPredictor(
            models=bundle.predictor.models[start_idx:end_idx],
            model_hash=bundle.predictor.model_hash,
            zero_anchor=bool(bundle.predictor.zero_anchor),
        )
        fold_shapes = np.stack(
            [
                np.asarray(
                    slice_pred.degradation_table(c_idx, tau_grid, q_value=q_fold, compound_offset_s=0.0)
                )
                for c_idx in c_indices
            ],
            axis=1,
        )
        fold_blocks.append(fold_shapes)

    return np.concatenate(fold_blocks, axis=0), resolved_alloc, c_names, raw_q, q_by_fold


def build_r2_race_tables(
    bundle: LoadedR2Bundle,
    *,
    event_id: str,
    allocation: Mapping[str, str],
    race_length: int,
    mode: str = PRIMARY_STRATUM,
    severity_arm: str = "h2_causal_2023_2024",
    raw_energy_index: float | None = None,
    noise_mode: str = "calibrated_h5",
) -> DegTables | None:
    """Build 30-member [30, 3, L] R2 strategy tables for one event under a declared C6 stratum."""
    if noise_mode not in ("calibrated_h5", "zero"):
        raise ValueError(f"unsupported noise_mode {noise_mode!r}")
    extracted = extract_r2_raw_race_values(
        bundle,
        event_id=event_id,
        allocation=allocation,
        race_length=race_length,
        mode=mode,
        raw_energy_index=raw_energy_index,
    )
    if extracted is None:
        return None
    raw_values, resolved_alloc, c_names, raw_q, q_by_fold = extracted
    circuit_id = str(event_id).split("_", 1)[1] if "_" in str(event_id) else None
    monotone_values = project_tables_monotone_pava(raw_values)
    sev_scale = _resolve_severity_scale(bundle, circuit_id, severity_arm)
    offsets = tuple(float(x) for x in bundle.calibration_bundle["empirical_offsets"]["offsets_hms_s"])
    calibrated = monotone_values * sev_scale + np.asarray(offsets, dtype=np.float64)[None, :, None]
    noise = (
        bundle.predictor.member_noise_s()
        if noise_mode == "calibrated_h5"
        else np.zeros(len(bundle.predictor.models), dtype=np.float64)
    )
    table_config_hash = identity(
        {
            "bundle_model_hash": str(bundle.static_spec["model_hash"]),
            "event_id": str(event_id),
            "mode": str(mode),
            "stratum": str(resolved_alloc.stratum),
            "race_length": int(race_length),
            "severity_arm": str(severity_arm),
            "severity_scale": float(sev_scale),
            "compound_names": list(c_names),
            "compound_offsets_s": list(offsets),
            "monotone_project": "pava",
            "zero_anchor": bool(bundle.predictor.zero_anchor),
            "noise_mode": str(noise_mode),
            "raw_energy_index": float(raw_q),
            "q_by_fold": q_by_fold,
        }
    )
    return DegTables(
        values_s=calibrated,
        member_noise_s=noise,
        compound_names=c_names,
        compound_offsets_s=offsets,
        model_hash=str(bundle.static_spec["model_hash"]),
        zero_anchored=bool(bundle.predictor.zero_anchor),
        table_config_hash=table_config_hash,
        metadata={
            "model": "R2",
            "predictor_id": bundle.static_spec["predictor_id"],
            "event_id": str(event_id),
            "stratum": resolved_alloc.stratum,
            "raw_compounds": resolved_alloc.raw_compounds,
            "model_compounds": resolved_alloc.model_compounds,
            "remapped_roles": resolved_alloc.remapped_roles,
            "is_nonconsecutive": resolved_alloc.is_nonconsecutive,
            "severity_arm": severity_arm,
            "severity_scale": sev_scale,
            "raw_energy_index": raw_q,
            "q_by_fold": q_by_fold,
            "monotone_project": True,
            "table_config_hash": table_config_hash,
        },
    )


def predict_r2_stint_members(
    bundle: LoadedR2Bundle,
    *,
    compound_c: str,
    tau_grid: np.ndarray,
    raw_energy_knots: np.ndarray,
    mode: str = PRIMARY_STRATUM,
    severity_arm: str = "unit",
    circuit_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Evaluate all 30 frozen members on one stint under declared C6 and fold-normalizer rules."""
    resolved_compound, resolution_reason = resolve_compound_for_forecast(compound_c, mode=mode)
    if resolved_compound is None:
        return None
    c_idx = COMPOUNDS.index(resolved_compound)
    sev_scale = _resolve_severity_scale(bundle, circuit_id, severity_arm)
    tau_arr = np.asarray(tau_grid, dtype=np.float64)
    knots_arr = np.asarray(raw_energy_knots, dtype=np.float64)
    tau_jnp = jnp.asarray(tau_arr, dtype=jnp.float64)

    shapes: list[np.ndarray] = []
    folds_spec = bundle.static_spec["folds"]
    folds_norm = bundle.normalizer["folds"]
    for fold in SOURCE_FOLDS:
        start_idx, end_idx = (int(x) for x in folds_spec[fold]["member_slice"])
        f_norm = folds_norm[fold]
        q_scaled = _clip_normalize(knots_arr, f_norm["lower"], f_norm["upper"])
        q_knots = jnp.asarray(q_scaled, dtype=jnp.float64)
        for model in bundle.predictor.models[start_idx:end_idx]:
            shape = np.asarray(model.shape(c_idx, q_knots, tau_jnp)[0], dtype=np.float64) * sev_scale
            shapes.append(shape)

    stacked = np.stack(shapes, axis=0)
    noise = bundle.predictor.member_noise_s()
    return (
        stacked,
        noise,
        {
            "raw_compound": str(compound_c),
            "model_compound": resolved_compound,
            "resolution_reason": resolution_reason,
            "mode": mode,
            "severity_arm": severity_arm,
            "severity_scale": sev_scale,
            "circuit_id": circuit_id,
        },
    )
