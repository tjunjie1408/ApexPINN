"""Degradation table contracts and zero-fit loaders for saved M2/mid and B0 artifacts."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import yaml

from apexpinn.cloud.artifacts import digest, identity
from apexpinn.models.frozen import FrozenPredictor
from apexpinn.models.ode_model import ODEModel
from apexpinn.physics.residuals import COMPOUNDS, PhysicsParams
from apexpinn.sim.calibration import project_tables_monotone_pava
from apexpinn.train.trainer import LossWeights, TrainConfig

DRY_NOMINATION_KEYS = ("HARD", "MEDIUM", "SOFT")

SAVED_M2_MID_SOURCES: dict[str, dict[str, str]] = {
    "F1": {
        "job_dir": "data/colab_imports/t13_cloud_v1_run01_checkpoint_01/jobs/M2_F1_mid_main",
        "manifest_kind": "bundle",
        "bundle_manifest": "data/colab_imports/t13_cloud_v1_run01_checkpoint_01/bundle_manifest.json",
        "review": "data/colab_imports/t13_run01_checkpoint_01_report_with_s4/review.json",
    },
    "F2": {
        "job_dir": "data/colab_imports/t13_m2_f2_mid_run01_checkpoint_01/jobs/M2_F2_mid_main",
        "manifest_kind": "job",
    },
    "F3": {
        "job_dir": "data/colab_imports/t13_m2_f3_mid_run01_checkpoint_01/jobs/M2_F3_mid_main",
        "manifest_kind": "job",
    },
    "F4": {
        "job_dir": "data/colab_imports/t13_m2_f4_mid_run01_checkpoint_01/jobs/M2_F4_mid_main",
        "manifest_kind": "job",
    },
    "F5": {
        "job_dir": "data/colab_imports/t13_m2_f5_mid_run01_checkpoint_01/jobs/M2_F5_mid_main",
        "manifest_kind": "job",
    },
    "F6": {
        "job_dir": "data/kaggle_imports/f6_segment_164bb249f80d/verified/run/jobs/M2_F6_mid_main",
        "manifest_kind": "job",
    },
}


@dataclass(frozen=True, eq=False)
class DegTables:
    """Precomputed degradation tables [E, n_compounds, max_laps] consumed by simulate()."""

    values_s: np.ndarray
    member_noise_s: np.ndarray
    compound_names: tuple[str, ...]
    compound_offsets_s: tuple[float, ...]
    model_hash: str
    zero_anchored: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)
    table_config_hash: str | None = None

    def __post_init__(self) -> None:
        vals = np.asarray(self.values_s, dtype=np.float64)
        noise = np.asarray(self.member_noise_s, dtype=np.float64)
        if vals.ndim != 3:
            raise ValueError(f"values_s must have shape (E, n_compounds, max_laps), got {vals.shape}")
        n_members, n_compounds, max_laps = vals.shape
        if n_members < 1 or n_compounds < 2 or max_laps < 2:
            raise ValueError(f"DegTables requires E>=1, n_compounds>=2, max_laps>=2; got {vals.shape}")
        if not np.all(np.isfinite(vals)):
            raise ValueError("values_s must be finite")
        if noise.shape != (n_members,) or not np.all(np.isfinite(noise)) or np.any(noise < 0.0):
            raise ValueError(f"member_noise_s must have shape ({n_members},) and be finite >= 0")
        names = tuple(str(c) for c in self.compound_names)
        offsets = tuple(float(o) for o in self.compound_offsets_s)
        if len(names) != n_compounds:
            raise ValueError("compound_names length must match values_s.shape[1]")
        if len(offsets) != n_compounds or not all(np.isfinite(offsets)):
            raise ValueError("compound_offsets_s must be finite and match values_s.shape[1]")
        if not self.model_hash:
            raise ValueError("model_hash must be non-empty")
        object.__setattr__(self, "values_s", vals)
        object.__setattr__(self, "member_noise_s", noise)
        object.__setattr__(self, "compound_names", names)
        object.__setattr__(self, "compound_offsets_s", offsets)

    def verify_hash(self, expected_hash: str) -> None:
        """Enforce manifest hash equality before simulation (PROJECT section 5.3)."""
        if self.model_hash != expected_hash:
            raise ValueError(
                f"DegTables model_hash mismatch: got {self.model_hash!r}, expected {expected_hash!r}"
            )

    def verify_table_config_hash(self, expected_hash: str) -> None:
        """Enforce inference calibration/severity table configuration hash equality before simulation."""
        if not self.table_config_hash or self.table_config_hash != expected_hash:
            raise ValueError(
                "DegTables table_config_hash mismatch: "
                f"got {self.table_config_hash!r}, expected {expected_hash!r}"
            )


def make_linear_tables(
    slopes_s_per_lap: Sequence[float],
    *,
    offsets_s: Sequence[float] | None = None,
    max_laps: int = 70,
    noise_s: float | Sequence[float] = 0.0,
    compound_names: Sequence[str] | None = None,
    model_hash: str = "synthetic_linear",
) -> DegTables:
    """Build synthetic linear degradation tables g_c(tau) = offset_c + slope_c * tau for tau = 1..max_laps."""
    slopes = np.asarray(slopes_s_per_lap, dtype=np.float64)
    if slopes.ndim != 1 or slopes.size < 2 or not np.all(np.isfinite(slopes)):
        raise ValueError("slopes_s_per_lap must be a finite 1-D sequence of length >= 2")
    n_compounds = int(slopes.size)
    offs = (
        np.zeros(n_compounds, dtype=np.float64)
        if offsets_s is None
        else np.asarray(offsets_s, dtype=np.float64)
    )
    if offs.shape != (n_compounds,) or not np.all(np.isfinite(offs)):
        raise ValueError("offsets_s must match slopes_s_per_lap and be finite")
    if isinstance(noise_s, int | float | np.floating):
        noise_arr = np.array([float(noise_s)], dtype=np.float64)
    else:
        noise_arr = np.asarray(noise_s, dtype=np.float64)
    tau = np.arange(1, int(max_laps) + 1, dtype=np.float64)
    single = offs[:, None] + slopes[:, None] * tau[None, :]
    values = np.broadcast_to(single[None, :, :], (noise_arr.size, n_compounds, int(max_laps))).copy()
    names = (
        tuple(f"COMP_{i}" for i in range(n_compounds)) if compound_names is None else tuple(compound_names)
    )
    return DegTables(
        values_s=values,
        member_noise_s=noise_arr,
        compound_names=names,
        compound_offsets_s=tuple(float(x) for x in offs),
        model_hash=model_hash,
        zero_anchored=False,
        metadata={"kind": "synthetic_linear", "slopes_s_per_lap": [float(x) for x in slopes]},
    )


def _m2_template(method: dict[str, Any], learning_rate: float) -> ODEModel:
    spec = method["M2"]
    cfg = TrainConfig(
        n_steps=int(spec["steps"]),
        learning_rate=float(learning_rate),
        n_warm=int(spec["warm_steps"]),
        n_ramp=int(spec["ramp_steps"]),
        n_colloc=32,
        float64=True,
    )
    template = ODEModel.init(
        physics=PhysicsParams.from_constrained(k=0.3, rho=0.05, gamma=1.0, h_opt=0.5, kappa=0.5),
        train_cfg=cfg,
        weights=LossWeights(),
        rtol=float(spec["rtol"]),
        atol=float(spec["atol"]),
    )
    return jax.tree_util.tree_map(
        lambda leaf: leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf,
        template,
    )


def load_saved_m2_fold_ensemble(
    fold: str,
    *,
    phi_label: str = "mid",
    zero_anchor: bool = True,
    repo_root: str | Path = ".",
) -> tuple[FrozenPredictor, dict[str, Any]]:
    """Load and hash-verify one fold's saved 5-member M2/mid ensemble without refitting."""
    if phi_label != "mid":
        raise ValueError(f"only saved M2/mid six-fold checkpoints are covered here, got {phi_label!r}")
    if fold not in SAVED_M2_MID_SOURCES:
        raise ValueError(f"unknown fold {fold!r}; expected one of {sorted(SAVED_M2_MID_SOURCES)}")
    if not jax.config.x64_enabled:
        raise RuntimeError(
            "loading float64 M2 checkpoints requires jax.config.update('jax_enable_x64', True)"
        )

    root = Path(repo_root)
    info = SAVED_M2_MID_SOURCES[fold]
    job_dir = root / info["job_dir"]
    method = yaml.safe_load((root / "configs" / "t13_cloud_v1.yaml").read_text(encoding="utf-8"))
    selection = json.loads((job_dir / "selection.json").read_text(encoding="utf-8"))
    lr = float(selection["parameters"]["learning_rate"])

    if info["manifest_kind"] == "bundle":
        bundle = json.loads((root / info["bundle_manifest"]).read_text(encoding="utf-8"))
        review = json.loads((root / info["review"]).read_text(encoding="utf-8"))
        expected_hashes = [
            bundle["files"][f"jobs/M2_F1_mid_main/final/member_{m}/calibrated_model.eqx"]["sha256"]
            for m in range(5)
        ]
        saved_params = review["s4_recovery"]["diagnostics"]["member_parameters"]
    else:
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        expected_hashes = [job["files"][f"final/member_{m}/calibrated_model.eqx"] for m in range(5)]
        saved_params = job["diagnostics"]["member_parameters"]

    template = _m2_template(method, lr)
    models: list[ODEModel] = []
    actual_hashes: list[str] = []
    max_param_diff = 0.0
    for m_idx in range(5):
        eqx_path = job_dir / "final" / f"member_{m_idx}" / "calibrated_model.eqx"
        actual_sha = digest(eqx_path)
        if actual_sha != expected_hashes[m_idx]:
            raise ValueError(
                f"{fold} member {m_idx} SHA-256 mismatch: {actual_sha} != {expected_hashes[m_idx]}"
            )
        actual_hashes.append(actual_sha)
        model = eqx.tree_deserialise_leaves(eqx_path, template)
        ref = saved_params[m_idx]
        for attr in ("k", "rho", "gamma", "h_opt", "kappa"):
            diff = float(np.max(np.abs(np.asarray(getattr(model.physics, attr)) - np.asarray(ref[attr]))))
            max_param_diff = max(max_param_diff, diff)
            if diff > 1e-9:
                raise ValueError(f"{fold} member {m_idx} parameter {attr} disagrees with record by {diff}")
        models.append(model)

    predictor = FrozenPredictor.from_models(
        models,
        zero_anchor=zero_anchor,
        model_hash=identity({"fold": fold, "phi_label": phi_label, "member_sha256": actual_hashes}),
    )
    meta = {
        "fold": fold,
        "phi_label": phi_label,
        "job_dir": str(info["job_dir"]),
        "learning_rate": lr,
        "member_eqx_sha256": actual_hashes,
        "max_param_diff": max_param_diff,
        "member_noise_s": [float(m.noise_s) for m in models],
    }
    return predictor, meta


def recover_b0_fold_parameters(
    parquet_path: str | Path,
    gold_root: str | Path,
    *,
    folds: Sequence[str] = ("F1", "F2", "F3", "F4", "F5", "F6"),
    spread_tol: float = 1e-10,
) -> dict[str, dict[str, Any]]:
    """Recover exact B0 compound slopes and inferred noise_s from saved G1 forecasts without fitting."""
    b_df = pd.read_parquet(parquet_path)
    b0 = b_df.loc[b_df["model"] == "B0"].copy()
    if b0.empty:
        raise ValueError("no B0 rows found in baseline forecast parquet")

    recovered: dict[str, dict[str, Any]] = {}
    for fold in folds:
        gold = pd.read_parquet(Path(gold_root) / fold / "laps.parquet")
        test_gold = gold.loc[gold["split_fold"] == fold].copy()
        stint_compound = test_gold[["stint_id", "compound_c"]].drop_duplicates()

        scored = test_gold.loc[test_gold["is_scored_lap"].eq(True)].sort_values(
            ["stint_id", "stint_lap"], kind="stable"
        )
        scored["cum_n"] = scored.groupby("stint_id").cumcount() + 1
        scored["cum_tau"] = scored.groupby("stint_id")["stint_lap"].cumsum().astype(np.float64)
        scored["cum_y"] = scored.groupby("stint_id")["proxy_y"].cumsum().astype(np.float64)
        history_lookup = scored[["stint_id", "stint_lap", "cum_n", "cum_tau", "cum_y"]].rename(
            columns={"stint_lap": "t0"}
        )

        sub = b0.loc[b0["fold"] == fold].merge(stint_compound, on="stint_id", how="left")
        sub = sub.merge(history_lookup, on=["stint_id", "t0"], how="left")
        if sub[["compound_c", "cum_n", "cum_tau", "cum_y"]].isna().any().any():
            raise ValueError(f"{fold}: failed to align saved B0 forecasts with Gold stint history")

        n_hist = sub["cum_n"].to_numpy(dtype=np.float64)
        mean_tau = sub["cum_tau"].to_numpy(dtype=np.float64) / n_hist
        mean_y = sub["cum_y"].to_numpy(dtype=np.float64) / n_hist
        denom = sub["t0"].to_numpy(dtype=np.float64) + sub["horizon"].to_numpy(dtype=np.float64) - mean_tau
        if np.any(np.abs(denom) <= 1e-12):
            raise ValueError(f"{fold}: degenerate B0 algebraic slope denominator")
        sub["recovered_slope"] = (sub["y_pred"].to_numpy(dtype=np.float64) - mean_y) / denom
        sub["noise_lb"] = sub["sigma_s"].to_numpy(dtype=np.float64) / np.sqrt(1.0 + 1.0 / n_hist)

        slopes: dict[str, float] = {}
        origin_counts: dict[str, int] = {}
        spreads: dict[str, float] = {}
        for compound, group in sub.groupby("compound_c", sort=True):
            vals = group["recovered_slope"].to_numpy(dtype=np.float64)
            spread = float(np.max(vals) - np.min(vals))
            if spread > spread_tol:
                raise ValueError(
                    f"{fold}/{compound} recovered B0 slope spread {spread} exceeds tolerance {spread_tol}"
                )
            slopes[str(compound)] = float(np.median(vals))
            origin_counts[str(compound)] = int(len(vals))
            spreads[str(compound)] = spread

        recovered[fold] = {
            "slopes_by_compound": slopes,
            "origin_counts_by_compound": origin_counts,
            "slope_spreads": spreads,
            "missing_compounds": [c for c in COMPOUNDS if c not in slopes],
            "noise_s": float(np.min(sub["noise_lb"])),
            "parquet_sha256": digest(parquet_path),
            "model_hashes": sorted(
                {str(row["model_hash"]) for row in sub["instrument"].tolist() if "model_hash" in row}
            ),
        }
    return recovered


def _resolve_race_calibration(
    delta_b_step_s: float,
    compound_offsets_s: Sequence[float] | None,
    severity_scale: float,
) -> tuple[tuple[float, ...], float]:
    scale = float(severity_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("severity_scale must be finite and positive")
    if compound_offsets_s is None:
        step = float(delta_b_step_s)
        offsets = (0.0, -step, -2.0 * step)
    else:
        offsets = tuple(float(offset) for offset in compound_offsets_s)
    if len(offsets) != len(DRY_NOMINATION_KEYS) or not np.isfinite(offsets).all():
        raise ValueError("compound_offsets_s must contain three finite values")
    return offsets, scale


def _calibrate_race_values(
    values: np.ndarray,
    offsets: tuple[float, ...],
    severity_scale: float,
    monotone_project: bool,
    *,
    offset_dtype: np.dtype | None = None,
) -> np.ndarray:
    if monotone_project:
        values = project_tables_monotone_pava(values)
    scaled = np.asarray(values, dtype=np.float64) * severity_scale
    return np.add(scaled, np.asarray(offsets, dtype=np.float64)[None, :, None], dtype=offset_dtype)


def build_race_tables_from_m2(
    predictor: FrozenPredictor,
    allocation: Mapping[str, str],
    *,
    race_length: int,
    q_value: float,
    delta_b_step_s: float = 0.0,
    noise_mode: str = "calibrated_h5",
    zero_anchor: bool | None = None,
    compound_offsets_s: Sequence[float] | None = None,
    monotone_project: bool = False,
    severity_scale: float = 1.0,
) -> DegTables:
    """Build [E, 3, L] DegTables for a race's (HARD, MEDIUM, SOFT) nomination from saved M2."""
    if noise_mode not in ("calibrated_h5", "zero"):
        raise ValueError(f"unsupported noise_mode {noise_mode!r}")
    offsets, scale = _resolve_race_calibration(delta_b_step_s, compound_offsets_s, severity_scale)
    if zero_anchor is not None and bool(zero_anchor) != bool(predictor.zero_anchor):
        predictor = FrozenPredictor(
            models=predictor.models,
            model_hash=predictor.model_hash,
            zero_anchor=bool(zero_anchor),
        )
    tau_grid = np.arange(1, int(race_length) + 1, dtype=np.float64)
    c_names = tuple(str(allocation[key]) for key in DRY_NOMINATION_KEYS)
    shapes = np.stack(
        [
            np.asarray(
                predictor.degradation_table(
                    COMPOUNDS.index(name), tau_grid, q_value=q_value, compound_offset_s=0.0
                )
            )
            for name in c_names
        ],
        axis=1,
    )
    # Legacy offsets were added inside JAX at the predictor's precision.
    legacy_dtype = (
        shapes.dtype if compound_offsets_s is None and not monotone_project and scale == 1.0 else None
    )
    values = _calibrate_race_values(shapes, offsets, scale, monotone_project, offset_dtype=legacy_dtype)
    noise = (
        predictor.member_noise_s()
        if noise_mode == "calibrated_h5"
        else np.zeros(len(predictor.models), dtype=np.float64)
    )
    table_config_hash = identity(
        {
            "model": "M2",
            "model_hash": str(predictor.model_hash),
            "race_length": int(race_length),
            "compound_names": list(c_names),
            "compound_offsets_s": list(offsets),
            "monotone_project": bool(monotone_project),
            "severity_scale": float(scale),
            "noise_mode": str(noise_mode),
            "q_value": float(q_value),
            "zero_anchored": bool(predictor.zero_anchor),
        }
    )
    return DegTables(
        values_s=values,
        member_noise_s=noise,
        compound_names=c_names,
        compound_offsets_s=offsets,
        model_hash=predictor.model_hash,
        zero_anchored=bool(predictor.zero_anchor),
        table_config_hash=table_config_hash,
        metadata={
            "model": "M2",
            "q_value": float(q_value),
            "delta_b_step_s": float(delta_b_step_s),
            "noise_mode": noise_mode,
            "monotone_project": bool(monotone_project),
            "severity_scale": scale,
            "compound_offsets_s": offsets,
            "table_config_hash": table_config_hash,
        },
    )


def build_race_tables_from_b0(
    b0_fold_params: Mapping[str, Any],
    allocation: Mapping[str, str],
    *,
    race_length: int,
    delta_b_step_s: float = 0.0,
    noise_mode: str = "calibrated_h5",
    compound_offsets_s: Sequence[float] | None = None,
    monotone_project: bool = False,
    severity_scale: float = 1.0,
) -> DegTables | None:
    """Build [1, 3, L] DegTables from algebraically recovered B0 slopes, or None if compound missing."""
    if noise_mode not in ("calibrated_h5", "zero"):
        raise ValueError(f"unsupported noise_mode {noise_mode!r}")
    offsets, scale = _resolve_race_calibration(delta_b_step_s, compound_offsets_s, severity_scale)
    slopes_map = b0_fold_params["slopes_by_compound"]
    c_names = tuple(str(allocation[key]) for key in DRY_NOMINATION_KEYS)
    if any(name not in slopes_map for name in c_names):
        return None
    slopes = [float(slopes_map[name]) for name in c_names]
    lap_age = np.arange(int(race_length), dtype=np.float64)
    shapes = np.asarray(slopes, dtype=np.float64)[None, :, None] * lap_age
    values = _calibrate_race_values(shapes, offsets, scale, monotone_project)
    noise = (
        np.array([float(b0_fold_params["noise_s"])], dtype=np.float64)
        if noise_mode == "calibrated_h5"
        else np.zeros(1, dtype=np.float64)
    )
    hashes = b0_fold_params.get("model_hashes") or ["b0_recovered"]
    model_hash = str(hashes[0])
    table_config_hash = identity(
        {
            "model": "B0",
            "model_hash": model_hash,
            "race_length": int(race_length),
            "compound_names": list(c_names),
            "compound_offsets_s": list(offsets),
            "monotone_project": bool(monotone_project),
            "severity_scale": float(scale),
            "noise_mode": str(noise_mode),
            "slopes_s_per_lap": list(slopes),
        }
    )
    return DegTables(
        values_s=values,
        member_noise_s=noise,
        compound_names=c_names,
        compound_offsets_s=offsets,
        model_hash=model_hash,
        zero_anchored=True,
        table_config_hash=table_config_hash,
        metadata={
            "model": "B0",
            "slopes_s_per_lap": slopes,
            "delta_b_step_s": float(delta_b_step_s),
            "noise_mode": noise_mode,
            "monotone_project": bool(monotone_project),
            "severity_scale": scale,
            "compound_offsets_s": offsets,
            "table_config_hash": table_config_hash,
        },
    )


def derive_table_variant(
    tables: DegTables,
    *,
    variant: str,
    values_s: np.ndarray | None = None,
    member_noise_s: np.ndarray | None = None,
    compound_offsets_s: Sequence[float] | None = None,
    zero_anchored: bool | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> DegTables:
    """Return a derived DegTables variant with recalculated table_config_hash and metadata."""
    new_vals = np.array(tables.values_s if values_s is None else values_s, dtype=np.float64, copy=True)
    new_vals.flags.writeable = False
    new_noise = np.array(
        tables.member_noise_s if member_noise_s is None else member_noise_s,
        dtype=np.float64,
        copy=True,
    )
    new_noise.flags.writeable = False
    new_offsets = (
        tables.compound_offsets_s
        if compound_offsets_s is None
        else tuple(float(x) for x in compound_offsets_s)
    )
    new_zero = tables.zero_anchored if zero_anchored is None else bool(zero_anchored)
    extra_meta_copy = copy.deepcopy(dict(extra_metadata)) if extra_metadata else {}
    payload: dict[str, Any] = {
        "parent_table_config_hash": tables.table_config_hash,
        "model_hash": str(tables.model_hash),
        "variant": str(variant),
        "values_shape": list(new_vals.shape),
        "values_sha256": hashlib.sha256(np.ascontiguousarray(new_vals).tobytes()).hexdigest(),
        "noise_shape": list(new_noise.shape),
        "noise_sha256": hashlib.sha256(np.ascontiguousarray(new_noise).tobytes()).hexdigest(),
        "compound_offsets_s": list(new_offsets),
        "zero_anchored": new_zero,
    }
    if extra_meta_copy:
        payload["extra_metadata"] = extra_meta_copy
    new_hash = identity(payload)
    new_meta = copy.deepcopy(dict(tables.metadata))
    if extra_meta_copy:
        new_meta.update(copy.deepcopy(extra_meta_copy))
    new_meta["variant"] = str(variant)
    new_meta["parent_table_config_hash"] = tables.table_config_hash
    new_meta["table_config_hash"] = new_hash
    return replace(
        tables,
        values_s=new_vals,
        member_noise_s=new_noise,
        compound_offsets_s=new_offsets,
        zero_anchored=new_zero,
        metadata=new_meta,
        table_config_hash=new_hash,
    )
