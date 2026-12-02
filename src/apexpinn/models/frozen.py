"""Read-only frozen predictor wrapper for strategy simulation (PLAN T14, PROJECT section 5.3)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.models.ode_model import ODEModel
from apexpinn.physics.residuals import N_COMPOUNDS
from apexpinn.train.cloud_checkpoint import tree_digest


class FrozenPredictor(eqx.Module):
    """Frozen, read-only M2 ensemble exposing deterministic degradation tables only.

    Exposes no fit or update method. Optionally zero-anchors each member's curve per compound
    so unidentifiable steady-state gamma_c * (q - h_opt,c)^2 constant offsets absorbed by b_s
    during training never leak into cross-compound simulator comparisons.
    """

    models: tuple[ODEModel, ...]
    model_hash: str = eqx.field(static=True)
    zero_anchor: bool = eqx.field(static=True, default=True)

    @classmethod
    def from_models(
        cls,
        models: Sequence[ODEModel],
        *,
        zero_anchor: bool = True,
        model_hash: str | None = None,
    ) -> FrozenPredictor:
        model_tuple = tuple(models)
        if not model_tuple:
            raise ValueError("FrozenPredictor requires at least one member model")
        resolved_hash = model_hash or identity([tree_digest(m) for m in model_tuple])
        if not resolved_hash:
            raise ValueError("model_hash must be non-empty")
        return cls(models=model_tuple, model_hash=resolved_hash, zero_anchor=bool(zero_anchor))

    def member_noise_s(self) -> np.ndarray:
        """Per-member calibrated scale (seconds) in float64."""
        return np.array([float(m.noise_s) for m in self.models], dtype=np.float64)

    def degradation_table(
        self,
        compound_idx: int,
        tau_grid: ArrayLike,
        q_value: float = 0.5,
        *,
        compound_offset_s: float = 0.0,
    ) -> jax.Array:
        """Deterministic table of shape (E, len(tau_grid)) for one compound at scenario heat load q."""
        if isinstance(compound_idx, bool) or not 0 <= int(compound_idx) < N_COMPOUNDS:
            raise ValueError(f"compound_idx must be in [0, {N_COMPOUNDS}), got {compound_idx!r}")
        q_val = float(q_value)
        if not np.isfinite(q_val) or not 0.0 <= q_val <= 1.0:
            raise ValueError(f"q_value must be finite in [0, 1], got {q_value!r}")
        offset = float(compound_offset_s)
        if not np.isfinite(offset):
            raise ValueError(f"compound_offset_s must be finite, got {compound_offset_s!r}")

        tau_np = np.asarray(tau_grid, dtype=np.float64)
        if tau_np.ndim != 1 or tau_np.size == 0:
            raise ValueError(f"tau_grid must be a non-empty 1-D array, got shape {tau_np.shape}")
        if not np.all(np.isfinite(tau_np)) or np.any(tau_np <= 0.0) or np.any(np.diff(tau_np) < 0.0):
            raise ValueError("tau_grid must contain finite positive non-decreasing values")

        tau = jnp.asarray(tau_np, dtype=float)
        max_knot = max(1, int(np.ceil(float(tau_np[-1]))))
        q_knots = jnp.full((max_knot + 1,), q_val, dtype=tau.dtype)

        curves = jnp.stack([m.shape(int(compound_idx), q_knots, tau)[0] for m in self.models], axis=0)
        if self.zero_anchor:
            curves = curves - jnp.min(curves, axis=-1, keepdims=True)
        return curves + jnp.asarray(offset, dtype=curves.dtype)


def save_frozen_predictor(
    predictor: FrozenPredictor,
    model_path: str | Path,
    manifest_path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize FrozenPredictor leaves and write a SHA-256 bound manifest."""
    if not isinstance(predictor, FrozenPredictor):
        raise ValueError("predictor must be a FrozenPredictor")
    m_path = Path(model_path)
    man_path = Path(manifest_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(m_path, predictor)
    manifest = {
        "schema": "apexpinn.frozen_predictor/v1",
        "model_hash": predictor.model_hash,
        "file_sha256": digest(m_path),
        "n_members": len(predictor.models),
        "zero_anchor": bool(predictor.zero_anchor),
        "metadata": dict(metadata or {}),
    }
    write_json(man_path, manifest)
    return manifest


def load_frozen_predictor(
    model_path: str | Path,
    manifest_path: str | Path,
    template: FrozenPredictor,
    *,
    expected_model_hash: str | None = None,
) -> FrozenPredictor:
    """Verify file and model hashes against manifest before deserializing FrozenPredictor."""
    m_path = Path(model_path)
    man_path = Path(manifest_path)
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "apexpinn.frozen_predictor/v1":
        raise ValueError(f"unsupported frozen predictor manifest schema: {manifest.get('schema')!r}")
    if digest(m_path) != manifest.get("file_sha256"):
        raise ValueError("frozen predictor file SHA-256 mismatch against manifest")
    manifest_hash = manifest.get("model_hash")
    if template.model_hash != manifest_hash:
        raise ValueError("template model_hash mismatch against manifest")
    if expected_model_hash is not None and expected_model_hash != manifest_hash:
        raise ValueError("expected_model_hash mismatch against manifest")
    if len(template.models) != manifest.get("n_members"):
        raise ValueError("template member count mismatch against manifest")
    if bool(template.zero_anchor) != bool(manifest.get("zero_anchor")):
        raise ValueError("template zero_anchor mismatch against manifest")
    return eqx.tree_deserialise_leaves(m_path, template)
