"""Route A physics with ordered base wear rates and compound pace offsets."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from apexpinn.physics.residuals import (
    N_COMPOUNDS,
    POSITIVITY_FLOOR,
    _check_per_compound,
    _inverse_softplus,
    _per_compound,
)

_C3_IDX = 2


class MonotonePhysicsParams(eqx.Module):
    """Raw Route A parameters in C1 through C5 order, with C3 pace fixed at zero."""

    raw_k: jax.Array
    raw_rho_base: jax.Array
    raw_rho_deltas: jax.Array
    raw_gamma: jax.Array
    raw_h_opt: jax.Array
    raw_kappa: jax.Array
    raw_delta_b_free: jax.Array

    @property
    def k(self) -> jax.Array:
        return POSITIVITY_FLOOR + jax.nn.softplus(self.raw_k)

    @property
    def rho(self) -> jax.Array:
        rho_base = POSITIVITY_FLOOR + jax.nn.softplus(self.raw_rho_base)
        deltas = POSITIVITY_FLOOR + jax.nn.softplus(self.raw_rho_deltas)
        return jnp.concatenate([rho_base[None], rho_base + jnp.cumsum(deltas)])

    @property
    def gamma(self) -> jax.Array:
        return jax.nn.softplus(self.raw_gamma)

    @property
    def h_opt(self) -> jax.Array:
        return jax.nn.sigmoid(self.raw_h_opt)

    @property
    def kappa(self) -> jax.Array:
        return jax.nn.softplus(self.raw_kappa)

    @property
    def compound_delta_b(self) -> jax.Array:
        c3_offset = jnp.zeros(1, dtype=self.raw_delta_b_free.dtype)
        return jnp.concatenate([self.raw_delta_b_free[:_C3_IDX], c3_offset, self.raw_delta_b_free[_C3_IDX:]])

    @classmethod
    def from_constrained(
        cls,
        k: ArrayLike,
        rho: ArrayLike,
        gamma: ArrayLike,
        h_opt: ArrayLike,
        kappa: ArrayLike,
        compound_delta_b: ArrayLike | None = None,
    ) -> MonotonePhysicsParams:
        """Build from physical values in C1 through C5 order."""
        k_arr = _per_compound("k", k)
        rho_arr = _per_compound("rho", rho)
        gamma_arr = _per_compound("gamma", gamma)
        h_opt_arr = _per_compound("h_opt", h_opt)
        kappa_arr = np.asarray(kappa, dtype=np.float64)
        if kappa_arr.ndim != 0 or not np.isfinite(kappa_arr) or kappa_arr <= 0:
            raise ValueError(f"kappa must be a finite scalar > 0, got {kappa!r}")

        floor_rule = f"> POSITIVITY_FLOOR ({POSITIVITY_FLOOR})"
        _check_per_compound("k", k_arr, k_arr > POSITIVITY_FLOOR, floor_rule)
        _check_per_compound("rho", rho_arr, rho_arr > POSITIVITY_FLOOR, floor_rule)
        rho_deltas = np.diff(rho_arr)
        if not np.all(rho_deltas > POSITIVITY_FLOOR):
            raise ValueError(f"rho must increase from C1 through C5 with each adjacent gap {floor_rule}")
        _check_per_compound("gamma", gamma_arr, gamma_arr > 0, "> 0")
        _check_per_compound("h_opt", h_opt_arr, (h_opt_arr > 0) & (h_opt_arr < 1), "in (0, 1)")

        offsets = (
            np.zeros(N_COMPOUNDS, dtype=np.float64)
            if compound_delta_b is None
            else np.asarray(compound_delta_b, dtype=np.float64)
        )
        if offsets.shape != (N_COMPOUNDS,) or not np.all(np.isfinite(offsets)):
            raise ValueError(f"compound_delta_b must be finite and have shape ({N_COMPOUNDS},)")
        if offsets[_C3_IDX] != 0.0:
            raise ValueError("compound_delta_b for C3 must be exactly 0.0")

        return cls(
            raw_k=jnp.asarray(_inverse_softplus(k_arr - POSITIVITY_FLOOR), dtype=float),
            raw_rho_base=jnp.asarray(_inverse_softplus(rho_arr[0] - POSITIVITY_FLOOR), dtype=float),
            raw_rho_deltas=jnp.asarray(_inverse_softplus(rho_deltas - POSITIVITY_FLOOR), dtype=float),
            raw_gamma=jnp.asarray(_inverse_softplus(gamma_arr), dtype=float),
            raw_h_opt=jnp.asarray(np.log(h_opt_arr) - np.log1p(-h_opt_arr), dtype=float),
            raw_kappa=jnp.asarray(_inverse_softplus(kappa_arr), dtype=float),
            raw_delta_b_free=jnp.asarray(np.delete(offsets, _C3_IDX), dtype=float),
        )


def circuit_wear_rhs(
    params: MonotonePhysicsParams,
    compound_idx: ArrayLike,
    h: ArrayLike,
    circuit_severity: ArrayLike = 1.0,
) -> jax.Array:
    """Wear rate in seconds per lap, scaled by circuit severity."""
    excess_heat = jax.nn.relu(h - params.h_opt[compound_idx])
    return circuit_severity * params.rho[compound_idx] * (1.0 + params.kappa * excess_heat)


def route_a_observation(
    params: MonotonePhysicsParams,
    compound_idx: ArrayLike,
    h: ArrayLike,
    w: ArrayLike,
    b: ArrayLike,
    *,
    include_compound_delta_b: bool = True,
) -> jax.Array:
    """Lap-time target in seconds with an optional compound pace offset."""
    delta_b = params.compound_delta_b[compound_idx] if include_compound_delta_b else 0.0
    return b + delta_b + params.gamma[compound_idx] * (h - params.h_opt[compound_idx]) ** 2 + w
