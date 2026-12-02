"""Route A ODE model with ordered compound wear and circuit severity."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from apexpinn.cloud.artifacts import identity
from apexpinn.contracts import PredictionOutput
from apexpinn.models.ode_model import FORECAST_PAD, _as_knots, _pad_edge, _round_up
from apexpinn.models.pinn import INIT_NOISE_S, masked_mean
from apexpinn.models.stints import (
    Scenario,
    StintBatch,
    StintHistory,
    build_prediction,
    forecast_q_knots,
    validate_horizon,
)
from apexpinn.physics.identifiability import sample_prior_physics
from apexpinn.physics.monotone_residuals import (
    MonotonePhysicsParams,
    circuit_wear_rhs,
    route_a_observation,
)
from apexpinn.physics.residuals import N_COMPOUNDS, thermal_rhs
from apexpinn.train.cloud_checkpoint import tree_digest
from apexpinn.train.trainer import LossWeights, TrainConfig

if TYPE_CHECKING:
    from apexpinn.data.route_a_batch import RouteAStintBatch


def sample_route_a_prior_physics(key: jax.Array) -> MonotonePhysicsParams:
    """Draw the shared physics priors with ordered wear rates and zero compound offsets."""
    prior_key, base_key, deltas_key = jax.random.split(key, 3)
    prior = sample_prior_physics(prior_key)
    base = jax.random.uniform(base_key, (1,), minval=0.015, maxval=0.04)
    deltas = jax.random.uniform(deltas_key, (N_COMPOUNDS - 1,), minval=0.005, maxval=0.025)
    rho = jnp.cumsum(jnp.concatenate([base, deltas]))
    return MonotonePhysicsParams.from_constrained(prior.k, rho, prior.gamma, prior.h_opt, prior.kappa)


def center_stint_offsets(u_stint: jax.Array, compound_idx: jax.Array) -> jax.Array:
    """Center residual offsets with one equal weight per training stint."""
    one_hot = jax.nn.one_hot(compound_idx, N_COMPOUNDS, dtype=u_stint.dtype)
    counts = jnp.maximum(jnp.sum(one_hot, axis=0), 1.0)
    means = jnp.sum(u_stint[:, None] * one_hot, axis=0) / counts
    return u_stint - means[compound_idx]


def _vector_field(
    t: jax.Array,
    y: tuple[jax.Array, jax.Array],
    args: tuple[MonotonePhysicsParams, jax.Array, diffrax.LinearInterpolation, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    physics, compound_idx, q_of_tau, severity = args
    h, _ = y
    # The shared thermal equation uses only the constrained k property.
    dh = thermal_rhs(physics, compound_idx, h, q_of_tau.evaluate(t))  # type: ignore[arg-type]
    return dh, circuit_wear_rhs(physics, compound_idx, h, severity)


class CircuitSeverityODEModel(eqx.Module):
    """Route A latent ODEs and forward loss terms for known training circuits."""

    uses_collocation: ClassVar[bool] = False

    physics: MonotonePhysicsParams
    raw_log_severity: jax.Array
    noise_s: jax.Array
    train_circuit_ids: tuple[str, ...] = eqx.field(static=True)
    train_cfg: TrainConfig = eqx.field(static=True)
    weights: LossWeights = eqx.field(static=True)
    severity_reg_weight: float = eqx.field(static=True, default=0.05)
    rtol: float = eqx.field(static=True, default=1e-6)
    atol: float = eqx.field(static=True, default=1e-6)
    max_steps: int = eqx.field(static=True, default=4096)
    stint_offset_reg_weight: float = eqx.field(static=True, default=0.50)
    delta_b_reg_weight: float = eqx.field(static=True, default=0.05)

    @property
    def log_severity(self) -> jax.Array:
        return self.raw_log_severity - jnp.mean(self.raw_log_severity)

    @property
    def circuit_severity(self) -> jax.Array:
        return jnp.exp(self.log_severity)

    @classmethod
    def init(
        cls,
        train_circuit_ids: Sequence[str],
        *,
        physics: MonotonePhysicsParams | None = None,
        train_cfg: TrainConfig | None = None,
        weights: LossWeights | None = None,
        severity_reg_weight: float = 0.05,
        stint_offset_reg_weight: float = 0.50,
        delta_b_reg_weight: float = 0.05,
        rtol: float = 1e-6,
        atol: float = 1e-6,
        max_steps: int = 4096,
    ) -> CircuitSeverityODEModel:
        """Initialize ordered base wear rates and unit severity for each training circuit."""
        if isinstance(train_circuit_ids, str):
            raise ValueError("train_circuit_ids must be a sequence of circuit IDs")
        circuit_ids = tuple(train_circuit_ids)
        if not circuit_ids or any(
            not isinstance(circuit_id, str) or not circuit_id for circuit_id in circuit_ids
        ):
            raise ValueError("train_circuit_ids must contain at least one non-empty string")
        if len(set(circuit_ids)) != len(circuit_ids):
            raise ValueError("train_circuit_ids must be unique")
        for name, value in (
            ("severity_reg_weight", severity_reg_weight),
            ("stint_offset_reg_weight", stint_offset_reg_weight),
            ("delta_b_reg_weight", delta_b_reg_weight),
        ):
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and >= 0")
        for name, value in (("rtol", rtol), ("atol", atol)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int | np.integer) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if physics is None:
            physics = MonotonePhysicsParams.from_constrained(
                k=0.3, rho=np.array([0.03, 0.05, 0.07, 0.09, 0.11]), gamma=1.0, h_opt=0.5, kappa=0.5
            )
        return cls(
            physics=physics,
            raw_log_severity=jnp.zeros(len(circuit_ids), dtype=float),
            noise_s=jnp.asarray(INIT_NOISE_S, dtype=float),
            train_circuit_ids=circuit_ids,
            train_cfg=TrainConfig() if train_cfg is None else train_cfg,
            weights=LossWeights() if weights is None else weights,
            severity_reg_weight=float(severity_reg_weight),
            stint_offset_reg_weight=float(stint_offset_reg_weight),
            delta_b_reg_weight=float(delta_b_reg_weight),
            rtol=float(rtol),
            atol=float(atol),
            max_steps=int(max_steps),
        )

    def severity_for_circuit(self, circuit_id: str | None) -> jax.Array:
        """Look up a training circuit or use unit severity on an unseen circuit."""
        if circuit_id in self.train_circuit_ids:
            return self.circuit_severity[self.train_circuit_ids.index(circuit_id)]
        return jnp.asarray(1.0, dtype=self.noise_s.dtype)

    def solve(
        self,
        compound_idx: ArrayLike,
        q_knots: ArrayLike,
        ts: ArrayLike,
        *,
        circuit_severity: ArrayLike = 1.0,
    ) -> tuple[jax.Array, jax.Array]:
        """Solve from zero initial states at sorted times in [0, len(q_knots) - 1]."""
        q_knots = _as_knots(q_knots)
        ts = jnp.asarray(ts, dtype=q_knots.dtype)
        if ts.ndim != 1:
            raise ValueError(f"ts must be 1-D, got shape {ts.shape}")
        knots = jnp.arange(q_knots.shape[0], dtype=q_knots.dtype)
        q_of_tau = diffrax.LinearInterpolation(ts=knots, ys=q_knots)
        zero = jnp.zeros((), dtype=q_knots.dtype)
        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(_vector_field),
            diffrax.Tsit5(),
            t0=knots[0],
            t1=knots[-1],
            dt0=0.1,
            y0=(zero, zero),
            args=(
                self.physics,
                jnp.asarray(compound_idx),
                q_of_tau,
                jnp.asarray(circuit_severity, dtype=q_knots.dtype),
            ),
            saveat=diffrax.SaveAt(ts=ts),
            stepsize_controller=diffrax.ClipStepSizeController(
                diffrax.PIDController(rtol=self.rtol, atol=self.atol), jump_ts=knots[1:-1]
            ),
            adjoint=diffrax.RecursiveCheckpointAdjoint(),
            max_steps=self.max_steps,
        )
        return solution.ys

    def shape(
        self,
        compound_idx: ArrayLike,
        q_knots: ArrayLike,
        tau: ArrayLike,
        *,
        circuit_severity: ArrayLike = 1.0,
        include_compound_delta_b: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return lap-time shape, thermal state, and wear with the stint offset set to zero."""
        h, w = self.solve(compound_idx, q_knots, tau, circuit_severity=circuit_severity)
        g = route_a_observation(
            self.physics, compound_idx, h, w, 0.0, include_compound_delta_b=include_compound_delta_b
        )
        return g, h, w

    def degradation_table(
        self,
        compound_idx: int,
        tau_grid: ArrayLike,
        *,
        q_value: float,
        circuit_severity: float = 1.0,
        zero_anchor: bool = True,
        include_compound_delta_b: bool = False,
    ) -> np.ndarray:
        """Evaluate the lap-time shape under constant heat with optional minimum anchoring."""
        tau = np.asarray(tau_grid, dtype=float)
        if tau.ndim != 1 or tau.size == 0 or not np.all(np.isfinite(tau) & (tau >= 0)):
            raise ValueError("tau_grid must be a non-empty 1-D array of finite nonnegative times")
        last_knot = math.ceil(max(float(np.max(tau)), 1.0))
        q_knots = np.full(last_knot + 1, q_value)
        g, _, _ = self.shape(
            compound_idx,
            q_knots,
            tau,
            circuit_severity=circuit_severity,
            include_compound_delta_b=include_compound_delta_b,
        )
        values = np.asarray(g)
        return values - np.min(values) if zero_anchor else values

    def loss_terms(
        self,
        b: jax.Array,
        batch: StintBatch,
        circuit_idx: ArrayLike,
        colloc_tau: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        """Return masked MSE and raw severity penalty. The ODE needs no collocation times."""
        y_hat = self._batch_observation(batch, circuit_idx, b[:, None], include_compound_delta_b=True)
        return {
            "data": masked_mean((y_hat - batch.y) ** 2, batch.mask),
            "severity_reg": jnp.mean(self.log_severity**2),
        }

    def _batch_observation(
        self,
        batch: StintBatch,
        circuit_idx: ArrayLike,
        b: ArrayLike,
        *,
        include_compound_delta_b: bool,
    ) -> jax.Array:
        severity = self.circuit_severity[jnp.asarray(circuit_idx)]

        def solve_stint(c: jax.Array, q: jax.Array, sev: jax.Array) -> tuple[jax.Array, jax.Array]:
            return self.solve(c, q, batch.tau, circuit_severity=sev)

        h, w = jax.vmap(solve_stint)(batch.compound_idx, batch.q, severity)
        return route_a_observation(
            self.physics,
            batch.compound_idx[:, None],
            h,
            w,
            b,
            include_compound_delta_b=include_compound_delta_b,
        )

    def _model_circuit_idx(self, batch: RouteAStintBatch) -> jax.Array:
        if batch.circuit_ids == self.train_circuit_ids:
            return batch.circuit_idx
        indices = {circuit: i for i, circuit in enumerate(self.train_circuit_ids)}
        if unknown := set(batch.circuit_ids) - indices.keys():
            raise ValueError(f"Route A batch contains unknown training circuits: {sorted(unknown)}")
        return jnp.asarray([indices[circuit] for circuit in batch.circuit_ids], dtype=jnp.int32)[
            batch.circuit_idx
        ]

    def batch_shape(self, batch: RouteAStintBatch, *, include_compound_delta_b: bool = True) -> jax.Array:
        """Evaluate each stint at the padded lap grid with zero hierarchical offsets."""
        return self._batch_observation(
            batch.stints,
            self._model_circuit_idx(batch),
            0.0,
            include_compound_delta_b=include_compound_delta_b,
        )

    def init_hierarchical_offsets(self, batch: RouteAStintBatch) -> tuple[jax.Array, jax.Array]:
        """Initialize group offsets by valid-lap means and stint deviations at zero."""
        g = self.batch_shape(batch)
        mask = batch.stints.mask
        residuals = jnp.where(mask, batch.stints.y - g, 0.0)
        totals = jax.ops.segment_sum(residuals.sum(axis=1), batch.group_idx, batch.n_groups)
        counts = jax.ops.segment_sum(mask.sum(axis=1, dtype=g.dtype), batch.group_idx, batch.n_groups)
        return totals / jnp.maximum(counts, 1.0), jnp.zeros(batch.stints.n_stints, dtype=g.dtype)

    def hierarchical_loss_terms(
        self, b_group: jax.Array, u_stint: jax.Array, batch: RouteAStintBatch
    ) -> dict[str, jax.Array]:
        """Return the raw data loss and three regularization terms."""
        u_centered = center_stint_offsets(u_stint, batch.stints.compound_idx)
        b_eff = b_group[batch.group_idx] + u_centered
        terms = self.loss_terms(b_eff, batch.stints, self._model_circuit_idx(batch))
        terms["stint_offset_reg"] = jnp.mean(u_stint**2)
        terms["delta_b_reg"] = jnp.mean(self.physics.compound_delta_b**2)
        return terms

    def objective_from_terms(self, raw: Mapping[str, jax.Array]) -> jax.Array:
        """Combine the data loss and penalties with their declared weights."""
        return (
            raw["data"]
            + self.severity_reg_weight * raw["severity_reg"]
            + self.stint_offset_reg_weight * raw["stint_offset_reg"]
            + self.delta_b_reg_weight * raw["delta_b_reg"]
        )

    def forecast(
        self,
        history: StintHistory,
        horizon: int,
        scenario: Scenario,
        *,
        circuit_id: str | None = None,
        circuit_severity: float | None = None,
    ) -> PredictionOutput:
        """Forecast from observed history using the known circuit severity or unit fallback."""
        horizon = validate_horizon(horizon)
        severity = (
            self.severity_for_circuit(circuit_id) if circuit_severity is None else float(circuit_severity)
        )
        q_knots = forecast_q_knots(history, horizon, scenario)
        tau_future = np.arange(history.t0 + 1, history.t0 + horizon + 1, dtype=np.float64)
        ts = np.concatenate([history.tau, tau_future])
        n_ts = ts.shape[0]
        q_pad = _pad_edge(q_knots, _round_up(q_knots.shape[0] - 1, FORECAST_PAD) + 1)
        ts_pad = _pad_edge(ts, _round_up(n_ts, FORECAST_PAD))
        shape = self.shape(
            history.ctx.compound_idx, q_pad, ts_pad, circuit_severity=severity, include_compound_delta_b=False
        )
        g, h, w = (np.asarray(values)[:n_ts] for values in shape)
        n_hist = history.tau.shape[0]
        return build_prediction(
            g[None, :n_hist],
            g[None, n_hist:],
            history.y,
            float(self.noise_s),
            latent_h=h[n_hist:],
            latent_w_s=w[n_hist:],
        )


@dataclass
class RouteAMember:
    model: CircuitSeverityODEModel
    stint_to_circuit: Mapping[str, str] | None = None
    force_unit_severity: bool = False

    def forecast(self, history: StintHistory, horizon: int, scenario: Scenario) -> PredictionOutput:
        circuit_id = None if self.stint_to_circuit is None else self.stint_to_circuit.get(history.stint_id)
        return self.model.forecast(
            history,
            horizon,
            scenario,
            circuit_id=circuit_id,
            circuit_severity=1.0 if self.force_unit_severity else None,
        )

    def state_digest(self) -> str:
        return identity(
            {
                "model": tree_digest(self.model),
                "train_circuit_ids": self.model.train_circuit_ids,
                "solver": (self.model.rtol, self.model.atol, self.model.max_steps),
                "stint_to_circuit": None if self.stint_to_circuit is None else dict(self.stint_to_circuit),
                "force_unit_severity": self.force_unit_severity,
            }
        )


@dataclass(frozen=True)
class RouteAEnsemble:
    members: tuple[RouteAMember, ...]

    def state_digest(self) -> str:
        return identity([member.state_digest() for member in self.members])

    def forecast(self, history: StintHistory, horizon: int, scenario: Scenario) -> PredictionOutput:
        if len(self.members) != 5:
            raise ValueError("the declared Route A ensemble has five members")
        predictions = [member.forecast(history, horizon, scenario) for member in self.members]
        means = np.stack([prediction.mean_s for prediction in predictions])
        scales = np.stack([prediction.sigma_s for prediction in predictions])
        return PredictionOutput(
            mean_s=means.mean(axis=0),
            member_means_s=means,
            sigma_s=np.sqrt(np.mean(scales**2, axis=0) + np.var(means, axis=0)),
            member_sigma_s=scales,
            latent_h=np.stack([prediction.latent_h for prediction in predictions]).mean(axis=0),
            latent_w_s=np.stack([prediction.latent_w_s for prediction in predictions]).mean(axis=0),
        )
