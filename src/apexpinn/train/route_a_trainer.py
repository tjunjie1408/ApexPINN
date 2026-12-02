"""Remote-only Route A optimization with full-state continuation."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from apexpinn.cloud.artifacts import identity, write_json
from apexpinn.cloud.session import check_session, pause_due
from apexpinn.data.route_a_batch import RouteAStintBatch
from apexpinn.models.ode_route_a import CircuitSeverityODEModel, center_stint_offsets
from apexpinn.train.cloud_checkpoint import load_state, require_remote_gpu, save_state, tree_digest
from apexpinn.train.trainer import _optimizer, _to_float64

jax.tree_util.register_dataclass(
    RouteAStintBatch,
    data_fields=("stints", "circuit_idx", "group_idx"),
    meta_fields=("circuit_ids", "group_keys", "stint_ids", "n_groups"),
)


def _raw_terms(params, static, batch):
    model, b_group, u_stint = eqx.combine(params, static)
    return model.hierarchical_loss_terms(b_group, u_stint, batch)


def _objective(params, static, batch):
    model, b_group, u_stint = eqx.combine(params, static)
    return model.objective_from_terms(model.hierarchical_loss_terms(b_group, u_stint, batch))


@eqx.filter_jit
def _evaluate(params, static, batch):
    raw, pullback = eqx.filter_vjp(lambda p: _raw_terms(p, static, batch), params)
    norms = {}
    for name in raw:
        cotangent = {
            term: jnp.ones_like(value) if term == name else jnp.zeros_like(value)
            for term, value in raw.items()
        }
        (gradient,) = pullback(cotangent)
        norms[name] = optax.tree.norm(gradient)
    return raw, norms


@eqx.filter_jit
def _update(params, static, opt_state, batch, optimizer):
    objective, grads = eqx.filter_value_and_grad(_objective)(params, static, batch)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = eqx.apply_updates(params, updates)
    return objective, optax.tree.norm(grads), params, opt_state


def train_route_a_remote(
    model: CircuitSeverityODEModel,
    batch: RouteAStintBatch,
    key: jax.Array,
    folder: Path,
    run_identity: dict,
    *,
    checkpoint_every: int = 100,
    stop_after: int | None = None,
) -> tuple[CircuitSeverityODEModel, dict]:
    """Optimize the declared raw weighted loss and checkpoint the model, offsets and Adam state."""
    require_remote_gpu()
    check_session()
    cfg = model.train_cfg
    if cfg.float64 is not True or batch.stints.h_true is not None:
        raise ValueError("Route A requires float64 real-data batches with no true thermal states")
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer")
    if cfg.grad_clip is None or cfg.n_warm or cfg.n_ramp:
        raise ValueError("Route A requires gradient clipping and no curriculum")
    if stop_after is not None and (type(stop_after) is not int or stop_after < 0):
        raise ValueError("stop_after must be a nonnegative integer")
    started = time.perf_counter()
    model, batch = _to_float64(model), _to_float64(batch)
    weights = {
        "data": 1.0,
        "severity_reg": model.severity_reg_weight,
        "stint_offset_reg": model.stint_offset_reg_weight,
        "delta_b_reg": model.delta_b_reg_weight,
    }
    key_data = jax.random.key_data(key)
    expected = {
        **run_identity,
        "train_config": asdict(cfg),
        "loss_weights": weights,
        "solver": [model.rtol, model.atol, model.max_steps],
        "seed_key": np.asarray(key_data).tolist(),
        "training_circuits": list(model.train_circuit_ids),
        "initial_model_sha256": tree_digest(model),
        "batch_sha256": tree_digest(batch),
        "batch_index_sha256": identity([batch.circuit_ids, batch.group_keys, batch.stint_ids]),
    }
    checkpoint = folder / "checkpoints"
    resuming = (checkpoint / "latest.json").exists()
    if resuming:
        b_group = jnp.zeros(batch.n_groups, dtype=batch.stints.y.dtype)
        u_stint = jnp.zeros(batch.stints.n_stints, dtype=batch.stints.y.dtype)
    else:
        b_group, u_stint = model.init_hierarchical_offsets(batch)
    params, static = eqx.partition((model, b_group, u_stint), eqx.is_inexact_array)
    optimizer = _optimizer(cfg.learning_rate, cfg.grad_clip)
    opt_state = optimizer.init(params)
    metadata = {
        "identity": expected,
        "step": 0,
        "trace": [],
        "recorded_elapsed_s": 0.0,
        "resumed": resuming,
        "loss_normalization": "none",
    }
    if resuming:
        (params, opt_state, key_data), metadata = load_state(
            checkpoint, (params, opt_state, key_data), expected
        )
        metadata.update(
            resumed=True,
            uncheckpointed_interruption_overhead="Unknown; excluded from recorded elapsed time",
        )
    prior_elapsed = metadata["recorded_elapsed_s"]
    end = cfg.n_steps if stop_after is None else min(stop_after, cfg.n_steps)
    if type(metadata["step"]) is not int or not 0 <= metadata["step"] <= end:
        raise ValueError("invalid continuation/stop cursor")

    def checkpoint_progress(step: int) -> None:
        metadata.update(step=step, recorded_elapsed_s=prior_elapsed + time.perf_counter() - started)
        save_state(checkpoint, (params, opt_state, key_data), metadata)
        progress = {"step": step, "total": cfg.n_steps, "recorded_elapsed_s": metadata["recorded_elapsed_s"]}
        write_json(folder / "progress.json", progress)
        print({"fit": str(folder), **progress}, flush=True)

    for step in range(metadata["step"], end):
        log_step = step % cfg.log_every == 0 or step + 1 == end
        if log_step:
            raw, norms = _evaluate(params, static, batch)
        value, gradient_norm, params, opt_state = _update(params, static, opt_state, batch, optimizer)
        objective, global_norm = float(value), float(gradient_norm)
        if not np.isfinite([objective, global_norm]).all():
            raise ValueError("nonfinite Route A training objective or gradient")
        if log_step:
            raw_values = {name: float(term) for name, term in raw.items()}
            raw_norms = {name: float(norm) for name, norm in norms.items()}
            if not np.isfinite([*raw_values.values(), *raw_norms.values()]).all():
                raise ValueError("nonfinite Route A loss term or gradient norm")
            metadata["trace"].append(
                {
                    "step": step,
                    "raw": raw_values,
                    "weighted": {name: value * weights[name] for name, value in raw_values.items()},
                    "objective_before_update": objective,
                    "raw_gradient_norm": raw_norms,
                    "normalized_gradient_norm": raw_norms,
                    "objective_gradient_norm": global_norm,
                }
            )
        paused = pause_due()
        if (step + 1) % checkpoint_every == 0 or step + 1 == end or paused:
            checkpoint_progress(step + 1)
            if paused:
                check_session()
    if end == 0 and not resuming:
        checkpoint_progress(0)
    fitted, b_group, u_stint = eqx.combine(params, static)
    if end == cfg.n_steps:
        raw, _ = _evaluate(params, static, batch)
        if not np.isfinite([float(term) for term in raw.values()]).all():
            raise ValueError("nonfinite final Route A loss")
        noise = jnp.asarray(np.sqrt(max(float(raw["data"]), cfg.norm_floor)))
        fitted = eqx.tree_at(lambda m: m.noise_s, fitted, noise)
    u_centered = np.asarray(center_stint_offsets(u_stint, batch.stints.compound_idx))
    compounds = np.asarray(batch.stints.compound_idx)
    metadata.update(
        complete=end == cfg.n_steps,
        recorded_elapsed_s=prior_elapsed + time.perf_counter() - started,
        training_offset_sha256=tree_digest((b_group, u_stint)),
        continuation_state_sha256=tree_digest((params, opt_state, key_data)),
        centered_stint_offset_means={
            str(compound): float(u_centered[compounds == compound].mean())
            for compound in np.unique(compounds)
        },
    )
    return fitted, metadata
