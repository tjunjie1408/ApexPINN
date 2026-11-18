"""Fit circuit-validation baselines with resumable neural checkpoints."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.train.cloud_checkpoint import CheckpointError


def _checked_checkpoint(folder: Path, tree, metadata: dict, expected: dict):
    from apexpinn.train.cloud_checkpoint import load_state, save_state, tree_digest

    save_state(folder, tree, metadata)
    restored, _ = load_state(folder, tree, expected)
    if tree_digest(restored) != tree_digest(tree):
        raise CheckpointError("B3 checkpoint leaves changed on roundtrip")
    return restored


def _train_b3(model, batch, key, folder: Path, expected: dict, checkpoint_every: int):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    from apexpinn.models.baselines import _mlp_features, _mlp_step, _noise, _rows
    from apexpinn.train.cloud_checkpoint import load_state

    tau, y, groups, ctx, _, _ = _rows(batch)
    x, targets = jnp.asarray(_mlp_features(tau, ctx)), jnp.asarray(y)
    ids, counts = jnp.asarray(groups), jnp.asarray(np.bincount(groups))
    net = model.net
    state = optax.adam(model.learning_rate).init(eqx.filter(net, eqx.is_inexact_array))
    checkpoint = folder / "checkpoints"
    key_data = jax.random.key_data(key)
    metadata = {"identity": expected, "step": 0, "recorded_elapsed_s": 0.0, "value": None}
    if (checkpoint / "latest.json").exists():
        (net, state, key_data), metadata = load_state(checkpoint, (net, state, key_data), expected)
    net, state, key_data = _checked_checkpoint(checkpoint, (net, state, key_data), metadata, expected)
    metadata["checkpoint_leaf_roundtrip"] = "PASS"
    start = time.perf_counter()
    committed_elapsed = metadata["recorded_elapsed_s"]
    for step in range(metadata["step"], model.n_steps):
        net, state, value = _mlp_step(net, state, x, targets, ids, counts, jnp.asarray(model.learning_rate))
        if not np.isfinite(float(value)):
            raise ValueError("B3 training produced nonfinite loss")
        if (step + 1) % checkpoint_every == 0 or step + 1 == model.n_steps:
            metadata = {
                "identity": expected,
                "step": step + 1,
                "value": float(value),
                "recorded_elapsed_s": committed_elapsed + time.perf_counter() - start,
                "uncheckpointed_interruption_overhead": "Unknown; excluded from recorded time",
            }
            net, state, key_data = _checked_checkpoint(checkpoint, (net, state, key_data), metadata, expected)
            metadata["checkpoint_leaf_roundtrip"] = "PASS"
            write_json(folder / "progress.json", metadata)
    shape = np.asarray(jax.vmap(net)(x))[:, 0]
    return eqx.tree_at(lambda m: (m.net, m.noise_s), model, (net, _noise(y, shape, groups))), metadata


def fit_baseline(
    name: str, parameters: dict, seed: int, batch, folder: Path, run_id: dict, *, checkpoint_every: int
):
    """Never restart an interrupted, uncheckpointed B1 fit as if it were continuation."""
    import equinox as eqx
    import jax

    from apexpinn.train.baseline_study import make_baseline
    from apexpinn.train.cloud_checkpoint import require_colab_gpu, tree_digest

    require_colab_gpu()
    if name not in ("B1", "B3") or checkpoint_every != 100:
        raise ValueError("unsupported circuit validation baseline fit")
    key = jax.random.key(seed)
    model = make_baseline(name, parameters, key, mlp_steps=500)
    expected = {
        **run_id,
        "model": name,
        "parameters": parameters,
        "seed": seed,
        "batch_sha256": tree_digest(batch),
    }
    path = folder / "fit.json"
    previous = json.loads(path.read_text()) if path.exists() else None
    filename = "model.txt" if name == "B1" else "model.eqx"
    if previous:
        if previous.get("identity") != expected:
            raise CheckpointError("circuit validation baseline fit identity changed")
        if previous["status"] == "failed":
            raise RuntimeError("failed baseline slot cannot be retried outside its budget")
        if previous["status"] == "finished":
            if digest(folder / filename) != previous["model_sha256"]:
                raise CheckpointError("circuit validation baseline model payload changed")
            if name == "B1":
                import lightgbm as lgb

                model = replace(
                    model, booster=lgb.Booster(model_file=str(folder / filename)), noise_s=previous["noise_s"]
                )
            else:
                model = eqx.tree_deserialise_leaves(folder / filename, model)
            if model.state_digest() != previous["state_sha256"]:
                raise CheckpointError("circuit validation baseline state differs from completed fit")
            return model, previous
        if name == "B1":
            raise CheckpointError(
                "Interrupted B1 slot has no exact native RNG/optimizer checkpoint. Preserve it; "
                "explicit separately recorded recovery is required, not an automatic fresh retry."
            )
    write_json(path, {"identity": expected, "status": "running"})
    start = time.perf_counter()
    try:
        if name == "B1":
            import lightgbm as lgb

            model = model.fit(batch, key)
            model.booster.save_model(str(folder / filename))
            restored = replace(model, booster=lgb.Booster(model_file=str(folder / filename)))
            if restored.state_digest() != model.state_digest():
                raise CheckpointError("B1 native model state differs after save/load")
            model = restored
            trace = {
                "recorded_elapsed_s": time.perf_counter() - start,
                "continuation": "completed fits only",
                "native_model_state_roundtrip": "PASS",
            }
        else:
            model, trace = _train_b3(model, batch, key, folder, expected, checkpoint_every)
            eqx.tree_serialise_leaves(folder / filename, model)
        record = {
            "identity": expected,
            "status": "finished",
            "elapsed_s": trace["recorded_elapsed_s"],
            "state_sha256": model.state_digest(),
            "model_sha256": digest(folder / filename),
            "noise_s": float(model.noise_s),
            "trace": trace,
        }
        write_json(path, record)
        return model, record
    except (CheckpointError, OSError, KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        write_json(
            path,
            {
                "identity": expected,
                "status": "failed",
                "elapsed_s": time.perf_counter() - start,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise
