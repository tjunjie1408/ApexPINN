"""Tests for FrozenPredictor serialization, hash checks, and zero-anchoring (PLAN T14)."""

from __future__ import annotations

import json

import jax
import numpy as np
import pytest

from apexpinn.models.frozen import FrozenPredictor, load_frozen_predictor, save_frozen_predictor
from apexpinn.models.ode_model import ODEModel
from apexpinn.physics.residuals import PhysicsParams


@pytest.fixture
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _sample_predictor(*, zero_anchor: bool = True) -> FrozenPredictor:
    m0 = ODEModel.init(
        physics=PhysicsParams.from_constrained(k=0.4, rho=0.05, gamma=2.0, h_opt=0.6, kappa=1.2)
    )
    m1 = ODEModel.init(
        physics=PhysicsParams.from_constrained(k=0.5, rho=0.06, gamma=2.5, h_opt=0.55, kappa=1.5)
    )
    return FrozenPredictor.from_models([m0, m1], zero_anchor=zero_anchor)


# T14 acceptance test 1: serialize -> deserialize gives bitwise-identical tables
def test_serialize_roundtrip_is_bitwise_identical(tmp_path, x64):
    predictor = _sample_predictor()
    model_path = tmp_path / "frozen.eqx"
    manifest_path = tmp_path / "manifest.json"
    save_frozen_predictor(predictor, model_path, manifest_path, metadata={"tag": "test"})

    template = FrozenPredictor(models=(ODEModel.init(), ODEModel.init()), model_hash=predictor.model_hash)
    restored = load_frozen_predictor(model_path, manifest_path, template)

    grid = np.arange(1, 31, dtype=np.float64)
    for c in range(5):
        t_orig = np.asarray(predictor.degradation_table(c, grid, q_value=0.5))
        t_rest = np.asarray(restored.degradation_table(c, grid, q_value=0.5))
        assert np.array_equal(t_orig, t_rest)


# T14 acceptance test 2: model-hash mismatch against manifest raises
def test_hash_mismatch_raises(tmp_path, x64):
    predictor = _sample_predictor()
    model_path = tmp_path / "frozen.eqx"
    manifest_path = tmp_path / "manifest.json"
    save_frozen_predictor(predictor, model_path, manifest_path)

    bad_template = FrozenPredictor(models=(ODEModel.init(), ODEModel.init()), model_hash="wrong_hash")
    with pytest.raises(ValueError, match="model_hash"):
        load_frozen_predictor(model_path, manifest_path, bad_template)

    good_template = FrozenPredictor(
        models=(ODEModel.init(), ODEModel.init()), model_hash=predictor.model_hash
    )
    with pytest.raises(ValueError, match="expected_model_hash"):
        load_frozen_predictor(model_path, manifest_path, good_template, expected_model_hash="other")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["file_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_frozen_predictor(model_path, manifest_path, good_template)


# T14 acceptance test 3: table has shape [E, L] per compound
def test_degradation_table_shape(x64):
    predictor = _sample_predictor()
    grid = np.arange(1, 26, dtype=np.float64)
    table = np.asarray(predictor.degradation_table(2, grid, q_value=0.45))
    assert table.shape == (2, 25)
    assert np.all(np.isfinite(table))


# T14 acceptance test 4: repeated calls give identical results
def test_degradation_table_is_deterministic(x64):
    predictor = _sample_predictor()
    grid = np.arange(1, 21, dtype=np.float64)
    first = np.asarray(predictor.degradation_table(1, grid, q_value=0.5))
    second = np.asarray(predictor.degradation_table(1, grid, q_value=0.5))
    assert np.array_equal(first, second)


# T14 acceptance test 5: FrozenPredictor exposes no fit or update method
def test_frozen_predictor_has_no_fit_or_update(x64):
    predictor = _sample_predictor()
    assert not hasattr(predictor, "fit")
    assert not hasattr(predictor, "update")


# Zero-anchoring removes arbitrary steady-state constant shifts absorbed by b_s
def test_zero_anchor_makes_minimum_zero(x64):
    predictor = _sample_predictor(zero_anchor=True)
    grid = np.arange(1, 41, dtype=np.float64)
    tbl = np.asarray(predictor.degradation_table(0, grid, q_value=0.5, compound_offset_s=-0.3))
    assert np.allclose(tbl.min(axis=1), -0.3, atol=1e-12)
