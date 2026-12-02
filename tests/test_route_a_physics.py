"""CPU-only checks for Route A data, physics, gradients, and forecasts."""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from apexpinn.data.gold import FoldNormalization
from apexpinn.data.guards import batch_from_gold
from apexpinn.data.route_a_batch import RouteAStintBatch, route_a_batch_from_gold, stint_circuit_map
from apexpinn.models.ode_route_a import (
    CircuitSeverityODEModel,
    RouteAEnsemble,
    RouteAMember,
    sample_route_a_prior_physics,
)
from apexpinn.models.stints import (
    CTX_DIM,
    Scenario,
    StintBatch,
    StintContext,
    StintHistory,
    build_prediction,
    forecast_q_knots,
)
from apexpinn.physics.identifiability import PRIOR_RANGES
from apexpinn.physics.monotone_residuals import MonotonePhysicsParams, circuit_wear_rhs
from apexpinn.physics.residuals import N_COMPOUNDS, POSITIVITY_FLOOR


@pytest.fixture(autouse=True)
def x64() -> Iterator[None]:
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        with jax.default_device(jax.devices("cpu")[0]):
            yield
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_raw_wear_rates_are_strictly_ordered():
    rng = np.random.default_rng(0)
    raw_vectors = jnp.asarray(rng.normal(0.0, 5.0, size=(50, 25)))

    def wear_rates(raw: jax.Array) -> jax.Array:
        return MonotonePhysicsParams(
            raw_k=raw[:5],
            raw_rho_base=raw[5],
            raw_rho_deltas=raw[6:10],
            raw_gamma=raw[10:15],
            raw_h_opt=raw[15:20],
            raw_kappa=raw[20],
            raw_delta_b_free=raw[21:],
        ).rho

    rho = jax.vmap(wear_rates)(raw_vectors)
    assert rho.shape == (50, N_COMPOUNDS)
    assert rho.dtype == jnp.float64
    assert jnp.all(rho[:, 0] > POSITIVITY_FLOOR)
    assert jnp.all(jnp.diff(rho, axis=1) > 0)


@pytest.mark.parametrize(
    ("rho", "compound_delta_b", "message"),
    [
        ([0.03, 0.05, 0.04, 0.09, 0.11], None, "rho"),
        ([0.03, 0.03 + POSITIVITY_FLOOR / 2, 0.07, 0.09, 0.11], None, "rho"),
        ([POSITIVITY_FLOOR, 0.05, 0.07, 0.09, 0.11], None, "rho"),
        ([0.03, 0.05, np.nan, 0.09, 0.11], None, "rho"),
        ([0.03, 0.05, 0.07, 0.09, 0.11], [0, 0, 0.1, 0, 0], "C3"),
        ([0.03, 0.05, 0.07, 0.09, 0.11], [0, 0, 0, 0], "shape"),
        ([0.03, 0.05, 0.07, 0.09, 0.11], [0, 0, 0, np.inf, 0], "finite"),
    ],
)
def test_from_constrained_rejects_invalid_wear_or_offset(rho, compound_delta_b, message):
    with pytest.raises(ValueError, match=message):
        MonotonePhysicsParams.from_constrained(0.3, rho, 1.0, 0.5, 0.5, compound_delta_b)


def test_from_constrained_round_trip():
    values = {
        "k": np.array([0.21, 0.25, 0.3, 0.35, 0.41]),
        "rho": np.array([0.02, 0.04, 0.07, 0.08, 0.12]),
        "gamma": np.array([0.4, 0.7, 1.0, 1.3, 1.6]),
        "h_opt": np.array([0.25, 0.35, 0.5, 0.65, 0.75]),
        "kappa": 0.5,
        "compound_delta_b": np.array([-0.6, -0.3, 0.0, 0.2, 0.5]),
    }
    params = MonotonePhysicsParams.from_constrained(**values)
    for name, expected in values.items():
        actual = getattr(params, name)
        assert actual.dtype == jnp.float64
        assert np.max(np.abs(actual - expected)) < 1e-12
    assert params.raw_delta_b_free.shape == (4,)
    assert params.compound_delta_b[2] == 0.0


def test_wear_rhs_scales_base_wear_and_overheating():
    physics = CircuitSeverityODEModel.init(("a",)).physics
    h = jnp.array([0.4, 0.9])
    neutral = circuit_wear_rhs(physics, 2, h)
    severe = circuit_wear_rhs(physics, 2, h, 2.0)
    np.testing.assert_allclose(neutral, [0.07, 0.084], rtol=0, atol=1e-12)
    np.testing.assert_allclose(severe, 2.0 * neutral, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"train_circuit_ids": ()}, "train_circuit_ids"),
        ({"train_circuit_ids": ("a", "a")}, "train_circuit_ids"),
        ({"train_circuit_ids": ("",)}, "train_circuit_ids"),
        ({"train_circuit_ids": "abc"}, "train_circuit_ids"),
        ({"severity_reg_weight": -0.05}, "severity_reg_weight"),
        ({"severity_reg_weight": np.inf}, "severity_reg_weight"),
        ({"rtol": 0.0}, "rtol"),
        ({"atol": np.nan}, "atol"),
        ({"max_steps": 0}, "max_steps"),
    ],
)
def test_model_init_rejects_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CircuitSeverityODEModel.init(**({"train_circuit_ids": ("a",)} | kwargs))


def test_circuit_severity_gauge_and_unseen_circuit_fallback():
    model = CircuitSeverityODEModel.init(("a", "b", "c", "d"))
    np.testing.assert_array_equal(model.raw_log_severity, np.zeros(4))
    np.testing.assert_array_equal(model.circuit_severity, np.ones(4))
    np.testing.assert_array_equal(model.physics.compound_delta_b, np.zeros(5))

    raw_log_severity = jnp.asarray([4.2, -3.7, 0.25, 1.1])
    model = eqx.tree_at(lambda m: m.raw_log_severity, model, raw_log_severity)
    shifted = eqx.tree_at(lambda m: m.raw_log_severity, model, raw_log_severity + 10.0)
    assert jnp.all(model.circuit_severity > 0.0)
    assert abs(jnp.mean(model.log_severity)) < 1e-12
    assert abs(jnp.prod(model.circuit_severity) - 1.0) < 1e-12
    np.testing.assert_allclose(shifted.circuit_severity, model.circuit_severity, atol=1e-12, rtol=0)
    assert model.severity_for_circuit("b") == model.circuit_severity[1]
    for circuit_id in ("unseen", None):
        fallback = model.severity_for_circuit(circuit_id)
        assert fallback == 1.0
        assert fallback.dtype == jnp.float64


def test_constant_heat_ode_and_degradation_table():
    model = CircuitSeverityODEModel.init(("a",))
    tau = jnp.array([0.0, 1.0, 2.0, 2.5])
    q_value, severity = 0.4, 1.7
    q_knots = jnp.full(4, q_value)

    def shape_for_compound(compound_idx: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        return model.shape(compound_idx, q_knots, tau, circuit_severity=severity)

    g, h, w = jax.vmap(shape_for_compound)(jnp.arange(N_COMPOUNDS))
    for values in (g, h, w):
        assert values.dtype == jnp.float64
        assert jnp.all(jnp.isfinite(values))
    expected_h = q_value * (1.0 - jnp.exp(-model.physics.k[:, None] * tau))
    expected_w = severity * model.physics.rho[:, None] * tau
    np.testing.assert_allclose(h, expected_h, rtol=0, atol=1e-6)
    np.testing.assert_allclose(w, expected_w, rtol=0, atol=1e-9)
    assert jnp.all(jnp.diff(w[:, 1:], axis=0) > 0)
    assert jnp.all(jnp.diff(g[:, 1:], axis=0) > 0)

    defaults_h, defaults_w = model.solve(0, q_knots, tau)
    assert defaults_h.dtype == defaults_w.dtype == jnp.float64
    np.testing.assert_allclose(defaults_h, expected_h[0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(defaults_w, expected_w[0] / severity, rtol=0, atol=1e-9)
    table = model.degradation_table(0, tau, q_value=q_value, circuit_severity=severity)
    assert table.dtype == np.float64
    assert np.min(table) == 0.0
    np.testing.assert_allclose(table, g[0] - jnp.min(g[0]), rtol=0, atol=1e-10)


def test_loss_terms_use_circuit_severity_compound_offsets_and_mask():
    physics = MonotonePhysicsParams.from_constrained(
        0.3, [0.03, 0.05, 0.07, 0.09, 0.11], 1.0, 0.5, 0.5, [-0.6, -0.3, 0.0, 0.2, 0.5]
    )
    model = CircuitSeverityODEModel.init(("a", "b"), physics=physics)
    model = eqx.tree_at(lambda m: m.raw_log_severity, model, jnp.array([0.8, -0.4]))
    tau = jnp.arange(1.0, 4.0)
    compound_idx = jnp.array([0, 4])
    circuit_idx = jnp.array([1, 0])
    b = jnp.array([80.0, 85.0])
    q_value = 0.0
    expected_severity = jnp.exp(jnp.array([-0.6, 0.6]))
    g = (
        physics.compound_delta_b[compound_idx, None]
        + physics.gamma[compound_idx, None] * physics.h_opt[compound_idx, None] ** 2
        + (expected_severity * physics.rho[compound_idx])[:, None] * tau
    )
    batch = StintBatch(
        compound_idx=compound_idx,
        ctx=jnp.zeros((2, CTX_DIM)),
        tau=tau,
        mask=jnp.array([[True, True, True], [True, False, False]]),
        y=b[:, None] + g + jnp.array([[0.0, 1.0, -2.0], [3.0, 100.0, 100.0]]),
        q=jnp.full((2, 4), q_value),
        n_laps=jnp.array([3, 1]),
    )
    terms = model.loss_terms(b, batch, circuit_idx)
    assert set(terms) == {"data", "severity_reg"}
    assert all(value.dtype == jnp.float64 and jnp.isfinite(value) for value in terms.values())
    assert abs(terms["data"] - 3.5) < 1e-10
    assert abs(terms["severity_reg"] - 0.36) < 1e-12

    severity = model.severity_for_circuit("b")
    table = model.degradation_table(
        0, tau, q_value=q_value, circuit_severity=severity, zero_anchor=False, include_compound_delta_b=True
    )
    np.testing.assert_allclose(table, g[0], atol=1e-12, rtol=0)
    without_offset = model.degradation_table(
        0, tau, q_value=q_value, circuit_severity=severity, zero_anchor=False
    )
    np.testing.assert_allclose(without_offset, g[0] - physics.compound_delta_b[0], atol=1e-12, rtol=0)


def test_serialized_model_round_trip():
    template = CircuitSeverityODEModel.init(("a", "b"))
    model = eqx.tree_at(
        lambda m: (m.raw_log_severity, m.physics.raw_delta_b_free, m.noise_s),
        template,
        (jnp.array([0.7, -0.3]), jnp.array([-0.1, 0.1, 0.3, 0.25]), jnp.asarray(0.3)),
    )
    buffer = BytesIO()
    eqx.tree_serialise_leaves(buffer, model)
    buffer.seek(0)
    restored = eqx.tree_deserialise_leaves(buffer, template)

    assert jax.tree.structure(restored) == jax.tree.structure(model)
    for actual, expected in zip(jax.tree.leaves(restored), jax.tree.leaves(model), strict=True):
        assert actual.dtype == expected.dtype == jnp.float64
        assert np.max(np.abs(actual - expected)) < 1e-12
    tau = jnp.array([0.0, 1.0, 2.0])
    q_knots = jnp.full(3, 0.6)
    before = model.shape(
        4, q_knots, tau, circuit_severity=model.severity_for_circuit("a"), include_compound_delta_b=True
    )
    after = restored.shape(
        4, q_knots, tau, circuit_severity=restored.severity_for_circuit("a"), include_compound_delta_b=True
    )
    for actual, expected in zip(after, before, strict=True):
        assert np.max(np.abs(actual - expected)) < 1e-12


@pytest.fixture
def gold_and_stats() -> tuple[pd.DataFrame, FoldNormalization]:
    rows = []
    for stint, session, driver, circuit, season, fold, n_laps, last_clean in (
        ("a", "a23", 44, "a", 2023, "F1", 5, 5),
        ("b", "a23", 44, "a", 2023, "F1", 4, 4),
        ("c", "b24", 44, "b", 2024, "F2", 5, 5),
        ("d", "b24", 16, "b", 2024, "F2", 6, 3),
        ("e", "other", 16, "a", 2023, "F1", 4, 4),
        ("f", "outer", 16, "c", 2023, "F4", 4, 4),
    ):
        for lap in range(1, n_laps + 1):
            rows.append(
                {
                    "stint_id": stint,
                    "session_id": session,
                    "driver_id": driver,
                    "circuit_id": circuit,
                    "season": season,
                    "split_fold": fold,
                    "dataset_split": "development",
                    "normalization_test_fold": "F4",
                    "phi": 0.5,
                    "stint_lap": lap,
                    "race_lap": lap + 10,
                    "is_scored_lap": lap <= last_clean,
                    "is_model_input_lap": lap != 2,
                    "compound_c": "C4" if stint == "b" else "C2",
                    "obs_tyre_life": lap,
                    "obs_fresh_tyre": True,
                    "obs_track_temp_c": 28.0,
                    "proxy_q_heat": lap / 10,
                    "proxy_y": 80.0 + lap / 10,
                }
            )
    stats = FoldNormalization(
        test_fold="F4",
        proxy="test",
        phi=0.5,
        lower=0.0,
        upper=1.0,
        n_train=10,
        training_events=("a23", "b24", "outer"),
        training_circuits=("a", "b", "c"),
        circuit_q_means=(("a", 0.2), ("b", 0.3)),
        training_q_mean=0.25,
        decisions_sha256="",
        training_rows_sha256="",
    )
    return pd.DataFrame(rows).sample(frac=1, random_state=0), stats


def test_route_a_batch_matches_gold_guards_and_aligned_metadata(gold_and_stats):
    gold, stats = gold_and_stats
    batch = route_a_batch_from_gold(gold, stats)
    expected = batch_from_gold(gold.loc[gold.split_fold.ne(stats.test_fold)], stats)
    assert batch.stint_ids == ("a", "b", "c")
    assert batch.circuit_ids == ("a", "b")
    assert batch.group_keys == (("a23", "44"), ("b24", "44"))
    assert batch.n_groups == 2
    for values in (batch.circuit_idx, batch.group_idx):
        assert values.dtype == jnp.int32
        np.testing.assert_array_equal(values, [0, 0, 1])
    for actual, reference in zip(jax.tree.leaves(batch.stints), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(batch.stints.mask[1], [True, False, True, True, False])

    mapping = stint_circuit_map(gold)
    assert mapping == {"a": "a", "b": "a", "c": "b", "d": "b", "e": "a", "f": "c"}
    assert [mapping[stint_id] for stint_id in batch.stint_ids] == [
        batch.circuit_ids[idx] for idx in batch.circuit_idx
    ]


def test_route_a_batch_season_and_circuit_filters(gold_and_stats):
    gold, stats = gold_and_stats
    season = route_a_batch_from_gold(gold, stats, allowed_seasons={2023})
    assert season.stint_ids == ("a", "b")
    assert season.circuit_ids == ("a",)
    assert season.n_groups == 1
    assert season.stints.n_stints == 2
    circuit = route_a_batch_from_gold(gold, stats, allowed_circuits=("b", "unseen"))
    assert circuit.stint_ids == ("c",)
    assert circuit.circuit_ids == ("b",)
    np.testing.assert_array_equal(circuit.circuit_idx, [0])
    with pytest.raises(ValueError, match="no allowed training circuits"):
        route_a_batch_from_gold(gold, stats, allowed_circuits=("unseen",))


@pytest.mark.parametrize("split", ["holdout", pd.NA])
def test_route_a_batch_rejects_non_development_before_filtering(gold_and_stats, split):
    gold, stats = gold_and_stats
    gold["dataset_split"] = gold.dataset_split.astype("string")
    gold.loc[gold.stint_id.eq("f"), "dataset_split"] = split
    with pytest.raises(ValueError, match="holdout"):
        route_a_batch_from_gold(gold, stats)


def test_route_a_batch_rejects_empty_gold_and_ambiguous_circuit(gold_and_stats):
    gold, stats = gold_and_stats
    with pytest.raises(ValueError, match="non-empty"):
        route_a_batch_from_gold(gold.iloc[:0], stats)
    gold.loc[gold.index[0], "circuit_id"] = "other_circuit"
    with pytest.raises(ValueError, match="one circuit_id"):
        stint_circuit_map(gold)


@pytest.mark.parametrize("name", ["stint_offset_reg_weight", "delta_b_reg_weight"])
@pytest.mark.parametrize("value", [-0.01, np.nan, np.inf])
def test_hierarchical_penalty_weights_must_be_finite_and_nonnegative(name, value):
    with pytest.raises(ValueError, match=name):
        CircuitSeverityODEModel.init(("a",), **{name: value})


def test_hierarchical_offsets_and_loss_are_valid_lap_weighted():
    model = CircuitSeverityODEModel.init(("b", "a"), stint_offset_reg_weight=0.25, delta_b_reg_weight=0.12)
    model = eqx.tree_at(
        lambda m: (m.raw_log_severity, m.physics.raw_delta_b_free),
        model,
        (jnp.array([-0.2, 0.2]), jnp.array([-0.3, -0.1, 0.2, 0.5])),
    )
    tau = jnp.arange(1.0, 4.0)
    compound_idx = jnp.array([0, 4, 1])
    severity = jnp.exp(jnp.array([0.2, 0.2, -0.2]))
    delta_b = model.physics.compound_delta_b[compound_idx, None]
    shape = delta_b + 0.25 + (severity * model.physics.rho[compound_idx])[:, None] * tau
    residuals = jnp.array([[1.0, 3.0, 5.0], [7.0, 999.0, 999.0], [2.0, -1.0, 999.0]])
    mask = jnp.array([[True, True, True], [True, False, False], [True, True, False]])
    batch = RouteAStintBatch(
        stints=StintBatch(
            compound_idx=compound_idx,
            ctx=jnp.zeros((3, CTX_DIM)),
            tau=tau,
            mask=mask,
            y=shape + residuals,
            q=jnp.zeros((3, 4)),
            n_laps=jnp.array([3, 1, 2]),
        ),
        circuit_idx=jnp.array([0, 0, 1], dtype=jnp.int32),
        group_idx=jnp.array([0, 0, 1], dtype=jnp.int32),
        circuit_ids=("a", "b"),
        group_keys=(("session_a", "44"), ("session_b", "44")),
        stint_ids=("a1", "a2", "b1"),
        n_groups=2,
    )
    np.testing.assert_allclose(model.batch_shape(batch), shape, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        model.batch_shape(batch, include_compound_delta_b=False), shape - delta_b, atol=1e-12, rtol=0
    )
    b_group, initial_u = model.init_hierarchical_offsets(batch)
    assert b_group.dtype == initial_u.dtype == jnp.float64
    np.testing.assert_allclose(b_group, [4.0, 0.5], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(initial_u, [0.0, 0.0, 0.0])

    u_stint = jnp.array([0.2, -0.5, 0.1])
    raw = model.hierarchical_loss_terms(b_group, u_stint, batch)
    # Each compound appears in one stint here, so within-compound centering leaves u_centered == 0.
    mse = np.mean(np.square([-3.0, -1.0, 1.0, 3.0, 1.5, -1.5]))
    offset_penalty = (0.2**2 + 0.5**2 + 0.1**2) / 3
    delta_b_penalty = (0.3**2 + 0.1**2 + 0.2**2 + 0.5**2) / 5
    assert raw == pytest.approx(
        {
            "data": mse,
            "severity_reg": 0.04,
            "stint_offset_reg": offset_penalty,
            "delta_b_reg": delta_b_penalty,
        }
    )
    expected = mse + 0.05 * 0.04 + 0.25 * offset_penalty + 0.12 * delta_b_penalty
    assert model.objective_from_terms(raw) == pytest.approx(expected)
    assert not model.uses_collocation

    def objective(delta_b_free, log_severity):
        candidate = eqx.tree_at(
            lambda m: (m.physics.raw_delta_b_free, m.raw_log_severity), model, (delta_b_free, log_severity)
        )
        return candidate.objective_from_terms(candidate.hierarchical_loss_terms(b_group, u_stint, batch))

    value, grads = jax.value_and_grad(objective, argnums=(0, 1))(
        model.physics.raw_delta_b_free, model.raw_log_severity
    )
    assert value == pytest.approx(expected)
    for grad in grads:
        assert grad.dtype == jnp.float64
        assert jnp.all(jnp.isfinite(grad))
        assert jnp.linalg.norm(grad) > 0


def test_route_a_prior_samples_ordered_rho_and_shared_parameter_ranges():
    params = sample_route_a_prior_physics(jax.random.key(17))
    for name in ("k", "gamma", "h_opt", "kappa"):
        lower, upper, _ = PRIOR_RANGES[name]
        values = getattr(params, name)
        assert values.dtype == jnp.float64
        assert jnp.all((values >= lower) & (values <= upper))
    assert 0.015 <= params.rho[0] <= 0.04
    assert jnp.all((jnp.diff(params.rho) >= 0.005) & (jnp.diff(params.rho) <= 0.025))
    np.testing.assert_array_equal(params.compound_delta_b, np.zeros(N_COMPOUNDS))


@pytest.fixture
def route_a_forecast_inputs() -> tuple[CircuitSeverityODEModel, StintHistory, Scenario]:
    model = CircuitSeverityODEModel.init(("a", "b"))
    model = eqx.tree_at(lambda m: m.raw_log_severity, model, jnp.array([0.6, -0.6]))
    history = StintHistory(
        stint_id="a1",
        t0=5,
        tau=np.array([1.0, 3.0, 5.0]),
        y=np.array([80.0, 80.2, 80.6]),
        q=np.array([0.3, 0.6, 0.4]),
        ctx=StintContext(4, 1.0, True, 28.0, 0.4),
        race_lap_t0=15,
    )
    return model, history, Scenario(q_bar=0.8)


def test_route_a_forecast_severity_lookup_override_and_padding(route_a_forecast_inputs):
    model, history, scenario = route_a_forecast_inputs
    horizon = 3
    known = model.forecast(history, horizon, scenario, circuit_id="a")
    unseen = model.forecast(history, horizon, scenario, circuit_id="unseen")
    override = model.forecast(history, horizon, scenario, circuit_id="a", circuit_severity=1.0)
    np.testing.assert_allclose(unseen.mean_s, override.mean_s, atol=1e-12, rtol=0)
    # Different severities can lead the adaptive solver to choose different steps.
    np.testing.assert_allclose(known.latent_w_s, unseen.latent_w_s * np.exp(0.6), atol=1e-5, rtol=0)
    assert np.all(known.mean_s > unseen.mean_s)

    times = np.concatenate([history.tau, np.arange(6.0, 9.0)])
    q_knots = forecast_q_knots(history, horizon, scenario)
    g, h, w = model.shape(4, q_knots, times, circuit_severity=np.exp(0.6))
    unpadded = build_prediction(g[None, :3], g[None, 3:], history.y, float(model.noise_s), h[3:], w[3:])
    longer = model.forecast(history, 17, scenario, circuit_id="a")
    for name in ("mean_s", "sigma_s", "latent_h", "latent_w_s"):
        np.testing.assert_allclose(getattr(known, name), getattr(unpadded, name), atol=2e-6, rtol=0)
        np.testing.assert_allclose(getattr(known, name), getattr(longer, name)[:horizon], atol=2e-6, rtol=0)
    with pytest.raises(ValueError, match="horizon"):
        model.forecast(history, 0, scenario)


def test_route_a_ensemble_uses_exact_mixture_and_supports_unit_severity(route_a_forecast_inputs):
    model, history, scenario = route_a_forecast_inputs
    mapping = {history.stint_id: "a"}
    high_noise = eqx.tree_at(lambda m: m.noise_s, model, jnp.asarray(2.0))
    known = RouteAMember(model, mapping)
    unit = RouteAMember(model, mapping, force_unit_severity=True)
    noisy = RouteAMember(high_noise, mapping, force_unit_severity=True)
    ensemble = RouteAEnsemble((known, unit, unit, unit, noisy))
    forecast = ensemble.forecast(history, 3, scenario)
    direct_known = model.forecast(history, 3, scenario, circuit_id="a")
    direct_unit = model.forecast(history, 3, scenario)
    np.testing.assert_allclose(forecast.member_means_s[0], direct_known.mean_s)
    np.testing.assert_allclose(forecast.member_means_s[1], direct_unit.mean_s)
    assert not np.allclose(direct_known.mean_s, direct_unit.mean_s)
    assert known.state_digest() != unit.state_digest()
    assert known.state_digest() != RouteAMember(model, {}).state_digest()
    assert ensemble.state_digest() != RouteAEnsemble(tuple(reversed(ensemble.members))).state_digest()
    np.testing.assert_allclose(forecast.mean_s, forecast.member_means_s.mean(axis=0))
    variance = np.mean(forecast.member_sigma_s**2, axis=0) + np.var(forecast.member_means_s, axis=0)
    np.testing.assert_allclose(forecast.sigma_s**2, variance, atol=1e-12, rtol=0)
    assert np.all(forecast.sigma_s < forecast.member_sigma_s.max(axis=0))
    with pytest.raises(ValueError, match="five members"):
        RouteAEnsemble((known,)).forecast(history, 3, scenario)
