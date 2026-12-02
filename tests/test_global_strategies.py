"""Tests for global pit-strategy enumeration and risk-aware simulation."""

from __future__ import annotations

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from apexpinn.sim import (
    DegTables,
    RaceConfig,
    StrategyBatch,
    StrategySpec,
    generate_candidate_strategies,
    generate_global_candidate_strategies,
    make_linear_tables,
    simulate,
)


@pytest.fixture
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def test_global_candidates_cover_legal_grid():
    batch = generate_global_candidate_strategies(57)
    dispatched = generate_candidate_strategies(57, window_laps=None, step_2stop=5)

    assert batch.specs == dispatched.specs
    assert batch.strategy_ids == dispatched.strategy_ids
    assert len(batch.strategy_ids) == len(set(batch.strategy_ids))
    assert Counter(spec.stop_laps for spec in batch.specs if len(spec.stop_laps) == 1) == {
        (lap,): 6 for lap in range(5, 53)
    }
    assert Counter(spec.stop_laps for spec in batch.specs if len(spec.stop_laps) == 2) == {
        (first, second): 24 for first in range(5, 48, 5) for second in range(10, 53, 5) if second > first
    }
    for spec in batch.specs:
        assert len(set(spec.compounds)) >= 2
        assert np.all(np.diff((0, *spec.stop_laps, 57)) >= 5)


def test_global_dispatch_forwards_custom_options():
    batch = generate_candidate_strategies(
        20,
        window_laps=None,
        n_compounds=2,
        compound_labels=("A", "B"),
        max_stops=1,
        step_1stop=4,
        min_stint_laps=3,
    )
    assert batch.strategy_ids == tuple(f"1S_{pair}_L{lap}" for lap in (3, 7, 11, 15) for pair in ("AB", "BA"))


def test_shortest_feasible_race_has_only_one_stop_candidates():
    batch = generate_global_candidate_strategies(2, min_stint_laps=1)
    assert len(batch.specs) == 6
    assert all(spec.stop_laps == (1,) for spec in batch.specs)


@pytest.mark.parametrize("actual_stops", [None, ()])
def test_windowed_candidates_require_actual_stops(actual_stops):
    with pytest.raises(ValueError, match="actual_stops"):
        generate_candidate_strategies(57, actual_stops=actual_stops, window_laps=10)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("race_length", 9),
        ("race_length", 57.0),
        ("race_length", True),
        ("n_compounds", 1),
        ("n_compounds", True),
        ("compound_labels", ("H", "M")),
        ("max_stops", 3),
        ("max_stops", True),
        ("step_1stop", 0),
        ("step_1stop", True),
        ("step_2stop", 0),
        ("step_2stop", True),
        ("min_stint_laps", 0),
        ("min_stint_laps", True),
    ],
)
def test_global_candidates_reject_invalid_options(option, value):
    kwargs = {"race_length": 57, option: value}
    with pytest.raises(ValueError, match=option):
        generate_global_candidate_strategies(**kwargs)


def test_global_simulation_recovers_two_stop_optimum_outside_window(x64):
    race_length = 57
    tables = make_linear_tables([0.8, 0.95, 1.3], max_laps=race_length)
    race = RaceConfig(
        race_length=race_length,
        base_pace_s=80.0,
        phi=0.0,
        pit_loss_samples_s=(20.0,),
        use_lap_noise=False,
        deterministic_pit_loss=True,
    )
    global_batch = generate_global_candidate_strategies(race_length)
    window_batch = generate_candidate_strategies(race_length, actual_stops=(35,), step_2stop=5)
    key = jax.random.key(0)
    global_out = simulate(tables, global_batch, race, n_rollouts=1, key=key)
    window_out = simulate(tables, window_batch, race, n_rollouts=1, key=key)
    global_best = int(np.argmin(global_out.mean_s))
    window_best = int(np.argmin(window_out.mean_s))

    # The slope-weighted triangular sums are minimized by two 20-lap hard stints and 17 on medium.
    assert global_batch.specs[global_best] == StrategySpec("2S_HHM_L20_40", (0, 0, 1), (20, 40))
    expected_s = 57 * 80.0 + 2 * 20.0 + 2 * 0.8 * sum(range(1, 21)) + 0.95 * sum(range(1, 18))
    assert global_out.mean_s[global_best] == pytest.approx(expected_s, rel=0, abs=1e-9)
    assert global_out.strategy_ids[global_best] not in window_batch.strategy_ids

    # The second-stop anchor is 46 for a single observed stop at 35, so the window opens at 36.
    assert window_batch.specs[window_best].stop_laps == (18, 36)
    assert window_out.mean_s[window_best] - global_out.mean_s[global_best] == pytest.approx(2.7, abs=1e-9)


def test_p90_prefers_lower_ensemble_variance_at_equal_mean(x64, monkeypatch):
    race_length = 10
    n_members = 5
    slopes = np.full((n_members, 3), 0.25)
    slopes[:, 2] += np.arange(-2, 3) / 16
    tables = DegTables(
        values_s=slopes[:, :, None] * np.arange(1, race_length + 1),
        member_noise_s=np.zeros(n_members),
        compound_names=("H", "M", "S"),
        compound_offsets_s=(0.0, 0.0, 0.0),
        model_hash="synthetic_variance",
        zero_anchored=False,
    )
    batch = StrategyBatch.from_specs(
        [StrategySpec("riskier", (0, 2), (5,)), StrategySpec("steadier", (0, 1), (5,))],
        race_length,
        n_compounds=3,
    )
    race = RaceConfig(
        race_length=race_length,
        base_pace_s=80.0,
        phi=0.0,
        pit_loss_samples_s=(20.0,),
        use_lap_noise=False,
        deterministic_pit_loss=True,
    )
    # Exercise the full rollout and summary with an exactly balanced draw from the five members.
    monkeypatch.setattr(jax.random, "randint", lambda *args, **kwargs: jnp.arange(n_members, dtype=jnp.int32))
    out = simulate(tables, batch, race, n_rollouts=n_members, key=jax.random.key(0))

    np.testing.assert_allclose(out.mean_s, [827.5, 827.5], rtol=0, atol=1e-9)
    np.testing.assert_allclose(out.p90_s, [829.0, 827.5], rtol=0, atol=1e-9)
    assert out.std_s[0] > out.std_s[1]
    assert int(np.argmin(out.p90_s)) == 1
