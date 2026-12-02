"""Tests for the single-car JAX simulator and NumPy reference (PLAN T15, S5a)."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from apexpinn.sim.reference_numpy import simulate_numpy
from apexpinn.sim.simulator import RaceConfig, simulate
from apexpinn.sim.strategies import (
    StrategyBatch,
    StrategySpec,
    generate_candidate_strategies,
    validate_strategy,
)
from apexpinn.sim.tables import make_linear_tables


@pytest.fixture
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _one_stop_batch(race_length: int, c_start: int = 0, c_next: int = 1) -> StrategyBatch:
    specs = [StrategySpec(f"1S_L{lap}", (c_start, c_next), (lap,)) for lap in range(1, race_length)]
    return StrategyBatch.from_specs(specs, race_length, 2, max_stops=2)


# T15 acceptance test 1: S5a analytic 1-stop optimum
@pytest.mark.parametrize(
    ("race_length", "rho1", "rho2", "offset1", "offset2"),
    [
        (50, 0.05, 0.05, 0.0, 0.0),
        (60, 0.04, 0.08, 0.0, 0.0),
        (56, 0.03, 0.09, 0.6, 0.0),  # delta_b = offset2 - offset1 = -0.6
        (54, 0.08, 0.04, 0.0, 0.6),  # delta_b = +0.6
    ],
)
def test_s5a_analytic_one_stop_optimum(x64, race_length, rho1, rho2, offset1, offset2):
    tables = make_linear_tables([rho1, rho2], offsets_s=[offset1, offset2], max_laps=race_length)
    batch = _one_stop_batch(race_length)
    race = RaceConfig(
        race_length=race_length,
        base_pace_s=90.0,
        phi=0.06,
        pit_loss_samples_s=(22.0,),
        use_lap_noise=False,
        deterministic_pit_loss=True,
    )
    out = simulate(tables, batch, race, n_rollouts=1, key=jax.random.key(0))
    best_idx = int(np.argmin(out.mean_s))
    best_lap = int(batch.first_stop_lap[best_idx])
    delta_b = offset2 - offset1
    analytic = (rho2 * race_length + delta_b) / (rho1 + rho2)
    assert abs(best_lap - analytic) <= 1.0


@given(
    race_length=st.integers(min_value=30, max_value=66),
    rho1=st.floats(min_value=0.02, max_value=0.12),
    rho2=st.floats(min_value=0.02, max_value=0.12),
    delta_b=st.floats(min_value=-0.8, max_value=0.8),
)
@settings(max_examples=25, deadline=None)
def test_s5a_analytic_one_stop_property(race_length, rho1, rho2, delta_b):
    analytic = (rho2 * race_length + delta_b) / (rho1 + rho2)
    if not 2.0 <= analytic <= race_length - 2.0:
        return
    tables = make_linear_tables([rho1, rho2], offsets_s=[0.0, delta_b], max_laps=race_length)
    batch = _one_stop_batch(race_length)
    race = RaceConfig(
        race_length=race_length,
        base_pace_s=90.0,
        phi=0.06,
        pit_loss_samples_s=(20.0,),
        use_lap_noise=False,
        deterministic_pit_loss=True,
    )
    out = simulate_numpy(tables, batch, race)
    best_lap = int(batch.first_stop_lap[int(np.argmin(out.mean_s))])
    assert abs(best_lap - analytic) <= 1.0


# T15 acceptance test 2: stint_lap resets after stop, compound switches, pit loss added once per stop
def test_pit_reset_compound_switch_and_single_pit_loss(x64):
    # Linear table: c0 -> 0.1 * tau, c1 -> 0.2 * tau
    tables = make_linear_tables([0.1, 0.2], offsets_s=[0.0, 1.0], max_laps=10)
    s_1stop = StrategySpec("one_stop", (0, 1), (3,))
    s_2stop = StrategySpec("two_stop", (0, 1, 0), (2, 4))
    batch = StrategyBatch.from_specs([s_1stop, s_2stop], race_length=6, n_compounds=2, max_stops=2)
    race = RaceConfig(
        race_length=6,
        base_pace_s=80.0,
        phi=0.0,
        pit_loss_samples_s=(15.5,),
        use_lap_noise=False,
        deterministic_pit_loss=True,
    )
    out = simulate(tables, batch, race, n_rollouts=1, key=jax.random.key(0))
    # 1-stop at lap 3: c0 laps 1,2,3 (0.1, 0.2, 0.3) + 15.5 + c1 laps 1,2,3 (1.2, 1.4, 1.6)
    expected_1 = 6 * 80.0 + (0.1 + 0.2 + 0.3) + (1.2 + 1.4 + 1.6) + 15.5
    # 2-stop at laps 2,4: c0 (0.1, 0.2) + 15.5 + c1 (1.2, 1.4) + 15.5 + c0 (0.1, 0.2)
    expected_2 = 6 * 80.0 + (0.1 + 0.2) + (1.2 + 1.4) + (0.1 + 0.2) + 2 * 15.5
    assert out.mean_s[0] == pytest.approx(expected_1, abs=1e-12)
    assert out.mean_s[1] == pytest.approx(expected_2, abs=1e-12)


# T15 acceptance test 3: two-dry-compound legality
def test_rejects_single_compound_and_invalid_stops():
    with pytest.raises(ValueError, match="two-dry-compound"):
        validate_strategy(StrategySpec("illegal", (0, 0), (10,)), race_length=30, n_compounds=3)
    with pytest.raises(ValueError, match="two-dry-compound"):
        validate_strategy(StrategySpec("illegal2", (1, 1, 1), (10, 20)), race_length=30, n_compounds=3)
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_strategy(StrategySpec("bad_order", (0, 1, 2), (20, 10)), race_length=30, n_compounds=3)
    with pytest.raises(ValueError, match="stops"):
        validate_strategy(
            StrategySpec("three_stop", (0, 1, 2, 0), (5, 10, 15)), race_length=30, n_compounds=3
        )


# T15 acceptance test 4: PRNG determinism
def test_prng_determinism(x64):
    tables = make_linear_tables([0.04, 0.07, 0.10], offsets_s=[0.0, -0.3, -0.6], max_laps=40, noise_s=0.4)
    batch = generate_candidate_strategies(40, actual_stops=(18,))
    race = RaceConfig(
        race_length=40,
        base_pace_s=85.0,
        phi=0.06,
        pit_loss_samples_s=(20.5, 22.0, 24.5),
        use_lap_noise=True,
        deterministic_pit_loss=False,
    )
    out1 = simulate(tables, batch, race, n_rollouts=32, key=jax.random.key(42))
    out2 = simulate(tables, batch, race, n_rollouts=32, key=jax.random.key(42))
    out3 = simulate(tables, batch, race, n_rollouts=32, key=jax.random.key(99))
    assert np.array_equal(out1.finish_times_s, out2.finish_times_s)
    assert np.array_equal(out1.rank, out2.rank)
    assert not np.array_equal(out1.finish_times_s, out3.finish_times_s)


# T15 acceptance test 5: JAX vs NumPy parity within 1e-4 s
def test_jax_and_numpy_reference_parity(x64):
    tables = make_linear_tables([0.03, 0.06, 0.09], offsets_s=[0.0, -0.3, -0.6], max_laps=45)
    batch = generate_candidate_strategies(45, actual_stops=(20,), step_1stop=5, step_2stop=6)
    race = RaceConfig(
        race_length=45,
        base_pace_s=88.0,
        phi=0.06,
        pit_loss_samples_s=(21.0, 23.0, 25.0),
        use_lap_noise=False,
        deterministic_pit_loss=True,
    )
    jax_out = simulate(tables, batch, race, n_rollouts=1, key=jax.random.key(0))
    np_out = simulate_numpy(tables, batch, race, n_rollouts=1)
    max_diff = float(np.max(np.abs(jax_out.mean_s - np_out.mean_s)))
    assert max_diff < 1e-9
    assert np.array_equal(jax_out.rank, np_out.rank)


# T15 acceptance test 6: phi shifts finish times identically and leaves rankings unchanged
def test_phi_shift_preserves_strategy_ranks(x64):
    race_length = 41
    tables = make_linear_tables([0.041, 0.073, 0.117], offsets_s=[0.0, -0.37, -0.83], max_laps=race_length)
    batch = generate_candidate_strategies(race_length, actual_stops=(17,), step_1stop=2, step_2stop=5)
    race_low = RaceConfig(
        race_length=race_length,
        base_pace_s=90.0,
        phi=0.03,
        pit_loss_samples_s=(22.0,),
        use_lap_noise=False,
        deterministic_pit_loss=True,
    )
    race_high = RaceConfig(
        race_length=race_length,
        base_pace_s=90.0,
        phi=0.09,
        pit_loss_samples_s=(22.0,),
        use_lap_noise=False,
        deterministic_pit_loss=True,
    )
    out_low = simulate(tables, batch, race_low, n_rollouts=1, key=jax.random.key(0))
    out_high = simulate(tables, batch, race_high, n_rollouts=1, key=jax.random.key(0))
    expected_shift = (0.09 - 0.03) * race_length * (race_length - 1) / 2.0
    assert np.allclose(out_high.mean_s - out_low.mean_s, expected_shift, atol=1e-9)
    # Strict order over all non-tied strategy pairs is invariant; 1-stop ranks match exactly.
    non_tied = np.abs(out_low.mean_s[:, None] - out_low.mean_s[None, :]) > 1e-9
    order_low = out_low.mean_s[:, None] < out_low.mean_s[None, :]
    order_high = out_high.mean_s[:, None] < out_high.mean_s[None, :]
    assert np.array_equal(order_low & non_tied, order_high & non_tied)
    one_stop_mask = batch.n_stops == 1
    assert np.array_equal(
        np.argsort(out_low.mean_s[one_stop_mask]), np.argsort(out_high.mean_s[one_stop_mask])
    )


def test_expected_model_hash_enforced_and_candidate_bounds(x64):
    tables = make_linear_tables([0.05, 0.08, 0.10], model_hash="abc123", max_laps=50)
    batch = generate_candidate_strategies(50, actual_stops=(25,), window_laps=10, min_stint_laps=5)
    one_stop_laps = batch.first_stop_lap[batch.n_stops == 1]
    assert np.all(one_stop_laps >= 15)
    assert np.all(one_stop_laps <= 35)
    assert np.all(batch.first_stop_lap >= 5)
    assert set(batch.n_stops.tolist()) == {1, 2}

    bad_race = RaceConfig(
        race_length=50,
        base_pace_s=85.0,
        phi=0.06,
        pit_loss_samples_s=(22.0,),
        expected_model_hash="wrong",
    )
    with pytest.raises(ValueError, match="model_hash"):
        simulate(tables, batch, bad_race, n_rollouts=1, key=jax.random.key(0))


def test_summarize_eval_events_and_report_render(tmp_path):
    from apexpinn.eval.strategy_eval import (
        rebuild_prototype_report,
        render_prototype_report,
        summarize_eval_events,
    )

    arm_entry = {
        "strategy_id": "1S_L28",
        "compounds": [1, 0],
        "stop_laps": [28],
        "n_stops": 1,
        "first_stop_lap": 28,
        "mean_s": 5000.0,
        "std_s": 5.0,
        "p90_s": 5006.0,
        "is_extreme_boundary": False,
        "is_min_stint_boundary": False,
    }
    midpoint_entry = {k: v for k, v in arm_entry.items() if k != "compounds"}
    h4_entry = {
        "pit_shift_m2_ens_mean": 0.99,
        "pit_shift_m2_ens_p90": 0.99,
        "pit_shift_m2_point_mean": 0.99,
        "pit_shift_b0_mean": None,
        "boot_m2_ens5_mean": 0.90,
        "boot_m2_ens5_p90": 0.90,
        "boot_m2_single1_point": 0.80,
    }
    row = {
        "event_id": "2024_melbourne",
        "stratum": "primary_clean_green_1_or_2_stop",
        "race_length": 58,
        "actual_stops": [26],
        "actual_first_stop_median": 26,
        "modal_clean_stops": 1,
        "arms": {
            "m2_raw_bs0_db_0.0": arm_entry,
            "m2_zero_anchored_db_0.0": arm_entry,
            "m2_zero_anchored_db_0.3": arm_entry,
            "m2_zero_anchored_db_0.6": arm_entry,
            "m2_point_mean_db_0.3": arm_entry,
            "m2_circuit_q_db_0.3": arm_entry,
            "b0_zero_anchored_db_0.0": None,
            "b0_zero_anchored_db_0.3": None,
            "b0_zero_anchored_db_0.6": None,
            "naive_midpoint": midpoint_entry,
        },
        "h4": {"db_0.0": h4_entry, "db_0.3": h4_entry, "db_0.6": h4_entry},
    }
    summary = summarize_eval_events([row], excluded_unsupported_events=0, wall_time_s=1.25)
    assert summary["primary_clean_events"] == 1
    assert summary["primary_b0_paired_events"] == 0
    m2_arm = summary["primary_arms"]["m2_zero_anchored_db_0.3"]
    assert m2_arm["n_events"] == 1
    assert m2_arm["gap_median_laps"] == 2.0
    assert m2_arm["window_boundary_rate"] == 0.0
    assert m2_arm["hard_usage_rate"] == 1.0
    assert m2_arm["soft_usage_rate"] == 0.0
    assert m2_arm["two_stop_rate"] == 0.0
    assert summary["clamped_midpoint_primary"]["n_events"] == 1
    assert summary["primary_b0_paired_arms"]["m2_zero_anchored_db_0.3"]["n_events"] == 0

    pit_audit = {
        "instrument": {"gold_sha256": "0" * 64},
        "status_counts": {"ok": 1},
        "circuits": {
            "melbourne": {
                "n_dry_events": 2,
                "n_total_pit_in": 40,
                "n_green_pairs": 35,
                "n_usable_bracket": 33,
                "median_s": 20.55,
                "iqr_s": 1.85,
                "status": "ok",
            }
        },
    }
    comp_entry = {"raw_bs0_at_q_0p5": {"tau_5": 0.1}}
    table_audit = {
        "folds": {
            "F1": {
                "monotone_c1_to_c5_net_rise": False,
                "validation_scale_s_summary": {"mean": 1.3},
                "b0_recovered": {"noise_s": 0.8372, "missing_compounds": ["C5"]},
                "compounds": {"C2": comp_entry, "C5": comp_entry},
            }
        }
    }
    eval_payload = {
        "conditions": {"n_rollouts": 256, "seed": 0, "delta_b_step_grid_s": [0.0, 0.3, 0.6]},
        "summary": summary,
        "events": [row],
    }
    report = render_prototype_report(pit_audit, table_audit, eval_payload, out_dir=tmp_path)
    assert "\u2014" not in report
    assert "Median |rec - act|" not in report
    assert "Median abs(rec - act) (laps)" in report
    assert "m2_zero_anchored_db_0.3" in report

    from apexpinn.cloud.artifacts import write_json

    write_json(tmp_path / "pit_loss_audit.json", pit_audit)
    write_json(tmp_path / "table_audit.json", table_audit)
    write_json(tmp_path / "strategy_eval.json", eval_payload)
    rebuilt = rebuild_prototype_report(tmp_path)
    assert rebuilt["summary"]["primary_arms"]["m2_zero_anchored_db_0.3"]["n_events"] == 1
    assert (tmp_path / "report.md").is_file()
