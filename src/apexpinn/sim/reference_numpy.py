"""Plain Python/NumPy reference loop simulator for parity verification (PLAN T15)."""

from __future__ import annotations

import numpy as np

from apexpinn.contracts import SimulationOutput
from apexpinn.sim.simulator import RaceConfig, summarize_simulation
from apexpinn.sim.strategies import StrategyBatch
from apexpinn.sim.tables import DegTables


def simulate_numpy(
    tables: DegTables,
    strategies: StrategyBatch,
    race: RaceConfig,
    *,
    n_rollouts: int = 1,
    member_indices: np.ndarray | None = None,
    lap_noise: np.ndarray | None = None,
    pit_loss_draws: np.ndarray | None = None,
) -> SimulationOutput:
    """Reference CPU Python-loop rollout matching simulate() arithmetic without JAX."""
    if race.expected_model_hash is not None:
        tables.verify_hash(race.expected_model_hash)
    if race.expected_table_config_hash is not None:
        tables.verify_table_config_hash(race.expected_table_config_hash)
    if strategies.race_length != race.race_length:
        raise ValueError("strategy race_length does not match RaceConfig race_length")
    if tables.values_s.shape[2] < race.race_length:
        raise ValueError("DegTables max_laps is smaller than race_length")
    if n_rollouts < 1:
        raise ValueError("n_rollouts must be >= 1")

    n_strat = len(strategies.strategy_ids)
    race_len = race.race_length

    m_idx = (
        np.zeros(n_rollouts, dtype=np.int64)
        if member_indices is None
        else np.asarray(member_indices, dtype=np.int64)
    )
    noise = (
        np.zeros((n_rollouts, race_len), dtype=np.float64)
        if lap_noise is None
        else np.asarray(lap_noise, dtype=np.float64)
    )
    if pit_loss_draws is None:
        pit_val = float(np.median(race.pit_loss_samples_s)) + race.pit_loss_shift_s
        pits = np.full((n_rollouts, race_len), pit_val, dtype=np.float64)
    else:
        pits = np.asarray(pit_loss_draws, dtype=np.float64)

    finish = np.zeros((n_strat, n_rollouts), dtype=np.float64)
    vals = tables.values_s
    for s_idx in range(n_strat):
        start_c = int(strategies.start_compound_idx[s_idx])
        flags = strategies.stop_flags[s_idx]
        next_cs = strategies.next_compound_idx[s_idx]
        for r_idx in range(n_rollouts):
            table_m = vals[m_idx[r_idx]]
            cum_time = 0.0
            stint_lap = 0
            compound_idx = start_c
            for lap_idx in range(race_len):
                race_lap = lap_idx + 1
                deg = float(table_m[compound_idx, stint_lap])
                lap_time = (
                    race.base_pace_s + race.phi * (race_len - race_lap) + deg + float(noise[r_idx, lap_idx])
                )
                if bool(flags[lap_idx]):
                    lap_time += float(pits[r_idx, lap_idx])
                    stint_lap = 0
                    compound_idx = int(next_cs[lap_idx])
                else:
                    stint_lap += 1
                cum_time += lap_time
            finish[s_idx, r_idx] = cum_time

    return summarize_simulation(strategies.strategy_ids, finish)
