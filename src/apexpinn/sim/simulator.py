"""JAX Monte Carlo pit-strategy simulator (PLAN T15, PROJECT sections 4.8 and 5.5)."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from apexpinn.contracts import SimulationOutput
from apexpinn.sim.strategies import StrategyBatch
from apexpinn.sim.tables import DegTables


@dataclass(frozen=True)
class RaceConfig:
    """Static race parameters and empirical pit-loss pool for simulate()."""

    race_length: int
    base_pace_s: float
    phi: float
    pit_loss_samples_s: tuple[float, ...]
    pit_loss_shift_s: float = 0.0
    use_lap_noise: bool = True
    deterministic_pit_loss: bool = False
    expected_model_hash: str | None = None
    expected_table_config_hash: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.race_length, bool) or self.race_length < 2:
            raise ValueError(f"race_length must be an integer >= 2, got {self.race_length!r}")
        for name in ("base_pace_s", "phi", "pit_loss_shift_s"):
            val = float(getattr(self, name))
            if not np.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")
            object.__setattr__(self, name, val)
        samples = tuple(float(x) for x in self.pit_loss_samples_s)
        if not samples or not all(np.isfinite(samples)):
            raise ValueError("pit_loss_samples_s must be a non-empty sequence of finite floats")
        object.__setattr__(self, "pit_loss_samples_s", samples)


def _rollout_one(
    table_m: jax.Array,
    start_compound_idx: jax.Array,
    stop_flags: jax.Array,
    next_compound_idx: jax.Array,
    lap_noise: jax.Array,
    pit_draws: jax.Array,
    base_pace: jax.Array,
    phi: jax.Array,
    race_laps: jax.Array,
    race_length_scalar: jax.Array,
) -> jax.Array:
    """One rollout for one strategy using jax.lax.scan over race laps 1..L."""
    dtype = table_m.dtype

    def step(carry, xs):
        cum_time, stint_lap, compound_idx = carry
        race_lap, stop_flag, next_comp, noise_t, pit_t = xs
        deg = table_m[compound_idx, stint_lap]
        lap_time = (
            base_pace
            + phi * (race_length_scalar - race_lap)
            + deg
            + noise_t
            + jnp.where(stop_flag, pit_t, jnp.zeros((), dtype=dtype))
        )
        next_stint = jnp.where(stop_flag, jnp.asarray(0, dtype=jnp.int32), stint_lap + 1)
        next_compound = jnp.where(stop_flag, next_comp, compound_idx)
        return (cum_time + lap_time, next_stint, next_compound), lap_time

    init_carry = (jnp.zeros((), dtype=dtype), jnp.asarray(0, dtype=jnp.int32), start_compound_idx)
    (total_time, _, _), _ = jax.lax.scan(
        step, init_carry, (race_laps, stop_flags, next_compound_idx, lap_noise, pit_draws)
    )
    return total_time


def _simulate_kernel_impl(
    tables: jax.Array,
    member_indices: jax.Array,
    start_compound_idx: jax.Array,
    stop_flags: jax.Array,
    next_compound_idx: jax.Array,
    lap_noise: jax.Array,
    pit_draws: jax.Array,
    base_pace: jax.Array,
    phi: jax.Array,
) -> jax.Array:
    """Vectorized rollout kernel over (n_strategies, n_rollouts)."""
    race_len = stop_flags.shape[1]
    dtype = tables.dtype
    race_laps = jnp.arange(1, race_len + 1, dtype=dtype)
    length_scalar = jnp.asarray(float(race_len), dtype=dtype)

    def one_strategy(start_c, flags, next_c):
        def one_rollout(m_idx, noise_r, pit_r):
            return _rollout_one(
                tables[m_idx],
                start_c,
                flags,
                next_c,
                noise_r,
                pit_r,
                base_pace,
                phi,
                race_laps,
                length_scalar,
            )

        return jax.vmap(one_rollout)(member_indices, lap_noise, pit_draws)

    return jax.vmap(one_strategy)(start_compound_idx, stop_flags, next_compound_idx)


_simulate_kernel = jax.jit(_simulate_kernel_impl)


def prepare_simulation_draws(
    tables: DegTables,
    race: RaceConfig,
    n_rollouts: int,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Generate shared CRN member indices, lap noise, and pit-loss draws."""
    dtype = jnp.result_type(float)
    n_members = tables.values_s.shape[0]
    race_len = race.race_length

    k_mem, k_noise, k_pit = jax.random.split(key, 3)
    if n_members == 1:
        member_indices = jnp.zeros((n_rollouts,), dtype=jnp.int32)
    else:
        member_indices = jax.random.randint(k_mem, (n_rollouts,), 0, n_members, dtype=jnp.int32)

    member_noise = jnp.asarray(tables.member_noise_s, dtype=dtype)
    if race.use_lap_noise:
        z = jax.random.normal(k_noise, (n_rollouts, race_len), dtype=dtype)
        lap_noise = z * member_noise[member_indices, None]
    else:
        lap_noise = jnp.zeros((n_rollouts, race_len), dtype=dtype)

    if race.deterministic_pit_loss:
        med = float(np.median(race.pit_loss_samples_s)) + race.pit_loss_shift_s
        pit_draws = jnp.full((n_rollouts, race_len), med, dtype=dtype)
    else:
        pool = jnp.asarray(race.pit_loss_samples_s, dtype=dtype) + jnp.asarray(
            race.pit_loss_shift_s, dtype=dtype
        )
        draw_idx = jax.random.randint(k_pit, (n_rollouts, race_len), 0, pool.shape[0], dtype=jnp.int32)
        pit_draws = pool[draw_idx]
    return member_indices, lap_noise, pit_draws


def simulate(
    tables: DegTables,
    strategies: StrategyBatch,
    race: RaceConfig,
    n_rollouts: int,
    key: jax.Array,
) -> SimulationOutput:
    """Evaluate all candidate strategies across n_rollouts with shared common random numbers."""
    if race.expected_model_hash is not None:
        tables.verify_hash(race.expected_model_hash)
    if race.expected_table_config_hash is not None:
        tables.verify_table_config_hash(race.expected_table_config_hash)
    if strategies.race_length != race.race_length:
        raise ValueError(
            f"strategy race_length {strategies.race_length} != RaceConfig race_length {race.race_length}"
        )
    if tables.values_s.shape[2] < race.race_length:
        raise ValueError(f"DegTables max_laps {tables.values_s.shape[2]} < race_length {race.race_length}")
    if isinstance(n_rollouts, bool) or n_rollouts < 1:
        raise ValueError(f"n_rollouts must be >= 1, got {n_rollouts!r}")

    dtype = jnp.result_type(float)
    race_len = race.race_length
    member_indices, lap_noise, pit_draws = prepare_simulation_draws(tables, race, n_rollouts, key)

    finish_jax = _simulate_kernel(
        jnp.asarray(tables.values_s[:, :, :race_len], dtype=dtype),
        member_indices,
        jnp.asarray(strategies.start_compound_idx, dtype=jnp.int32),
        jnp.asarray(strategies.stop_flags, dtype=bool),
        jnp.asarray(strategies.next_compound_idx, dtype=jnp.int32),
        lap_noise,
        pit_draws,
        jnp.asarray(race.base_pace_s, dtype=dtype),
        jnp.asarray(race.phi, dtype=dtype),
    )
    finish = np.asarray(jax.block_until_ready(finish_jax), dtype=np.float64)
    return summarize_simulation(strategies.strategy_ids, finish)


def summarize_simulation(strategy_ids: tuple[str, ...], finish_times_s: np.ndarray) -> SimulationOutput:
    """Aggregate finish times into SimulationOutput with deterministic stable ranking."""
    finish = np.asarray(finish_times_s, dtype=np.float64)
    mean_s = np.mean(finish, axis=1)
    std_s = np.std(finish, axis=1, ddof=0)
    p10_s, p50_s, p90_s = np.percentile(finish, [10.0, 50.0, 90.0], axis=1)
    order = np.argsort(mean_s, kind="stable")
    rank = np.empty(len(strategy_ids), dtype=np.int64)
    rank[order] = np.arange(1, len(strategy_ids) + 1, dtype=np.int64)
    return SimulationOutput(
        strategy_ids=strategy_ids,
        finish_times_s=finish,
        mean_s=mean_s,
        std_s=std_s,
        p10_s=p10_s,
        p50_s=p50_s,
        p90_s=p90_s,
        rank=rank,
    )
