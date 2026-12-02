"""Legal 1-stop and 2-stop strategy construction and O8 candidate generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class StrategySpec:
    """One pit strategy: ordered stint compounds and strictly increasing stop laps."""

    strategy_id: str
    compounds: tuple[int, ...]
    stop_laps: tuple[int, ...]


def validate_strategy(
    spec: StrategySpec,
    race_length: int,
    n_compounds: int,
    *,
    max_stops: int = 2,
) -> None:
    """Enforce compound bounds, stop count limits, strict stop ordering, and two-dry-compound rule."""
    if isinstance(race_length, bool) or race_length < 2:
        raise ValueError(f"race_length must be >= 2, got {race_length!r}")
    if isinstance(n_compounds, bool) or n_compounds < 2:
        raise ValueError(f"n_compounds must be >= 2, got {n_compounds!r}")
    if not spec.strategy_id:
        raise ValueError("strategy_id must be non-empty")
    n_stops = len(spec.stop_laps)
    if n_stops < 1 or n_stops > max_stops:
        raise ValueError(f"strategy {spec.strategy_id!r} must have 1..{max_stops} stops, got {n_stops}")
    if len(spec.compounds) != n_stops + 1:
        raise ValueError(f"strategy {spec.strategy_id!r} compounds length must equal n_stops + 1")
    for c in spec.compounds:
        if isinstance(c, bool) or not isinstance(c, int | np.integer) or not 0 <= int(c) < n_compounds:
            raise ValueError(f"compound index {c!r} out of [0, {n_compounds})")
    if len(set(int(c) for c in spec.compounds)) < 2:
        raise ValueError(f"strategy {spec.strategy_id!r} violates the two-dry-compound rule")
    prev = 0
    for lap in spec.stop_laps:
        if isinstance(lap, bool) or not isinstance(lap, int | np.integer):
            raise ValueError(f"stop lap must be an integer, got {lap!r}")
        lap_i = int(lap)
        if lap_i <= prev or lap_i >= race_length:
            raise ValueError(
                f"stop laps must be strictly increasing in [1, {race_length - 1}], got {spec.stop_laps}"
            )
        prev = lap_i


@dataclass(frozen=True, eq=False)
class StrategyBatch:
    """Vectorized schedule arrays consumed by simulate() and simulate_numpy()."""

    strategy_ids: tuple[str, ...]
    race_length: int
    start_compound_idx: np.ndarray  # (S,) int32
    stop_flags: np.ndarray  # (S, L) bool
    next_compound_idx: np.ndarray  # (S, L) int32
    n_stops: np.ndarray  # (S,) int32
    first_stop_lap: np.ndarray  # (S,) int32
    specs: tuple[StrategySpec, ...]

    @classmethod
    def from_specs(
        cls,
        specs: Sequence[StrategySpec],
        race_length: int,
        n_compounds: int,
        *,
        max_stops: int = 2,
    ) -> StrategyBatch:
        spec_tuple = tuple(specs)
        if not spec_tuple:
            raise ValueError("StrategyBatch requires at least one strategy")
        ids = [s.strategy_id for s in spec_tuple]
        if len(set(ids)) != len(ids):
            raise ValueError("strategy_ids must be unique")

        n_strat = len(spec_tuple)
        start_c = np.zeros(n_strat, dtype=np.int32)
        stop_flags = np.zeros((n_strat, race_length), dtype=bool)
        next_c = np.zeros((n_strat, race_length), dtype=np.int32)
        n_stops = np.zeros(n_strat, dtype=np.int32)
        first_stop = np.zeros(n_strat, dtype=np.int32)

        for idx, spec in enumerate(spec_tuple):
            validate_strategy(spec, race_length, n_compounds, max_stops=max_stops)
            start_c[idx] = int(spec.compounds[0])
            n_stops[idx] = len(spec.stop_laps)
            first_stop[idx] = int(spec.stop_laps[0])
            for stop_pos, lap in enumerate(spec.stop_laps):
                stop_flags[idx, int(lap) - 1] = True
                next_c[idx, int(lap) - 1] = int(spec.compounds[stop_pos + 1])

        return cls(
            strategy_ids=tuple(ids),
            race_length=int(race_length),
            start_compound_idx=start_c,
            stop_flags=stop_flags,
            next_compound_idx=next_c,
            n_stops=n_stops,
            first_stop_lap=first_stop,
            specs=spec_tuple,
        )


def _window_range(anchor: int, window_laps: int, low: int, high: int, step: int) -> list[int]:
    start = max(low, int(anchor) - int(window_laps))
    stop = min(high, int(anchor) + int(window_laps))
    if start > stop:
        return []
    values = list(range(start, stop + 1, int(step)))
    if start <= anchor <= stop and anchor not in values:
        values = sorted({*values, int(anchor)})
    return values


def generate_candidate_strategies(
    race_length: int,
    *,
    actual_stops: Sequence[int] | None = None,
    n_compounds: int = 3,
    compound_labels: Sequence[str] = ("H", "M", "S"),
    window_laps: int | None = 10,
    max_stops: int = 2,
    step_1stop: int = 1,
    step_2stop: int = 4,
    min_stint_laps: int = 5,
) -> StrategyBatch:
    """Generate O8 candidates around actual stops, or across the race when window_laps is None."""
    if window_laps is None:
        return generate_global_candidate_strategies(
            race_length,
            n_compounds=n_compounds,
            compound_labels=compound_labels,
            max_stops=max_stops,
            step_1stop=step_1stop,
            step_2stop=step_2stop,
            min_stint_laps=min_stint_laps,
        )
    if not actual_stops:
        raise ValueError("actual_stops must contain at least one stop lap")
    if len(compound_labels) != n_compounds:
        raise ValueError("compound_labels length must match n_compounds")
    if max_stops not in (1, 2):
        raise ValueError("O8 candidate generator supports max_stops in {1, 2}")
    stops = sorted(int(s) for s in actual_stops)

    specs: list[StrategySpec] = []
    # 1-stop candidates around actual first stop.
    anchor1 = min(max(stops[0], 2), race_length - 1)
    for s1 in _window_range(anchor1, window_laps, 2, race_length - 1, step_1stop):
        if s1 < min_stint_laps and race_length - s1 >= min_stint_laps:
            continue
        if race_length - s1 < min_stint_laps and s1 >= min_stint_laps:
            continue
        for c0, c1 in product(range(n_compounds), repeat=2):
            if c0 == c1:
                continue
            sid = f"1S_{compound_labels[c0]}{compound_labels[c1]}_L{s1}"
            specs.append(StrategySpec(sid, (c0, c1), (s1,)))

    if max_stops >= 2:
        if len(stops) >= 2:
            a1_2s = min(max(stops[0], 2), race_length - 2)
            a2_2s = min(max(stops[1], a1_2s + min_stint_laps), race_length - 1)
        else:
            a1_2s = max(2, round(0.67 * anchor1))
            a2_2s = min(race_length - 1, round(anchor1 + 0.5 * (race_length - anchor1)))

        for s1 in _window_range(a1_2s, window_laps, 2, race_length - min_stint_laps - 1, step_2stop):
            for s2 in _window_range(a2_2s, window_laps, s1 + min_stint_laps, race_length - 1, step_2stop):
                if s1 < min_stint_laps or (race_length - s2) < min_stint_laps or (s2 - s1) < min_stint_laps:
                    continue
                for c0, c1, c2 in product(range(n_compounds), repeat=3):
                    if len({c0, c1, c2}) < 2:
                        continue
                    sid = f"2S_{compound_labels[c0]}{compound_labels[c1]}{compound_labels[c2]}_L{s1}_{s2}"
                    specs.append(StrategySpec(sid, (c0, c1, c2), (s1, s2)))

    if not specs:
        raise ValueError("no valid candidate strategies generated within bounds")
    return StrategyBatch.from_specs(specs, race_length, n_compounds, max_stops=max_stops)


def generate_global_candidate_strategies(
    race_length: int,
    *,
    n_compounds: int = 3,
    compound_labels: Sequence[str] = ("H", "M", "S"),
    max_stops: int = 2,
    step_1stop: int = 1,
    step_2stop: int = 5,
    min_stint_laps: int = 5,
) -> StrategyBatch:
    """Generate legal 1-stop and 2-stop candidates on a grid across the whole race."""
    for name, value, minimum in (
        ("n_compounds", n_compounds, 2),
        ("step_1stop", step_1stop, 1),
        ("step_2stop", step_2stop, 1),
        ("min_stint_laps", min_stint_laps, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    min_race_length = 2 * min_stint_laps
    if isinstance(race_length, bool) or not isinstance(race_length, int) or race_length < min_race_length:
        raise ValueError(f"race_length must be an integer >= {min_race_length}, got {race_length!r}")
    if len(compound_labels) != n_compounds:
        raise ValueError("compound_labels length must match n_compounds")
    if isinstance(max_stops, bool) or not isinstance(max_stops, int) or max_stops not in (1, 2):
        raise ValueError(f"max_stops must be 1 or 2, got {max_stops!r}")

    specs: list[StrategySpec] = []
    last_stop = race_length - min_stint_laps
    for s1 in range(min_stint_laps, last_stop + 1, step_1stop):
        for c0, c1 in product(range(n_compounds), repeat=2):
            if c0 != c1:
                sid = f"1S_{compound_labels[c0]}{compound_labels[c1]}_L{s1}"
                specs.append(StrategySpec(sid, (c0, c1), (s1,)))

    if max_stops >= 2:
        # The first-stop range is empty when three minimum-length stints cannot fit.
        for s1 in range(min_stint_laps, last_stop - min_stint_laps + 1, step_2stop):
            for s2 in range(s1 + min_stint_laps, last_stop + 1, step_2stop):
                for c0, c1, c2 in product(range(n_compounds), repeat=3):
                    if len({c0, c1, c2}) >= 2:
                        sid = f"2S_{compound_labels[c0]}{compound_labels[c1]}{compound_labels[c2]}_L{s1}_{s2}"
                        specs.append(StrategySpec(sid, (c0, c1, c2), (s1, s2)))

    return StrategyBatch.from_specs(specs, race_length, n_compounds, max_stops=max_stops)
