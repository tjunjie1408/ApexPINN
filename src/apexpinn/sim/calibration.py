"""Zero-fit simulator calibration from development laps and degradation tables."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EmpiricalCompoundOffsets:
    delta_b_medium_vs_hard_s: float
    delta_b_soft_vs_medium_s: float
    raw_medium_vs_hard_s: float
    raw_soft_vs_medium_s: float
    offsets_hms_s: tuple[float, float, float]
    n_pairs_hm: int
    n_pairs_mh: int
    n_pairs_ms: int
    n_pairs_sm: int
    excluded_fold: str | None
    exclude_circuits: tuple[str, ...]
    enforce_nonpositive: bool = True
    evidence: str = "Observed"


@dataclass(frozen=True)
class CircuitSeverityEstimate:
    circuit_id: str
    n_stints: int
    source_seasons: tuple[int, ...]
    circuit_median_slope: float
    global_median_slope: float
    raw_ratio: float
    severity_scale: float


def _scored_dry_development_mask(gold_df: pd.DataFrame) -> pd.Series:
    if gold_df.empty or not gold_df["dataset_split"].eq("development").fillna(False).all():
        raise ValueError("Gold must be non-empty and every dataset_split must be 'development'")
    return gold_df["is_scored_lap"].eq(True) & gold_df["event_is_dry"].eq(True)


def _antisymmetric_median(forward: Sequence[float], reverse: Sequence[float]) -> float:
    if forward and reverse:
        return float(0.5 * (np.median(forward) - np.median(reverse)))
    if forward:
        return float(np.median(forward))
    if reverse:
        return -float(np.median(reverse))
    return 0.0


def estimate_empirical_compound_offsets(
    gold_df: pd.DataFrame,
    *,
    exclude_fold: str | None = None,
    exclude_circuits: Sequence[str] = (),
    min_stint_laps: int = 5,
    enforce_nonpositive: bool = True,
) -> EmpiricalCompoundOffsets:
    """Estimate adjacent compound pace offsets from consecutive qualifying stints."""
    keep = _scored_dry_development_mask(gold_df)
    excluded_circuits = tuple(exclude_circuits)
    if exclude_fold is not None:
        keep &= gold_df["split_fold"].ne(exclude_fold)
    keep &= ~gold_df["circuit_id"].isin(excluded_circuits)

    stints_by_driver: dict[tuple[str, str], list[tuple[int, str, float]]] = defaultdict(list)
    for (session_id, driver_id, _), stint in gold_df.loc[keep].groupby(
        ["session_id", "driver_id", "stint_id"], observed=True
    ):
        compounds = stint["obs_compound"].unique()
        if (
            len(stint) < min_stint_laps
            or len(compounds) != 1
            or compounds[0] not in {"HARD", "MEDIUM", "SOFT"}
        ):
            continue
        early_laps = stint.loc[stint["stint_lap"].between(2, 5), "proxy_y"]
        if early_laps.empty:
            early_y = float(stint.sort_values("stint_lap", kind="stable")["proxy_y"].iloc[0])
        else:
            early_y = float(np.median(early_laps))
        if not np.isfinite(early_y):
            raise ValueError("early stint proxy_y must be finite")
        start_rl = int(stint["race_lap"].min())
        stints_by_driver[session_id, driver_id].append((start_rl, compounds[0], early_y))

    diffs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for stints in stints_by_driver.values():
        stints.sort(key=lambda stint: stint[0])
        for (_, first_compound, first_y), (_, second_compound, second_y) in pairwise(stints):
            if first_compound != second_compound:
                diffs[first_compound, second_compound].append(second_y - first_y)

    hm, mh = diffs["HARD", "MEDIUM"], diffs["MEDIUM", "HARD"]
    ms, sm = diffs["MEDIUM", "SOFT"], diffs["SOFT", "MEDIUM"]
    raw_m_h = _antisymmetric_median(hm, mh)
    raw_s_m = _antisymmetric_median(ms, sm)
    m_h = min(0.0, raw_m_h) if enforce_nonpositive else raw_m_h
    s_m = min(0.0, raw_s_m) if enforce_nonpositive else raw_s_m
    return EmpiricalCompoundOffsets(
        delta_b_medium_vs_hard_s=m_h,
        delta_b_soft_vs_medium_s=s_m,
        raw_medium_vs_hard_s=raw_m_h,
        raw_soft_vs_medium_s=raw_s_m,
        offsets_hms_s=(0.0, m_h, m_h + s_m),
        n_pairs_hm=len(hm),
        n_pairs_mh=len(mh),
        n_pairs_ms=len(ms),
        n_pairs_sm=len(sm),
        excluded_fold=exclude_fold,
        exclude_circuits=excluded_circuits,
        enforce_nonpositive=enforce_nonpositive,
    )


def project_tables_monotone_pava(values_s: np.ndarray) -> np.ndarray:
    """Project each member and lap onto nondecreasing compound degradation in L2."""
    values = np.asarray(values_s, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("values_s must be finite with shape (E, C, L) and C >= 2")

    projected = np.empty_like(values)
    for member, lap in np.ndindex(values.shape[0], values.shape[2]):
        blocks: list[tuple[float, int]] = []
        for value in values[member, :, lap]:
            mean, count = float(value), 1
            while blocks and blocks[-1][0] > mean:
                previous_mean, previous_count = blocks.pop()
                total = previous_count + count
                mean = previous_mean * (previous_count / total) + mean * (count / total)
                count = total
            blocks.append((mean, count))

        start = 0
        for mean, count in blocks:
            projected[member, start : start + count, lap] = mean
            start += count
    return projected


def estimate_past_season_circuit_severity(
    gold_df: pd.DataFrame,
    *,
    target_season: int,
    min_stint_laps: int = 8,
    min_stints: int = 5,
    clip_bounds: tuple[float, float] = (0.4, 2.0),
) -> dict[str, CircuitSeverityEstimate]:
    """Scale circuit degradation by its past-season median slope relative to the global median."""
    keep = _scored_dry_development_mask(gold_df) & gold_df["season"].lt(target_season)
    lower, upper = clip_bounds
    if not np.isfinite(clip_bounds).all() or lower > upper:
        raise ValueError("clip_bounds must be finite and ordered")

    slopes_by_circuit: dict[str, list[float]] = defaultdict(list)
    seasons_by_circuit: dict[str, set[int]] = defaultdict(set)
    for (_, circuit_id, _), stint in gold_df.loc[keep].groupby(
        ["session_id", "circuit_id", "stint_id"], observed=True
    ):
        if len(stint) < min_stint_laps:
            continue
        tau = stint["stint_lap"].to_numpy(dtype=np.float64)
        centered_tau = tau - tau.mean()
        denominator = np.sum(centered_tau**2)
        if denominator <= 0.0:
            continue
        y = stint["proxy_y"].to_numpy(dtype=np.float64)
        slope = float(np.sum(centered_tau * (y - y.mean())) / denominator)
        if not np.isfinite(slope):
            raise ValueError("stint slope must be finite")
        circuit = str(circuit_id)
        slopes_by_circuit[circuit].append(slope)
        seasons_by_circuit[circuit].update(int(season) for season in stint["season"].unique())

    all_slopes = [slope for slopes in slopes_by_circuit.values() for slope in slopes]
    if not all_slopes:
        raise ValueError("no qualifying past-season stint slopes")
    global_median = float(np.median(all_slopes))
    if global_median <= 1e-6:
        raise ValueError("global median stint slope must exceed 1e-6")

    estimates = {}
    for circuit, slopes in slopes_by_circuit.items():
        if len(slopes) < min_stints:
            continue
        circuit_median = float(np.median(slopes))
        raw_ratio = circuit_median / global_median
        estimates[circuit] = CircuitSeverityEstimate(
            circuit_id=circuit,
            n_stints=len(slopes),
            source_seasons=tuple(sorted(seasons_by_circuit[circuit])),
            circuit_median_slope=circuit_median,
            global_median_slope=global_median,
            raw_ratio=raw_ratio,
            severity_scale=float(np.clip(raw_ratio, lower, upper)),
        )
    return estimates
