"""Development-only relative pit-stop time loss estimator (O8, PROJECT section 4.8)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "session_id",
    "circuit_id",
    "driver_id",
    "lap_number",
    "race_lap",
    "dataset_split",
    "event_is_dry",
    "obs_lap_time_s",
    "obs_pit_in_s",
    "obs_pit_out_s",
    "obs_track_status",
    "obs_is_accurate",
    "obs_deleted",
)

SUPPORTED_MIN_SAMPLES = 20
LOW_SAMPLE_MIN_SAMPLES = 10


@dataclass(frozen=True)
class PitLossEstimate:
    """Per-circuit green-flag relative pit loss via 4-lap symmetric matched brackets."""

    circuit_id: str
    n_dry_events: int
    n_total_pit_in: int
    n_green_pairs: int
    n_usable_bracket: int
    missing_in_lap_time: int
    missing_out_lap_time: int
    median_s: float | None
    iqr_s: float | None
    q25_s: float | None
    q75_s: float | None
    mean_s: float | None
    min_s: float | None
    max_s: float | None
    samples_s: tuple[float, ...]
    status: str  # "supported" | "low_sample" | "small_sample" | "unsupported"


def _status_for_count(n: int) -> str:
    if n <= 0:
        return "unsupported"
    if n < LOW_SAMPLE_MIN_SAMPLES:
        return "small_sample"
    if n < SUPPORTED_MIN_SAMPLES:
        return "low_sample"
    return "supported"


def _as_bool(series: pd.Series) -> pd.Series:
    return series.eq(True)


def estimate_circuit_pit_loss(
    frame: pd.DataFrame, *, circuits: Sequence[str] | None = None
) -> dict[str, PitLossEstimate]:
    """Estimate per-circuit relative pit loss using 2023-2024 development dry races only.

    For each pit-in lap k paired with pit-out lap k+1 under green TrackStatus ("1") on both laps,
    relative loss is (lap_time[k] + lap_time[k+1]) - (lap_time[k-1] + lap_time[k+2]), requiring
    clean, green, accurate, non-deleted, non-pit flying laps k-1 (race_lap > 1) and k+2. Because
    (k + (k+1)) == ((k-1) + (k+2)), any linear race-lap trend phi cancels identically. Missing
    lap times never fall back to pit-lane timestamps.
    """
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"pit-loss input missing required columns: {missing}")
    if frame.empty:
        raise ValueError("pit-loss input frame must not be empty")
    if not frame["dataset_split"].eq("development").all():
        raise ValueError("holdout or non-development rows are forbidden in pit-loss estimation")

    target_circuits = (
        sorted(str(c) for c in frame["circuit_id"].dropna().unique())
        if circuits is None
        else sorted({str(c) for c in circuits})
    )
    dry = frame.loc[_as_bool(frame["event_is_dry"])].copy()
    if dry.duplicated(["session_id", "driver_id", "lap_number"]).any():
        raise ValueError("duplicate (session_id, driver_id, lap_number) keys in pit-loss input")

    dry = dry.sort_values(["session_id", "driver_id", "lap_number"], kind="stable").reset_index(drop=True)
    dry_events_by_circuit = dry.groupby("circuit_id")["session_id"].nunique().to_dict()

    lap_num = pd.to_numeric(dry["lap_number"], errors="raise").astype(np.int64)
    race_lap = pd.to_numeric(dry["race_lap"], errors="raise").astype(np.int64)
    lap_time = pd.to_numeric(dry["obs_lap_time_s"], errors="coerce").astype(np.float64)
    valid_time = pd.Series(np.isfinite(lap_time.to_numpy()) & (lap_time.to_numpy() > 0), index=dry.index)
    is_green = dry["obs_track_status"].astype("string").eq("1").fillna(False).astype(bool)
    has_pit_in = dry["obs_pit_in_s"].notna().astype(bool)
    has_pit_out = dry["obs_pit_out_s"].notna().astype(bool)
    accurate = _as_bool(dry["obs_is_accurate"]).astype(bool)
    not_deleted = (~_as_bool(dry["obs_deleted"])).astype(bool)
    clean_flying = (
        is_green & (~has_pit_in) & (~has_pit_out) & (race_lap > 1) & accurate & not_deleted & valid_time
    ).astype(bool)

    keys = [dry["session_id"], dry["driver_id"]]
    prev_lap = lap_num.groupby(keys, sort=False).shift(1, fill_value=-10)
    prev_clean = clean_flying.groupby(keys, sort=False).shift(1, fill_value=False)
    prev_time = lap_time.groupby(keys, sort=False).shift(1, fill_value=np.nan)

    next1_lap = lap_num.groupby(keys, sort=False).shift(-1, fill_value=-10)
    next1_pit_out = has_pit_out.groupby(keys, sort=False).shift(-1, fill_value=False)
    next1_green = is_green.groupby(keys, sort=False).shift(-1, fill_value=False)
    next1_valid = valid_time.groupby(keys, sort=False).shift(-1, fill_value=False)
    next1_time = lap_time.groupby(keys, sort=False).shift(-1, fill_value=np.nan)

    next2_lap = lap_num.groupby(keys, sort=False).shift(-2, fill_value=-10)
    next2_clean = clean_flying.groupby(keys, sort=False).shift(-2, fill_value=False)
    next2_time = lap_time.groupby(keys, sort=False).shift(-2, fill_value=np.nan)

    pit_mask = has_pit_in
    paired = pit_mask & (next1_lap == lap_num + 1) & next1_pit_out
    green_pair = paired & is_green & next1_green
    usable = (
        green_pair
        & (prev_lap == lap_num - 1)
        & prev_clean
        & (next2_lap == lap_num + 2)
        & next2_clean
        & valid_time
        & next1_valid
    )

    pit_rows = dry.loc[pit_mask, ["circuit_id"]].copy()
    pit_rows["is_green_pair"] = green_pair.loc[pit_mask].to_numpy()
    pit_rows["missing_in"] = (~valid_time.loc[pit_mask]).to_numpy()
    pit_rows["missing_out"] = (paired & (~next1_valid)).loc[pit_mask].to_numpy()
    pit_rows["usable"] = usable.loc[pit_mask].to_numpy()
    pit_rows["rel_loss_s"] = ((lap_time + next1_time) - (prev_time + next2_time)).loc[pit_mask].to_numpy()

    estimates: dict[str, PitLossEstimate] = {}
    for circuit in target_circuits:
        sub = pit_rows.loc[pit_rows["circuit_id"] == circuit]
        samples = sub.loc[sub["usable"], "rel_loss_s"].to_numpy(dtype=np.float64)
        samples = samples[np.isfinite(samples)]
        n_usable = int(samples.size)
        if n_usable > 0:
            q25 = float(np.percentile(samples, 25.0))
            med = float(np.median(samples))
            q75 = float(np.percentile(samples, 75.0))
            iqr = float(q75 - q25)
            mean_v = float(np.mean(samples))
            min_v = float(np.min(samples))
            max_v = float(np.max(samples))
        else:
            q25 = med = q75 = iqr = mean_v = min_v = max_v = None
        estimates[circuit] = PitLossEstimate(
            circuit_id=circuit,
            n_dry_events=int(dry_events_by_circuit.get(circuit, 0)),
            n_total_pit_in=int(len(sub)),
            n_green_pairs=int(sub["is_green_pair"].sum()),
            n_usable_bracket=n_usable,
            missing_in_lap_time=int(sub["missing_in"].sum()),
            missing_out_lap_time=int(sub["missing_out"].sum()),
            median_s=med,
            iqr_s=iqr,
            q25_s=q25,
            q75_s=q75,
            mean_s=mean_v,
            min_s=min_v,
            max_s=max_v,
            samples_s=tuple(float(v) for v in samples),
            status=_status_for_count(n_usable),
        )
    return estimates
