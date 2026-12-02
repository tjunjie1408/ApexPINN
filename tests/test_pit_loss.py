"""Tests for development-only relative pit-loss estimation (O8, Work Item A)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apexpinn.sim.pit_loss import estimate_circuit_pit_loss


def _make_stint_laps(
    *,
    session_id: str = "2024_bahrain",
    circuit_id: str = "bahrain",
    driver_id: str = "1",
    dataset_split: str = "development",
    event_is_dry: bool = True,
    n_laps: int = 10,
    pit_lap: int = 5,
    true_pit_loss_s: float = 22.5,
    phi: float = 0.0,
    in_track_status: str = "1",
    out_track_status: str = "1",
    missing_in_lap_time: bool = False,
    missing_out_lap_time: bool = False,
) -> pd.DataFrame:
    laps = np.arange(1, n_laps + 1, dtype=int)
    race_len = n_laps
    # Base pace increases linearly with stint lap and includes fuel effect phi * (L - lap).
    base = 90.0 + 0.05 * laps + phi * (race_len - laps)
    pit_in = np.full(n_laps, np.nan)
    pit_out = np.full(n_laps, np.nan)
    track_status = np.full(n_laps, "1", dtype=object)

    # Split pit loss across in-lap (k) and out-lap (k+1).
    in_idx = pit_lap - 1
    out_idx = pit_lap
    pit_in[in_idx] = 500.0
    pit_out[out_idx] = 522.0
    base[in_idx] += 0.35 * true_pit_loss_s
    base[out_idx] += 0.65 * true_pit_loss_s
    track_status[in_idx] = in_track_status
    track_status[out_idx] = out_track_status
    if missing_in_lap_time:
        base[in_idx] = np.nan
    if missing_out_lap_time:
        base[out_idx] = np.nan

    return pd.DataFrame(
        {
            "session_id": session_id,
            "circuit_id": circuit_id,
            "driver_id": driver_id,
            "lap_number": laps,
            "race_lap": laps,
            "dataset_split": dataset_split,
            "event_is_dry": event_is_dry,
            "obs_lap_time_s": base,
            "obs_pit_in_s": pit_in,
            "obs_pit_out_s": pit_out,
            "obs_track_status": track_status,
            "obs_is_accurate": True,
            "obs_deleted": False,
        }
    )


def test_matched_bracket_cancels_linear_phi_exactly():
    df0 = _make_stint_laps(phi=0.0, true_pit_loss_s=24.0)
    df1 = _make_stint_laps(phi=0.09, true_pit_loss_s=24.0)
    est0 = estimate_circuit_pit_loss(df0)["bahrain"]
    est1 = estimate_circuit_pit_loss(df1)["bahrain"]
    assert est0.n_usable_bracket == 1
    assert est1.n_usable_bracket == 1
    assert est0.median_s == pytest.approx(24.0, abs=1e-12)
    assert est1.median_s == pytest.approx(est0.median_s, abs=1e-12)


def test_rejects_non_green_or_missing_lap_times_without_pit_lane_fallback():
    good = _make_stint_laps(driver_id="1", true_pit_loss_s=21.0)
    sc_in = _make_stint_laps(driver_id="2", in_track_status="4")
    vsc_out = _make_stint_laps(driver_id="3", out_track_status="6")
    no_in_time = _make_stint_laps(driver_id="4", missing_in_lap_time=True)
    no_out_time = _make_stint_laps(driver_id="5", missing_out_lap_time=True)
    combined = pd.concat([good, sc_in, vsc_out, no_in_time, no_out_time], ignore_index=True)

    est = estimate_circuit_pit_loss(combined)["bahrain"]
    assert est.n_total_pit_in == 5
    assert est.n_green_pairs == 3  # drivers 1, 4, 5 had green in+out
    assert est.n_usable_bracket == 1  # only driver 1 has both valid lap times
    assert est.missing_in_lap_time == 1
    assert est.missing_out_lap_time == 1
    assert est.median_s == pytest.approx(21.0, abs=1e-12)


def test_rejects_holdout_rows():
    df = _make_stint_laps(dataset_split="holdout")
    with pytest.raises(ValueError, match="holdout"):
        estimate_circuit_pit_loss(df)


def test_status_tiers_and_unsupported_circuit():
    frames = []
    for i in range(22):
        frames.append(_make_stint_laps(session_id="2024_a", circuit_id="a", driver_id=str(i)))
    for i in range(12):
        frames.append(_make_stint_laps(session_id="2024_b", circuit_id="b", driver_id=str(i)))
    for i in range(5):
        frames.append(_make_stint_laps(session_id="2024_c", circuit_id="c", driver_id=str(i)))
    # Unsupported dry-check circuit (wet race excluded from usable stops).
    frames.append(_make_stint_laps(session_id="2024_d", circuit_id="d", driver_id="1", event_is_dry=False))
    df = pd.concat(frames, ignore_index=True)

    res = estimate_circuit_pit_loss(df, circuits=["a", "b", "c", "d"])
    assert res["a"].status == "supported"
    assert res["a"].n_usable_bracket == 22
    assert res["b"].status == "low_sample"
    assert res["c"].status == "small_sample"
    assert res["d"].status == "unsupported"
    assert res["d"].n_usable_bracket == 0
    assert res["d"].median_s is None
