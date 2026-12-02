"""Synthetic, no-fit checks for Route A calibration and table construction."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import partial

import jax
import numpy as np
import pandas as pd
import pytest

from apexpinn.models.frozen import FrozenPredictor
from apexpinn.physics.residuals import COMPOUNDS
from apexpinn.sim.calibration import (
    estimate_empirical_compound_offsets,
    estimate_past_season_circuit_severity,
    project_tables_monotone_pava,
)
from apexpinn.sim.tables import build_race_tables_from_b0, build_race_tables_from_m2

ALLOCATION = {"HARD": "C2", "MEDIUM": "C3", "SOFT": "C4"}


def _stint_rows(
    session,
    order,
    compound,
    pace,
    *,
    driver="01",
    fold="F1",
    circuit="reference",
    season=2023,
    slope=0.0,
    laps=tuple(range(1, 9)),
):
    return [
        {
            "session_id": session,
            "driver_id": driver,
            "stint_id": str(10 - order),
            "race_lap": 10 * order + lap,
            "stint_lap": lap,
            "obs_compound": compound,
            "proxy_y": pace + slope * (lap - 1),
            "split_fold": fold,
            "circuit_id": circuit,
            "season": season,
            "dataset_split": "development",
            "is_scored_lap": True,
            "event_is_dry": True,
        }
        for lap in laps
    ]


@pytest.mark.parametrize("split", ["holdout", pd.NA])
def test_estimators_reject_non_development_rows_before_filtering(split):
    gold = pd.DataFrame(_stint_rows("session", 0, "HARD", 80.0))
    other = gold.iloc[:1].assign(dataset_split=split, season=2025, is_scored_lap=False, split_fold="F2")
    mixed = pd.concat([gold, other], ignore_index=True).astype({"dataset_split": "string"})

    with pytest.raises(ValueError, match="dataset_split.*development"):
        estimate_empirical_compound_offsets(mixed, exclude_fold="F2")
    with pytest.raises(ValueError, match="dataset_split.*development"):
        estimate_past_season_circuit_severity(mixed, target_season=2024)


def test_offsets_cancel_order_drift_and_exclude_fold_and_circuit():
    offsets = {"HARD": 0.0, "MEDIUM": -0.15, "SOFT": -0.25}
    rows = []
    for driver, order in (("01", tuple(offsets)), ("02", tuple(reversed(offsets)))):
        for stint, compound in enumerate(order):
            pace = 80.0 + offsets[compound] - 0.6 * stint
            rows.extend(_stint_rows("shared_session", stint, compound, pace, driver=driver))
    for session, fold, circuit in (("excluded_fold", "F2", "reference"), ("excluded_circuit", "F1", "away")):
        rows.extend(_stint_rows(session, 0, "HARD", 100.0, fold=fold, circuit=circuit))
        rows.extend(_stint_rows(session, 1, "MEDIUM", 50.0, fold=fold, circuit=circuit))
    gold = pd.DataFrame(rows).sample(frac=1.0, random_state=3)

    out = estimate_empirical_compound_offsets(gold, exclude_fold="F2", exclude_circuits=["away"])

    assert out.raw_medium_vs_hard_s == pytest.approx(-0.15, abs=1e-12)
    assert out.raw_soft_vs_medium_s == pytest.approx(-0.10, abs=1e-12)
    assert out.offsets_hms_s == pytest.approx((0.0, -0.15, -0.25), abs=1e-12)
    assert (out.n_pairs_hm, out.n_pairs_mh, out.n_pairs_ms, out.n_pairs_sm) == (1, 1, 1, 1)
    assert out.excluded_fold == "F2"
    assert out.exclude_circuits == ("away",)


def test_offsets_use_first_scored_lap_when_early_laps_absent_and_clamp():
    laps = (1, 6, 7, 8, 9)
    rows = _stint_rows("session", 0, "MEDIUM", 81.0, laps=laps)
    rows += _stint_rows("session", 1, "HARD", 80.0, slope=0.4, laps=laps)
    gold = pd.DataFrame(rows).iloc[::-1]
    unscored = gold.assign(is_scored_lap=False, proxy_y=-100.0)
    wet = gold.assign(event_is_dry=False, proxy_y=-200.0)
    gold = pd.concat([gold, unscored, wet], ignore_index=True)

    clamped = estimate_empirical_compound_offsets(gold)
    unclamped = estimate_empirical_compound_offsets(gold, enforce_nonpositive=False)

    assert (clamped.n_pairs_hm, clamped.n_pairs_mh) == (0, 1)
    assert clamped.raw_medium_vs_hard_s == 1.0
    assert clamped.offsets_hms_s == (0.0, 0.0, 0.0)
    assert unclamped.offsets_hms_s == (0.0, 1.0, 1.0)


def test_pava_pools_violating_blocks_and_is_idempotent():
    values = np.array(
        [
            [[0, 4, 1], [0, 2, 4], [0, 0, 3], [0, 5, 9]],
            [[0, 4, 1], [0, 1, 2], [0, 2, 3], [0, 1, 5]],
        ],
        dtype=np.float32,
    )
    original = values.copy()
    projected = project_tables_monotone_pava(values)
    expected = np.array(
        [
            [[0, 2, 1], [0, 2, 3.5], [0, 2, 3.5], [0, 5, 9]],
            [[0, 2, 1], [0, 2, 2], [0, 2, 3], [0, 2, 5]],
        ]
    )

    assert projected.dtype == np.float64
    np.testing.assert_array_equal(values, original)
    np.testing.assert_array_equal(projected[:, :, 0], 0.0)
    assert np.all(np.diff(projected, axis=1) >= 0.0)
    np.testing.assert_allclose(projected, expected, atol=1e-15, rtol=0.0)
    np.testing.assert_array_equal(project_tables_monotone_pava(projected), projected)
    # Prefix residuals give the L2 multipliers for the monotonicity constraints.
    multipliers = np.cumsum(values - projected, axis=1)
    assert np.all(multipliers >= -1e-15)
    np.testing.assert_allclose(multipliers[:, -1], 0.0, atol=1e-15)
    np.testing.assert_allclose(multipliers[:, :-1] * np.diff(projected, axis=1), 0.0, atol=1e-15)


@pytest.mark.parametrize("values", [np.zeros((2, 2)), np.zeros((1, 1, 2)), np.full((1, 2, 1), np.nan)])
def test_pava_rejects_invalid_inputs(values):
    with pytest.raises(ValueError, match="finite with shape"):
        project_tables_monotone_pava(values)


def test_severity_uses_only_qualifying_past_stints_and_clips_ratios():
    rows = []
    for circuit, slope, count in (
        ("gentle", 0.02, 10),
        ("reference", 0.10, 5),
        ("severe", 0.30, 5),
        ("few", 0.5, 1),
    ):
        for i in range(count):
            rows.extend(
                _stint_rows(
                    f"{circuit}_{i}", 0, "HARD", 80.0, circuit=circuit, slope=slope, season=2022 + i % 2
                )
            )
    for season in (2024, 2025):
        rows.extend(_stint_rows(f"later_{season}", 0, "HARD", 80.0, season=season, slope=9.0))
    rows.extend(_stint_rows("too_short", 0, "HARD", 80.0, slope=9.0, laps=(1, 2, 3)))
    rows.extend(_stint_rows("constant_tau", 0, "HARD", 80.0, laps=(1,) * 8))
    wet = pd.DataFrame(_stint_rows("wet", 0, "HARD", 80.0, slope=9.0)).assign(event_is_dry=False)
    unscored = wet.assign(session_id="unscored", event_is_dry=True, is_scored_lap=False)
    gold = pd.concat([pd.DataFrame(rows), wet, unscored], ignore_index=True)

    estimates = estimate_past_season_circuit_severity(gold, target_season=2024, clip_bounds=(0.5, 1.75))

    assert set(estimates) == {"gentle", "reference", "severe"}
    for name, slope, ratio, scale in (
        ("gentle", 0.02, 0.2, 0.5),
        ("reference", 0.10, 1.0, 1.0),
        ("severe", 0.30, 3.0, 1.75),
    ):
        estimate = estimates[name]
        assert estimate.circuit_id == name
        assert estimate.n_stints == (10 if name == "gentle" else 5)
        assert estimate.source_seasons == (2022, 2023)
        assert json.loads(json.dumps(asdict(estimate)))["source_seasons"] == [2022, 2023]
        assert estimate.circuit_median_slope == pytest.approx(slope)
        # The sparse circuit is omitted from the output and still contributes to the global median.
        assert estimate.global_median_slope == pytest.approx(0.10)
        assert estimate.raw_ratio == pytest.approx(ratio)
        assert estimate.severity_scale == pytest.approx(scale)


def test_severity_rejects_empty_or_nonpositive_slope_pool():
    gold = pd.DataFrame(_stint_rows("session", 0, "HARD", 80.0))
    with pytest.raises(ValueError, match="no qualifying"):
        estimate_past_season_circuit_severity(gold, target_season=2023)
    with pytest.raises(ValueError, match="global median stint slope"):
        estimate_past_season_circuit_severity(gold, target_season=2024)


@dataclass(frozen=True)
class _LinearMember:
    slopes: dict[str, float]
    noise_s: float = 0.2

    def shape(self, compound_idx, q_knots, tau):
        return (self.slopes[COMPOUNDS[compound_idx]] * (tau - 1.0) + 3.0 + compound_idx,)


def _m2_predictor(zero_anchor=True):
    return FrozenPredictor(
        models=(
            _LinearMember({"C2": 4.0, "C3": 1.0, "C4": 2.0}),
            _LinearMember({"C2": 1.0, "C3": 2.0, "C4": 3.0}),
        ),
        model_hash="synthetic_m2",
        zero_anchor=zero_anchor,
    )


def _b0_parameters():
    return {"slopes_by_compound": {"C2": 4.0, "C3": 1.0, "C4": 2.0}, "noise_s": 0.2}


def test_calibrated_builders_project_and_scale_shape_before_adding_offsets():
    offsets = (0.05, -0.1, -0.25)
    options = dict(
        race_length=3,
        delta_b_step_s=0.3,
        monotone_project=True,
        severity_scale=1.5,
        compound_offsets_s=offsets,
    )
    m2 = build_race_tables_from_m2(
        _m2_predictor(zero_anchor=False), ALLOCATION, q_value=0.5, zero_anchor=True, **options
    )
    b0 = build_race_tables_from_b0(_b0_parameters(), ALLOCATION, **options)
    assert b0 is not None
    expected_shapes = 1.5 * np.array([[[0, 7 / 3, 14 / 3]] * 3, [[0, 1, 2], [0, 2, 4], [0, 3, 6]]])
    expected = expected_shapes + np.asarray(offsets)[None, :, None]
    np.testing.assert_allclose(m2.values_s, expected, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(b0.values_s, expected[:1], rtol=0.0, atol=1e-14)
    for table in (m2, b0):
        assert table.zero_anchored
        assert table.compound_offsets_s == offsets
        assert table.metadata["compound_offsets_s"] == offsets
        assert table.metadata["monotone_project"] is True
        assert table.metadata["severity_scale"] == 1.5
        assert table.metadata["delta_b_step_s"] == 0.3


@pytest.mark.parametrize("enable_x64", [False, True])
@pytest.mark.parametrize("zero_anchor", [False, True])
def test_m2_legacy_parity(enable_x64, zero_anchor):
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", enable_x64)
    try:
        predictor = _m2_predictor(zero_anchor=zero_anchor)
        offsets = (0.0, -0.3, -0.6)
        tau = np.arange(1, 4, dtype=np.float64)
        legacy = np.stack(
            [
                np.asarray(
                    predictor.degradation_table(COMPOUNDS.index(name), tau, 0.5, compound_offset_s=offset)
                )
                for name, offset in zip(ALLOCATION.values(), offsets, strict=True)
            ],
            axis=1,
        )
        actual = build_race_tables_from_m2(
            predictor, ALLOCATION, race_length=3, q_value=0.5, delta_b_step_s=0.3
        )
    finally:
        jax.config.update("jax_enable_x64", previous)
    assert np.max(np.abs(actual.values_s - legacy)) < 1e-12
    assert actual.compound_offsets_s == offsets


def test_b0_legacy_parity():
    params = _b0_parameters()
    offsets = (0.0, -0.3, -0.6)
    tau = np.arange(1, 4, dtype=np.float64)
    legacy = np.array(
        [
            offset + params["slopes_by_compound"][name] * (tau - 1.0)
            for name, offset in zip(ALLOCATION.values(), offsets, strict=True)
        ]
    )[None, :, :]
    actual = build_race_tables_from_b0(params, ALLOCATION, race_length=3, delta_b_step_s=0.3)
    assert actual is not None
    assert np.max(np.abs(actual.values_s - legacy)) < 1e-12
    assert actual.compound_offsets_s == offsets
    assert build_race_tables_from_b0({"slopes_by_compound": {}}, ALLOCATION, race_length=3) is None


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("severity_scale", 0.0),
        ("severity_scale", np.inf),
        ("compound_offsets_s", (0.0,)),
        ("compound_offsets_s", (0.0, np.nan, -0.3)),
    ],
)
def test_builders_validate_calibration_options(option, value):
    builders = (
        partial(build_race_tables_from_m2, _m2_predictor(), q_value=0.5),
        partial(build_race_tables_from_b0, _b0_parameters()),
    )
    for build in builders:
        with pytest.raises(ValueError, match=option):
            build(ALLOCATION, race_length=3, **{option: value})
