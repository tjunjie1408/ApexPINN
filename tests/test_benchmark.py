"""No-fit acceptance tests for PLAN T16 simulator timing benchmark."""

from __future__ import annotations

import jax
import pytest

from apexpinn.sim.benchmark import benchmark_workload, render_benchmark_report
from apexpinn.sim.simulator import RaceConfig
from apexpinn.sim.strategies import generate_global_candidate_strategies
from apexpinn.sim.tables import make_linear_tables


@pytest.fixture
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _synthetic_workload():
    tables = make_linear_tables([0.03, 0.06, 0.09], offsets_s=[0.0, -0.1, -0.2], max_laps=12, noise_s=0.1)
    # Broadcast across 3 synthetic members for multi-member indexing parity.
    tables = type(tables)(
        values_s=tables.values_s.repeat(3, axis=0),
        member_noise_s=tables.member_noise_s.repeat(3, axis=0),
        compound_names=tables.compound_names,
        compound_offsets_s=tables.compound_offsets_s,
        model_hash=tables.model_hash,
        zero_anchored=tables.zero_anchored,
        metadata=tables.metadata,
    )
    batch = generate_global_candidate_strategies(
        12, n_compounds=3, max_stops=1, step_1stop=2, min_stint_laps=3
    )
    race = RaceConfig(
        race_length=12,
        base_pace_s=90.0,
        phi=0.06,
        pit_loss_samples_s=(20.0, 21.0),
        use_lap_noise=True,
        deterministic_pit_loss=False,
        expected_model_hash=tables.model_hash,
    )
    return tables, batch, race


# T16 acceptance test 1: required fields, >= 20 warm runs, versions, device string, and NumPy parity
def test_benchmark_record_fields_and_numpy_parity(x64) -> None:
    tables, batch, race = _synthetic_workload()
    record = benchmark_workload(
        tables,
        batch,
        race,
        workload_name="synthetic_small",
        n_rollouts=8,
        warm_runs=20,
        numpy_runs=2,
        seed=0,
    )
    assert record["status"] == "Observed"
    assert record["warm_runs"] >= 20
    assert len(record["warm_times_s"]) == 20
    for key in (
        "compile_s",
        "warm_median_s",
        "transfer_s",
        "end_to_end_jax_median_s",
        "numpy_reference_s",
        "speedup_warm_vs_numpy",
        "speedup_end_to_end_vs_numpy",
    ):
        assert record[key] > 0.0
    assert record["parity_max_abs_diff_s"] <= 1e-4
    assert isinstance(record["device"], str) and len(record["device"]) > 3
    for ver_key in ("python", "jax", "numpy", "scipy", "equinox", "diffrax"):
        assert ver_key in record["versions"]
    for four_field in ("quantity", "population", "conditions", "instrument"):
        assert four_field in record

    md = render_benchmark_report(
        {
            "schema": "apexpinn.sim_benchmark/v1",
            "evidence": "Observed",
            "generated_utc": "2026-12-02T00:00:00Z",
            "versions": record["versions"],
            "bundle": {
                "predictor_id": "synthetic",
                "model_hash": "hash",
                "n_members": 3,
                "sha256_manifest_sha256": "abc",
            },
            "rows": [record],
            "artifact_paths": {"json": "tmp/benchmark.json"},
        }
    )
    assert "\u2014" not in md
    assert record["device"] in md
    assert "Speedup Warm" in md


# T16 acceptance test 2: warm timing path calls jax.block_until_ready (checked via monkeypatched counter)
def test_warm_timing_calls_block_until_ready(monkeypatch, x64) -> None:
    tables, batch, race = _synthetic_workload()
    real_block = jax.block_until_ready
    calls = {"count": 0}

    def counting_block(val):
        calls["count"] += 1
        return real_block(val)

    monkeypatch.setattr(jax, "block_until_ready", counting_block)
    record = benchmark_workload(
        tables,
        batch,
        race,
        workload_name="block_counter_check",
        n_rollouts=8,
        warm_runs=20,
        numpy_runs=1,
        seed=0,
    )
    assert record["warm_runs"] == 20
    # Warm loop + cold + warmups + CRN/transfer + E2E calls strictly exceed warm_runs.
    assert calls["count"] >= 20 * 2


def test_benchmark_rejects_fewer_than_20_warm_runs(x64) -> None:
    tables, batch, race = _synthetic_workload()
    with pytest.raises(ValueError, match="warm_runs >= 20"):
        benchmark_workload(
            tables,
            batch,
            race,
            workload_name="too_few_runs",
            n_rollouts=4,
            warm_runs=19,
            numpy_runs=1,
        )
