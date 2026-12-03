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


def test_render_benchmark_report_combines_cpu_and_gpu_payloads() -> None:
    def _fake_payload(backend: str, device_str: str, warm_s: float, json_rel: str) -> dict:
        row = {
            "workload": {
                "name": "canonical_route_a_global",
                "n_strategies": 1368,
                "n_rollouts": 256,
                "race_length": 57,
            },
            "device": device_str,
            "compile_s": 0.2,
            "warm_median_s": warm_s,
            "transfer_s": 0.005,
            "end_to_end_jax_median_s": 0.03,
            "numpy_reference_s": 9.0,
            "speedup_warm_vs_numpy": 9.0 / warm_s,
            "speedup_end_to_end_vs_numpy": 300.0,
            "parity_max_abs_diff_s": 0.0,
        }
        return {
            "schema": "apexpinn.sim_benchmark/v1",
            "evidence": "Observed",
            "generated_utc": "2026-12-03T00:00:00Z",
            "versions": {
                "python": "3.12.13",
                "jax": "0.12.0.1",
                "numpy": "2.5.4",
                "scipy": "1.18.1",
                "equinox": "0.13.8",
                "diffrax": "0.7.2",
                "jax_backend": backend,
                "x64_enabled": True,
                "device_string": device_str,
            },
            "bundle": {
                "predictor_id": "r2_m2_v1_route_a_v1",
                "model_hash": "hash",
                "n_members": 30,
                "sha256_manifest_sha256": "abc",
            },
            "rows": [row],
            "artifact_paths": {"json": json_rel},
        }

    cpu = _fake_payload("cpu", "cpu:0 | float64", 0.02, "data/reviews/cpu/benchmark.json")
    gpu = _fake_payload("gpu", "cuda:0 (RTX 5060) | float64", 0.002, "data/reviews/gpu/benchmark.json")
    combined = render_benchmark_report(cpu, extra_payloads=[gpu])
    assert "\u2014" not in combined
    assert "cpu:0 | float64" in combined
    assert "cuda:0 (RTX 5060) | float64" in combined
    assert "data/reviews/cpu/benchmark.json" in combined
    assert "data/reviews/gpu/benchmark.json" in combined
    assert "local RTX 5060 via WSL2" not in combined
    assert "Colab / datacenter L4 or T4" in combined
