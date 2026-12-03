"""Zero-fit hardware timing benchmark for the JAX simulator vs. NumPy reference (PLAN T16)."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.models.r2_freeze import (
    DEFAULT_R2_BUNDLE_DIR,
    LoadedR2Bundle,
    build_r2_race_tables,
    load_r2_frozen_bundle,
)
from apexpinn.sim.reference_numpy import simulate_numpy
from apexpinn.sim.simulator import (
    RaceConfig,
    _simulate_kernel_impl,
    prepare_simulation_draws,
    simulate,
)
from apexpinn.sim.strategies import (
    StrategyBatch,
    generate_candidate_strategies,
    generate_global_candidate_strategies,
)
from apexpinn.sim.tables import DegTables

DEFAULT_BENCHMARK_OUT_DIR = Path("data/reviews/benchmark_t16_20261202")
DEFAULT_BENCHMARK_REPORT_PATH = Path("reports/benchmark.md")
PROTECTED_DIRS = ("configs", "experiments", "src", "scripts", "tests", "paper")
PARITY_TOLERANCE_S = 1e-4


@dataclass(frozen=True)
class WorkloadSpec:
    """Identical-workload definition timed on both JAX and NumPy."""

    name: str
    description: str
    race_length: int
    n_strategies: int
    n_rollouts: int
    n_members: int
    strategy_mode: str


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def runtime_versions() -> dict[str, Any]:
    """Collect active device descriptor and runtime package versions."""
    devices = jax.devices()
    primary = devices[0]
    precision = "float64" if jax.config.x64_enabled else "float32"
    proc = platform.processor() or platform.machine() or "unknown"
    plat = platform.platform()
    device_kind = getattr(primary, "device_kind", str(primary))
    device_string = f"{primary} ({device_kind}) | {proc} | {plat} | {precision}"
    return {
        "python": sys.version.split()[0],
        "jax": jax.__version__,
        "numpy": np.__version__,
        "scipy": _pkg_version("scipy"),
        "equinox": _pkg_version("equinox"),
        "diffrax": _pkg_version("diffrax"),
        "platform": plat,
        "processor": proc,
        "jax_backend": primary.platform,
        "device_kind": str(device_kind),
        "x64_enabled": bool(jax.config.x64_enabled),
        "device_string": device_string,
    }


def _check_safe_report_path(resolved_report: Path, resolved_repo: Path) -> None:
    for base in (resolved_repo, Path.cwd().resolve()):
        for name in PROTECTED_DIRS:
            target = (base / name).resolve()
            if resolved_report == target or resolved_report.is_relative_to(target):
                raise ValueError(
                    f"refusing to write benchmark report inside protected directory: {resolved_report}"
                )


def _check_safe_benchmark_paths(out_dir: Path, report_path: Path, repo_root: Path) -> None:
    resolved_repo = repo_root.resolve()
    resolved_out = out_dir.resolve()
    resolved_report = report_path.resolve()
    for base in (resolved_repo, Path.cwd().resolve()):
        for name in (*PROTECTED_DIRS, "reports"):
            target = (base / name).resolve()
            if resolved_out == target or resolved_out.is_relative_to(target):
                raise ValueError(
                    f"refusing to write benchmark output into protected directory: {resolved_out}"
                )
    _check_safe_report_path(resolved_report, resolved_repo)


def benchmark_workload(
    tables: DegTables,
    batch: StrategyBatch,
    race: RaceConfig,
    *,
    workload_name: str,
    description: str = "",
    strategy_mode: str = "custom",
    n_rollouts: int = 256,
    warm_runs: int = 25,
    numpy_runs: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Time compile, warm median, transfer, and identical-workload NumPy reference."""
    if isinstance(warm_runs, bool) or warm_runs < 20:
        raise ValueError(f"PLAN T16 requires warm_runs >= 20, got {warm_runs!r}")
    if isinstance(numpy_runs, bool) or numpy_runs < 1:
        raise ValueError(f"numpy_runs must be >= 1, got {numpy_runs!r}")
    if isinstance(n_rollouts, bool) or n_rollouts < 1:
        raise ValueError(f"n_rollouts must be >= 1, got {n_rollouts!r}")
    if race.expected_model_hash is not None:
        tables.verify_hash(race.expected_model_hash)

    versions = runtime_versions()
    device = jax.devices()[0]
    race_len = race.race_length
    dtype = jnp.result_type(float)
    np_dtype = np.float64 if jax.config.x64_enabled else np.float32
    key = jax.random.key(seed)

    spec = WorkloadSpec(
        name=workload_name,
        description=description or workload_name,
        race_length=race_len,
        n_strategies=len(batch.strategy_ids),
        n_rollouts=int(n_rollouts),
        n_members=int(tables.values_s.shape[0]),
        strategy_mode=strategy_mode,
    )

    m_jax, noise_jax, pit_jax = prepare_simulation_draws(tables, race, n_rollouts, key)
    m_np = np.asarray(jax.block_until_ready(m_jax), dtype=np.int64)
    noise_np = np.asarray(jax.block_until_ready(noise_jax), dtype=np.float64)
    pit_np = np.asarray(jax.block_until_ready(pit_jax), dtype=np.float64)

    host_args = (
        np.asarray(tables.values_s[:, :, :race_len], dtype=np_dtype),
        np.asarray(m_np, dtype=np.int32),
        np.asarray(batch.start_compound_idx, dtype=np.int32),
        np.asarray(batch.stop_flags, dtype=bool),
        np.asarray(batch.next_compound_idx, dtype=np.int32),
        np.asarray(noise_np, dtype=np_dtype),
        np.asarray(pit_np, dtype=np_dtype),
        np.asarray(race.base_pace_s, dtype=np_dtype),
        np.asarray(race.phi, dtype=np_dtype),
    )
    device_args = tuple(jax.block_until_ready(jax.device_put(arg, device)) for arg in host_args)

    # Measure fresh AOT lower+compile and cold first-call latency separately.
    aot_jit = jax.jit(_simulate_kernel_impl)
    t0 = time.perf_counter()
    compiled = aot_jit.lower(*device_args).compile()
    compile_s = float(time.perf_counter() - t0)

    cold_jit = jax.jit(_simulate_kernel_impl)
    t0 = time.perf_counter()
    cold_out = jax.block_until_ready(cold_jit(*device_args))
    cold_first_call_s = float(time.perf_counter() - t0)
    del cold_out

    # Two untimed warmups, then >= 20 timed warm iterations explicitly synced with block_until_ready.
    for _ in range(2):
        jax.block_until_ready(compiled(*device_args))

    warm_times: list[float] = []
    last_out: jax.Array | None = None
    for _ in range(warm_runs):
        t0 = time.perf_counter()
        last_out = jax.block_until_ready(compiled(*device_args))
        warm_times.append(float(time.perf_counter() - t0))

    assert last_out is not None
    jax_finish = np.asarray(jax.block_until_ready(last_out), dtype=np.float64)

    # Host<->device transfer overhead for the kernel input buffers and output finish matrix.
    h2d_times: list[float] = []
    d2h_times: list[float] = []
    for _ in range(warm_runs):
        t0 = time.perf_counter()
        _ = tuple(jax.block_until_ready(jax.device_put(arg, device)) for arg in host_args)
        h2d_times.append(float(time.perf_counter() - t0))

        t1 = time.perf_counter()
        _ = np.asarray(jax.block_until_ready(last_out), dtype=np.float64)
        d2h_times.append(float(time.perf_counter() - t1))

    h2d_median_s = float(np.median(h2d_times))
    d2h_median_s = float(np.median(d2h_times))
    transfer_s = h2d_median_s + d2h_median_s

    # Production simulate() end-to-end latency (includes CRN generation + transfer + kernel + summarize).
    _ = simulate(tables, batch, race, n_rollouts=n_rollouts, key=key)
    e2e_times: list[float] = []
    e2e_finish: np.ndarray | None = None
    for _ in range(warm_runs):
        t0 = time.perf_counter()
        e2e_out = simulate(tables, batch, race, n_rollouts=n_rollouts, key=key)
        e2e_times.append(float(time.perf_counter() - t0))
        e2e_finish = e2e_out.finish_times_s
    assert e2e_finish is not None

    # Exact NumPy reference on the identical workload and CRN draws.
    numpy_times: list[float] = []
    np_out = None
    for _ in range(numpy_runs):
        t0 = time.perf_counter()
        np_out = simulate_numpy(
            tables,
            batch,
            race,
            n_rollouts=n_rollouts,
            member_indices=m_np,
            lap_noise=noise_np,
            pit_loss_draws=pit_np,
        )
        numpy_times.append(float(time.perf_counter() - t0))
    assert np_out is not None

    parity_kernel_diff = float(np.max(np.abs(jax_finish - np_out.finish_times_s)))
    parity_e2e_diff = float(np.max(np.abs(e2e_finish - np_out.finish_times_s)))
    parity_max = max(parity_kernel_diff, parity_e2e_diff)
    if parity_max > PARITY_TOLERANCE_S:
        raise RuntimeError(
            f"JAX/NumPy benchmark parity violated on {workload_name}: max_abs_diff={parity_max:.3e} s"
        )

    warm_arr = np.asarray(warm_times, dtype=np.float64)
    q25, q75 = np.percentile(warm_arr, [25.0, 75.0])
    warm_median_s = float(np.median(warm_arr))
    e2e_median_s = float(np.median(e2e_times))
    numpy_ref_s = float(np.median(numpy_times))

    return {
        "schema": "apexpinn.sim_benchmark_row/v1",
        "workload": asdict(spec),
        "device": versions["device_string"],
        "versions": versions,
        "compile_s": compile_s,
        "cold_first_call_s": cold_first_call_s,
        "warm_runs": int(warm_runs),
        "warm_times_s": warm_times,
        "warm_median_s": warm_median_s,
        "warm_iqr_s": float(q75 - q25),
        "warm_min_s": float(np.min(warm_arr)),
        "warm_max_s": float(np.max(warm_arr)),
        "transfer_s": transfer_s,
        "transfer_h2d_median_s": h2d_median_s,
        "transfer_d2h_median_s": d2h_median_s,
        "end_to_end_jax_median_s": e2e_median_s,
        "end_to_end_jax_times_s": e2e_times,
        "numpy_runs": int(numpy_runs),
        "numpy_times_s": numpy_times,
        "numpy_reference_s": numpy_ref_s,
        "speedup_warm_vs_numpy": numpy_ref_s / warm_median_s,
        "speedup_warm_plus_transfer_vs_numpy": numpy_ref_s / (warm_median_s + transfer_s),
        "speedup_end_to_end_vs_numpy": numpy_ref_s / e2e_median_s,
        "parity_max_abs_diff_s": parity_max,
        "total_rollout_steps": int(spec.n_strategies * spec.n_rollouts * spec.race_length),
        "dtype": str(np.dtype(dtype)),
        "quantity": {"metric": "simulator execution timing", "unit": "s"},
        "population": {
            "workload": workload_name,
            "n_strategies": spec.n_strategies,
            "n_rollouts": spec.n_rollouts,
            "race_length": spec.race_length,
            "n_members": spec.n_members,
        },
        "conditions": {
            "zero_fit": True,
            "shared_crn_across_jax_and_numpy": True,
            "warm_runs": int(warm_runs),
            "numpy_runs": int(numpy_runs),
            "x64_enabled": bool(jax.config.x64_enabled),
            "seed": int(seed),
        },
        "instrument": {
            "jax_kernel": "apexpinn.sim.simulator._simulate_kernel_impl",
            "jax_e2e": "apexpinn.sim.simulator.simulate",
            "numpy_reference": "apexpinn.sim.reference_numpy.simulate_numpy",
            "sync_primitive": "jax.block_until_ready",
            "device": versions["device_string"],
        },
        "status": "Observed",
    }


def _build_default_bahrain_r2_tables(
    bundle: LoadedR2Bundle,
    *,
    race_length: int = 57,
) -> tuple[DegTables, RaceConfig]:
    """Construct a development-only 30-member 2024_bahrain table and RaceConfig (zero 2025 data)."""
    allocation = {"HARD": "C1", "MEDIUM": "C2", "SOFT": "C3"}
    tables = build_r2_race_tables(
        bundle,
        event_id="2024_bahrain",
        allocation=allocation,
        race_length=race_length,
        mode="primary_c1_c5",
        severity_arm="unit",
    )
    if tables is None:
        raise RuntimeError("expected valid 2024_bahrain DegTables from frozen R2 bundle")
    pit = bundle.calibration_bundle["pit_loss"]["bahrain"]
    race = RaceConfig(
        race_length=race_length,
        base_pace_s=95.0,
        phi=float(bundle.static_spec["phi"]),
        pit_loss_samples_s=tuple(float(x) for x in pit["samples_s"]),
        expected_model_hash=bundle.static_spec["model_hash"],
    )
    return tables, race


def render_benchmark_report(
    payload: Mapping[str, Any],
    *,
    extra_payloads: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Render deterministic Markdown report for one or more T16 payloads without Unicode em dashes."""
    all_payloads = [payload, *extra_payloads]
    versions = payload["versions"]
    rows: list[Mapping[str, Any]] = [row for item in all_payloads for row in item["rows"]]
    has_gpu = any(item.get("versions", {}).get("jax_backend") == "gpu" for item in all_payloads)

    device_lines: list[str] = []
    version_lines: list[str] = []
    if len(all_payloads) == 1:
        device_lines.append(f"- **Active Device**: `{versions['device_string']}`")
        version_lines.append(
            f"- **Versions**: Python `{versions['python']}`, JAX `{versions['jax']}`, "
            f"NumPy `{versions['numpy']}`, SciPy `{versions['scipy']}`, "
            f"Equinox `{versions['equinox']}`, Diffrax `{versions['diffrax']}`, "
            f"`x64={versions['x64_enabled']}`"
        )
    else:
        for idx, item in enumerate(all_payloads, start=1):
            v = item["versions"]
            tag = str(v.get("jax_backend", "unknown")).upper()
            device_lines.append(f"- **Measured Device {idx} ({tag})**: `{v['device_string']}`")
            version_lines.append(
                f"- **Versions ({tag})**: Python `{v['python']}`, JAX `{v['jax']}`, "
                f"NumPy `{v['numpy']}`, SciPy `{v['scipy']}`, Equinox `{v['equinox']}`, "
                f"Diffrax `{v['diffrax']}`, `x64={v['x64_enabled']}`"
            )

    timestamps = ", ".join(f"`{item['generated_utc']}`" for item in all_payloads)
    lines = [
        "# Hardware Simulator Timing Benchmark (PLAN T16)",
        "",
        f"- **Schema**: `{payload['schema']}` (`evidence = {payload['evidence']}`)",
        f"- **Generated UTC**: {timestamps}",
        f"- **Frozen Predictor**: `{payload['bundle']['predictor_id']}` "
        f"(`n_members={payload['bundle']['n_members']}`, `model_hash={payload['bundle']['model_hash']}`)",
        *device_lines,
        *version_lines,
        "- **Scope & Fitting Policy**: Zero model fitting, zero training loops, zero 2025 holdout data. "
        "Every speedup is computed strictly against the same-workload `simulate_numpy` reference "
        "on identical CRN draws (`jax.block_until_ready` synced).",
        "",
        "## Measured Simulator Workloads",
        "",
        "| Workload | Device | Strat. | Rollouts | Laps | Compile (s) | Warm Med (ms) "
        "| Transfer (ms) | JAX E2E (s) | NumPy Ref (s) | Speedup Warm | Speedup E2E | Parity Diff (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        w = row["workload"]
        lines.append(
            f"| `{w['name']}` | `{row['device']}` | {w['n_strategies']} | {w['n_rollouts']} | "
            f"{w['race_length']} | {row['compile_s']:.4f} | {row['warm_median_s'] * 1000.0:.3f} | "
            f"{row['transfer_s'] * 1000.0:.3f} | {row['end_to_end_jax_median_s']:.4f} | "
            f"{row['numpy_reference_s']:.4f} | {row['speedup_warm_vs_numpy']:.1f}x | "
            f"{row['speedup_end_to_end_vs_numpy']:.1f}x | {row['parity_max_abs_diff_s']:.2e} |"
        )

    lines.extend(
        [
            "",
            "## Unmeasured Accelerator Rows (Explicitly NOT RUN)",
            "",
            "| Environment / Device | Status | Notes |",
            "| --- | --- | --- |",
        ]
    )
    if not has_gpu:
        lines.append(
            "| `gpu:0 (local RTX 5060 via WSL2)` | `NOT RUN` | "
            "Windows JAX host measured CPU; WSL2 GPU timing deferred unless requested. |"
        )
    lines.extend(
        [
            "| `gpu:0 (Colab / datacenter L4 or T4)` | `NOT RUN` | "
            "Remote GPU runtime execution remains user-launched per policy. |",
            "",
            "## Artifact Provenance",
            "",
            *[f"- JSON Record: `{item['artifact_paths']['json']}`" for item in all_payloads],
            f"- Bundle Manifest SHA-256: `{payload['bundle']['sha256_manifest_sha256']}`",
            "",
        ]
    )
    text = "\n".join(lines)
    if "\u2014" in text:
        raise ValueError("Benchmark report contains forbidden Unicode em dash")
    return text


def render_combined_benchmark_report_from_paths(
    json_paths: Sequence[str | Path],
    *,
    report_path: str | Path = DEFAULT_BENCHMARK_REPORT_PATH,
    repo_root: str | Path = ".",
) -> str:
    """Combine saved T16 benchmark JSON files into a single Markdown report without reruns."""
    if not json_paths:
        raise ValueError("json_paths must contain at least one benchmark JSON path")
    resolved_repo = Path(repo_root).resolve()
    resolved_report = Path(report_path)
    if not resolved_report.is_absolute():
        resolved_report = (resolved_repo / resolved_report).resolve()
    _check_safe_report_path(resolved_report, resolved_repo)

    payloads: list[dict[str, Any]] = []
    for raw_path in json_paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = (resolved_repo / path).resolve()
        payloads.append(json.loads(path.read_text(encoding="utf-8")))

    report_text = render_benchmark_report(payloads[0], extra_payloads=payloads[1:])
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved_report.with_name(resolved_report.name + ".tmp")
    tmp.write_text(report_text, encoding="utf-8")
    tmp.replace(resolved_report)
    return report_text


def run_t16_benchmark(
    *,
    repo_root: str | Path = ".",
    bundle_dir: str | Path = DEFAULT_R2_BUNDLE_DIR,
    out_dir: str | Path = DEFAULT_BENCHMARK_OUT_DIR,
    report_path: str | Path = DEFAULT_BENCHMARK_REPORT_PATH,
    n_rollouts: int = 256,
    warm_runs: int = 25,
    numpy_runs: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Run PLAN T16 identical-workload benchmarks using the frozen 30-member R2 table."""
    resolved_repo = Path(repo_root).resolve()
    resolved_bundle = Path(bundle_dir)
    if not resolved_bundle.is_absolute():
        resolved_bundle = (resolved_repo / resolved_bundle).resolve()
    resolved_out = Path(out_dir)
    if not resolved_out.is_absolute():
        resolved_out = (resolved_repo / resolved_out).resolve()
    resolved_report = Path(report_path)
    if not resolved_report.is_absolute():
        resolved_report = (resolved_repo / resolved_report).resolve()

    _check_safe_benchmark_paths(resolved_out, resolved_report, resolved_repo)
    bundle = load_r2_frozen_bundle(resolved_bundle)
    tables, race = _build_default_bahrain_r2_tables(bundle, race_length=57)

    batch_global = generate_global_candidate_strategies(
        race.race_length, n_compounds=3, max_stops=2, step_1stop=1, step_2stop=5, min_stint_laps=5
    )
    batch_local = generate_candidate_strategies(
        race.race_length,
        actual_stops=(18, 38),
        n_compounds=3,
        window_laps=10,
        max_stops=2,
        step_1stop=1,
        step_2stop=4,
        min_stint_laps=5,
    )

    row_global = benchmark_workload(
        tables,
        batch_global,
        race,
        workload_name="canonical_route_a_global",
        description=(
            "Unconstrained legal 1- and 2-stop grid (2024_bahrain L=57, E=30 R2 members, 256 rollouts)"
        ),
        strategy_mode="global",
        n_rollouts=n_rollouts,
        warm_runs=warm_runs,
        numpy_runs=numpy_runs,
        seed=seed,
    )
    row_local = benchmark_workload(
        tables,
        batch_local,
        race,
        workload_name="local_o8_window",
        description="O8 +-10 lap candidate window (2024_bahrain L=57, E=30 R2 members, 256 rollouts)",
        strategy_mode="local_window",
        n_rollouts=n_rollouts,
        warm_runs=warm_runs,
        numpy_runs=max(numpy_runs, 5),
        seed=seed,
    )

    versions = runtime_versions()
    json_path = resolved_out / "benchmark.json"
    try:
        rel_json = json_path.relative_to(resolved_repo).as_posix()
    except ValueError:
        rel_json = json_path.as_posix()

    payload: dict[str, Any] = {
        "schema": "apexpinn.sim_benchmark/v1",
        "evidence": "Observed",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versions": versions,
        "bundle": {
            "predictor_id": bundle.static_spec["predictor_id"],
            "model_hash": bundle.static_spec["model_hash"],
            "n_members": int(bundle.static_spec["n_members"]),
            "sha256_manifest_sha256": digest(resolved_bundle / "sha256_manifest.json"),
        },
        "rows": [row_global, row_local],
        "deferred_environments": [
            {"device": "gpu:0 (WSL2 RTX 5060)", "status": "NOT RUN"},
            {"device": "gpu:0 (Colab / remote datacenter)", "status": "NOT RUN"},
        ],
        "artifact_paths": {
            "json": rel_json,
            "report": str(resolved_report),
        },
        "source_sha256": {
            "benchmark.py": digest(Path(__file__)),
            "simulator.py": digest(Path(__file__).with_name("simulator.py")),
            "reference_numpy.py": digest(Path(__file__).with_name("reference_numpy.py")),
        },
    }
    write_json(json_path, payload)
    report_text = render_benchmark_report(payload)
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved_report.with_name(resolved_report.name + ".tmp")
    tmp.write_text(report_text, encoding="utf-8")
    tmp.replace(resolved_report)
    return json.loads(json.dumps(payload))
