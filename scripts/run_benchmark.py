"""Run PLAN T16 simulator hardware benchmark (zero fitting)."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from apexpinn.models.r2_freeze import DEFAULT_R2_BUNDLE_DIR  # noqa: E402
from apexpinn.sim.benchmark import (  # noqa: E402
    DEFAULT_BENCHMARK_OUT_DIR,
    DEFAULT_BENCHMARK_REPORT_PATH,
    render_combined_benchmark_report_from_paths,
    run_t16_benchmark,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_R2_BUNDLE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_BENCHMARK_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_BENCHMARK_REPORT_PATH)
    parser.add_argument("--n-rollouts", type=int, default=256)
    parser.add_argument("--warm-runs", type=int, default=25)
    parser.add_argument("--numpy-runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--combine-json",
        nargs="+",
        type=Path,
        default=None,
        help="Combine saved benchmark.json records into --report without rerunning simulations.",
    )
    args = parser.parse_args(argv)

    if args.combine_json:
        render_combined_benchmark_report_from_paths(
            args.combine_json,
            report_path=args.report,
            repo_root=args.repo,
        )
        print(
            json.dumps(
                {
                    "schema": "apexpinn.sim_benchmark/v1",
                    "mode": "combine_json",
                    "inputs": [p.as_posix() for p in args.combine_json],
                    "report": args.report.as_posix(),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    payload = run_t16_benchmark(
        repo_root=args.repo,
        bundle_dir=args.bundle_dir,
        out_dir=args.out_dir,
        report_path=args.report,
        n_rollouts=args.n_rollouts,
        warm_runs=args.warm_runs,
        numpy_runs=args.numpy_runs,
        seed=args.seed,
    )
    summary = {
        "schema": payload["schema"],
        "device": payload["versions"]["device_string"],
        "rows": [
            {
                "name": r["workload"]["name"],
                "n_strategies": r["workload"]["n_strategies"],
                "compile_s": round(r["compile_s"], 6),
                "warm_median_s": round(r["warm_median_s"], 6),
                "transfer_s": round(r["transfer_s"], 6),
                "end_to_end_jax_median_s": round(r["end_to_end_jax_median_s"], 6),
                "numpy_reference_s": round(r["numpy_reference_s"], 6),
                "speedup_warm_vs_numpy": round(r["speedup_warm_vs_numpy"], 2),
                "speedup_end_to_end_vs_numpy": round(r["speedup_end_to_end_vs_numpy"], 2),
                "parity_max_abs_diff_s": r["parity_max_abs_diff_s"],
            }
            for r in payload["rows"]
        ],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
