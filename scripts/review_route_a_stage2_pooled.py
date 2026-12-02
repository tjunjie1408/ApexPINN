"""Run zero-fit pooled 6-fold Stage 2 LOCO gate evaluation across F1..F6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apexpinn.eval.route_a_eval import EVENT_BOOTSTRAP_DRAWS, EVENT_BOOTSTRAP_SEED
from apexpinn.eval.route_a_stage2_pooled import DEFAULT_POOLED_OUT_DIR, run_stage2_pooled_review


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=DEFAULT_POOLED_OUT_DIR)
    parser.add_argument("--bootstrap-draws", type=int, default=EVENT_BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=EVENT_BOOTSTRAP_SEED)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing review files in --out; prefer a fresh output directory.",
    )
    args = parser.parse_args(argv)

    review = run_stage2_pooled_review(
        repo_root=args.repo_root.resolve(),
        out_dir=args.out,
        bootstrap_draws=args.bootstrap_draws,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "verdict": review["verdict"],
                "failed_gates": review["failed_gates"],
                "n_folds": len(review["folds"]),
                "h5_n_forecasts": review["gates"]["forecast_parity"]["horizons"]["5"]["n_forecasts"],
                "h5_rmse_route_a_s": review["gates"]["forecast_parity"]["primary_rmse_route_a_s"],
                "h5_rmse_m2_v1_s": review["gates"]["forecast_parity"]["primary_rmse_m2_v1_s"],
                "h5_rmse_b0_s": review["gates"]["forecast_parity"]["primary_rmse_b0_s"],
                "out_dir": str((args.repo_root.resolve() / args.out).resolve()),
                "wall_time_s": round(float(review["wall_time_s"]), 2),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
