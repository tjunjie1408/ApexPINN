"""Run PLAN T18 zero-fit one-shot 2025 temporal holdout evaluation."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from apexpinn.eval.holdout_2025 import (  # noqa: E402
    DEFAULT_BASELINE_MID_PARQUET,
    DEFAULT_HOLDOUT_BRONZE_ROOT,
    DEFAULT_HOLDOUT_GOLD_ROOT,
    DEFAULT_HOLDOUT_OUT_DIR,
    DEFAULT_HOLDOUT_REPORT_PATH,
    DEFAULT_HOLDOUT_SILVER_ROOT,
    run_holdout_2025_evaluation,
)
from apexpinn.models.r2_freeze import DEFAULT_GOLD_MID_ROOT, DEFAULT_R2_BUNDLE_DIR  # noqa: E402
from apexpinn.sim.c6_policy import DEFAULT_HOLD_R2_POLICY_PATH  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-holdout-commit", required=True, help="40-char lowercase Git commit SHA")
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--bronze-root", type=Path, default=DEFAULT_HOLDOUT_BRONZE_ROOT)
    parser.add_argument("--silver-root", type=Path, default=DEFAULT_HOLDOUT_SILVER_ROOT)
    parser.add_argument("--gold-root", type=Path, default=DEFAULT_HOLDOUT_GOLD_ROOT)
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_R2_BUNDLE_DIR)
    parser.add_argument("--policy", type=Path, default=DEFAULT_HOLD_R2_POLICY_PATH)
    parser.add_argument("--baseline-parquet", type=Path, default=DEFAULT_BASELINE_MID_PARQUET)
    parser.add_argument("--dev-gold-root", type=Path, default=DEFAULT_GOLD_MID_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_HOLDOUT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_HOLDOUT_REPORT_PATH)
    parser.add_argument("--n-rollouts", type=int, default=256)
    parser.add_argument("--n-bootstrap", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    review = run_holdout_2025_evaluation(
        pre_holdout_git_commit=args.pre_holdout_commit,
        repo_root=args.repo,
        bronze_root=args.bronze_root,
        silver_root=args.silver_root,
        gold_root=args.gold_root,
        bundle_dir=args.bundle_dir,
        policy_path=args.policy,
        baseline_parquet=args.baseline_parquet,
        dev_gold_root=args.dev_gold_root,
        out_dir=args.out_dir,
        report_path=args.report,
        n_rollouts=args.n_rollouts,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "schema": review["schema"],
                "pre_holdout_git_commit": review["provenance"]["pre_holdout_git_commit"],
                "eligibility_summary": review["eligibility_summary"],
                "primary_h5": review["forecasts"]["primary_c1_c5"]["summary"]["horizons"].get("5", {}),
                "primary_h5_paired": review["forecasts"]["primary_c1_c5"]["summary"]["paired"].get("5", {}),
                "c6_h5": review["forecasts"]["sensitivity_c6_only"]["summary"]["horizons"].get("5", {}),
                "strategy_primary_n": review["strategy"]["primary_c1_c5"]["summary"]["n_total"],
                "strategy_c6_n": review["strategy"]["sensitivity_c6_to_c5"]["summary"]["n_total"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
