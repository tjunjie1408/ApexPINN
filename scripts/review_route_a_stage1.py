"""Run the CPU zero-fit Stage 1 Go/No-Go gate review on verified Stage 1 Kaggle outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")

from apexpinn.eval.route_a_stage1_review import (  # noqa: E402
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_IMPORT_DIR,
    DEFAULT_N_H4_BOOT,
    DEFAULT_N_ROLLOUTS,
    DEFAULT_OUT_DIR,
    run_stage1_review,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--import-dir", type=Path, default=DEFAULT_IMPORT_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-rollouts", type=int, default=DEFAULT_N_ROLLOUTS)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_H4_BOOT)
    parser.add_argument("--forecast-bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = parser.parse_args(argv)

    review = run_stage1_review(
        repo_root=args.repo_root.resolve(),
        import_dir=args.import_dir.resolve(),
        out_dir=args.out.resolve(),
        n_rollouts=args.n_rollouts,
        n_bootstrap=args.n_bootstrap,
        forecast_bootstrap_draws=args.forecast_bootstrap_draws,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "verdict": review["verdict"],
                "failed_gates": review["failed_gates"],
                "out_dir": str(args.out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
