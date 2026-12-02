"""Evaluate saved Route A simulator arms over six development LOCO folds on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")

from apexpinn.eval.route_a_eval import (  # noqa: E402
    DEFAULT_OUT_DIR,
    rebuild_route_a_report,
    run_route_a_evaluation,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-rollouts", type=int, default=256)
    parser.add_argument("--n-bootstrap", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--report-only", action="store_true", help="Rebuild the report from saved JSON without rollouts."
    )
    args = parser.parse_args(argv)
    if args.report_only:
        rebuild_route_a_report(args.out)
    else:
        run_route_a_evaluation(
            repo_root=args.repo_root,
            out_dir=args.out,
            n_rollouts=args.n_rollouts,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
    print(f"Route A report written to {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
