"""Zero-training 6-fold LOCO pit-strategy evaluation CLI (Work Items A, D, E)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from apexpinn.eval.strategy_eval import rebuild_prototype_report, run_prototype_evaluation  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/reviews/simulator_prototype_v1_20261122"),
    )
    parser.add_argument("--n-rollouts", type=int, default=256)
    parser.add_argument("--n-bootstrap", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Recompute summary tables and report.md from saved JSON artifacts without rerunning rollouts.",
    )
    args = parser.parse_args(argv)

    if args.report_only:
        payload = rebuild_prototype_report(args.out)
    else:
        payload = run_prototype_evaluation(
            repo_root=args.repo_root,
            out_dir=args.out,
            n_rollouts=args.n_rollouts,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
