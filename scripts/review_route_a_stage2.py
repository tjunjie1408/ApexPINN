"""Import, verify, and run CPU zero-fit Stage 2 LOCO gate review for any fold F1..F6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")

from apexpinn.eval.route_a_stage2_review import (  # noqa: E402
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_N_H4_BOOT,
    DEFAULT_N_ROLLOUTS,
    STAGE2_FOLDS,
    run_stage2_fold_review,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, choices=STAGE2_FOLDS)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--export-zip",
        type=Path,
        help="Downloaded Kaggle Stage 2 LOCO segment export ZIP to verify, unpack cleanly, and review.",
    )
    src.add_argument(
        "--import-dir",
        type=Path,
        help="Already-unpacked verified Stage 2 fold directory containing execution_identity.json.",
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--import-root",
        type=Path,
        default=None,
        help="Destination folder for unpacking --export-zip (defaults to data/kaggle_imports/<zip_stem>).",
    )
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--expected-sha256", type=str, default=None)
    parser.add_argument("--handoff-spec", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Review output folder (defaults to data/reviews/route_a_stage2_<fold>_review_<stem>).",
    )
    parser.add_argument("--n-rollouts", type=int, default=DEFAULT_N_ROLLOUTS)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_H4_BOOT)
    parser.add_argument("--forecast-bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--skip-h4", action="store_true")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    fold = str(args.fold).upper()
    out_dir = (
        args.out.resolve()
        if args.out is not None
        else (repo_root / "data" / "reviews" / f"route_a_stage2_{fold.lower()}_review_20261127").resolve()
    )
    review = run_stage2_fold_review(
        fold=fold,
        repo_root=repo_root,
        import_dir=args.import_dir.resolve() if args.import_dir is not None else None,
        export_zip=args.export_zip.resolve() if args.export_zip is not None else None,
        import_root=args.import_root.resolve() if args.import_root is not None else None,
        receipt_path=args.receipt.resolve() if args.receipt is not None else None,
        summary_path=args.summary.resolve() if args.summary is not None else None,
        expected_sha256=args.expected_sha256,
        handoff_spec_path=args.handoff_spec.resolve() if args.handoff_spec is not None else None,
        out_dir=out_dir,
        n_rollouts=args.n_rollouts,
        n_bootstrap=args.n_bootstrap,
        forecast_bootstrap_draws=args.forecast_bootstrap_draws,
        seed=args.seed,
        run_h4=not args.skip_h4,
    )
    print(
        json.dumps(
            {
                "fold": fold,
                "verdict": review["verdict"],
                "failed_gates": review["failed_gates"],
                "import_dir": review["sources"]["import_dir"],
                "out_dir": str(out_dir),
                "report_md": str(out_dir / "report.md"),
                "wall_time_s": round(float(review["wall_time_s"]), 2),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
