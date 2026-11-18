"""Verify archived baseline checkpoint bytes without loading models."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--job-root", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--expected-job", type=Path, required=True)
    parser.add_argument("--full-caches", action="store_true")
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.archive and args.receipt is None:
        parser.error("--archive requires --receipt")
    if args.full_caches and args.core_only:
        parser.error("--full-caches and --core-only are mutually exclusive")
    from apexpinn.eval.baseline_checkpoint_audit import audit_archive, audit_directory, save

    result = (
        audit_archive(args.archive, args.receipt, args.expected_job, full_caches=not args.core_only)
        if args.archive
        else audit_directory(args.job_root, args.expected_job, full_caches=args.full_caches)
    )
    save(result, args.out)
    print(result["status"], result["model"], result["model_files"], result["checkpoint_generations"])


if __name__ == "__main__":
    main()
