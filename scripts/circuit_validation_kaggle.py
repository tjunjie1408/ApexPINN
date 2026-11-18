"""Prepare or resume a circuit-validation job on hosted Kaggle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("preflight", "trial_preflight", "execute", "export_only"), default="preflight"
    )
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    args = parser.parse_args()
    from apexpinn.cloud.circuit_validation_kaggle import prepare, run_segment

    if args.action == "prepare":
        result = prepare(args.root, args.out)
    else:
        result = run_segment(
            args.root,
            args.out,
            mode=args.mode,
            hours=args.hours,
            resume=args.resume,
            resume_sha256=args.resume_sha256,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
