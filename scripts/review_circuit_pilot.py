"""Compare saved forecasts across platforms on matching targets."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--colab-evidence", type=Path, required=True)
    parser.add_argument("--parent-input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from apexpinn.eval.circuit_pilot_review import build_review

    result = build_review(
        args.archive, args.receipt, args.summary, args.colab_evidence, args.parent_input, args.out
    )
    print(result["status"])
    print(args.out / "review.md")


if __name__ == "__main__":
    main()
