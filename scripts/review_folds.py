"""Review saved six-fold forecasts without loading or executing models."""

from __future__ import annotations

import argparse
from pathlib import Path

from apexpinn.eval.fold_review import build_review, render_saved_review
from apexpinn.eval.saved_diagnostic import build_diagnostic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true")
    mode.add_argument(
        "--diagnose-review", type=Path, help="Saved review.json for a separate no-fit failure review"
    )
    args = parser.parse_args()
    if args.report_only:
        render_saved_review(args.out)
        print(f"Report rebuilt from saved review.json: {args.out}; no model execution or resampling")
        return
    if args.manifest is None:
        parser.error("--manifest is required unless --report-only is selected")
    if args.diagnose_review is not None:
        build_diagnostic(args.manifest, args.diagnose_review, args.out)
        print(f"Saved-artifact failure diagnostic written: {args.out}; no model execution")
        return
    result = build_review(args.manifest, args.out)
    print(f"Artifact review written: {args.out}; {len(result['metrics'])} metric groups; no model execution")


if __name__ == "__main__":
    main()
