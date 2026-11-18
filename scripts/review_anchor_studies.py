"""Consolidate completed pilot/extension anchors and review calibration without model execution."""

from __future__ import annotations

import argparse
from pathlib import Path

from apexpinn.eval.anchor_review import build_review, render_saved_review


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, help="completed F2/F5 run directory")
    parser.add_argument("--extension", type=Path, help="completed F1/F3/F4/F6 v2 run directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true", help="render the saved hash-bound review only")
    args = parser.parse_args(argv)
    if args.report_only:
        print(render_saved_review(args.out))
    else:
        if args.pilot is None or args.extension is None:
            parser.error("--pilot and --extension are required unless --report-only is selected")
        result = build_review(args.pilot, args.extension, args.out, root=Path(__file__).resolve().parents[1])
        print(f"COMPLETE_DESCRIPTIVE_REVIEW: {result['population']['origins']} origins; {args.out}")
    print("No models, fitting, inference or bootstrap resampling executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
