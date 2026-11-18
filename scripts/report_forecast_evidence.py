"""Consolidate saved anchoring and clean-calibration evidence without running models."""

from __future__ import annotations

import argparse
from pathlib import Path

from apexpinn.eval.evidence_summary import build_summary, render_saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, help="completed six-fold anchor review folder")
    parser.add_argument("--calibration", type=Path, help="verified complete clean F3 import folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--report-path", type=Path, help="optional local Markdown copy, never overwrite changed text"
    )
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    if args.report_only:
        report = render_saved(args.out)
    else:
        if args.anchor is None or args.calibration is None:
            parser.error("--anchor and --calibration are required unless --report-only is selected")
        build_summary(args.anchor, args.calibration, args.out, root=Path(__file__).resolve().parents[1])
        report = args.out / "summary.md"
    if args.report_path is not None:
        target = args.report_path
        if target.exists() and target.read_bytes() != report.read_bytes():
            raise ValueError("existing local report differs; preserve it and select a new version")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(report.read_bytes())
        print(target)
    else:
        print(report)
    print("COMPLETE_LOCAL_CONSOLIDATION: study families remain separate. No fitting/inference/resampling.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
