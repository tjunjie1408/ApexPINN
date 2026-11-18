"""Prepare or run the separate quality/anchoring pilot without retraining any model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="local archive-only preparation; no inference")
    preparation.add_argument("--sources", type=Path, required=True)
    preparation.add_argument("--review", type=Path, required=True)
    preparation.add_argument("--out", type=Path, required=True)
    commands.add_parser("plan", help="print fixed settings without loading models")
    run = commands.add_parser("run", help="user-launched hosted L4 inference only")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument(
        "--max-new-origins", type=int, help="positive cooperative pause budget; not a sample filter"
    )
    report = commands.add_parser("report", help="render saved evaluation; no inference or bootstrap")
    report.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run" and args.max_new_origins is not None and args.max_new_origins < 1:
        parser.error("--max-new-origins must be positive")
    root = Path(__file__).resolve().parents[1]
    from apexpinn.eval.quality_anchor import read_method

    method = read_method(root / "configs/quality_anchor_v1.yaml")
    if args.command == "plan":
        print(json.dumps({**method, "real_replay": "NOT RUN", "runtime_estimate": "Unknown"}, indent=2))
        return 0
    if args.command == "prepare":
        from apexpinn.cloud.quality_handoff import prepare

        print(json.dumps(prepare(args.sources, args.review, args.out, root=root), indent=2))
        return 0
    if args.command == "report":
        from apexpinn.eval.quality_anchor import render_report

        print(render_report(args.out))
        return 0
    from apexpinn.eval.quality_anchor_remote import RemoteShapes, require_runtime

    runtime = require_runtime()  # Before any original model/data is loaded. Never a CPU/local fallback.
    from apexpinn.cloud.artifacts import write_json
    from apexpinn.cloud.quality_handoff import INPUTS, verify_workspace
    from apexpinn.eval.quality_anchor import evaluate, render_report, run_cases

    manifest = verify_workspace(root)
    inputs = root / INPUTS
    output = args.out.resolve()
    if output.is_relative_to(inputs.resolve()) or inputs.resolve().is_relative_to(output):
        raise ValueError("outputs must be separate from immutable inputs")
    provider = RemoteShapes(inputs, output)
    counts = {fold: sum(c["M2"]["fold"] == fold for c in provider.cases) for fold in method["folds"]}
    if counts != method["expected_origins"]:
        raise ValueError("canonical origin population differs from declared counts")
    binding = provider.binding(manifest, runtime, method)
    result = run_cases(provider.cases, provider, output, binding, max_new=args.max_new_origins)
    if result["status"] == "PARTIAL":
        print("PARTIAL: resume with the same inputs and output. No alternative scores produced.")
        return 0
    # Complete numerical evaluation precedes rendering; `report` repairs rendering without inference.
    stage = "EVALUATING"
    try:
        write_json(output / "progress.json", {**result, "status": stage})
        evaluate(output)
        stage = "RENDERING"
        write_json(output / "progress.json", {**result, "status": stage})
        render_report(output)
    except BaseException as exc:
        write_json(
            output / "progress.json",
            {**result, "status": f"{stage}_FAILED", "error_type": type(exc).__name__, "error": str(exc)},
        )
        raise
    print(f"COMPLETE_EXPLORATORY: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
