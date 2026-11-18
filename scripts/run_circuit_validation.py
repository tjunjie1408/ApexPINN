"""H2 proposal planning, explicitly sealed remote execution, and saved-artifact reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--execute", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--report-only", action="store_true")
    parser.add_argument("--method", type=Path, default=Path("configs/h2_validation_proposal_v1.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/decisions_v1.yaml"))
    parser.add_argument("--gold-root", type=Path, default=Path("data/gold_development_frozen_v1"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", choices=("M1", "M2", "B1", "B3"))
    parser.add_argument("--fold", choices=tuple(f"F{i}" for i in range(1, 7)))
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--max-trials-this-call", type=int)
    args = parser.parse_args(argv)
    if args.bootstrap and not args.report_only:
        parser.error("--bootstrap is only valid with --report-only")
    if not args.plan and args.out is None:
        parser.error("--out is required for execution/reporting")
    if (args.execute or args.preflight) and (args.model is None or args.fold is None):
        parser.error("select exactly one --model and --fold for execution")
    if args.max_trials_this_call is not None and (not args.execute or args.max_trials_this_call < 1):
        parser.error("a positive --max-trials-this-call requires --execute")
    import jax

    jax.config.update("jax_enable_x64", True)
    if args.report_only:
        from apexpinn.eval.circuit_validation_report import collect

        print(json.dumps(collect(args.out, bootstrap=args.bootstrap)["conditions"], indent=2))
        return 0
    from apexpinn.train.circuit_validation import execute, read_spec

    method = read_spec(args.method)
    if args.plan:
        models, folds = (
            ([args.model] if args.model else method["models"]),
            ([args.fold] if args.fold else method["folds"]),
        )
        if any(m not in method["models"] for m in models) or any(f not in method["folds"] for f in folds):
            parser.error("selection is outside the declared method scope")
        print(
            json.dumps(
                {
                    "status": "NOT RUN",
                    "declaration_status": method["status"],
                    "jobs": [(m, f) for m in models for f in folds],
                    "conditional_fresh_fit_slots": sum(30 if m in ("M1", "M2") else 25 for m in models)
                    * len(folds),
                    "runtime_hours": "Unknown",
                    "new_method_not_original_T13": True,
                    "B1_interruption": "no exact native mid-fit continuation; explicit recovery needed",
                },
                indent=2,
            )
        )
        return 0
    result = execute(
        args.method,
        args.config,
        args.gold_root,
        args.out,
        args.model,
        args.fold,
        args.seal,
        preflight=args.preflight,
        max_trials_this_call=args.max_trials_this_call,
    )
    print(
        json.dumps(
            {
                "status": result.get("status", "JOB_COMPLETE"),
                "mode": "preflight" if args.preflight else "execute",
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
