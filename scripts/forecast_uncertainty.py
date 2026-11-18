"""Prepare or run a separately declared, saved-forecast-only F1 uncertainty analysis."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "worker", "restore"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("preflight", "full", "report", "export"), default="preflight")
    parser.add_argument("--allow-full", action="store_true")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    from apexpinn.cloud.forecast_uncertainty import (
        prepare,
        read,
        require_cpu_runtime,
        restore,
        run,
        verify_workspace,
    )

    if args.action == "prepare":
        result = prepare(args.root, args.out)
    elif args.action == "restore":
        if not args.archive or not args.sha256:
            parser.error("restore requires --archive and --sha256")
        restore(args.root, args.out, args.archive, args.sha256)
        result = {"status": "RESTORED_NO_RESAMPLING"}
    elif args.action == "run":
        result = run(args.root, args.out, args.phase, allow_full=args.allow_full)
    else:
        from apexpinn.cloud.runtime import require_kaggle_environment

        require_kaggle_environment()
        if os.environ.get("APEXPINN_DIAGNOSTIC_CHILD") != "1":
            raise RuntimeError("use the bounded analysis controller")
        method = read(args.root / "inputs/method.json")
        require_cpu_runtime(method)
        context = verify_workspace(args.root)
        from apexpinn.eval.forecast_uncertainty import execute

        result = execute(
            context["population"],
            context["method"],
            context["binding"],
            args.out,
            args.phase,
            verify_inputs=lambda: verify_workspace(args.root),
        )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    if args.action == "run" and (
        result["process"]["status"]
        in ("FAILED_PARTIAL", "TIMEOUT_PARTIAL", "INTERRUPTED_PARTIAL", "LOG_CAPTURE_FAILED", "START_FAILED")
        or result["numerical_status"] == "NUMERICAL_RECEIPT_INVALID"
    ):
        raise SystemExit(75 if result["process"]["status"] == "TIMEOUT_PARTIAL" else 1)


if __name__ == "__main__":
    main()
