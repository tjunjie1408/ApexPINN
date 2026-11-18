"""Verify the inputs and run frozen-checkpoint diagnostics."""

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
    from apexpinn.cloud.checkpoint_diagnostics import prepare, restore, run, verify_workspace

    if args.action == "prepare":
        result = prepare(args.root, args.out)
    elif args.action == "restore":
        if not args.archive or not args.sha256:
            parser.error("restore requires --archive and --sha256")
        restore(args.root, args.out, args.archive, args.sha256)
        result = {"status": "RESTORED_NO_MODEL_EXECUTION"}
    elif args.action == "run":
        result = run(args.root, args.out, args.phase, allow_full=args.allow_full)
    else:
        from apexpinn.cloud.runtime import require_kaggle_environment

        require_kaggle_environment()
        if os.environ.get("APEXPINN_DIAGNOSTIC_CHILD") != "1":
            raise RuntimeError("Use the bounded run controller, not a standalone worker")
        import jax

        jax.config.update("jax_enable_x64", True)
        from apexpinn.cloud.artifacts import write_json
        from apexpinn.eval.checkpoint_diagnostics import bind_output, diagnose
        from apexpinn.eval.checkpoint_replay import FrozenM1

        context = verify_workspace(args.root)
        bind_output(context["binding"], args.out)
        write_json(
            args.out / "trace_audit.json",
            {"binding": context["binding"], "checkpoints": context["trace_audit"]},
        )
        backend = FrozenM1(args.root, context)
        result = diagnose(
            context, backend, args.out, args.phase, verify_inputs=lambda: verify_workspace(args.root)
        )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    if args.action == "run" and result["process"]["status"] in (
        "FAILED_PARTIAL",
        "TIMEOUT_PARTIAL",
        "INTERRUPTED_PARTIAL",
        "LOG_CAPTURE_FAILED",
        "START_FAILED",
    ):
        raise SystemExit(75 if result["process"]["status"] == "TIMEOUT_PARTIAL" else 1)


if __name__ == "__main__":
    main()
