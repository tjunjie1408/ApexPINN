"""Prepare or remotely replay the saved clean F3 anchor-calibration experiment."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declaration", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="archive-only local packaging; no model execution")
    for name in ("parent-archive", "parent-receipt", "input-archive", "input-receipt", "out"):
        preparation.add_argument("--" + name, type=Path, required=True)
    commands.add_parser("plan", help="inspect the sealed method without models or GPU")
    for name in ("preflight", "run", "report"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name == "run":
            command.add_argument("--max-new-origins", type=int)
    args = parser.parse_args(argv)
    if args.command == "run" and args.max_new_origins is not None and args.max_new_origins < 1:
        parser.error("--max-new-origins must be positive")
    root = Path(__file__).resolve().parents[1]
    from apexpinn.cloud.anchor_calibration_handoff import (
        DECLARATION,
        INPUTS,
        LOCAL_DECLARATION,
        METHOD,
        prepare,
        read_declaration,
        verify_workspace,
    )

    snapshot = args.declaration or root / DECLARATION
    if args.declaration is None and not snapshot.exists():
        snapshot = root / LOCAL_DECLARATION
    method, inventory = read_declaration(snapshot, root / METHOD)
    if args.command == "prepare":
        print(
            json.dumps(
                prepare(
                    args.parent_archive,
                    args.parent_receipt,
                    args.input_archive,
                    args.input_receipt,
                    snapshot,
                    args.out,
                    root=root,
                ),
                indent=2,
            )
        )
        return 0
    if args.command == "plan":
        print(
            json.dumps(
                {
                    "method": method,
                    "source_populations": inventory["roles"],
                    "execution": "NOT RUN",
                    "new_model_fits": 0,
                    "runtime_cost": "Unknown until user-launched bounded preflight",
                },
                indent=2,
            )
        )
        return 0
    from apexpinn.eval.anchor_calibration import render_report

    output = args.out.resolve()
    if args.command == "report":
        print(json.dumps(render_report(output), indent=2))
        return 0
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("outputs must be separate from the immutable workspace")
    manifest = verify_workspace(root)
    from apexpinn.eval.anchor_calibration_remote import CleanAnchorSource

    started = time.perf_counter()
    source = CleanAnchorSource(root / INPUTS, method, inventory)
    from apexpinn.cloud.artifacts import identity, write_json
    from apexpinn.eval.anchor_calibration import run_experiment

    setup_elapsed = time.perf_counter() - started
    binding = {
        "method": method,
        "inputs_manifest_sha256": identity(manifest),
        "runtime": source.runtime,
        "keys_sha256": identity(source.cases),
    }
    try:
        result = run_experiment(
            source,
            output,
            binding,
            preflight=args.command == "preflight",
            max_new=getattr(args, "max_new_origins", None),
        )
        source.verify_immutable()
        verify_workspace(root)
    except BaseException as exc:
        declaration = output / "declaration.json"
        if declaration.exists() and json.loads(declaration.read_text())["sha256"] == identity(binding):
            failure = {
                "binding": identity(binding),
                "phase": args.command,
                "error": f"{type(exc).__name__}: {exc}",
                "at": datetime.now(UTC).isoformat(),
                "status": "FAILED_ATTEMPT_CHECKPOINTS_PRESERVED",
            }
            if (output / "progress.json").exists():
                failure["last_progress"] = json.loads((output / "progress.json").read_text())
            write_json(output / "failures" / (uuid.uuid4().hex + ".json"), failure)
            write_json(output / "progress.json", failure)
        raise
    print(
        json.dumps(
            {
                **result,
                "setup_elapsed_s_this_invocation": setup_elapsed,
                "command_elapsed_s_this_invocation": time.perf_counter() - started,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
