"""Prepare or execute the sealed four-fold, fixed-weight anchor comparison on hosted Colab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declaration", type=Path, help="sealed declaration directory")
    parser.add_argument("--method-version", choices=("v1", "v2"), default="v1")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="archive-only local preparation; no model execution")
    for name in ("sources", "review", "out"):
        prepare.add_argument("--" + name, type=Path, required=True)
    commands.add_parser("plan", help="display declaration and delivered source readiness without models")
    for name in ("preflight", "run", "report"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name == "run":
            command.add_argument(
                "--max-new-origins", type=int, help="cooperative pause budget, not a population filter"
            )
    args = parser.parse_args(argv)
    if args.command == "run" and args.max_new_origins is not None and args.max_new_origins < 1:
        parser.error("--max-new-origins must be positive")
    root = Path(__file__).resolve().parents[1]
    from apexpinn.eval.quality_anchor_extension import DECLARATION_INPUT, read_declaration

    snapshot = args.declaration or root / DECLARATION_INPUT
    if args.declaration is None and not snapshot.exists():
        snapshot = root / f"data/method_declarations/quality_anchor_extension_{args.method_version}_20261113"
    method, inventory = read_declaration(
        snapshot, root / f"configs/quality_anchor_extension_{args.method_version}.yaml"
    )
    if args.command == "prepare":
        from apexpinn.cloud.quality_handoff import prepare_extension

        print(
            json.dumps(
                prepare_extension(
                    args.sources,
                    args.review,
                    args.out,
                    root=root,
                    snapshot=snapshot,
                    method_version=args.method_version,
                ),
                indent=2,
            )
        )
        return 0
    from apexpinn.cloud.quality_handoff import INPUTS, verify_workspace
    from apexpinn.eval.quality_anchor_extension import source_readiness

    inputs = root / INPUTS
    readiness = (
        source_readiness(inputs, method) if inputs.exists() else {"status": "INPUT_BUNDLE_NOT_PREPARED"}
    )
    if args.command == "plan":
        print(
            json.dumps(
                {
                    "declared_method": method,
                    "operational_readiness": readiness,
                    "inference": "NOT RUN",
                    "runtime_estimate": "Unknown",
                },
                indent=2,
            )
        )
        return 0
    from apexpinn.eval.quality_anchor import render_report

    if args.command == "report":
        run_declaration = json.loads((args.out / "declaration.json").read_text())
        if run_declaration["binding"]["method"] != method:
            raise ValueError("report method differs from selected version")
        print(render_report(args.out))
        return 0
    manifest = verify_workspace(root)
    if readiness["status"] != "READY_FOR_REMOTE_PREFLIGHT":
        raise ValueError(f"Declared B0 restoration is blocked before model loading: {readiness}")
    from apexpinn.eval.quality_anchor_remote import require_runtime

    runtime = require_runtime()
    from apexpinn.cloud.artifacts import write_json
    from apexpinn.eval.quality_anchor import evaluate, run_cases
    from apexpinn.eval.quality_anchor_extension import ExtensionShapes, run_preflight

    output = args.out.resolve()
    if output.is_relative_to(inputs.resolve()) or inputs.resolve().is_relative_to(output):
        raise ValueError("outputs must be separate from immutable inputs")
    provider = ExtensionShapes(inputs, output, method, inventory)
    counts = {fold: sum(c["M2"]["fold"] == fold for c in provider.cases) for fold in method["folds"]}
    if counts != method["expected_origins"]:
        raise ValueError("extension population differs from declared fold counts")
    binding = provider.binding(manifest, runtime, method)
    if args.command == "preflight":
        print(
            json.dumps(
                run_preflight(provider.cases, provider, output, binding, provider.preflight_keys), indent=2
            )
        )
        return 0
    proof = output / "preflight.json"
    if not proof.is_file():
        raise ValueError("run the declared preflight before full replay")
    # Revalidates all durable caches and the eight source-bound controls without new inference.
    run_preflight(provider.cases, provider, output, binding, provider.preflight_keys)
    result = run_cases(provider.cases, provider, output, binding, max_new=args.max_new_origins)
    if result["status"] == "PARTIAL":
        print("PARTIAL: same inputs/output resume; no alternative scores")
        return 0
    stage = "EVALUATING"
    try:
        write_json(output / "progress.json", {**result, "status": stage})
        evaluate(output, n_resamples=method["bootstrap"]["n_resamples"])
        stage = "RENDERING"
        write_json(output / "progress.json", {**result, "status": stage})
        render_report(output)
    except BaseException as exc:
        write_json(
            output / "progress.json",
            {**result, "status": stage + "_FAILED", "error_type": type(exc).__name__, "error": str(exc)},
        )
        raise
    print(f"COMPLETE_EXPLORATORY extension F1/F3/F4/F6: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
