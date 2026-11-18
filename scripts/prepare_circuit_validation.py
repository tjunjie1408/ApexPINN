"""Package a circuit-validation notebook and its inputs for remote execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("preview", "pilot"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.scope == "pilot":
        from apexpinn.cloud.circuit_pilot_handoff import prepare
    else:
        from apexpinn.cloud.circuit_validation_handoff import prepare

    print(json.dumps(prepare(args.root, args.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
