"""Build and verify the zero-fit R2 (T14) 30-member frozen predictor bundle."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from apexpinn.models.r2_freeze import (  # noqa: E402
    DEFAULT_GOLD_MID_ROOT,
    DEFAULT_R2_BUNDLE_DIR,
    build_r2_frozen_bundle,
)
from apexpinn.sim.c6_policy import DEFAULT_HOLD_R2_POLICY_PATH  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=DEFAULT_R2_BUNDLE_DIR)
    parser.add_argument("--policy", type=Path, default=DEFAULT_HOLD_R2_POLICY_PATH)
    parser.add_argument("--gold-root", type=Path, default=DEFAULT_GOLD_MID_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    receipt = build_r2_frozen_bundle(
        repo_root=args.repo_root.resolve(),
        out_dir=args.out,
        policy_path=args.policy,
        gold_root=args.gold_root,
        overwrite=args.overwrite,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
