"""Export verified repository experiment numbers into LaTeX macros and tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apexpinn.eval.paper_artifacts import export_paper_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    provenance = export_paper_artifacts(args.repo.resolve(), args.out)
    print(
        json.dumps(
            {
                "schema": provenance["schema"],
                "sources": provenance["sources"],
                "outputs": provenance["outputs"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
