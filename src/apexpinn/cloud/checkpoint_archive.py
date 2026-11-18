"""Linear manifest construction and one-pass ZIP output for saved, quiescent run folders."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.transfer import PRIVATE_EXPORT_DOCS, safe_name


def pack_snapshot(root: Path, output: Path) -> dict:
    """Write local ZIP_STORED checkpoints, hashing bytes as written and reporting file progress."""
    root, output = root.resolve(), output.resolve()
    if output.is_relative_to(root):
        raise ValueError("export must be outside the saved run")
    if output.exists():
        raise FileExistsError(output)
    paths = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
        and not p.name.endswith((".tmp", ".pending"))
        and p.name != "bundle_manifest.json"
    )
    if not paths or sum(p.stat().st_size for p in paths) > 8 * (1 << 30):
        raise ValueError("empty state or state over eight GiB; preserve raw files for review")
    files, seen = {}, set()
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting {len(paths)} saved files to {output}", flush=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for index, path in enumerate(paths, 1):
            name = safe_name(path.relative_to(root).as_posix())
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("snapshot contains a symlink or escaped file")
            if name.casefold() in seen or path.name.casefold() in PRIVATE_EXPORT_DOCS:
                raise ValueError("snapshot contains a duplicate or private document")
            seen.add(name.casefold())
            before = path.stat()
            sha, size = hashlib.sha256(), 0
            with path.open("rb") as source, archive.open(name, "w", force_zip64=True) as target:
                for chunk in iter(lambda: source.read(1 << 20), b""):
                    target.write(chunk)
                    sha.update(chunk)
                    size += len(chunk)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (
                after.st_size,
                after.st_mtime_ns,
            ) or size != before.st_size:
                raise ValueError("saved state changed during export; stop writers and export again")
            files[name] = {"sha256": sha.hexdigest(), "bytes": size}
            if index % 250 == 0 or index == len(paths):
                print(f"Exported {index}/{len(paths)} files", flush=True)
        manifest = {"schema": "apexpinn.cloud_bundle/v1", "kind": "results", "files": files}
        archive.writestr("bundle_manifest.json", json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    write_json(output.with_suffix(output.suffix + ".receipt.json"), {"sha256": digest(output), **manifest})
    return manifest
