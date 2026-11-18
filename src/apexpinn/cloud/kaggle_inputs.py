"""Standard-library bootstrap for intact or automatically extracted Kaggle inputs."""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


def stage_inputs(
    search_root: Path,
    workspace: Path,
    *,
    archive_name: str,
    archive_sha256: str,
    manifest_sha256: str,
    kind: str,
) -> Path:
    """Verify pinned bytes before importing any dataset code; never modify an existing workspace."""

    def sha(path):
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    archives = sorted(search_root.rglob(archive_name))
    if len(archives) > 1:
        raise ValueError(f"Multiple input ZIPs found; detach duplicates: {archives}")
    archive = archives[0] if archives else None
    extracted = None
    if archive is not None:
        if sha(archive) != archive_sha256:
            raise ValueError("input archive SHA-256 mismatch")
        with zipfile.ZipFile(archive) as zipped:
            raw = zipped.read("bundle_manifest.json")
    else:
        manifests = sorted(search_root.rglob("bundle_manifest.json"))
        matches = [p for p in manifests if p.is_file() and sha(p) == manifest_sha256]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one verified extracted input, found {len(matches)}. "
                f"Attach the matching private dataset. Manifest candidates: {manifests[:10]}"
            )
        extracted = matches[0].parent
        raw = matches[0].read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("input manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    if manifest.get("schema") != "apexpinn.cloud_bundle/v1" or manifest.get("kind") != kind:
        raise ValueError("input schema/kind mismatch")
    files = manifest["files"]
    if not files or sum(item["bytes"] for item in files.values()) > 64 * (1 << 30):
        raise ValueError("empty or oversized input manifest")
    seen = set()
    for name in files:
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or str(path) != name
            or any(c in name for c in ("\\", ":", "\x00"))
            or name.casefold() in seen
        ):
            raise ValueError("unsafe or duplicate input path")
        seen.add(name.casefold())
    if archive is not None:
        with zipfile.ZipFile(archive) as zipped:
            infos = zipped.infolist()
            if len(infos) != len(files) + 1 or {i.filename for i in infos} != {
                *files,
                "bundle_manifest.json",
            }:
                raise ValueError("unmanifested or duplicate ZIP entry")
            if any(stat.S_ISLNK(i.external_attr >> 16) or i.is_dir() for i in infos):
                raise ValueError("ZIP links or directories are unsupported")

    def verify(folder):
        for name, item in files.items():
            source = folder / name
            if (
                source.is_symlink()
                or not source.resolve().is_relative_to(folder.resolve())
                or not source.is_file()
                or source.stat().st_size != item["bytes"]
                or sha(source) != item["sha256"]
            ):
                raise ValueError(f"input payload changed or missing: {name}")
        for prefix in ("src", "scripts"):
            actual = {p.relative_to(folder).as_posix() for p in (folder / prefix).rglob("*.py")}
            expected = {n for n in files if n.startswith(prefix + "/") and n.endswith(".py")}
            if actual != expected:
                raise ValueError("unexpected Python source in input")

    if workspace.exists():
        if (workspace / "bundle_manifest.json").read_bytes() != raw:
            raise ValueError("existing workspace manifest differs; preserve it and use a new runtime")
        verify(workspace)
        return workspace
    if extracted is not None:
        verify(extracted)
    workspace.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workspace.parent) as temporary:
        staging = Path(temporary) / "verified"
        staging.mkdir()
        if archive is not None:
            with zipfile.ZipFile(archive) as zipped:
                for name in files:
                    destination = staging / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with zipped.open(name) as source, destination.open("xb") as target:
                        shutil.copyfileobj(source, target)
        else:
            for name in files:
                destination = staging / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(extracted / name, destination)
        (staging / "bundle_manifest.json").write_bytes(raw)
        verify(staging)
        staging.rename(workspace)
    print(f"Verified {'ZIP' if archive else 'extracted'} input: {len(files)} payloads -> {workspace}")
    return workspace
