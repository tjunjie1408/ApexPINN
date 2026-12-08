"""Package the 10 non-Git aggregate summary JSONs into an LF-normalized Zenodo companion ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import uuid
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from apexpinn.cloud.artifacts import digest
from apexpinn.eval.paper_artifacts import (
    DEFAULT_MANIFEST_PATH,
    INPUT_RELATIVE_PATHS,
    load_release_manifest,
    validate_release_candidate_paths,
)

SUMMARY_RELATIVE_PATHS: dict[str, Path] = {
    key: rel
    for key, rel in INPUT_RELATIVE_PATHS.items()
    if key not in ("derived_numbers", "release_manifest")
}

FORBIDDEN_RAW_TOKENS = (
    "LapTime",
    "Sector1Time",
    "Sector2Time",
    "Sector3Time",
    "SpeedI1",
    "SpeedI2",
    "SpeedFL",
    "SpeedST",
    "TrackStatus",
    "DriverNumber",
    "PitInTime",
    "PitOutTime",
    "driver_id",
    "stint_id",
)

WORKSTATION_USER_PATH_RE = re.compile(r"(C:\\+Users\\|Users\\|Lenovo|/Users/|/home/)", re.IGNORECASE)

LAP_ROW_KEYS = frozenset(
    {
        "historical_rows",
        "obs_lap_time_s",
        "proxy_y",
        "obs_pit_in_s",
        "obs_pit_out_s",
        "obs_track_status",
        "obs_is_accurate",
    }
)

_FIXED_ZIP_TIME = (2026, 12, 8, 0, 0, 0)


def _find_key_paths(obj: Any, target_keys: frozenset[str], prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_str = str(k)
            path = f"{prefix}.{key_str}" if prefix else key_str
            if key_str in target_keys:
                hits.append(path)
            hits.extend(_find_key_paths(v, target_keys, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_key_paths(item, target_keys, f"{prefix}[{idx}]"))
    return hits


def validate_summary_payload(key: str, raw_text: str, payload: Any) -> None:
    """Reject raw F1 columns, workstation user paths, and unapproved lap-row dumps."""
    for token in FORBIDDEN_RAW_TOKENS:
        if token in raw_text:
            raise ValueError(f"{key}: forbidden raw F1 token {token!r} found in summary JSON")
    user_match = WORKSTATION_USER_PATH_RE.search(raw_text)
    if user_match is not None:
        raise ValueError(f"{key}: personal workstation path segment {user_match.group(0)!r} found")

    if key != "g1_review":
        lap_hits = _find_key_paths(payload, LAP_ROW_KEYS)
        if lap_hits:
            raise ValueError(f"{key}: disallowed lap-row keys outside g1_review: {lap_hits[:5]}")
        return

    if not isinstance(payload, Mapping):
        raise ValueError("g1_review: expected top-level JSON mapping")
    diag = payload.get("posthoc_source_flag_diagnostic")
    if diag is not None:
        if not isinstance(diag, Mapping):
            raise ValueError("g1_review: posthoc_source_flag_diagnostic must be a mapping")
        cases = diag.get("cases", [])
        if not isinstance(cases, list) or len(cases) > 2:
            raise ValueError("g1_review: expected at most 2 slow-lap posthoc diagnostic cases")
        total_rows = sum(len(case.get("historical_rows", [])) for case in cases if isinstance(case, Mapping))
        if total_rows > 8:
            raise ValueError(
                f"g1_review: posthoc_source_flag_diagnostic exceeds 8 historical rows ({total_rows})"
            )

    lap_hits = _find_key_paths(payload, LAP_ROW_KEYS)
    unexpected = [p for p in lap_hits if not p.startswith("posthoc_source_flag_diagnostic.cases[")]
    if unexpected:
        raise ValueError(f"g1_review: disallowed lap-row keys outside slow-lap diagnostic: {unexpected[:5]}")


def _write_text_lf_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _write_zip_entry(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    zi = zipfile.ZipInfo(filename=arcname, date_time=_FIXED_ZIP_TIME)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.create_system = 3
    zi.external_attr = 0o644 << 16
    zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED)


def _render_readme_summaries(release_version: str) -> str:
    return (
        f"# ApexPINN v{release_version} Companion Aggregate Summary Bundle\n\n"
        "This archive packages the 10 approved, LF-normalized aggregate JSON summaries cited by the\n"
        "ApexPINN manuscript (`paper/generated/provenance.json` and `paper/figures/sources.json`),\n"
        "enabling zero-fit macro, table, and figure regeneration from a clean source checkout without\n"
        "redistributing raw FastF1 timing or telemetry feeds.\n\n"
        "## Scope and Disclosure\n\n"
        "- Zero raw FastF1 lap tables (`bronze`, `silver`, `gold_*`, `holdout_*`) or telemetry columns\n"
        "  are included.\n"
        "- Frozen `experiments/g1_real_20261103/review.json` retains the two four-lap slow-outlier\n"
        "  diagnostic examples (`2023_mexico_city:55:3` and `2023_interlagos:1:3`, 8 rows total inside\n"
        "  `posthoc_source_flag_diagnostic.cases`) already published in `reports/eval_baselines.md`.\n"
        "- All 10 JSONs use canonical Unix LF line endings so SHA-256 checksums match `provenance.json`\n"
        "  and `sources.json` across Linux, macOS, and Windows.\n\n"
        "## Verify and Regenerate\n\n"
        "Unpack this archive at the root of an ApexPINN v"
        f"{release_version} source tree and run:\n\n"
        "```bash\n"
        "sha256sum -c SHA256SUMS.txt\n"
        "uv sync --frozen\n"
        "uv run python scripts/export_paper_artifacts.py\n"
        "uv run python scripts/make_paper_figures.py\n"
        "```\n"
    )


def pack_paper_summaries(
    repo_root: Path,
    out_zip: Path,
    *,
    provenance_path: Path | None = None,
    release_version: str = "1.0.0",
) -> dict[str, Any]:
    """Verify, LF-normalize in memory, and package the 10 companion summary JSONs into a ZIP."""
    resolved_root = repo_root.resolve()
    resolved_zip = out_zip.resolve()
    manifest = load_release_manifest(resolved_root / DEFAULT_MANIFEST_PATH)

    rel_list = [rel.as_posix() for rel in SUMMARY_RELATIVE_PATHS.values()]
    violations = validate_release_candidate_paths(rel_list, manifest, target="huggingface_dataset")
    if violations:
        raise ValueError("summary bundle allowlist check failed: " + "; ".join(violations))

    prov_sources: dict[str, Any] = {}
    if provenance_path is not None:
        resolved_prov = provenance_path.resolve()
        if not resolved_prov.is_file():
            raise FileNotFoundError(f"missing provenance manifest: {resolved_prov}")
        prov_data = json.loads(resolved_prov.read_text(encoding="utf-8"))
        prov_sources = dict(prov_data.get("sources") or {})

    staged_entries: list[tuple[str, str, bytes, str]] = []
    for key, rel in sorted(SUMMARY_RELATIVE_PATHS.items(), key=lambda kv: kv[1].as_posix()):
        src_path = resolved_root / rel
        if not src_path.is_file():
            raise FileNotFoundError(f"missing summary JSON for {key}: {src_path}")
        raw_bytes = src_path.read_bytes()
        raw_text = raw_bytes.decode("utf-8")
        payload = json.loads(raw_text)
        validate_summary_payload(key, raw_text, payload)

        lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
        lf_sha = hashlib.sha256(lf_bytes).hexdigest()
        if prov_sources:
            expected_entry = prov_sources.get(key)
            if not isinstance(expected_entry, Mapping) or expected_entry.get("sha256") != lf_sha:
                raise ValueError(
                    f"{key}: LF SHA-256 {lf_sha} mismatches provenance.json entry {expected_entry!r}"
                )
        staged_entries.append((key, rel.as_posix(), lf_bytes, lf_sha))

    sha_lines = "".join(f"{sha}  {arc}\n" for _, arc, _, sha in staged_entries)
    bundle_manifest: dict[str, Any] = {
        "schema": "apexpinn.paper_summaries_bundle/v1",
        "release_version": str(release_version),
        "license": str(manifest["license"]),
        "line_endings": "lf",
        "file_count": len(staged_entries),
        "files": {
            arc: {"key": key, "bytes": len(data), "sha256": sha} for key, arc, data, sha in staged_entries
        },
    }
    manifest_bytes = (json.dumps(bundle_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    readme_bytes = _render_readme_summaries(release_version).encode("utf-8")

    resolved_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = resolved_zip.with_name(f"{resolved_zip.name}.{uuid.uuid4().hex}.tmp")
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for _, arc, data, _ in staged_entries:
            _write_zip_entry(zf, arc, data)
        _write_zip_entry(zf, "SHA256SUMS.txt", sha_lines.encode("utf-8"))
        _write_zip_entry(zf, "MANIFEST.json", manifest_bytes)
        _write_zip_entry(zf, "README_SUMMARIES.md", readme_bytes)
    os.replace(tmp_zip, resolved_zip)

    zip_sha = digest(resolved_zip)
    sidecar_path = resolved_zip.with_suffix(".sha256.txt")
    _write_text_lf_atomic(sidecar_path, f"{zip_sha}  {resolved_zip.name}\n")

    return {
        "schema": "apexpinn.paper_summaries_receipt/v1",
        "release_version": str(release_version),
        "zip_path": str(resolved_zip),
        "zip_bytes": resolved_zip.stat().st_size,
        "zip_sha256": zip_sha,
        "sidecar_path": str(sidecar_path),
        "provenance_verified": bool(prov_sources),
        "file_count": len(staged_entries),
        "files": bundle_manifest["files"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/release_bundles/apexpinn_v1.0.0_paper_summaries.zip"),
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=Path("paper/generated/provenance.json"),
    )
    parser.add_argument("--release-version", type=str, default="1.0.0")
    parser.add_argument("--skip-provenance-check", action="store_true")
    args = parser.parse_args()
    prov = None if args.skip_provenance_check else args.provenance
    receipt = pack_paper_summaries(
        args.repo,
        args.out,
        provenance_path=prov,
        release_version=args.release_version,
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
