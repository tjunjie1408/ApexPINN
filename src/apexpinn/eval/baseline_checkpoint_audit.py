"""Audit saved baseline artifacts without loading model parameters."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Callable
from pathlib import Path

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.cloud.transfer import safe_name


def is_core(name: str) -> bool:
    return "forecast_cache" not in Path(name).parts


def verify_job(job: dict, read: Callable[[str], bytes], *, full_caches: bool) -> dict:
    """Read exact serialized bytes; native save/load and restart parity are separate claims."""
    model = job.get("model")
    if job.get("schema") != "apexpinn.h2_job/v1" or model not in ("B1", "B3") or job["fold"] != "F1":
        raise ValueError("expected a saved F1 baseline job")
    trials = job["trials"]
    if sorted(t["identity"]["trial"] for t in trials) != list(range(20)):
        raise ValueError("twenty unique declared trial slots required")
    if any(t["status"] != "finished" for t in trials) or len(job["final_fits"]) != 5:
        raise ValueError("this completion audit requires twenty finished trials and five final fits")
    selected = {n: sha for n, sha in job["files"].items() if full_caches or is_core(n)}
    for index, (name, expected) in enumerate(selected.items(), 1):
        safe_name(name)
        if hashlib.sha256(read(name)).hexdigest() != expected:
            raise ValueError(f"job payload checksum differs: {name}")
        if index % 5000 == 0:
            print(f"Verified {index}/{len(selected)} job files", flush=True)
    summaries, generations = [], 0
    for prefix in ("trial_fits", "final_fits"):
        count = 20 if prefix == "trial_fits" else 5
        for index in range(count):
            tag = f"trial_{index:02d}" if prefix == "trial_fits" else f"member_{index}"
            folder = f"{prefix}/{tag}"
            fit_name = folder + "/fit.json"
            fit = json.loads(read(fit_name))
            filename = folder + ("/model.txt" if model == "B1" else "/model.eqx")
            if fit["status"] != "finished" or job["files"].get(filename) != fit["model_sha256"]:
                raise ValueError("fit/model manifest binding differs")
            if hashlib.sha256(read(fit_name)).hexdigest() != job["files"][fit_name]:
                raise ValueError("fit record differs")
            if prefix == "trial_fits":
                if trials[index]["fit_sha256"] != job["files"][fit_name]:
                    raise ValueError("trial ledger/fit binding differs")
            elif fit != job["final_fits"][index]["fit"]:
                raise ValueError("final-member fit differs from completed job")
            if any(fit["identity"].get(k) != v for k, v in job["run_identity"].items()):
                raise ValueError("fit execution identity differs from job")
            row = {"folder": folder, "model_sha256": fit["model_sha256"]}
            if model == "B1":
                if fit["trace"].get("native_model_state_roundtrip") != "PASS":
                    raise ValueError("missing recorded B1 native persistence check")
                row["native_roundtrip"] = "Recorded remotely PASS; not rerun locally"
            else:
                marker = json.loads(read(folder + "/checkpoints/latest.json"))["generation"]
                safe_name(marker)
                if len(Path(marker).parts) != 1:
                    raise ValueError("unsafe checkpoint pointer")
                checkpoint_names = sorted(
                    n
                    for n in selected
                    if n.startswith(folder + "/checkpoints/") and n.endswith("/state.json")
                )
                steps = []
                for name in checkpoint_names:
                    state = json.loads(read(name))
                    binary = name[: -len("state.json")] + "state.eqx"
                    if state["identity"] != fit["identity"] or selected.get(binary) != state["state_sha256"]:
                        raise ValueError("checkpoint identity/state binding differs")
                    steps.append(state["step"])
                latest = json.loads(read(folder + "/checkpoints/" + marker + "/state.json"))
                expected_latest = folder + "/checkpoints/" + marker + "/state.json"
                if (
                    expected_latest not in checkpoint_names
                    or not steps
                    or latest["step"] != max(steps)
                    or latest["step"] != fit["trace"]["step"]
                    or latest["step"] != 500
                    or fit["trace"].get("checkpoint_leaf_roundtrip") != "PASS"
                ):
                    raise ValueError("latest checkpoint/finished trace differs")
                row.update(checkpoint_generations=len(steps), latest_step=latest["step"])
                generations += len(steps)
            summaries.append(row)
    return {
        "model": model,
        "fold": "F1",
        "verified_job_files": len(selected),
        "total_declared_job_files": len(job["files"]),
        "model_files": len(summaries),
        "checkpoint_generations": generations,
        "fit_records": summaries,
        "scope": "all_job_payloads" if full_caches else "all_non_cache_job_payloads",
        "per_origin_cache_integrity": "VERIFIED" if full_caches else "NOT FULLY IMPORTED",
        "native_model_loading_or_optimizer_replay": "NOT RUN",
        "B1_mid_fit_resume": "Not supported by the declared native baseline wrapper",
        "empirical_resume_parity": "NOT ESTABLISHED by byte verification",
    }


def audit_archive(archive: Path, receipt: Path, expected_job: Path, *, full_caches: bool = True) -> dict:
    detached = json.loads(receipt.read_text())
    sha = digest(archive)
    if sha != detached["sha256"]:
        raise ValueError("archive SHA-256 differs from detached receipt")
    expected = expected_job.read_bytes()
    with zipfile.ZipFile(archive) as zipped:
        manifest = json.loads(zipped.read("bundle_manifest.json"))
        if manifest.get("schema") != "apexpinn.cloud_bundle/v1" or manifest.get("kind") != "results":
            raise ValueError("expected a results bundle")
        if detached != {"sha256": sha, **manifest}:
            raise ValueError("archive manifests differ")
        names = zipped.namelist()
        if len(names) != len(set(n.casefold() for n in names)) or set(names) != {
            *manifest["files"],
            "bundle_manifest.json",
        }:
            raise ValueError("archive contains unexpected or duplicate members")
        for name, item in manifest["files"].items():
            safe_name(name)
            data = zipped.read(name)
            if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError("archive payload checksum differs")
        job = json.loads(expected)
        prefix = "" if "job.json" in names else f"run/jobs/{job['model']}_F1_mid/"
        if zipped.read(prefix + "job.json") != expected:
            raise ValueError("archived job differs from previously reviewed job")
        result = verify_job(job, lambda n: zipped.read(prefix + n), full_caches=full_caches)
        return {
            "schema": "apexpinn.h2_checkpoint_audit/v1",
            "archive_sha256": sha,
            "job_sha256": hashlib.sha256(expected).hexdigest(),
            "archive_payloads": len(manifest["files"]),
            "status": "VERIFIED_COMPLETE_ARCHIVE" if full_caches else "VERIFIED_CORE_ARCHIVE",
            **result,
        }


def audit_directory(root: Path, expected_job: Path, *, full_caches: bool = False) -> dict:
    if (root / "job.json").read_bytes() != expected_job.read_bytes():
        raise ValueError("downloaded job differs from previously reviewed job")

    def read(name):
        path = root / safe_name(name)
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("artifact path escaped its root")
        return path.read_bytes()

    result = verify_job(json.loads(expected_job.read_text()), read, full_caches=full_caches)
    return {
        "schema": "apexpinn.h2_checkpoint_audit/v1",
        "job_sha256": digest(expected_job),
        "status": "VERIFIED_CORE_ARTIFACTS" if not full_caches else "VERIFIED_COMPLETE_JOB",
        **result,
    }


def save(result: dict, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    write_json(output, result)


def consolidate(prior: dict, audits: list[dict]) -> dict:
    """Attach stronger artifact evidence without replacing or recalculating scientific metrics."""
    if prior.get("schema") != "apexpinn.h2_mixed_platform_pilot_review/v1":
        raise ValueError("expected the saved mixed-platform pilot review")
    by_model = {a["model"]: a for a in audits}
    if len(by_model) != len(audits) or set(by_model) != {"B1", "B3"}:
        raise ValueError("one independent audit per baseline is required")
    for model, audit in by_model.items():
        expected = [
            sha
            for path, sha in prior["sources_sha256"].items()
            if path.replace("\\", "/").endswith("/" + model + "_job.json")
        ]
        if len(expected) != 1 or audit.get("job_sha256") != expected[0] or audit["model_files"] != 25:
            raise ValueError("audit is not bound to the previously reviewed baseline job")
        if audit["status"] not in ("VERIFIED_COMPLETE_ARCHIVE", "VERIFIED_CORE_ARCHIVE"):
            raise ValueError("a verified independent archive is required")
        full = audit["scope"] == "all_job_payloads"
        if (
            audit["verified_job_files"] > audit["total_declared_job_files"]
            or (full and audit["verified_job_files"] != audit["total_declared_job_files"])
            or (audit["per_origin_cache_integrity"] == "VERIFIED") != full
        ):
            raise ValueError("audit scope overclaims its verified files")
    return {
        "schema": "apexpinn.h2_checkpoint_review_addendum/v1",
        "evidence": "Observed",
        "status": "BASELINE_MODEL_AND_CHECKPOINT_BYTES_VERIFIED",
        "baseline_audits": by_model,
        "metrics_unchanged": prior["metrics"],
        "bootstrap": "NOT RUN",
        "G2": "NOT ESTABLISHED",
        "P2": "USER DECISION PENDING",
        "native_model_loading_or_optimizer_replay": "NOT RUN",
        "remaining_cache_scope": {
            model: {
                "status": audit["per_origin_cache_integrity"],
                "unverified_declared_files": audit["total_declared_job_files"] - audit["verified_job_files"],
            }
            for model, audit in by_model.items()
        },
    }


def render_addendum(result: dict) -> str:
    lines = [
        "# H2 baseline checkpoint audit",
        "",
        "Generated by apexpinn.eval.baseline_checkpoint_audit.",
        "",
        "Observed source: adjacent review.json and its receipt. Scientific scores remain unchanged.",
        "",
        "| Model | Saved model files | Optimizer generations | Verified job files | Scope |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for model, audit in result["baseline_audits"].items():
        lines.append(
            f"| {model} | {audit['model_files']} | {audit['checkpoint_generations']} | "
            f"{audit['verified_job_files']} | {audit['scope']} |"
        )
    lines += [
        "",
        "B1 has recorded remote native save/load checks. Exact mid-fit continuation is unsupported.",
        (
            "B3 models, optimizer/RNG generations, pointers, fit receipts "
            "and final forecast/audit bytes are verified."
        ),
        "B3 per-origin caches remain on the original Drive run and are excluded from the new core archive.",
        (
            "Native deserialization, optimizer restart and numerical replay "
            "were NOT RUN in this byte-level audit."
        ),
        "No fitting, inference, numerical metric change or production bootstrap was run.",
        "Full H2/G2 and the user's P2 decision remain open.",
    ]
    return "\n".join(lines) + "\n"
