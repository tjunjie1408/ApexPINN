"""Descriptive mixed-platform F1 pilot review from saved forecasts, without model execution."""

from __future__ import annotations

import ast
import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.cloud.transfer import safe_name
from apexpinn.eval.circuit_validation_report import summarize

MODELS = ("M1", "B1", "B3")


def analyze_records(records: list[dict]) -> dict:
    """Compare absolute errors and error ratios on matched forecast keys."""
    metrics = summarize(records, models=MODELS)
    if metrics["folds"] != ["F1"] or metrics["phi"] != 0.06:
        raise ValueError("this review is restricted to the F1/mid pilot")
    if {r["horizon"] for r in records} != {1, 3, 5, 10}:
        raise ValueError("the pilot requires all four declared horizons")
    groups = defaultdict(list)
    for row in records:
        groups[row["model"], row["conditions"]["h2_role"], row["horizon"], row["event_id"]].append(row)
    strata = []
    for (model, role, horizon, event), rows in sorted(groups.items()):
        error = np.asarray([r["y_pred"] - r["y_true"] for r in rows])
        strata.append(
            {
                "model": model,
                "role": role,
                "horizon": horizon,
                "event_id": event,
                "n": len(rows),
                "rmse_s": float(np.sqrt(np.mean(error**2))),
                "mae_s": float(np.mean(abs(error))),
                "bias_s": float(np.mean(error)),
                "absolute_error_quantiles_50_90_99_s": np.quantile(abs(error), [0.5, 0.9, 0.99]).tolist(),
            }
        )
    h5 = {r["model"]: r for r in metrics["ratios"] if r["horizon"] == 5 and r["fold"] == "F1"}
    ratios = {
        model: h5["M1"]["role_scores"]["ood"]["rmse_s"] / h5[model]["role_scores"]["ood"]["rmse_s"]
        for model in ("B1", "B3")
    }
    return {
        "metrics": metrics,
        "event_diagnostics": strata,
        "h5_M1_OOD_RMSE_over_baseline": ratios,
        "interpretation": {
            "evidence": "Inferred from the saved matched forecasts",
            "absolute_h5_error_worse_than_both_baselines": all(v > 1 for v in ratios.values()),
            "ratio_warning": (
                "A low OOD/ID ratio can result from high ID error; it does not establish accuracy."
            ),
            "hypothesis": "One descriptive F1 pilot cannot establish the full H2 hypothesis.",
            "root_cause": "Not established; saved-output diagnostics do not identify a training defect.",
        },
    }


def _rows(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.splitlines() if line]


def _validate_rows(rows: list[dict], job: dict, role: str) -> None:
    if len(rows) != job["role_counts"][role]:
        raise ValueError("role count differs from saved job")
    for row in rows:
        if (
            row["model"] != job["model"]
            or row["fold"] != job["fold"]
            or row["conditions"]["h2_role"] != role
            or row["instrument"]["model_hash"] != job["ensemble_sha256"]
            or row["instrument"]["h2_partition_sha256"] != job["partition_sha256"]
        ):
            raise ValueError("forecast identity differs from saved job")


def _function(source: bytes, name: str) -> str:
    tree = ast.parse(source)
    return ast.dump(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name))


def build_review(
    archive: Path, receipt: Path, summary: Path, colab: Path, parent_input: Path, output: Path
) -> dict:
    """Verify complete M1 ZIP plus hash-bound baseline forecast evidence; preserve distinct identities."""
    if output.exists():
        raise FileExistsError(output)
    transport = json.loads(summary.read_text())
    detached = json.loads(receipt.read_text())
    sha = digest(archive)
    if (
        sha != transport["sha256"]
        or sha != detached["sha256"]
        or archive.stat().st_size != transport["bytes"]
    ):
        raise ValueError("archive transport receipts differ")
    records, source_files = [], {str(p): digest(p) for p in (archive, receipt, summary, parent_input)}
    parent_declaration = json.loads((colab / "declaration.json").read_text())
    source_files[str(colab / "declaration.json")] = digest(colab / "declaration.json")
    with zipfile.ZipFile(archive) as zipped, zipfile.ZipFile(parent_input) as original:
        manifest = json.loads(zipped.read("bundle_manifest.json"))
        if manifest.get("schema") != "apexpinn.cloud_bundle/v1" or manifest.get("kind") != "results":
            raise ValueError("not a result archive")
        if detached != {"sha256": sha, **manifest}:
            raise ValueError("detached and embedded manifests differ")
        names = zipped.namelist()
        if len(names) != len(set(n.casefold() for n in names)) or set(names) != {
            *manifest["files"],
            "bundle_manifest.json",
        }:
            raise ValueError("unexpected or duplicate archive member")
        for name, item in manifest["files"].items():
            safe_name(name)
            data = zipped.read(name)
            if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError("archive payload changed")
        declaration = json.loads(zipped.read("run/declaration.json"))
        job = json.loads(zipped.read("run/jobs/M1_F1_mid/job.json"))
        if job["run_identity"] != declaration["identity"] or job["model"] != "M1" or job["fold"] != "F1":
            raise ValueError("M1 job identity differs")
        if len(job["trials"]) != 20 or len(job["scale_fits"]) != 5 or len(job["final_fits"]) != 5:
            raise ValueError("M1 fit budget is incomplete")
        for name, expected in job["files"].items():
            if manifest["files"]["run/jobs/M1_F1_mid/" + safe_name(name)]["sha256"] != expected:
                raise ValueError("M1 completed-job payload differs")
        if len({r["fit"]["model_sha256"] for r in job["final_fits"]}) != 5:
            raise ValueError("M1 final members are not distinct")
        for fit in job["final_fits"]:
            name = f"final_fits/member_{fit['member']}/model.eqx"
            if fit["fit"]["status"] != "finished" or job["files"][name] != fit["fit"]["model_sha256"]:
                raise ValueError("M1 final model receipt differs")
        for name, expected in declaration["identity"]["source_sha256"].items():
            if manifest["files"]["run/source/" + name]["sha256"] != expected:
                raise ValueError("M1 source snapshot differs")
        for key in (
            "base_method_sha256",
            "config_sha256",
            "gold_sha256",
            "partition_sha256",
            "G0_sha256",
            "G1_sha256",
            "dependencies_sha256",
            "prerequisites_sha256",
            "versions",
        ):
            if declaration["identity"][key] != parent_declaration["identity"][key]:
                raise ValueError(f"mixed-platform scientific/dependency input differs: {key}")
        if declaration["partition"] != parent_declaration["partition"]:
            raise ValueError("pilot partitions differ")
        parent_seal = json.loads(original.read("data/h2_f1_pilot_declaration/execution_seal.json"))
        for key, expected in parent_seal.items():
            if parent_declaration["identity"][key] != expected:
                raise ValueError("parent Colab declaration differs from its sealed inputs")
        source_changes = []
        for name, expected in parent_declaration["identity"]["source_sha256"].items():
            if declaration["identity"]["source_sha256"].get(name) != expected:
                source_changes.append(name)
        if source_changes != ["src/apexpinn/train/h2_study.py"]:
            raise ValueError("unexpected shared-source change across platforms")
        old_code = original.read("src/apexpinn/train/h2_study.py")
        new_code = zipped.read("run/source/src/apexpinn/train/h2_study.py")
        for name in (
            "bind_execution",
            "_fit_model",
            "_forecaster",
            "_fit_receipt",
            "_trial_score",
            "run_model",
        ):
            if _function(old_code, name) != _function(new_code, name):
                raise ValueError("numerical circuit validation job function changed across platforms")
        for role in ("id", "ood"):
            rows = _rows(zipped.read("run/jobs/M1_F1_mid/" + role + ".jsonl"))
            _validate_rows(rows, job, role)
            records += rows
        job_counts = {"M1": {"trials": len(job["trials"]), "scale_fits": 5, "final_fits": 5}}
        signatures = ("h2_fit_stints_sha256", "h2_normalization_fit_rows_sha256", "h2_normalization")
        fitted = job["final_fits"][0]["fit"]["identity"]
        for model in ("B1", "B3"):
            path = colab / (model + "_job.json")
            baseline = json.loads(path.read_text())
            if baseline["run_identity"] != parent_declaration["identity"] or baseline["model"] != model:
                raise ValueError("baseline job identity differs")
            if len(baseline["trials"]) != 20 or len(baseline["final_fits"]) != 5:
                raise ValueError("baseline budget incomplete")
            for member in baseline["final_fits"]:
                if any(member["fit"]["identity"][k] != fitted[k] for k in signatures):
                    raise ValueError("final training population/normalization differs across models")
            source_files[str(path)] = digest(path)
            for role in ("id", "ood"):
                path = colab / (model + "_" + role + ".jsonl")
                if digest(path) != baseline["files"][role + ".jsonl"]:
                    raise ValueError("baseline forecast checksum differs")
                rows = _rows(path.read_bytes())
                _validate_rows(rows, baseline, role)
                source_files[str(path)] = digest(path)
                records += rows
            job_counts[model] = {"trials": 20, "scale_fits": 0, "final_fits": 5}
        result = {
            "schema": "apexpinn.h2_mixed_platform_pilot_review/v1",
            "evidence": "Observed",
            "status": "VERIFIED_DESCRIPTIVE_F1_COMPARISON",
            "archive_payloads": len(manifest["files"]),
            "job_counts": job_counts,
            "sources_sha256": source_files,
            "platforms": {
                "M1": declaration["identity"]["devices"],
                "B1_B3": parent_declaration["identity"]["devices"],
            },
            "execution_identities": {
                "M1": declaration["identity"]["execution_id"],
                "B1_B3": parent_declaration["identity"]["execution_id"],
            },
            "source_changes": source_changes,
            "baseline_integrity_scope": (
                "Job/declaration/forecast checksums only; full weight/checkpoint import pending."
            ),
            "bootstrap": "NOT RUN",
            "G2": "NOT ESTABLISHED",
            "P2": "USER DECISION PENDING",
            **analyze_records(records),
        }
    output.mkdir(parents=True)
    write_json(output / "review.json", result)
    (output / "review.md").write_text(render(result), encoding="utf-8")
    write_json(
        output / "review.receipt.json",
        {
            "review_sha256": digest(output / "review.json"),
            "markdown_sha256": digest(output / "review.md"),
            "builder_sha256": digest(Path(__file__)),
            "review_identity": identity(result),
        },
    )
    return result


def render(result: dict) -> str:
    lines = [
        "# H2 F1 pilot: saved M1/B1/B3 comparison",
        "",
        "Generated by apexpinn.eval.circuit_pilot_review; do not edit by hand.",
        "",
        "Observed source: adjacent review.json, with source hashes and a detached review receipt.",
        "M1 ran on Kaggle T4; B1/B3 ran on Colab L4. Preserve their separate execution identities.",
        "This is one development pilot, not full H2/G2 acceptance. P2 remains the user's decision.",
        "",
        "| Model | Horizon | ID N | OOD N | ID RMSE (s) | OOD RMSE (s) | OOD/ID ratio |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["metrics"]["ratios"]:
        if row["fold"] != "F1":
            continue
        a, b = row["role_scores"]["id"], row["role_scores"]["ood"]
        lines.append(
            f"| {row['model']} | {row['horizon']} | {a['n']} | {b['n']} | "
            f"{a['rmse_s']:.6f} | {b['rmse_s']:.6f} | {row['ratio']:.6f} |"
        )
    lines += [
        "",
        "Inferred interpretation:",
        "",
        result["interpretation"]["ratio_warning"],
        "The primary-horizon absolute-error comparison is retained alongside the ratio contrasts.",
        "A numerically smaller ratio is not sufficient to recommend M1 for deployment.",
        "",
        "Baseline integrity scope: " + result["baseline_integrity_scope"],
        "Bootstrap confidence intervals: NOT RUN. No refit, inference or threshold change.",
        "Next: inspect saved M1 bias/event/compound behavior before declaring any further GPU experiment.",
    ]
    return "\n".join(lines) + "\n"
