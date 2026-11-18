"""Consolidate hash-bound anchor/calibration evidence without combining study populations."""

from __future__ import annotations

import copy
import json
import math
from collections import Counter
from pathlib import Path

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.cloud.transfer import safe_name


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _check(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f"source checksum mismatch: {path.name}")


def _select(metrics: list[dict], **fields) -> dict:
    matches = [r for r in metrics if all(r.get(k) == v for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f"one unique metric row required: {fields}")
    row = matches[0]
    for name in ("rmse", "mae", "crps", "width_50", "width_90"):
        if not math.isfinite(row[name]) or row[name] < 0:
            raise ValueError("finite nonnegative summary metrics required")
    for name in ("coverage_50", "coverage_90"):
        if not math.isfinite(row[name]) or not 0 <= row[name] <= 1:
            raise ValueError("coverage must be a finite fraction")
    if row["n"] < 1 or row["events"] < 1 or row["stints"] < 1:
        raise ValueError("nonempty population counts required")
    return copy.deepcopy(row)


def load_anchor(folder: Path) -> tuple[dict, dict[str, str]]:
    receipt = _read(folder / "review.receipt.json")
    _check(folder / "review.json", receipt["sha256"])
    rendered = _read(folder / "report.receipt.json")
    if rendered["review_sha256"] != receipt["sha256"]:
        raise ValueError("anchor review/report identities differ")
    _check(folder / "review.md", rendered["report_sha256"])
    review = _read(folder / "review.json")
    if (
        review["schema"] != "apexpinn.anchor_sixfold_review/v1"
        or review["status"] != "COMPLETE_DESCRIPTIVE_REVIEW"
        or review["shared_contract"]["phi"] != 0.06
        or review["shared_contract"]["horizon"] != 5
        or review["shared_contract"]["ensemble_members"] != 5
        or review["shared_contract"]["bootstrap"]["level"] != 0.95
    ):
        raise ValueError("completed mid-phi h5 six-fold anchor review required")
    expected = {
        "pilot": ("apexpinn.quality_anchor/v1", {"F2", "F5"}),
        "extension": ("apexpinn.quality_anchor_extension/v2", {"F1", "F3", "F4", "F6"}),
    }
    if set(review["sources"]) != set(expected):
        raise ValueError("pilot and extension lineage required")
    for role, (method_id, folds) in expected.items():
        source = review["sources"][role]
        if source["method_id"] != method_id or set(source["folds"]) != folds:
            raise ValueError("anchor method/fold lineage differs")
    for model in ("M2", "B0"):
        for arm in ("mean_all", "median_last3"):
            row = _select(
                review["metrics"], model=model, arm=arm, dimension="combined_descriptive", group="all"
            )
            if row["n"] != review["population"]["origins"]:
                raise ValueError("combined anchor denominator differs")
    paths = ("review.json", "review.receipt.json", "review.md", "report.receipt.json")
    return review, {str(folder / n): digest(folder / n) for n in paths}


def load_calibration(folder: Path) -> tuple[dict, dict, dict[str, str]]:
    """Read the completed import/archive chain; do not rerun its origin or metric audits."""
    receipt = _read(folder / "review_receipt.json")
    paths = ["review_receipt.json", "export.zip", "export.zip.receipt.json"]
    for name, sha in receipt["files_sha256"].items():
        _check(folder / safe_name(name), sha)
        paths.append(name)
    verification = _read(folder / "import_verification.json")
    transport = _read(folder / "export.zip.receipt.json")
    if (
        verification["status"] != "VERIFIED_COMPLETE_EXPLORATORY"
        or verification["archive_sha256"] != transport["sha256"]
        or receipt["archive_sha256"] != transport["sha256"]
    ):
        raise ValueError("complete hash-bound calibration import required")
    _check(folder / "export.zip", transport["sha256"])
    run = folder / "payload/run"
    for name in (
        "evaluation.json",
        "declaration.json",
        "calibrator.json",
        "completion.json",
        "report.md",
        "report_receipt.json",
        "progress.json",
        "preflight.json",
        "forecasts.json",
    ):
        _check(run / name, transport["files"]["run/" + name]["sha256"])
        paths.append("payload/run/" + name)
    evaluation, declaration, recipe = (
        _read(run / n) for n in ("evaluation.json", "declaration.json", "calibrator.json")
    )
    for record in (evaluation, recipe):
        if record["sha256"] != identity({k: v for k, v in record.items() if k != "sha256"}):
            raise ValueError("calibration numerical record changed")
    binding = declaration["sha256"]
    if identity(declaration["binding"]) != binding:
        raise ValueError("calibration declaration identity differs")
    method = declaration["binding"]["method"]
    if (
        evaluation["schema"] != "apexpinn.anchor_calibration_evaluation/v1"
        or evaluation["status"] != "COMPLETE_EXPLORATORY"
        or evaluation["method_id"] != "apexpinn.anchor_calibration_f3/v1"
        or method["method_id"] != evaluation["method_id"]
        or method["phi"] != 0.06
        or method["horizons"] != [5]
        or method["ensemble_members"] != 5
        or method["execution"]["new_model_fits"] != 0
        or method["execution"]["optimizer_updates"] != 0
    ):
        raise ValueError("declared F3 mid-phi h5 calibration required")
    for record in (
        verification,
        evaluation,
        recipe,
        _read(run / "progress.json"),
        _read(run / "completion.json"),
        _read(run / "report_receipt.json"),
    ):
        if record["binding"] != binding:
            raise ValueError("calibration completion binding differs")
    for name, sha in evaluation["files_sha256"].items():
        if transport["files"]["run/" + safe_name(name)]["sha256"] != sha:
            raise ValueError("evaluation inputs differ from verified archive")
    for record in (_read(run / "completion.json"), _read(run / "report_receipt.json")):
        if record["evaluation_sha256"] != digest(run / "evaluation.json") or record[
            "report_sha256"
        ] != digest(run / "report.md"):
            raise ValueError("calibration report/completion chain differs")
    if any(
        _read(run / name)["status"] != "COMPLETE_EXPLORATORY" for name in ("progress.json", "completion.json")
    ):
        raise ValueError("calibration completion status remains partial")
    if (
        receipt["remote_evaluation_sha256"] != digest(run / "evaluation.json")
        or receipt["remote_report_sha256"] != digest(run / "report.md")
        or verification["verified_origins"] != sum(evaluation["population"].values())
        or verification["population"] != evaluation["population"]
        or any(
            evaluation[k] != v
            for k, v in (("new_model_fits", 0), ("optimizer_updates", 0), ("scale_estimation_runs", 1))
        )
    ):
        raise ValueError("calibration import population or fit accounting differs")
    plan = recipe["recipe"]["plan"]
    if (
        plan["outer_fold"] != "F3"
        or plan["calibration_fold"] != "F5"
        or set(plan["final_circuits"]) & (set(plan["calibration_circuits"]) | set(plan["outer_circuits"]))
        or set(plan["calibration_circuits"]) & set(plan["outer_circuits"])
        or (set(plan["tuning_circuits"]) | set(plan["validation_circuits"]))
        & (set(plan["calibration_circuits"]) | set(plan["outer_circuits"]))
    ):
        raise ValueError("clean training/calibration/comparison roles overlap")
    keys = recipe["calibration_keys"]
    if len(keys) != evaluation["population"]["calibration"] or len({tuple(k) for k in keys}) != len(keys):
        raise ValueError("calibration endpoint population differs")
    for k in keys:
        year, circuit = k[1].split("_", 1)
        if (
            k[0] != "F5"
            or k[4:] != [5, 0.06]
            or int(year) not in (2023, 2024)
            or circuit not in plan["calibration_circuits"]
        ):
            raise ValueError("recipe contains a non-calibration endpoint")
    events = Counter(k[1] for k in keys)
    if len(recipe["weights"]) != len(keys) or any(
        not math.isclose(weight, 1 / (len(events) * events[k[1]]), abs_tol=1e-15, rel_tol=0)
        for k, weight in zip(keys, recipe["weights"], strict=True)
    ):
        raise ValueError("recipe event weighting differs")
    raw, scaled = [
        _select(evaluation["metrics"], arm=arm, dimension="pooled", group="all")
        for arm in ("median_last3_raw", "median_last3_scaled")
    ]
    if (
        raw["n"] != scaled["n"]
        or raw["n"] != evaluation["population"]["outer_test"]
        or any(not math.isclose(raw[k], scaled[k], abs_tol=1e-12, rel_tol=0) for k in ("rmse", "mae", "bias"))
    ):
        raise ValueError("paired calibration point metrics or denominator differ")
    factor = evaluation["scale_factor"]
    if (
        not math.isfinite(factor)
        or factor <= 0
        or recipe["recipe"]["factors"] != {"5": factor}
        or not math.isclose(scaled["width_90"], raw["width_90"] * factor, abs_tol=1e-10, rel_tol=1e-10)
    ):
        raise ValueError("fixed mixture scale or interval width identity differs")
    evaluation = {**evaluation, "plan": plan}
    return evaluation, verification, {str(folder / n): digest(folder / n) for n in sorted(set(paths))}


def consolidate(anchor: dict, calibration: dict, verification: dict) -> dict:
    """Retain separate study families and derive only within-comparison effect sizes."""
    anchors = [
        _select(anchor["metrics"], model=model, arm=arm, dimension="combined_descriptive", group="all")
        for model in ("M2", "B0")
        for arm in ("mean_all", "median_last3")
    ]
    raw, scaled = [
        _select(calibration["metrics"], arm=arm, dimension="pooled", group="all")
        for arm in ("median_last3_raw", "median_last3_scaled")
    ]
    reductions = {
        model: 1 - anchors[i + 1]["rmse"] / anchors[i]["rmse"] for i, model in ((0, "M2"), (2, "B0"))
    }
    return {
        "schema": "apexpinn.forecast_evidence_summary/v1",
        "status": "COMPLETE_LOCAL_CONSOLIDATION",
        "scope": "separate_exploratory_study_families_no_cross_family_pooling",
        "anchor": {
            "population": anchor["population"],
            "sources": anchor["sources"],
            "metrics": anchors,
            "original_study_contrasts": copy.deepcopy(anchor["original_study_contrasts"]),
            "equal_fold_summary": copy.deepcopy(anchor["equal_fold_summary"]),
            "rmse_reductions": reductions,
            "conditional_metrics": [
                copy.deepcopy(x)
                for x in anchor["metrics"]
                if x["dimension"] in ("fold", "circuit", "compound") and x["arm"] == "median_last3"
            ],
        },
        "calibration": {
            "method_id": calibration["method_id"],
            "population": calibration["population"],
            "plan": calibration["plan"],
            "scale_factor": calibration["scale_factor"],
            "metrics": copy.deepcopy(calibration["metrics"]),
            "crps_reduction": 1 - scaled["crps"] / raw["crps"],
            "width_reduction": 1 - scaled["width_90"] / raw["width_90"],
            "original_model_fits_in_this_followup": 0,
            "remote_scale_recipes": 1,
        },
        "runtime": {
            "recorded_command_seconds_sum": verification["recorded_command_seconds_sum"],
            "final_successful_resume_seconds": verification["final_successful_resume_seconds"],
            "processes": copy.deepcopy(verification["processes"]),
            "billing": "NOT VERIFIED; command clocks exclude idle allocation and unknown lost overhead",
        },
        "checks": {
            "source_origin_and_metric_audits": "previously verified imports, hashes rechecked",
            "origin_or_metric_audit_repeated": False,
            "model_execution": "NOT RUN",
            "new_model_fits": 0,
            "calibration_estimation": "NOT RUN",
            "bootstrap_resampling": "NOT RUN",
        },
        "gates": {
            "G2": "NOT ESTABLISHED",
            "P2": "USER DECISION",
            "H2": "NOT ESTABLISHED",
            "predictor_freeze": "NOT ESTABLISHED",
            "simulator_and_temporal_holdout": "NOT ESTABLISHED",
            "publication": "NOT PERFORMED",
        },
    }


def render(result: dict) -> str:
    a, c = result["anchor"], result["calibration"]
    lines = [
        "# Anchoring and calibration: consolidated evidence",
        "",
        "Generated from saved, hash-bound results. This is a local descriptive consolidation, not a "
        "new experiment or gate acceptance.",
        "No models, calibrators or bootstrap intervals were fitted or run for this report.",
        "",
        "## Conclusions supported by the evidence",
        "",
        "Residual anchoring improves point forecasts for both M2 and B0 across the completed "
        "six-fold comparison. "
        "This supports reviewing the shared anchoring choice; it does not establish a "
        "physics-specific advantage.",
        "A separate clean F3 ensemble supports a paired uncertainty comparison: one scale estimated "
        "on reserved F5 "
        "reduces excess pooled coverage and improves CRPS on F3 without changing point predictions. "
        "Conditional calibration remains uneven. The clean ensemble's training population differs "
        "from the original T13 models.",
        "These study families are kept separate. Their scores and origin counts are never pooled "
        "into a new performance estimate.",
        "",
        "## Six-fold anchor evidence",
        "",
        f"Observed source A: review.json, combined_descriptive metric rows. "
        f"Population: {a['population']['origins']:,} origins, {a['population']['events']} events, "
        f"{a['population']['stints']:,} stints, {a['population']['circuits']} circuits. "
        "Pilot F2/F5 and extension F1/F3/F4/F6 retain separate method identities. "
        "The extension's declared F4/C5 restoration exception remains unchanged.",
        "",
        "| Model | Anchor | RMSE (s) | MAE (s) | CRPS (s) | 90% coverage | 90% width (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in a["metrics"]:
        lines.append(
            f"| {row['model']} | {row['arm']} | {row['rmse']:.6f} | {row['mae']:.6f} | "
            f"{row['crps']:.6f} | {100 * row['coverage_90']:.3f}% | {row['width_90']:.6f} |"
        )
    lines += [
        "",
        "Inferred within-model RMSE reductions, 100*(1-median_last3/mean_all): "
        + "; ".join(f"{model} {100 * value:.3f}%" for model, value in a["rmse_reductions"].items())
        + ". "
        "These combined point estimates are secondary descriptive results. No combined confidence "
        "interval was calculated.",
        "The equal-fold summaries remain separately available in summary.json; pooled RMSE is not "
        "the mean of fold RMSEs.",
        "",
        "### Original primary study intervals",
        "",
        "Observed source A: original_study_contrasts. Existing saved paired race-then-stint "
        "bootstrap intervals are reproduced unchanged. "
        "They are neither recomputed nor combined across studies.",
        "",
        "| Study | Model | RMSE reduction | Original 95% interval |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for row in a["original_study_contrasts"]:
        if row["arm"] == "median_last3":
            lines.append(
                f"| {row['study']} | {row['model']} | {100 * row['estimate'][0]:.3f}% | "
                f"[{100 * row['ci_low'][0]:.3f}%, {100 * row['ci_high'][0]:.3f}%] |"
            )
    lines += [
        "",
        "## Separate clean F3 interval comparison",
        "",
        "Observed source B: payload/run/evaluation.json. "
        f"Reserved F5 calibration origins: {c['population']['calibration']:,}; "
        f"F3 comparison origins: {c['population']['outer_test']:,}. "
        f"Scale factor: {c['scale_factor']:.12f}. Same five saved models and identical targets in both arms. "
        "No neural refitting occurred in this follow-up; its original clean-pilot training remains "
        "historical work.",
        "",
        "| Arm | RMSE (s) | MAE (s) | CRPS (s) | 50% coverage | 90% coverage | 90% width (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("median_last3_raw", "median_last3_scaled"):
        row = _select(c["metrics"], arm=arm, dimension="pooled", group="all")
        lines.append(
            f"| {arm} | {row['rmse']:.6f} | {row['mae']:.6f} | {row['crps']:.6f} | "
            f"{100 * row['coverage_50']:.3f}% | {100 * row['coverage_90']:.3f}% | {row['width_90']:.6f} |"
        )
    lines += [
        "",
        f"Inferred paired CRPS reduction: {100 * c['crps_reduction']:.3f}%; "
        f"90% width reduction: {100 * c['width_reduction']:.3f}% (each is 100*(1-scaled/raw)). "
        "Point RMSE/MAE are unchanged by the affine scale transform. No new confidence interval or "
        "statistical-significance claim is introduced.",
        "The scale was fitted only on the reserved calibration role, not on F3 errors. "
        "Prior development results were already inspected, so this remains exploratory rather than "
        "an untouched confirmatory test.",
        "",
        "## Conditional limitations",
        "",
        "Observed source B: calibrated circuit rows. Coverage levels are nominal targets, not newly "
        "selected pass thresholds.",
        "",
        "| Circuit | Origins | 50% coverage | 90% coverage | 90% width (s) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for row in c["metrics"]:
        if row["arm"] == "median_last3_scaled" and row["dimension"] == "circuit":
            if row["n"] == 0:
                lines.append(f"| {row['group']} | 0 | unavailable | unavailable | unavailable |")
            else:
                lines.append(
                    f"| {row['group']} | {row['n']} | {100 * row['coverage_50']:.3f}% | "
                    f"{100 * row['coverage_90']:.3f}% | {row['width_90']:.6f} |"
                )
    for row in a["conditional_metrics"]:
        if row["model"] == "M2" and row["dimension"] == "circuit" and row["group"] == "monaco":
            lines += [
                "",
                f"Observed source A: original anchored M2 Monaco coverage90={100 * row['coverage_90']:.3f}% "
                f"over {row['n']} origins. Monaco is not in the new F3 comparison; no repair is established.",
            ]
    lines += [
        "",
        "Barcelona remains below nominal 90% coverage; Silverstone is below nominal 50%, while Spielberg "
        "remains conservative at that level. A single global scale does not establish "
        "circuit-conditional calibration. "
        "Missing Montreal targets remain visible. Per-event, per-compound and equal-event F3 metrics "
        "are preserved in summary.json.",
        "Dependent lap origins, small event counts, the changed clean-model training population and "
        "the absence of a paired "
        "B0 calibration control limit interpretation. The F3 result does not recalibrate the "
        "original six-fold model set.",
        "",
        "## Execution evidence and remaining work",
        "",
        f"Observed source B import verification: recorded command clocks sum "
        f"{result['runtime']['recorded_command_seconds_sum'] / 60:.3f} minutes. "
        "The final successful resume took "
        f"{result['runtime']['final_successful_resume_seconds'] / 60:.3f} minutes. "
        "Interrupted attempts remain recorded. "
        "These are command clocks, not verified GPU billing; idle allocation and uncheckpointed "
        "overhead are not established.",
        "This completed calibration follow-up needs no additional GPU work. "
        "Remaining T13 M1 comparisons, ablations, phi sensitivity, H2 and user-owned P2 review "
        "precede further scope decisions. "
        "G2 remains unestablished. Its accuracy research target is not an acceptance threshold, and "
        "an interval CRPS reduction is not an H1 comparison against the strongest baseline.",
        "Predictor freezing, the pit simulator, temporal-holdout/C6 policy, and public "
        "source/data/model releases remain separate tasks. "
        "No decision is made on them by this consolidation.",
        "",
        "## Provenance and verification scope",
        "",
        "Source A is the existing six-fold anchor review. Source B is the verified completed clean "
        "F3 import. "
        "Their numerical/report receipts, archive identities and relevant source bytes were checked. "
        "Original full history/model replay and metric audits were performed in their import steps; "
        "this report does not repeat them.",
        "",
    ]
    for label, record in result.get("provenance", {}).items():
        lines.append(
            f"- Source {label}: `{record['location']}`. Numerical SHA-256: `{record['numerical_sha256']}`."
        )
    lines += [
        "",
        "The full source fingerprints, unchanged original study contrasts, separate populations and "
        "scope limits are stored in summary.json. "
        "A checksum validates artifact identity; it is not a guarantee of scientific correctness. No "
        "upload, commit, publication or deployment is performed by this report command.",
        "",
    ]
    return "\n".join(lines)


def render_saved(output: Path) -> Path:
    _check(output / "summary.json", _read(output / "summary.receipt.json")["sha256"])
    content = render(_read(output / "summary.json"))
    report = output / "summary.md"
    if report.exists() and report.read_text() != content:
        raise ValueError("existing summary changed; preserve it and use a new version")
    if not report.exists():
        report.write_text(content, encoding="utf-8", newline="\n")
    write_json(
        output / "report.receipt.json",
        {"summary_sha256": digest(output / "summary.json"), "report_sha256": digest(report)},
    )
    return report


def build_summary(anchor: Path, calibration: Path, output: Path, *, root: Path) -> dict:
    for source in (anchor.resolve(), calibration.resolve()):
        if output.resolve().is_relative_to(source) or source.is_relative_to(output.resolve()):
            raise ValueError("summary output must be separate from source studies")
    if output.exists():
        raise FileExistsError("use a new consolidation output directory")
    a, a_files = load_anchor(anchor)
    c, verification, c_files = load_calibration(calibration)
    result = consolidate(a, c, verification)
    result["provenance"] = {}
    for label, folder, files, numerical in (
        ("A", anchor, a_files, anchor / "review.json"),
        ("B", calibration, c_files, calibration / "payload/run/evaluation.json"),
    ):
        for name, sha in files.items():
            _check(Path(name), sha)
        location = (
            folder.resolve().relative_to(root.resolve()).as_posix()
            if folder.resolve().is_relative_to(root.resolve())
            else folder.name
        )
        result["provenance"][label] = {
            "location": location,
            "numerical_sha256": digest(numerical),
            "files": {Path(k).relative_to(folder).as_posix(): v for k, v in files.items()},
        }
    output.mkdir(parents=True)
    write_json(output / "summary.json", result)
    write_json(output / "summary.receipt.json", {"sha256": digest(output / "summary.json")})
    render_saved(output)
    return result
