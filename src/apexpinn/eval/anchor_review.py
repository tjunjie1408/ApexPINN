"""Descriptive six-fold consolidation of completed anchor studies; no models or resampling."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.eval.fold_review import distribution_scores, key, pair_rows, summarize
from apexpinn.eval.quality_anchor import ARMS, MODELS

SHARED_FIELDS = (
    "phi",
    "horizon",
    "models",
    "arms",
    "primary_model",
    "primary_arm",
    "control_arm",
    "ensemble_members",
    "new_fits",
    "optimizer_updates",
    "component_scales",
    "replay_atol_s",
    "bootstrap",
    "runtime",
)
ROLES = {
    "pilot": ("apexpinn.quality_anchor/v1", {"F2", "F5"}),
    "extension": ("apexpinn.quality_anchor_extension/v2", {"F1", "F3", "F4", "F6"}),
}


def load_study(folder: Path, role: str, method: dict) -> dict:
    """Validate the complete saved numerical/report chain against its original contract."""
    declaration = json.loads((folder / "declaration.json").read_text())
    progress = json.loads((folder / "progress.json").read_text())
    completion = json.loads((folder / "completion.json").read_text())
    evaluation = json.loads((folder / "evaluation.json").read_text())
    receipt = json.loads((folder / "evaluation.receipt.json").read_text())
    rendered = json.loads((folder / "report_receipt.json").read_text())
    audit = json.loads((folder / "replay_audit.json").read_text())
    binding = declaration["sha256"]
    expected_id, folds = ROLES[role]
    if method["method_id"] != expected_id or set(method["folds"]) != folds:
        raise ValueError("study role, method or folds differ from declared comparison")
    if declaration["binding"]["method"] != method or identity(declaration["binding"]) != binding:
        raise ValueError("source contract/run identity changed")
    if any(r["binding"] != binding for r in (progress, completion, evaluation, audit)):
        raise ValueError("source completion binding mismatch")
    if any(r["status"] != "COMPLETE_EXPLORATORY" for r in (progress, completion, evaluation)):
        raise ValueError("only completed exploratory sources may be consolidated")
    if progress["new_fits"] != 0 or progress["optimizer_updates"] != 0:
        raise ValueError("source includes undeclared fitting/optimizer work")
    expected = sum(method["expected_origins"].values())
    if (
        progress["completed_origins"] != expected
        or progress["expected_origins"] != expected
        or audit["status"] != "PASS"
        or len(audit["origins"]) != expected
        or audit["atol_s"] != method["replay_atol_s"]
        or any(not np.isfinite(v) or v > audit["atol_s"] for v in audit["max_difference_s"].values())
    ):
        raise ValueError("source full-population replay is incomplete")
    if receipt != {"sha256": digest(folder / "evaluation.json"), "binding": binding}:
        raise ValueError("source evaluation receipt mismatch")
    if (
        evaluation["forecasts_sha256"] != digest(folder / "forecasts.json")
        or evaluation["replay_audit_sha256"] != digest(folder / "replay_audit.json")
        or completion["evaluation_sha256"] != receipt["sha256"]
        or rendered["evaluation_sha256"] != receipt["sha256"]
        or rendered["report_sha256"] != digest(folder / "report.md")
        or completion["report_receipt_sha256"] != digest(folder / "report_receipt.json")
    ):
        raise ValueError("source forecast/report/replay chain changed")
    names = (
        "declaration.json",
        "progress.json",
        "completion.json",
        "evaluation.json",
        "evaluation.receipt.json",
        "replay_audit.json",
        "report.md",
        "report_receipt.json",
        "forecasts.json",
    )
    return {
        "role": role,
        "method": method,
        "rows": json.loads((folder / "forecasts.json").read_text()),
        "evaluation": evaluation,
        "provenance": {
            "root": str(folder.resolve()),
            "binding": binding,
            "files": {name: digest(folder / name) for name in names},
            "origin_integrity_scope": (
                "Full imported source verified previously; this review rechecks the saved numerical/report "
                "chain, not model replay or every origin cache"
            ),
        },
    }


def _validate_rows(study: dict) -> list[dict]:
    method, rows = study["method"], study["rows"]
    expected_id, expected_folds = ROLES[study["role"]]
    if method["method_id"] != expected_id or set(method["folds"]) != expected_folds:
        raise ValueError("study role and declared fold population differ")
    groups = defaultdict(list)
    for row in rows:
        if (
            row["model"] not in MODELS
            or row["arm"] not in ARMS
            or row["fold"] not in method["folds"]
            or row["phi"] != method["phi"]
            or row["horizon"] != method["horizon"]
            or row["event_id"].split("_", 1)[0] not in ("2023", "2024")
            or len(row["member_means_s"]) != 5
            or len(row["member_sigma_s"]) != 5
        ):
            raise ValueError("unexpected model/arm/fold/horizon/phi/member count or holdout row")
        conditions = row["conditions"]
        expected_population = {
            "event_id": row["event_id"],
            "fold": row["fold"],
            "horizon_actual_laps": row["horizon"],
            "stint_id": row["stint_id"],
            "t0_original_lap": row["t0"],
        }
        if (
            conditions.get("config_status") != "frozen"
            or conditions.get("evaluation_stage") != "outer_test"
            or conditions.get("validation_only") is not False
            or conditions.get("k_min") != 3
            or conditions.get("phi") != method["phi"]
            or conditions.get("model") != row["model"]
            or row["quantity"] != {"target": "race-lap-trend-corrected lap time", "unit": "s"}
            or row["target_stint_lap"] != row["t0"] + row["horizon"]
            or row["population"] != expected_population
            or row["instrument"]["evaluated_fold"] != row["fold"]
        ):
            raise ValueError("forecast quantity or evaluation conditions changed")
        groups[row["model"], row["arm"]].append(row)
    if set(groups) != {(m, a) for m in MODELS for a in ARMS}:
        raise ValueError("all eight model/arm groups required")
    for model in MODELS:
        control = groups[model, "mean_all"]
        counts = {fold: sum(r["fold"] == fold for r in control) for fold in method["folds"]}
        if counts != method["expected_origins"]:
            raise ValueError("original per-fold population changed")
        for arm in ARMS:
            paired = pair_rows(control, groups[model, arm])
            for old, changed in zip(control, paired, strict=True):
                if (
                    old["compound"] != changed["compound"]
                    or old["instrument"]["model_hash"] != changed["instrument"]["model_hash"]
                    or old["member_sigma_s"] != changed["member_sigma_s"]
                ):
                    raise ValueError("anchor comparison changed compound, model or component scales")
    pair_rows(groups["M2", "mean_all"], groups["B0", "mean_all"])
    return [{**row, "study": study["role"]} for row in rows]


def consolidate(studies: list[dict]) -> dict:
    """Recalculate point metrics with unchanged rows; retain original CIs separately by study."""
    if len(studies) != 2 or {s["role"] for s in studies} != set(ROLES):
        raise ValueError("exactly one pilot and one extension source required")
    pilot = next(s for s in studies if s["role"] == "pilot")
    extension = next(s for s in studies if s["role"] == "extension")
    if any(pilot["method"][f] != extension["method"][f] for f in SHARED_FIELDS):
        raise ValueError("shared numerical contracts differ; do not pool")
    if set(pilot["method"]["folds"]) & set(extension["method"]["folds"]):
        raise ValueError("pilot and extension folds overlap")
    all_rows = [row for study in studies for row in _validate_rows(study)]
    if len({(r["model"], r["arm"], key(r)) for r in all_rows}) != len(all_rows):
        raise ValueError("duplicate source origins; never repair by intersection")
    metrics = []
    saved = {
        (s["role"], r["model"], r["arm"], r["dimension"], r["group"]): r
        for s in studies
        for r in s["evaluation"]["metrics"]
    }
    if len(saved) != sum(len(s["evaluation"]["metrics"]) for s in studies):
        raise ValueError("duplicate source metric rows")
    checked = set()
    for model in MODELS:
        for arm in ARMS:
            rows = sorted([r for r in all_rows if r["model"] == model and r["arm"] == arm], key=key)
            scores = distribution_scores(rows)
            partitions = defaultdict(list)
            for i, row in enumerate(rows):
                for dim, label in (
                    ("combined_descriptive", "all"),
                    ("study", row["study"]),
                    ("fold", row["fold"]),
                    ("circuit", row["event_id"].split("_", 1)[1]),
                    ("compound", row["compound"]),
                ):
                    partitions[dim, label].append(i)
            for (dimension, label), indices in partitions.items():
                take = np.asarray(indices)
                sources = sorted({rows[i]["study"] for i in indices})
                actual = summarize(scores, take)
                metric = {
                    "model": model,
                    "arm": arm,
                    "dimension": dimension,
                    "group": label,
                    "studies": sources,
                    "events": len({rows[i]["event_id"] for i in indices}),
                    "stints": len({rows[i]["stint_id"] for i in indices}),
                    **actual,
                    **{
                        f"covered_{level}": int(scores[f"coverage_{level}"][take].sum()) for level in (50, 90)
                    },
                    **{
                        f"coverage_gap_{level}_pp": 100 * (actual[f"coverage_{level}"] - level / 100)
                        for level in (50, 90)
                    },
                }
                metrics.append(metric)
                # Source subgroups must still reproduce their original reported metrics.
                for source in sources:
                    source_indices = np.array([i for i in indices if rows[i]["study"] == source])
                    source_dim, source_label = (
                        ("pooled", "all")
                        if dimension in ("study", "combined_descriptive")
                        else (dimension, label)
                    )
                    lookup = source, model, arm, source_dim, source_label
                    if lookup in checked:
                        continue
                    expected = saved[lookup]
                    values = summarize(scores, source_indices)
                    if (
                        expected["events"] != len({rows[i]["event_id"] for i in source_indices})
                        or expected["stints"] != len({rows[i]["stint_id"] for i in source_indices})
                        or any(
                            not np.isclose(expected[name], value, atol=1e-10, rtol=1e-10)
                            for name, value in values.items()
                        )
                    ):
                        raise ValueError("saved source metric differs from its frozen forecasts")
                    checked.add(lookup)
    if checked != set(saved):
        raise ValueError("source metric coverage is incomplete or duplicated")
    macro = []
    for model in MODELS:
        for arm in ARMS:
            folds = [
                r for r in metrics if r["dimension"] == "fold" and r["model"] == model and r["arm"] == arm
            ]
            macro.append(
                {
                    "model": model,
                    "arm": arm,
                    "folds": len(folds),
                    "mean_fold_rmse": float(np.mean([r["rmse"] for r in folds])),
                    "mean_fold_coverage_90": float(np.mean([r["coverage_90"] for r in folds])),
                }
            )
    index = {(r["model"], r["arm"], r["dimension"], r["group"]): r for r in metrics}
    for study in studies:
        contrasts = study["evaluation"]["contrasts"]
        if len(contrasts) != 6 or {(r["model"], r["arm"]) for r in contrasts} != {
            (m, a) for m in MODELS for a in ARMS if a != "mean_all"
        }:
            raise ValueError("original source contrasts are missing or duplicated")
        for contrast in contrasts:
            source = study["role"]
            control = index[contrast["model"], "mean_all", "study", source]
            changed = index[contrast["model"], contrast["arm"], "study", source]
            if (
                contrast["control"] != "mean_all"
                or contrast["seed"] != study["method"]["bootstrap"]["seed"]
                or contrast["n_resamples"] != study["method"]["bootstrap"]["n_resamples"]
                or contrast["n_races"] != control["events"]
                or contrast["n_stints"] != control["stints"]
                or not np.isclose(contrast["estimate"][0], 1 - changed["rmse"] / control["rmse"], atol=1e-12)
                or not np.isfinite([*contrast["ci_low"], *contrast["ci_high"]]).all()
                or contrast["ci_low"][0] > contrast["ci_high"][0]
            ):
                raise ValueError("original source contrast metadata or point estimate differs")
    contrasts = [
        {
            "model": m,
            "arm": a,
            "control": "mean_all",
            "scope": "combined_secondary_descriptive",
            "relative_rmse_reduction": 1
            - index[m, a, "combined_descriptive", "all"]["rmse"]
            / index[m, "mean_all", "combined_descriptive", "all"]["rmse"],
            "confidence_interval": None,
        }
        for m in MODELS
        for a in ARMS
        if a != "mean_all"
    ]
    reference = [r for r in all_rows if r["model"] == "M2" and r["arm"] == "mean_all"]
    return {
        "schema": "apexpinn.anchor_sixfold_review/v1",
        "status": "COMPLETE_DESCRIPTIVE_REVIEW",
        "scope": "secondary_descriptive_pilot_plus_extension; original primary populations retained",
        "population": {
            "origins": len(reference),
            "arm_forecasts": len(all_rows),
            "events": len({r["event_id"] for r in reference}),
            "stints": len({r["stint_id"] for r in reference}),
            "circuits": len({r["event_id"].split("_", 1)[1] for r in reference}),
            "keys_sha256": identity([list(key(r)) for r in sorted(reference, key=key)]),
        },
        "shared_contract": {f: pilot["method"][f] for f in SHARED_FIELDS},
        "sources": {
            s["role"]: {
                "method_id": s["method"]["method_id"],
                "folds": s["method"]["folds"],
                **s["provenance"],
            }
            for s in studies
        },
        "source_metrics_checked": len(checked),
        "metrics": metrics,
        "equal_fold_summary": macro,
        "descriptive_contrasts": contrasts,
        "original_study_contrasts": [
            {"study": s["role"], **r} for s in studies for r in s["evaluation"]["contrasts"]
        ],
        "limits": [
            "Pilot F2/F5 and extension F1/F3/F4/F6 retain separate exploratory development labels",
            "Combined point metrics are origin-weighted; equal-fold mean RMSE is reported separately",
            "No combined confidence interval, new bootstrap, calibrator or physics model was fitted",
            "Coverage gaps are descriptive, not newly tuned acceptance thresholds",
            "Retained component scales; review coverage alongside width, bias and CRPS",
            "B0 anchoring improvement does not establish physics-specific superiority",
            "G2/P2, predictor freeze, simulator and temporal-holdout/C6 remain open",
        ],
        "new_fits": 0,
        "model_execution": "NOT RUN",
        "calibration_fit": "NOT RUN",
        "bootstrap_resampling": "NOT RUN",
    }


def render(result: dict) -> str:
    metrics = result["metrics"]
    p = result["population"]
    lines = [
        "# Six-fold anchor consolidation and calibration review",
        "",
        f"Status: {result['status']}",
        "",
        "All numerical summaries are Inferred from the hash-bound saved forecasts; "
        "original source-study CIs are Observed saved outputs.",
        "Combined results are secondary descriptive evidence, not a new primary or confirmatory study.",
        "",
        f"Population: {p['origins']} original h5 origins, {p['events']} events, "
        f"{p['stints']} stints and {p['circuits']} circuits. "
        "Phi=0.06; unchanged five-member M2/B0 models.",
        "",
        "## Original studies, kept separate",
        "",
        "| Study | Folds | Method | Evaluation SHA256 |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for label, source in result["sources"].items():
        lines.append(
            f"| {label} | {', '.join(source['folds'])} | {source['method_id']} | "
            f"{source['files']['evaluation.json']} |"
        )
    lines += [
        "",
        "Original paired RMSE contrasts below retain their own populations and saved 95% intervals.",
        "",
    ]
    for c in result["original_study_contrasts"]:
        if c["arm"] == "median_last3":
            lines.append(
                f"- {c['study']}, {c['model']}: {c['estimate'][0]:.2%}; "
                f"saved interval [{c['ci_low'][0]:.2%}, {c['ci_high'][0]:.2%}]."
            )
    lines += [
        "",
        "## Combined six-fold point metrics",
        "",
        "Origin-weighted RMSE uses the square root of total squared error divided by total N. "
        "It is not an average of fold RMSEs.",
        "",
        "| Model | Anchor | N | RMSE (s) | MAE (s) | Bias (s) | CRPS (s) | "
        "Coverage 50% | Coverage 90% | Width 90% (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in metrics:
        if r["dimension"] == "combined_descriptive":
            lines.append(
                f"| {r['model']} | {r['arm']} | {r['n']} | {r['rmse']:.6f} | {r['mae']:.6f} | "
                f"{r['bias']:.6f} | {r['crps']:.6f} | {r['coverage_50']:.2%} | "
                f"{r['coverage_90']:.2%} | {r['width_90']:.6f} |"
            )
    lines += ["", "Combined reductions are descriptive only; no combined interval is computed.", ""]
    for c in result["descriptive_contrasts"]:
        if c["arm"] == "median_last3":
            lines.append(f"- {c['model']}, median_last3 versus mean_all: {c['relative_rmse_reduction']:.2%}.")
    lines += [
        "",
        "## Fold calibration, control and declared primary anchor",
        "",
        "Coverage gaps are observed coverage minus nominal coverage, in percentage points. "
        "They are not hypothesis tests or new pass/fail thresholds.",
        "",
        "| Study | Fold | Model | Anchor | N | RMSE (s) | Bias (s) | CRPS (s) | "
        "50% gap (pp) | 90% coverage | 90% gap (pp) | 90% width (s) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    selected = sorted(
        (r for r in metrics if r["dimension"] == "fold" and r["arm"] in ("mean_all", "median_last3")),
        key=lambda r: (r["group"], r["model"], r["arm"]),
    )
    for r in selected:
        lines.append(
            f"| {r['studies'][0]} | {r['group']} | {r['model']} | {r['arm']} | {r['n']} | "
            f"{r['rmse']:.6f} | {r['bias']:.6f} | {r['crps']:.6f} | {r['coverage_gap_50_pp']:+.2f} | "
            f"{r['coverage_90']:.2%} | {r['coverage_gap_90_pp']:+.2f} | {r['width_90']:.6f} |"
        )
    lines += [
        "",
        "## Equal-fold sensitivity",
        "",
        "These averages give every fold equal weight; they are distinct from pooled origin-weighted metrics.",
        "",
        "| Model | Anchor | Mean fold RMSE (s) | Mean fold 90% coverage |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for r in result["equal_fold_summary"]:
        if r["arm"] in ("mean_all", "median_last3"):
            lines.append(
                f"| {r['model']} | {r['arm']} | {r['mean_fold_rmse']:.6f} | "
                f"{r['mean_fold_coverage_90']:.2%} |"
            )
    lines += [
        "",
        "## M2 primary-anchor conditional calibration",
        "",
        "Every circuit/compound is retained. Read small-group N alongside its descriptive coverage; "
        "no groups are hidden or filtered.",
        "",
        "| Stratum | Group | Study | N | RMSE (s) | Bias (s) | CRPS (s) | "
        "Coverage 50% | Coverage 90% | Width 90% (s) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sorted(
        (
            r
            for r in metrics
            if r["model"] == "M2" and r["arm"] == "median_last3" and r["dimension"] in ("circuit", "compound")
        ),
        key=lambda r: (r["dimension"], r["coverage_90"], r["group"]),
    ):
        lines.append(
            f"| {r['dimension']} | {r['group']} | {', '.join(r['studies'])} | {r['n']} | "
            f"{r['rmse']:.6f} | {r['bias']:.6f} | {r['crps']:.6f} | {r['coverage_50']:.2%} | "
            f"{r['coverage_90']:.2%} | {r['width_90']:.6f} |"
        )
    lines += [
        "",
        "## Interpretation boundaries and next work",
        "",
        *[f"- {s}" for s in result["limits"]],
        "",
        "High pooled coverage does not establish conditional calibration. The original scales were "
        "deliberately retained, so improved point forecasts need not bring interval coverage toward nominal.",
        "Any calibration change needs a separate declaration and training-only/inner calibration evidence. "
        "Do not fit a correction to these outer-test residuals and call it untouched validation.",
        "Before predictor freezing or simulator work, review the remaining T13 M1/ablation/phi-sweep "
        "and H2 evidence with the user. A useful negative or mixed predictive result is not the same "
        "as completing the missing evidence.",
        "",
        "Source root and SHA256 maps, all granular metrics, covered counts and computation scope "
        f"are in review.json. Rechecked {result['source_metrics_checked']} original source metric rows. "
        "No model loading, fitting, inference or resampling occurred.",
        "",
    ]
    return "\n".join(lines)


def render_saved_review(output: Path) -> Path:
    receipt = json.loads((output / "review.receipt.json").read_text())
    if receipt["sha256"] != digest(output / "review.json"):
        raise ValueError("saved consolidation changed")
    result = json.loads((output / "review.json").read_text())
    content = render(result)
    report = output / "review.md"
    if report.exists() and report.read_text() != content:
        raise ValueError("existing review differs; preserve it and use a new version")
    if not report.exists():
        report.write_text(content, encoding="utf-8")
    write_json(
        output / "report.receipt.json", {"review_sha256": receipt["sha256"], "report_sha256": digest(report)}
    )
    return report


def build_review(pilot: Path, extension: Path, output: Path, *, root: Path) -> dict:
    for source in (pilot.resolve(), extension.resolve()):
        if output.resolve().is_relative_to(source) or source.is_relative_to(output.resolve()):
            raise ValueError("review output must be separate from source studies")
    if output.exists():
        raise FileExistsError("use a new review directory; source results stay immutable")
    methods = {
        role: yaml.safe_load((root / f"configs/{name}").read_text())
        for role, name in (
            ("pilot", "quality_anchor_v1.yaml"),
            ("extension", "quality_anchor_extension_v2.yaml"),
        )
    }
    studies = [
        load_study(folder, role, methods[role])
        for role, folder in (("pilot", pilot), ("extension", extension))
    ]
    result = consolidate(studies)
    for study in studies:
        if any(
            digest(Path(study["provenance"]["root"]) / name) != sha
            for name, sha in study["provenance"]["files"].items()
        ):
            raise ValueError("source changed during review; no result published")
    output.mkdir(parents=True)
    write_json(output / "review.json", result)
    write_json(output / "review.receipt.json", {"sha256": digest(output / "review.json")})
    render_saved_review(output)
    return result
