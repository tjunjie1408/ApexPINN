"""Fixed-weight anchor experiment: pure arithmetic, resumable replay and saved reporting.

No model or optimizer is imported here. Real shape evaluation belongs to the remote adapter.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.eval.fold_review import bootstrap_reductions, distribution_scores, key, pair_rows, summarize

ARMS = ("mean_all", "median_all", "mean_last3", "median_last3")
MODELS = ("M2", "B0")


def read_method(path: Path) -> dict:
    method = yaml.safe_load(path.read_text())
    expected = {
        "method_id": "apexpinn.quality_anchor/v1",
        "status": "prepared_not_run",
        "scope": "post_hoc_exploratory_fixed_weight_inference",
        "runtime": "colab_l4_float64_python312_user_launched",
        "folds": ["F2", "F5"],
        "phi": 0.06,
        "horizon": 5,
        "expected_origins": {"F2": 1990, "F5": 2817},
        "models": list(MODELS),
        "arms": list(ARMS),
        "primary_model": "M2",
        "primary_arm": "median_last3",
        "control_arm": "mean_all",
        "ensemble_members": 5,
        "new_fits": 0,
        "optimizer_updates": 0,
        "component_scales": "retain_original_predictive_scales_including_offset_variance",
        "replay_atol_s": 1e-8,
        "bootstrap": {"n_resamples": 2000, "seed": 0, "level": 0.95},
    }
    if any(method.get(k) != v for k, v in expected.items()):
        raise ValueError("quality-anchor v1 contract changed; declare a separate method")
    return method


def anchor_predictions(tau, y, historical, future, noise, t0: int) -> dict:
    """Four residual locations; only the control recomputes the original component scales."""
    tau, y, historical, future, noise = (
        np.asarray(a, dtype=np.float64) for a in (tau, y, historical, future, noise)
    )
    if (
        tau.ndim != 1
        or len(tau) < 3
        or y.shape != tau.shape
        or historical.shape != (5, len(tau))
        or future.shape != (5,)
        or noise.shape != (5,)
        or not all(np.isfinite(a).all() for a in (tau, y, historical, future, noise))
        or np.any(noise <= 0)
        or np.any(np.diff(tau) <= 0)
        or np.any(tau != np.floor(tau))
        or np.any(tau < 1)
        or not np.array_equal(tau[-3:], np.arange(t0 - 2, t0 + 1))
    ):
        raise ValueError("invalid finite five-member shapes or consecutive past-only history")
    residuals = y[None, :] - historical
    offsets = {
        "mean_all": residuals.mean(axis=1),
        "median_all": np.median(residuals, axis=1),
        "mean_last3": residuals[:, -3:].mean(axis=1),
        "median_last3": np.median(residuals[:, -3:], axis=1),
    }
    variance = np.mean((residuals - offsets["mean_all"][:, None]) ** 2, axis=1)
    scales = np.sqrt(noise**2 + np.maximum(variance, noise**2) / len(y))
    return {
        "offsets": {arm: value.tolist() for arm, value in offsets.items()},
        "means": {arm: (future + value).tolist() for arm, value in offsets.items()},
        "control_scales": scales.tolist(),
    }


def recover_linear_member(tau, y, means, scales, target_lap: int) -> tuple[np.ndarray, np.ndarray]:
    """Invert a frozen B0 h1 prediction, never regress on future observed targets."""
    tau, y, means, scales = (np.asarray(a, dtype=float) for a in (tau, y, means, scales))
    if (
        tau.ndim != 1
        or len(tau) < 3
        or y.shape != tau.shape
        or means.shape != (5,)
        or scales.shape != (5,)
        or not all(np.isfinite(a).all() for a in (tau, y, means, scales))
        or np.any(scales <= 0)
        or target_lap != tau[-1] + 1
    ):
        raise ValueError("B0 reconstruction requires a finite original h1 record and clean history")
    slopes = (means - y.mean()) / (target_lap - tau.mean())
    residuals = y[None, :] - slopes[:, None] * tau
    variance = np.var(residuals, axis=1)
    n = len(tau)
    noise_squared = np.where(
        scales**2 >= variance * (1 + 1 / n), scales**2 / (1 + 1 / n), scales**2 - variance / n
    )
    if np.any(noise_squared <= 0):
        raise ValueError("frozen B0 component scale cannot be inverted to positive noise")
    return slopes, np.sqrt(noise_squared)


def check_replay(reference: dict, means, scales, *, atol: float = 1e-8) -> dict:
    means, scales = (np.asarray(a, dtype=float) for a in (means, scales))
    if means.shape != (5,) or scales.shape != (5,) or np.any(scales <= 0):
        raise ValueError("replay requires five positive-scale components")
    actual = {
        "member_means_s": means,
        "member_sigma_s": scales,
        "y_pred": means.mean(),
        "sigma_s": np.sqrt(np.mean(scales**2) + np.var(means)),
    }
    differences = {}
    for field, value in actual.items():
        saved = np.asarray(reference[field], dtype=float)
        if saved.shape != np.shape(value) or not np.isfinite(saved).all() or not np.isfinite(value).all():
            raise ValueError(f"invalid replay {field}")
        differences[field] = float(np.max(np.abs(value - saved)))
    if max(differences.values()) > atol:
        raise ValueError(f"original forecast replay mismatch: {differences}")
    return differences


def _validate_cache(record: dict, binding: str, references: dict) -> dict:
    if (
        record["binding"] != binding
        or record["references"] != references
        or record["sha256"] != identity({k: v for k, v in record.items() if k != "sha256"})
        or set(record["shapes"]) != set(MODELS)
    ):
        raise ValueError("origin checkpoint identity/payload mismatch; preserve and inspect it")
    differences = {}
    for model in MODELS:
        shape = record["shapes"][model]
        predictions = anchor_predictions(**shape, t0=references[model]["t0"])
        differences[model] = check_replay(
            references[model], predictions["means"]["mean_all"], predictions["control_scales"]
        )
    return differences


def run_cases(
    cases: list[dict],
    provider,
    output: Path,
    binding: dict,
    *,
    max_new: int | None = None,
    allowed_new_keys: set[tuple] | None = None,
) -> dict:
    """Execute an injected shape provider; tests supply arithmetic fixtures, never real models."""
    if max_new is not None and (type(max_new) is not int or max_new < 1):
        raise ValueError("max_new must be a positive pause budget or None")
    if (
        not cases
        or len({key(c["M2"]) for c in cases}) != len(cases)
        or any(key(c["M2"]) != key(c["B0"]) for c in cases)
    ):
        raise ValueError("nonempty unique paired origins required")
    pair_rows([c["M2"] for c in cases], [c["B0"] for c in cases])
    run_binding = identity(binding)
    output.mkdir(parents=True, exist_ok=True)
    declaration = {"schema": "apexpinn.quality_anchor_run/v1", "binding": binding, "sha256": run_binding}
    declared = output / "declaration.json"
    if declared.exists():
        if json.loads(declared.read_text()) != declaration:
            raise ValueError("run identity changed; use a new output directory")
    elif any(output.iterdir()):
        raise ValueError("new run needs an empty output directory")
    else:
        write_json(declared, declaration)
    cache = output / "origins"
    cache.mkdir(exist_ok=True)
    paths = {identity(key(c["M2"])) + ".json" for c in cases}
    if any(p.name not in paths for p in cache.glob("*.json")):
        raise ValueError("unexpected origin checkpoint; no intersection repair")
    complete, new = set(), 0
    origin_hashes = {}
    max_differences = dict.fromkeys(MODELS, 0.0)
    started = time.perf_counter()

    def progress(status: str, **extra):
        state = {
            "status": status,
            "binding": run_binding,
            "updated_at": datetime.now(UTC).isoformat(),
            "completed_origins": len(complete),
            "expected_origins": len(cases),
            "new_origins_this_attempt": new,
            "attempt_elapsed_s": time.perf_counter() - started,
            "new_fits": 0,
            "optimizer_updates": 0,
            **extra,
        }
        write_json(output / "progress.json", state)
        return state

    progress("replay_running")
    try:
        # Inspect every cached record before spending compute on a missing origin.
        for references in cases:
            path = cache / (identity(key(references["M2"])) + ".json")
            if path.exists():
                payload = path.read_bytes()
                record = json.loads(payload)
                differences = _validate_cache(record, run_binding, references)
                for model in MODELS:
                    max_differences[model] = max(max_differences[model], max(differences[model].values()))
                complete.add(path.name)
                origin_hashes[path.name] = hashlib.sha256(payload).hexdigest()
        progress("replay_running")
        for references in cases:
            case_key = key(references["M2"])
            path = cache / (identity(case_key) + ".json")
            if path.name in complete:
                continue
            if (max_new is not None and new >= max_new) or (
                allowed_new_keys is not None and case_key not in allowed_new_keys
            ):
                return progress("PARTIAL")
            begin = time.perf_counter()
            provided = provider(case_key)
            record = {
                "binding": run_binding,
                "references": references,
                "shapes": provided["shapes"],
                "input_audit": provided["input_audit"],
                "recorded_inference_s": time.perf_counter() - begin,
                "completed_at": datetime.now(UTC).isoformat(),
            }
            record["sha256"] = identity(record)
            differences = _validate_cache(record, run_binding, references)
            for model in MODELS:
                max_differences[model] = max(max_differences[model], max(differences[model].values()))
            write_json(path, record)
            complete.add(path.name)
            origin_hashes[path.name] = digest(path)
            new += 1
            progress("replay_running")
            print(f"Replay {len(complete)}/{len(cases)}: {case_key}; differences_s={differences}", flush=True)
    except BaseException as exc:
        progress("FAILED_OR_INTERRUPTED", error_type=type(exc).__name__, error=str(exc))
        raise
    audit = {
        "status": "PASS",
        "binding": run_binding,
        "atol_s": 1e-8,
        "origins": dict(sorted(origin_hashes.items())),
        "max_difference_s": max_differences,
    }
    write_json(output / "replay_audit.json", audit)
    return progress("REPLAY_COMPLETE")


def evaluate(output: Path, *, n_resamples: int = 2000) -> dict:
    """Score alternatives only after the complete original-control replay gate passed."""
    started = time.perf_counter()
    declaration = json.loads((output / "declaration.json").read_text())
    audit = json.loads((output / "replay_audit.json").read_text())
    progress = json.loads((output / "progress.json").read_text())
    if (
        audit["status"] != "PASS"
        or audit["binding"] != declaration["sha256"]
        or progress["binding"] != audit["binding"]
        or progress["completed_origins"] != progress["expected_origins"]
        or len(audit["origins"]) != progress["expected_origins"]
        or set(audit["origins"]) != {p.name for p in (output / "origins").glob("*.json")}
    ):
        raise ValueError("complete replay audit required before alternative evaluation")
    origin_records = []
    for name, sha in sorted(audit["origins"].items()):
        path = output / "origins" / name
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError("origin changed after replay acceptance")
        origin_records.append(json.loads(payload))
    if (output / "evaluation.receipt.json").exists():
        saved = json.loads((output / "evaluation.json").read_text())
        receipt = json.loads((output / "evaluation.receipt.json").read_text())
        if (
            receipt != {"sha256": digest(output / "evaluation.json"), "binding": declaration["sha256"]}
            or saved["binding"] != declaration["sha256"]
            or saved["replay_audit_sha256"] != digest(output / "replay_audit.json")
            or saved["forecasts_sha256"] != digest(output / "forecasts.json")
        ):
            raise ValueError("completed numerical evaluation changed; preserve and inspect it")
        return saved
    groups = defaultdict(list)
    for record in origin_records:
        _validate_cache(record, audit["binding"], record["references"])
        for model in MODELS:
            reference = record["references"][model]
            shape = record["shapes"][model]
            prediction = anchor_predictions(**shape, t0=reference["t0"])
            # Preserve the full original predictive component scales, including offset variance.
            scales = np.asarray(reference["member_sigma_s"])
            for arm in ARMS:
                means = np.asarray(prediction["means"][arm])
                groups[model, arm].append(
                    {
                        **reference,
                        "arm": arm,
                        "compound": reference["compound"],
                        "member_means_s": means.tolist(),
                        "member_sigma_s": scales.tolist(),
                        "y_pred": float(means.mean()),
                        "sigma_s": float(np.sqrt(np.mean(scales**2) + np.var(means))),
                        "anchor_offsets_s": prediction["offsets"][arm],
                    }
                )
    # Numerical artifacts precede report rendering. No new inference is needed to repair rendering.
    rows = [row for group in groups.values() for row in group]
    forecasts = output / "forecasts.json"
    write_json(forecasts, rows)
    metrics, contrasts = [], []
    for (model, arm), records in groups.items():
        records.sort(key=key)
        scores = distribution_scores(records)
        partitions = defaultdict(list)
        for index, row in enumerate(records):
            for dimension, label in (
                ("pooled", "all"),
                ("fold", row["fold"]),
                ("circuit", row["event_id"].split("_", 1)[1]),
                ("compound", row["compound"]),
            ):
                partitions[dimension, label].append(index)
        for (dimension, label), indices in partitions.items():
            selected = [records[i] for i in indices]
            metrics.append(
                {
                    "model": model,
                    "arm": arm,
                    "dimension": dimension,
                    "group": label,
                    "events": len({r["event_id"] for r in selected}),
                    "stints": len({r["stint_id"] for r in selected}),
                    **summarize(scores, np.array(indices)),
                }
            )
        if arm != "mean_all":
            control = pair_rows(records, groups[model, "mean_all"])
            errors = np.array(
                [
                    [r["y_pred"] - r["y_true"], c["y_pred"] - c["y_true"]]
                    for r, c in zip(records, control, strict=True)
                ]
            )
            contrast = bootstrap_reductions(
                errors,
                [r["event_id"] for r in records],
                [r["stint_id"] for r in records],
                n_resamples=n_resamples,
                seed=0,
            )
            contrasts.append({"model": model, "arm": arm, "control": "mean_all", **contrast})
    result = {
        "schema": "apexpinn.quality_anchor_evaluation/v1",
        "status": "COMPLETE_EXPLORATORY",
        "binding": declaration["sha256"],
        "replay_audit_sha256": digest(output / "replay_audit.json"),
        "forecasts_sha256": digest(forecasts),
        "metrics": metrics,
        "contrasts": contrasts,
        "primary": {"model": "M2", "arm": "median_last3", "control": "mean_all"},
        "worst_cases": sorted(rows, key=lambda r: abs(r["y_pred"] - r["y_true"]), reverse=True)[:20],
        "evaluation_s": time.perf_counter() - started,
        "recorded_inference_s": sum(r["recorded_inference_s"] for r in origin_records),
        "interruption_overhead_s": "Unknown: work before a durable origin commit is not measurable",
        "limits": [
            "Post-hoc inspected development folds; no confirmatory claim",
            "Fixed original weights",
            "Original predictive scales retained; no new calibration",
            "G2/P2 remain open",
        ],
    }
    indexed = {(model, arm): {key(row): row for row in records} for (model, arm), records in groups.items()}
    worst_control = sorted(
        groups["M2", "mean_all"], key=lambda r: abs(r["y_pred"] - r["y_true"]), reverse=True
    )[:20]
    result["paired_worst_control_cases"] = [
        {
            "key": list(key(row)),
            "model": model,
            "signed_error_s": {arm: indexed[model, arm][key(row)]["y_pred"] - row["y_true"] for arm in ARMS},
        }
        for row in worst_control
        for model in MODELS
    ]
    write_json(output / "evaluation.json", result)
    write_json(
        output / "evaluation.receipt.json",
        {"sha256": digest(output / "evaluation.json"), "binding": declaration["sha256"]},
    )
    return result


def render_report(output: Path) -> Path:
    """Render saved numerical evidence only; never import a model or invoke the provider."""
    started = time.perf_counter()
    result = json.loads((output / "evaluation.json").read_text())
    receipt = json.loads((output / "evaluation.receipt.json").read_text())
    if receipt != {"sha256": digest(output / "evaluation.json"), "binding": result["binding"]}:
        raise ValueError("saved evaluation receipt mismatch")
    if digest(output / "forecasts.json") != result["forecasts_sha256"]:
        raise ValueError("saved forecasts changed")
    declaration = json.loads((output / "declaration.json").read_text())
    if (
        result["status"] != "COMPLETE_EXPLORATORY"
        or declaration["sha256"] != identity(declaration["binding"])
        or declaration["sha256"] != result["binding"]
        or digest(output / "replay_audit.json") != result["replay_audit_sha256"]
    ):
        raise ValueError("saved evaluation source/replay binding mismatch")
    lines = [
        "# Quality and anchoring exploratory report",
        "",
        f"Status: {result['status']}",
        "",
        "All numbers are Inferred from the hash-bound saved forecasts in forecasts.json.",
        "Primary: M2 median_last3 versus mean_all. Original scientific results remain unchanged.",
        "",
        "| Model | Anchor | N | RMSE (s) | MAE (s) | Bias (s) | CRPS (s) | Coverage 90% | Width 90% (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["metrics"]:
        if row["dimension"] == "pooled":
            lines.append(
                f"| {row['model']} | {row['arm']} | {row['n']} | {row['rmse']:.6f} | "
                f"{row['mae']:.6f} | {row['bias']:.6f} | {row['crps']:.6f} | "
                f"{row['coverage_90']:.2%} | {row['width_90']:.6f} |"
            )
    lines += [
        "",
        "## Paired RMSE reductions",
        "",
        "Race-then-stint bootstrap, conditional on saved models. Positive favors the changed anchor.",
        "",
    ]
    for row in result["contrasts"]:
        lines.append(
            f"- {row['model']}/{row['arm']}: {row['estimate'][0]:.2%}; "
            f"95% interval [{row['ci_low'][0]:.2%}, {row['ci_high'][0]:.2%}]."
        )
    lines += [
        "",
        "## Conditional results",
        "",
        "| Model | Anchor | Stratum | Group | Events | Stints | N | RMSE (s) | Bias (s) | CRPS (s) | "
        "Coverage 90% | Width 90% (s) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["metrics"]:
        if row["dimension"] != "pooled":
            lines.append(
                f"| {row['model']} | {row['arm']} | {row['dimension']} | {row['group']} | "
                f"{row['events']} | {row['stints']} | {row['n']} | {row['rmse']:.6f} | "
                f"{row['bias']:.6f} | {row['crps']:.6f} | {row['coverage_90']:.2%} | {row['width_90']:.6f} |"
            )
    lines += [
        "",
        "## Paired worst original M2 cases",
        "",
        "Signed errors in seconds; cases selected by original-control error only. "
        "All endpoints remain scored.",
        "",
        "| Model | Stint | Origin | mean_all | median_all | mean_last3 | median_last3 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["paired_worst_control_cases"]:
        values = " | ".join(f"{row['signed_error_s'][arm]:.6f}" for arm in ARMS)
        lines.append(f"| {row['model']} | {row['key'][2]} | {row['key'][3]} | {values} |")
    lines += [
        "",
        "Full 50%/90% metrics, worst cases and runtime fields are in evaluation.json.",
        "",
        *[f"- {limit}" for limit in result["limits"]],
        "",
    ]
    path = output / "report.md"
    report_receipt = output / "report_receipt.json"
    if report_receipt.exists():
        rendered = json.loads(report_receipt.read_text())
        if rendered["report_sha256"] != digest(path) or rendered["evaluation_sha256"] != receipt["sha256"]:
            raise ValueError("completed report changed; preserve and inspect it")
    else:
        path.write_text("\n".join(lines), encoding="utf-8")
        write_json(
            report_receipt,
            {
                "report_sha256": digest(path),
                "evaluation_sha256": receipt["sha256"],
                "render_s": time.perf_counter() - started,
            },
        )
    write_json(
        output / "completion.json",
        {
            "status": result["status"],
            "binding": result["binding"],
            "evaluation_sha256": receipt["sha256"],
            "report_receipt_sha256": digest(output / "report_receipt.json"),
        },
    )
    progress_path = output / "progress.json"
    progress = json.loads(progress_path.read_text())
    write_json(
        progress_path, {**progress, "status": result["status"], "updated_at": datetime.now(UTC).isoformat()}
    )
    return path
