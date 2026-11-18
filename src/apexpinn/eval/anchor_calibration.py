"""Replay checkpoints and paired reports for the declared clean F3 calibration follow-up."""

from __future__ import annotations

import copy
import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.eval.calibration import apply_calibrator, event_weights, fit_calibrator
from apexpinn.eval.fold_review import distribution_scores, key, summarize
from apexpinn.eval.quality_anchor import anchor_predictions, check_replay

ROLES = ("calibration", "outer_test")


def _sealed(payload: dict) -> dict:
    return {**payload, "sha256": identity(payload)}


def _read_sealed(path: Path) -> dict:
    record = json.loads(path.read_text())
    if record["sha256"] != identity({k: v for k, v in record.items() if k != "sha256"}):
        raise ValueError(f"saved artifact changed: {path.name}")
    return record


def validate_roles(cases: dict, method: dict, plan: dict) -> None:
    """Reject population substitution before requesting any shape or calibration estimate."""
    if set(cases) != set(ROLES):
        raise ValueError("exact calibration and outer_test roles required")
    if (
        plan["outer_fold"] != "F3"
        or plan["calibration_fold"] != "F5"
        or set(plan["outer_circuits"]) & set(plan["calibration_circuits"])
    ):
        raise ValueError("calibration and comparison circuit roles overlap or differ")
    seen = set()
    for role in ROLES:
        fold = plan["calibration_fold"] if role == "calibration" else plan["outer_fold"]
        circuits = plan["calibration_circuits"] if role == "calibration" else plan["outer_circuits"]
        if not cases[role]:
            raise ValueError("empty declared role")
        for row in cases[role]:
            year, circuit = row["event_id"].split("_", 1)
            if (
                row["fold"] != fold
                or row["conditions"].get("data_role") != role
                or row["conditions"].get("outer_fold") != "F3"
                or row["horizon"] != 5
                or row["phi"] != method["phi"]
                or circuit not in circuits
                or int(year) not in (2023, 2024)
                or row["instrument"]["model_hash"] != method["parent_ensemble_sha256"]
                or row["instrument"]["normalization_numeric_sha256"]
                != method["parent_normalization_numeric_sha256"]
            ):
                raise ValueError("reference role, source identity or development population differs")
            if key(row) in seen:
                raise ValueError("duplicate source endpoint")
            seen.add(key(row))


def _anchored(reference: dict, supplied: dict, method: dict) -> tuple[dict, dict]:
    prediction = anchor_predictions(**supplied["shape"], t0=reference["t0"])
    differences = check_replay(
        reference,
        prediction["means"]["mean_all"],
        prediction["control_scales"],
        atol=method["execution"]["replay_atol_s"],
    )
    row = copy.deepcopy(reference)
    means = np.asarray(prediction["means"]["median_last3"])
    scales = np.asarray(reference["member_sigma_s"])
    row.update(
        model="M2/median_last3_raw",
        arm="median_last3_raw",
        member_means_s=means.tolist(),
        y_pred=float(means.mean()),
        sigma_s=float(np.sqrt(np.mean(scales**2) + np.var(means))),
    )
    row["conditions"]["model"] = row["model"]
    row["conditions"]["anchor_method"] = method["method_id"]
    return row, differences


def _origin(output: Path, reference: dict, source, binding: str, method: dict, *, allow_new: bool):
    path = output / "origins" / (identity(key(reference)) + ".json")
    if path.exists():
        record = _read_sealed(path)
        if record["binding"] != binding or record["reference"] != reference:
            raise ValueError("origin checkpoint belongs to different inputs")
        _, differences = _anchored(reference, record["supplied"], method)
        if record["differences_s"] != differences:
            raise ValueError("origin replay proof changed")
        return record, False
    if not allow_new:
        return None, False
    started = time.perf_counter()
    supplied = source(reference)
    _, differences = _anchored(reference, supplied, method)
    record = _sealed(
        {
            "binding": binding,
            "reference": reference,
            "supplied": supplied,
            "differences_s": differences,
            "inference_elapsed_s": time.perf_counter() - started,
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    write_json(path, record)
    return record, True


def _recipe(output: Path, rows: list[dict], source, binding: str, method: dict) -> dict:
    path = output / "calibrator.json"
    population_sha = identity(rows)
    if path.exists():
        saved = _read_sealed(path)
        if saved["binding"] != binding or saved["calibration_rows_sha256"] != population_sha:
            raise ValueError("frozen calibrator belongs to different calibration data")
        return saved
    # The existing estimator enforces hosted execution and explicit calibration roles.
    spec = {
        **method,
        "calibrator": {
            **method["calibrator"],
            "minimum_events_per_horizon": method["calibrator"]["minimum_events"],
        },
    }
    recipe = fit_calibrator(rows, source.plan, spec)
    saved = _sealed(
        {
            "binding": binding,
            "calibration_rows_sha256": population_sha,
            "recipe": recipe,
            "calibration_keys": [list(key(r)) for r in rows],
            "weights": event_weights([r["event_id"] for r in rows]).tolist(),
        }
    )
    write_json(path, saved)
    return saved


def _metrics(rows: list[dict]) -> list[dict]:
    scores = distribution_scores(rows)
    partitions = defaultdict(list)
    for i, row in enumerate(rows):
        for dimension, label in (
            ("pooled", "all"),
            ("event", row["event_id"]),
            ("circuit", row["event_id"].split("_", 1)[1]),
            ("compound", row["compound"]),
        ):
            partitions[dimension, label].append(i)
    metrics = []
    for (dimension, label), indices in sorted(partitions.items()):
        selected = [rows[i] for i in indices]
        metrics.append(
            {
                "dimension": dimension,
                "group": label,
                "events": len({r["event_id"] for r in selected}),
                "stints": len({r["stint_id"] for r in selected}),
                **summarize(scores, np.asarray(indices)),
            }
        )
    events = [m for m in metrics if m["dimension"] == "event"]
    equal = {
        name: float(np.mean([e[name] for e in events]))
        for name in ("mae", "bias", "crps", "coverage_50", "coverage_90", "width_50", "width_90")
    }
    equal["rmse"] = float(np.sqrt(np.mean([e["rmse"] ** 2 for e in events])))
    metrics.append(
        {
            "dimension": "equal_event",
            "group": "all",
            "events": len(events),
            "n": len(rows),
            "stints": len({r["stint_id"] for r in rows}),
            **equal,
        }
    )
    return metrics


def _evaluate(output: Path, records: dict, recipe: dict, binding: str, method: dict, plan: dict) -> dict:
    evaluation = output / "evaluation.json"
    if evaluation.exists():
        return verify_evaluation(output)
    raw = [_anchored(r["reference"], r["supplied"], method)[0] for r in records["outer_test"]]
    scaled = apply_calibrator(raw, recipe["recipe"])
    for a, b in zip(raw, scaled, strict=True):
        b["model"] = b["conditions"]["model"] = "M2/median_last3_scaled"
        b["arm"] = "median_last3_scaled"
        if not np.isclose(a["y_pred"], np.mean(b["member_means_s"]), atol=1e-10, rtol=0):
            raise ValueError("scale correction changed the point forecast")
    write_json(output / "forecasts.json", raw + scaled)
    metrics = [
        {"arm": arm, **row}
        for arm, rows in (("median_last3_raw", raw), ("median_last3_scaled", scaled))
        for row in _metrics(rows)
    ]
    for arm in ("median_last3_raw", "median_last3_scaled"):
        for circuit in sorted(set(plan["outer_circuits"]) - {r["event_id"].split("_", 1)[1] for r in raw}):
            metrics.append(
                {
                    "arm": arm,
                    "dimension": "circuit",
                    "group": circuit,
                    "status": "NO_ELIGIBLE_H5_ORIGINS",
                    "n": 0,
                    "events": 0,
                    "stints": 0,
                }
            )
    files = {
        "declaration.json": digest(output / "declaration.json"),
        "calibrator.json": digest(output / "calibrator.json"),
        "preflight.json": digest(output / "preflight.json"),
        "forecasts.json": digest(output / "forecasts.json"),
    }
    files.update(
        {
            "origins/" + identity(key(r["reference"])) + ".json": digest(
                output / "origins" / (identity(key(r["reference"])) + ".json")
            )
            for group in records.values()
            for r in group
        }
    )
    result = _sealed(
        {
            "schema": "apexpinn.anchor_calibration_evaluation/v1",
            "binding": binding,
            "status": "COMPLETE_EXPLORATORY",
            "evidence": "Observed",
            "method_id": method["method_id"],
            "metrics": metrics,
            "scale_factor": recipe["recipe"]["factors"]["5"],
            "population": {role: len(records[role]) for role in ROLES},
            "files_sha256": files,
            "new_model_fits": 0,
            "optimizer_updates": 0,
            "scale_estimation_runs": 1,
            "G2": "NOT ESTABLISHED",
            "P2": "USER DECISION",
            "confidence_intervals": "NOT RUN",
        }
    )
    write_json(evaluation, result)
    return result


def verify_evaluation(output: Path) -> dict:
    result = _read_sealed(output / "evaluation.json")
    if (
        result["schema"] != "apexpinn.anchor_calibration_evaluation/v1"
        or result["status"] != "COMPLETE_EXPLORATORY"
    ):
        raise ValueError("completed anchor-calibration evaluation required")
    for name, expected in result["files_sha256"].items():
        if digest(output / name) != expected:
            raise ValueError(f"evaluation source changed: {name}")
    return result


def render_report(output: Path) -> dict:
    """Render saved scores only. No runtime, model inference, scale fit or resampling."""
    result = verify_evaluation(output)
    lines = [
        "# Clean F3 anchor calibration",
        "",
        "Observed source: evaluation.json, hash-bound saved metrics.",
        "Exploratory development comparison; prior F3 outcomes were already reviewed.",
        "",
        f"F5 calibration origins: {result['population']['calibration']}; "
        f"F3 comparison origins: {result['population']['outer_test']}.",
        f"Frozen h5 scale: {result['scale_factor']:.8g}. No new neural fits or optimizer updates.",
        "",
        "| Arm | Dimension | Group | Origins | Events | Stints | RMSE (s) | CRPS (s) | "
        "50% coverage | 90% coverage | 50% width (s) | 90% width (s) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["metrics"]:
        fields = [
            f"{row[k]:.6f}" if k in row else "unavailable"
            for k in ("rmse", "crps", "coverage_50", "coverage_90", "width_50", "width_90")
        ]
        lines.append(
            f"| {row['arm']} | {row['dimension']} | {row['group']} | {row['n']} | "
            f"{row['events']} | {row['stints']} | " + " | ".join(fields) + " |"
        )
    lines += [
        "",
        "Exact mixture scores; nominal levels do not imply circuit-conditional coverage guarantees.",
        "MAE and bias (prediction minus observation) are retained in evaluation.json.",
        "Point predictions are unchanged by scaling. No new confidence intervals were estimated.",
        "Monaco is not in F3; its coverage is not evaluated here. Montreal has no eligible h5 targets.",
        "No G2/P2, predictor freeze, simulator, temporal-holdout or publication claim.",
        "",
    ]
    text = "\n".join(lines)
    path = output / "report.md"
    if path.exists() and path.read_text() != text:
        raise ValueError("existing report changed; preserve it and use a new report version")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    receipt = {
        "evaluation_sha256": digest(output / "evaluation.json"),
        "report_sha256": digest(path),
        "binding": result["binding"],
    }
    receipt_path = output / "report_receipt.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != receipt:
        raise ValueError("report receipt changed")
    write_json(receipt_path, receipt)
    write_json(output / "completion.json", {"status": "COMPLETE_EXPLORATORY", **receipt})
    return receipt


def run_experiment(
    source, output: Path, binding_data: dict, *, preflight: bool, max_new: int | None = None
) -> dict:
    """Resume compatible origin caches, then freeze calibration before any outer scoring."""
    if max_new is not None and (max_new < 1 or preflight):
        raise ValueError("positive cooperative budgets apply only to full execution")
    method, cases = binding_data["method"], source.cases
    validate_roles(cases, method, source.plan)
    binding = identity(binding_data)
    declaration = output / "declaration.json"
    if declaration.exists():
        if json.loads(declaration.read_text()) != {"binding": binding_data, "sha256": binding}:
            raise ValueError("run identity changed; use separate outputs")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("nonempty output has no matching declaration")
        write_json(declaration, {"binding": binding_data, "sha256": binding})
    expected_paths = {identity(key(r)) + ".json" for rows in cases.values() for r in rows}
    if any(p.name not in expected_paths for p in (output / "origins").glob("*.json")):
        raise ValueError("unexpected origin checkpoint outside the declared population")
    selected = {
        role: sorted(cases[role], key=key)[: method["execution"]["preflight_origins_per_role"]]
        for role in ROLES
    }
    if any(len(v) != method["execution"]["preflight_origins_per_role"] for v in selected.values()):
        raise ValueError("too few references for the declared bounded preflight")
    proof_path = output / "preflight.json"
    if not preflight:
        if not proof_path.exists():
            raise ValueError("run the bounded preflight before full execution")
        proof = _read_sealed(proof_path)
        if proof["binding"] != binding or proof["keys"] != {
            role: [list(key(r)) for r in selected[role]] for role in ROLES
        }:
            raise ValueError("preflight binding or selected source keys changed")
        for name, expected in proof["origin_sha256"].items():
            if digest(output / "origins" / name) != expected:
                raise ValueError("preflight origin changed")
    work = selected if preflight else cases
    records, new, complete = {}, 0, True
    for role in ROLES:
        records[role] = []
        for reference in sorted(work[role], key=key):
            record, created = _origin(
                output, reference, source, binding, method, allow_new=max_new is None or new < max_new
            )
            if record is None:
                complete = False
                continue
            new += created
            records[role].append(record)
            if created:
                print(
                    f"{role}: {len(records[role])}/{len(work[role])} replayed; "
                    f"origin wall time {record['inference_elapsed_s']:.3f}s",
                    flush=True,
                )
            write_json(
                output / "progress.json",
                {
                    "status": "PREFLIGHT" if preflight else "REPLAYING",
                    "binding": binding,
                    "completed_origins": sum(len(v) for v in records.values()),
                    "expected_origins": sum(len(v) for v in cases.values()),
                    "new_origins_this_invocation": new,
                    "updated_at": datetime.now(UTC).isoformat(),
                    "new_model_fits": 0,
                    "optimizer_updates": 0,
                },
            )
        if role == "calibration" and not preflight and len(records[role]) == len(cases[role]):
            progress = json.loads((output / "progress.json").read_text())
            write_json(output / "progress.json", {**progress, "status": "FREEZING_CALIBRATION"})
            cal_rows = [_anchored(r["reference"], r["supplied"], method)[0] for r in records[role]]
            _recipe(output, cal_rows, source, binding, method)
    source.verify_immutable()
    if preflight:
        hashes = {
            identity(key(r["reference"])) + ".json": digest(
                output / "origins" / (identity(key(r["reference"])) + ".json")
            )
            for group in records.values()
            for r in group
        }
        proof = _sealed(
            {
                "status": "PASS_PREFLIGHT_ONLY",
                "binding": binding,
                "keys": {role: [list(key(r)) for r in selected[role]] for role in ROLES},
                "origin_sha256": hashes,
                "origin_elapsed_s": {
                    role: [r["inference_elapsed_s"] for r in records[role]] for role in ROLES
                },
                "full_runtime": "NOT ESTABLISHED; compilation and history lengths affect scaling",
                "scale_estimation": "NOT RUN",
                "new_model_fits": 0,
            }
        )
        if proof_path.exists() and _read_sealed(proof_path) != proof:
            raise ValueError("completed preflight proof changed")
        write_json(proof_path, proof)
        if (output / "completion.json").exists():
            verify_evaluation(output)
            write_json(
                output / "progress.json",
                {
                    "status": "COMPLETE_EXPLORATORY",
                    "binding": binding,
                    "completed_origins": sum(len(v) for v in cases.values()),
                    "expected_origins": sum(len(v) for v in cases.values()),
                    "new_model_fits": 0,
                    "optimizer_updates": 0,
                    "scale_estimation_runs": 1,
                },
            )
        else:
            write_json(
                output / "progress.json",
                {
                    "status": proof["status"],
                    "binding": binding,
                    "completed_origins": sum(len(v) for v in records.values()),
                    "expected_origins": sum(len(v) for v in cases.values()),
                    "scale_estimation": "NOT RUN",
                    "new_model_fits": 0,
                    "optimizer_updates": 0,
                },
            )
        return proof
    if not complete:
        result = {
            "status": "PARTIAL",
            "binding": binding,
            "completed_origins": sum(len(v) for v in records.values()),
            "expected_origins": sum(len(v) for v in cases.values()),
            "new_model_fits": 0,
            "optimizer_updates": 0,
            "new_origins_this_invocation": new,
        }
        write_json(output / "progress.json", result)
        return result
    recipe = _read_sealed(output / "calibrator.json")
    write_json(
        output / "progress.json",
        {
            "status": "EVALUATING",
            "binding": binding,
            "completed_origins": sum(len(v) for v in records.values()),
            "expected_origins": sum(len(v) for v in cases.values()),
        },
    )
    result = _evaluate(output, records, recipe, binding, method, source.plan)
    write_json(
        output / "progress.json",
        {"status": "RENDERING", "binding": binding, "evaluation_sha256": digest(output / "evaluation.json")},
    )
    render_report(output)
    write_json(
        output / "progress.json",
        {
            "status": result["status"],
            "binding": binding,
            "completed_origins": sum(result["population"].values()),
            "new_model_fits": 0,
            "optimizer_updates": 0,
            "scale_estimation_runs": 1,
        },
    )
    return {
        "status": result["status"],
        "population": result["population"],
        "scale_factor": result["scale_factor"],
    }
