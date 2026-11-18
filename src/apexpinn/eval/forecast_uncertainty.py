"""Resumable uncertainty of frozen F1 forecasts. No model, JAX or fitting imports."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.cloud.transfer import safe_name
from apexpinn.eval.circuit_validation_report import cluster_weights, summarize

MODELS = ("M1", "B1", "B3")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def make_population(records: list[dict]) -> dict:
    """Aggregate fixed squared errors exactly as the existing bootstrap does, without drawing."""
    metrics = summarize(records, models=MODELS)
    if metrics["folds"] != ["F1"] or metrics["phi"] != 0.06:
        raise ValueError("only the frozen F1/mid population is supported")
    contrasts = [c for c in metrics["contrasts"] if c["fold"] is None]
    keys = sorted({(r["event_id"], r["stint_id"]) for r in records})
    index = {key: i for i, key in enumerate(keys)}
    totals = {}
    for row in records:
        key = row["model"], row["horizon"], row["conditions"]["h2_role"]
        sums, counts = totals.setdefault(key, (np.zeros(len(keys)), np.zeros(len(keys))))
        i = index[row["event_id"], row["stint_id"]]
        sums[i] += (row["y_pred"] - row["y_true"]) ** 2
        counts[i] += 1
    return {
        "metrics": metrics,
        "contrasts": contrasts,
        "keys": keys,
        "totals": totals,
        "clusters": [{"event_id": e, "stint_id": s} for e, s in keys],
    }


def draw(population: dict, rng: np.random.Generator) -> list[float | None]:
    weights = cluster_weights(population["clusters"], rng)
    w = np.asarray([weights[key] for key in population["keys"]])
    ratios = {}
    for model in MODELS:
        for horizon in {c["horizon"] for c in population["contrasts"]}:
            errors = []
            for role in ("id", "ood"):
                sums, counts = population["totals"].get(
                    (model, horizon, role), (np.zeros(len(w)), np.zeros(len(w)))
                )
                n = float(counts @ w)
                errors.append(float(sums @ w) / n if n else None)
            a, b = errors
            ratios[model, horizon] = (
                math.sqrt(b / a)
                if a is not None and b is not None and a > 0 and b > 0 and np.isfinite([a, b]).all()
                else None
            )
    output = []
    for c in population["contrasts"]:
        a, b = ratios[c["engine"], c["horizon"]], ratios[c["baseline"], c["horizon"]]
        output.append(None if a is None or b is None else math.log(a) - math.log(b))
    return output


def intervals(population: dict, samples: list[list], seed: int) -> list[dict]:
    output = []
    for i, contrast in enumerate(population["contrasts"]):
        valid = [row[i] for row in samples if row[i] is not None]
        complete = len(valid) == len(samples)
        output.append(
            {
                **contrast,
                "n_resamples": len(samples),
                "valid_replicates": len(valid),
                "seed": seed,
                "ci95_per_comparison": np.quantile(valid, [0.025, 0.975]).tolist() if complete else None,
                "status": "COMPLETE" if complete else "INCOMPLETE",
                "resampling": "global original event then stint; shared across models/roles/folds",
            }
        )
    return output


def progress(output: Path, event: str, **fields) -> None:
    record = {"at": datetime.now(UTC).isoformat(), "event": event, **fields}
    write_json(output / "progress.json", record)
    print(json.dumps(record, allow_nan=False), flush=True)


def load_state(output: Path, binding: dict) -> tuple[dict | None, dict | None]:
    pointer = output / "latest.json"
    if not pointer.exists():
        if list((output / "checkpoints").glob("*.json")):
            raise ValueError("checkpoint history has no committed pointer; preserve it")
        return None, None
    latest = read(pointer)
    cursor, current, descendant = latest, None, None
    visited = set()
    while cursor is not None:
        name = safe_name(cursor["file"])
        if "/" in name or name in visited:
            raise ValueError("invalid checkpoint chain")
        visited.add(name)
        path = output / "checkpoints" / name
        if digest(path) != cursor["sha256"]:
            raise ValueError("checkpoint hash changed")
        state = read(path)
        if state["binding"] != binding or state["completed"] != len(state["samples"]):
            raise ValueError("checkpoint identity/count differs")
        if state["completed"] != cursor["completed"] or state["completed"] < 1:
            raise ValueError("checkpoint pointer count differs")
        if descendant is not None and (
            state["completed"] >= descendant["completed"]
            or state["samples"] != descendant["samples"][: state["completed"]]
        ):
            raise ValueError("checkpoint sample prefix differs")
        if current is None:
            current = state
        descendant = state
        cursor = state["previous"]
    return current, latest


def save_state(output: Path, state: dict) -> dict:
    name = f"state_{state['completed']:06d}_{identity(state)}.json"
    path = output / "checkpoints" / name
    if path.exists():
        if read(path) != state:
            raise ValueError("existing checkpoint changed")
    else:
        write_json(path, state)
    pointer = {"file": name, "sha256": digest(path), "completed": state["completed"]}
    write_json(output / "latest.json", pointer)
    return pointer


def verify_numerical(output: Path, name: str) -> dict:
    path = output / name
    receipt = read(path.with_suffix(".receipt.json"))
    binding = read(output / "declaration.json")
    if digest(path) != receipt["sha256"] or receipt["binding"] != binding:
        raise ValueError("numerical receipt identity differs")
    checkpoint = output / "checkpoints" / safe_name(receipt["checkpoint"]["file"])
    if digest(checkpoint) != receipt["checkpoint"]["sha256"]:
        raise ValueError("numerical checkpoint changed")
    if digest(output / "point_metrics.json") != receipt["point_metrics_sha256"]:
        raise ValueError("numerical point metrics changed")
    state, _ = load_state(output, binding)
    result = read(path)
    snapshot = read(checkpoint)
    if (
        result["binding"] != binding
        or snapshot["binding"] != binding
        or snapshot["completed"] != result["completed_resamples"]
        or state["completed"] < snapshot["completed"]
        or snapshot["samples"] != state["samples"][: snapshot["completed"]]
    ):
        raise ValueError("numerical checkpoint prefix differs")
    return result


def execute(
    population: dict, method: dict, binding: dict, output: Path, phase: str, *, verify_inputs=None
) -> dict:
    """Pure execution core; production callers enforce hosted CPU execution before calling."""
    if phase not in ("preflight", "full"):
        raise ValueError("unsupported sampling phase")
    declaration = output / "declaration.json"
    if declaration.exists():
        if read(declaration) != binding:
            raise ValueError("output identity differs")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("nonempty output has no compatible identity")
    else:
        write_json(declaration, binding)
    point_path = output / "point_metrics.json"
    if point_path.exists() and read(point_path) != population["metrics"]:
        raise ValueError("saved point population differs")
    write_json(point_path, population["metrics"])
    for name in ("preflight.json", "evaluation.json"):
        if (output / name).exists():
            verify_numerical(output, name)
    spec = method["bootstrap"]
    if phase == "full" and (
        not (output / "preflight.json").exists()
        or verify_numerical(output, "preflight.json")["status"] != "PREFLIGHT_COMPLETE"
    ):
        raise ValueError("full sampling requires matching completed preflight")
    rng = np.random.default_rng(spec["seed"])
    state, pointer = load_state(output, binding)
    samples = [] if state is None else state["samples"]
    if state is not None:
        rng.bit_generator.state = state["rng_state"]
    target = spec["preflight_resamples"] if phase == "preflight" else spec["resamples"]
    if len(samples) > target:
        if phase == "preflight":
            return verify_numerical(output, "preflight.json")
        raise ValueError("checkpoint exceeds declared budget")
    if any(
        len(row) != len(population["contrasts"]) or any(v is not None and not np.isfinite(v) for v in row)
        for row in samples
    ):
        raise ValueError("checkpoint contrast shape/value differs")
    progress(output, "SAMPLING_START", completed=len(samples), target=target, phase=phase)
    while len(samples) < target:
        samples.append(draw(population, rng))
        if len(samples) % spec["checkpoint_every"] == 0 or len(samples) == target:
            state = {
                "binding": binding,
                "completed": len(samples),
                "samples": samples.copy(),
                "rng_state": rng.bit_generator.state,
                "previous": pointer,
            }
            pointer = save_state(output, state)
            progress(
                output,
                "CHECKPOINT_COMMITTED",
                completed=len(samples),
                target=target,
                undefined_by_comparison=[
                    sum(row[i] is None for row in samples) for i in range(len(population["contrasts"]))
                ],
            )
    if verify_inputs is not None and verify_inputs()["binding"] != binding:
        raise ValueError("post-compute input identity differs")
    contrasts = None if phase == "preflight" else intervals(population, samples, spec["seed"])
    result = {
        "schema": "apexpinn.h2_f1_saved_uncertainty/v1",
        "status": "PREFLIGHT_COMPLETE" if phase == "preflight" else "COMPLETE",
        "interval_status": "NOT ESTABLISHED"
        if contrasts is None
        else "COMPLETE"
        if all(c["status"] == "COMPLETE" for c in contrasts)
        else "INCOMPLETE_REPLICATES",
        "binding": binding,
        "completed_resamples": len(samples),
        "contrasts": contrasts,
        "quantity": "log(OOD/ID RMSE) M1 minus baseline; dimensionless",
        "population": "Frozen F1/mid M1/B1/B3 matched ID/OOD forecasts",
        "conditions": "fixed ensembles; event-then-stint weights shared across models/roles",
        "evidence": "Observed",
        "primary_horizon": 5,
        "new_model_fits": 0,
        "new_model_predictions": 0,
        "G2": "NOT ESTABLISHED",
        "P2": "USER DECISION PENDING",
    }
    path = output / ("preflight.json" if phase == "preflight" else "evaluation.json")
    write_json(path, result)
    write_json(
        path.with_suffix(".receipt.json"),
        {
            "sha256": digest(path),
            "binding": binding,
            "checkpoint": pointer,
            "point_metrics_sha256": digest(point_path),
        },
    )
    progress(output, result["status"], completed=len(samples), interval_status=result["interval_status"])
    return result


def render_report(output: Path) -> Path:
    """Render committed saved statistics only, without creating a random generator."""
    name = "evaluation.json" if (output / "evaluation.json").exists() else "preflight.json"
    result = verify_numerical(output, name)
    metrics = read(output / "point_metrics.json")
    lines = [
        "# Saved F1 pilot uncertainty",
        "",
        f"Execution: **{result['status']}**.",
        f"Interval status: **{result['interval_status']}**.",
        f"Completed replicates: {result['completed_resamples']}.",
        "",
        "Observed point metrics from frozen matched forecasts. Horizon 5 is primary.",
        "",
        "| Model | Horizon | ID N | OOD N | ID RMSE (s) | OOD RMSE (s) | OOD/ID |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics["ratios"]:
        if row["fold"] != "F1":
            continue
        a, b = row["role_scores"]["id"], row["role_scores"]["ood"]
        lines.append(
            f"| {row['model']} | {row['horizon']} | {a['n']} | {b['n']} | "
            f"{a['rmse_s']:.6f} | {b['rmse_s']:.6f} | {row['ratio']:.6f} |"
        )
    lines += [
        "",
        "| Comparison | Horizon | Log-ratio contrast | Valid draws | Per-comparison 95% CI | Status |",
        "| :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    if result["contrasts"] is None:
        lines += ["| Preflight only | | | | NOT ESTABLISHED | Full execution pending |"]
    else:
        for c in result["contrasts"]:
            lines.append(
                f"| {c['engine']}/{c['baseline']} | {c['horizon']} | {c['log_ratio_contrast']:.6f} | "
                f"{c['valid_replicates']} | {c['ci95_per_comparison']} | {c['status']} |"
            )
    lines += [
        "",
        "Source: `" + name + "`, its receipt, immutable checkpoint history and `point_metrics.json`.",
        "Negative contrasts favor M1 on the relative ratio only. Retain its adverse absolute errors.",
        "Intervals condition on fixed ensembles/F1; they exclude retraining uncertainty and full-H2 claims.",
        "Intervals are per comparison, not simultaneous. Undefined draws are retained, never redrawn.",
        "This is not predictive-band recalibration, G2 acceptance, a P2 decision or model improvement.",
    ]
    path = output / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        output / "report_receipt.json",
        {"report_sha256": digest(path), "numerical_sha256": digest(output / name)},
    )
    return path
