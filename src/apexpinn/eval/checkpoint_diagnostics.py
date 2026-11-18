"""Verify the inputs and run frozen-checkpoint diagnostics."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.eval.offset_diagnostic import decompose_error

METHOD = "apexpinn.h2_m1_frozen_diagnostic/v1"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def event(output: Path, name: str, **fields) -> None:
    path = output / "progress.json"
    previous = read(path) if path.exists() else {}
    counts = fields.pop(
        "committed_counts", previous.get("committed_counts", {"shape_batches": 0, "member_controls": 0})
    )
    if name == "shape_committed":
        counts["shape_batches"] += 1
    if name == "controls_committed":
        counts["member_controls"] += fields["forecasts"]
    record = {
        "at": datetime.now(UTC).isoformat(),
        "event": name,
        "committed_counts": counts,
        "last_completed_unit": fields.get("unit", previous.get("last_completed_unit")),
        **fields,
    }
    write_json(output / "progress.json", record)
    print(json.dumps(record, allow_nan=False), flush=True)


def decompose(arrays: dict) -> dict:
    result = decompose_error(*(arrays[k] for k in ("y", "shape", "mask", "offsets")))
    if result["trained_offset_rmse_s"] == 0:
        result["offset_share_of_training_sse"] = None
    return result


def audit_trace(fit: dict, method: dict) -> list[dict]:
    """Use archived scalar rows only; these norms do not describe a summed gradient."""
    weight = fit["conditions"]["parameters"]["physics_weight"]
    weights = {"data": 1.0, "thermal": weight, "wear": weight, "mono": 0.1, "reg": 1e-4, "state": 0.0}
    trace, result = fit["trace"], []
    tol = method["integrity"]
    for row in trace["trace"]:
        coefficients = {
            k: weights[k] * (row["curriculum"] if k in ("thermal", "wear", "mono") else 1.0)
            for k in row["raw"]
        }
        objective = sum(coefficients[k] * v / trace["normalizers"][k] for k, v in row["raw"].items())
        if not np.isclose(
            objective,
            row["objective_before_update"],
            atol=tol["saved_objective_atol"],
            rtol=tol["saved_objective_rtol"],
        ):
            raise ValueError("saved objective does not reconcile")
        norms = row["normalized_gradient_norm"]
        result.append(
            {
                "step": row["step"],
                "raw": row["raw"],
                "objective": objective,
                "weighted_component_gradient_norm": {k: coefficients[k] * v for k, v in norms.items()},
            }
        )
    return result


def cached_unit(output: Path, name: str, binding: dict) -> dict | None:
    path = output / "units" / (name + ".json")
    if not path.exists():
        return None
    record = read(path)
    content = {k: v for k, v in record.items() if k != "content_sha256"}
    if record.get("content_sha256") != identity(content):
        raise ValueError("cached receipt changed")
    if record["binding"] != binding:
        raise ValueError("cached unit identity differs")
    payload = path.parent / record["payload"]
    if payload.name != record["payload"] or digest(payload) != record["payload_sha256"]:
        raise ValueError("cached payload changed")
    return record["summary"]


def save_unit(output: Path, name: str, binding: dict, arrays: dict, summary: dict) -> dict:
    directory = output / "units"
    directory.mkdir(parents=True, exist_ok=True)
    payload = directory / f"{name}_{uuid.uuid4().hex}.npz"
    temporary = payload.with_suffix(".tmp")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, payload)
    content = {
        "schema": "apexpinn.h2_m1_diagnostic_unit/v1",
        "binding": binding,
        "payload": payload.name,
        "payload_sha256": digest(payload),
        "summary": summary,
    }
    write_json(directory / (name + ".json"), {**content, "content_sha256": identity(content)})
    return summary


def shape_plan(ids: list[str], selected: list[str], size: int, *, special: bool) -> list[list[str]]:
    if len(set(ids)) != len(ids) or not ids or (special and not set(selected) <= set(ids)):
        raise ValueError("training-stint membership differs")
    remaining = [s for s in ids if not special or s not in selected]
    return ([selected] if special else []) + [remaining[i : i + size] for i in range(0, len(remaining), size)]


def aggregate(rows: list[dict], expected: list[str], method: dict) -> dict:
    seen = [s for row in rows for s in row["stint_ids"]]
    if len(seen) != len(set(seen)) or set(seen) != set(expected):
        raise ValueError("training coverage is incomplete or duplicated")
    n = sum(row["n_observed_laps"] for row in rows)
    trained = sum(row["trained_offset_rmse_s"] ** 2 * row["n_observed_laps"] for row in rows) / n
    shape = sum(row["profiled_offset_rmse_s"] ** 2 * row["n_observed_laps"] for row in rows) / n
    offset = sum(row["offset_component_mse_s2"] * row["n_observed_laps"] for row in rows) / n
    tol = method["integrity"]
    if not np.isclose(
        trained, shape + offset, atol=tol["decomposition_atol_s2"], rtol=tol["decomposition_rtol"]
    ):
        raise ValueError("aggregate decomposition does not reconcile")
    return {
        "n_stints": len(seen),
        "n_observed_laps": n,
        "trained_offset_rmse_s": float(np.sqrt(trained)),
        "profiled_offset_rmse_s": float(np.sqrt(shape)),
        "offset_component_mse_s2": offset,
        "offset_share_of_training_sse": offset / trained if trained else None,
    }


def check_replay(mean: float, sigma: float, reference: dict, member: int, method: dict) -> None:
    tol = method["integrity"]
    actual = np.array([mean, sigma])
    expected = np.array([reference["member_means_s"][member], reference["member_sigma_s"][member]])
    if (
        sigma < 0
        or not np.isfinite(actual).all()
        or not np.allclose(
            actual, expected, atol=tol["replay_mean_sigma_atol_s"], rtol=tol["replay_mean_sigma_rtol"]
        )
    ):
        raise ValueError("control replay mismatch")


def bind_output(binding: dict, output: Path) -> None:
    declaration = output / "declaration.json"
    if declaration.exists():
        if read(declaration) != binding:
            raise ValueError("output identity differs")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("nonempty output has no compatible identity")
    else:
        write_json(declaration, binding)


def diagnose(context: dict, backend, output: Path, phase: str, *, verify_inputs=None) -> dict:
    """Run a fixed schedule; production callers supply a guarded frozen-model backend."""
    if phase not in ("preflight", "full"):
        raise ValueError("unknown model diagnostic phase")
    method, selection, binding = (context[k] for k in ("method", "selection", "binding"))
    bind_output(binding, output)
    preflight = output / "preflight.json"
    for name in ("preflight.json", "evaluation.json"):
        if (output / name).exists():
            verify_numerical(output, name)
    counts = {"shape_batches": 0, "member_controls": 0}
    for path in sorted((output / "units").glob("*.json")):
        stamp = read(path)["binding"]
        if any(stamp.get(k) != v for k, v in binding.items()):
            raise ValueError("cached unit belongs to another output identity")
        summary = cached_unit(output, path.stem, stamp)
        if stamp["kind"] == "shape":
            counts["shape_batches"] += 1
        else:
            counts["member_controls"] += len(summary["values"])
    event(output, "schedule_start", phase=phase, committed_counts=counts)
    if phase == "full" and (
        not preflight.exists()
        or read(preflight).get("binding") != binding
        or read(preflight).get("status") != "PREFLIGHT_COMPLETE"
    ):
        raise ValueError("full diagnosis requires matching completed preflight")
    checkpoints, replays = [], {}
    stages = ("final_fits",) if phase == "preflight" else ("scale_fits", "final_fits")
    for stage in stages:
        ids = backend.training_ids(stage)
        for member in [0] if phase == "preflight" else method["population"]["members"]:
            special = stage == "final_fits" and member == 0
            groups = shape_plan(
                ids,
                selection["preflight_training_stints"],
                method["runtime"]["shape_batch_max_stints"],
                special=special,
            )
            if phase == "preflight":
                groups = groups[:1]
            loaded, rows = False, []
            for group in groups:
                stamp = {**binding, "stage": stage, "member": member, "stints": group, "kind": "shape"}
                name = "shape_" + identity(stamp)
                summary = cached_unit(output, name, stamp)
                if summary is None:
                    if not loaded:
                        event(output, "load_start", stage=stage, member=member)
                        backend.restore(stage, member)
                        loaded = True
                        event(output, "load_end", stage=stage, member=member)
                    event(output, "shape_start", stage=stage, member=member, stints=group)
                    arrays = backend.arrays(stage, member, group)
                    summary = {
                        **decompose(arrays),
                        "stint_ids": group,
                        "training_noise": backend.training_noise(stage, member),
                    }
                    save_unit(output, name, stamp, arrays, summary)
                    event(output, "shape_committed", stage=stage, member=member, stints=len(group), unit=name)
                rows.append(summary)
            expected = selection["preflight_training_stints"] if phase == "preflight" else ids
            result = {"stage": stage, "member": member, **aggregate(rows, expected, method)}
            if phase == "full":
                noise = rows[0]["training_noise"]
                if any(row["training_noise"] != noise for row in rows):
                    raise ValueError("cached training noise differs across batches")
                tol = method["integrity"]
                actual = np.sqrt(max(result["trained_offset_rmse_s"] ** 2, noise["floor_s2"]))
                if not np.isclose(
                    actual,
                    noise["noise_s"],
                    atol=tol["training_noise_check_atol_s"],
                    rtol=tol["training_noise_check_rtol"],
                ):
                    raise ValueError("full-batch training noise does not reconcile")
            checkpoints.append(result)
            if stage != "final_fits":
                continue
            stamp = {
                **binding,
                "stage": stage,
                "member": member,
                "kind": "controls",
                "controls": selection["control_origins"],
            }
            name = "controls_" + identity(stamp)
            replay = cached_unit(output, name, stamp)
            if replay is None:
                if not loaded:
                    event(output, "load_start", stage=stage, member=member)
                    backend.restore(stage, member)
                    event(output, "load_end", stage=stage, member=member)
                values = []
                for control in selection["control_origins"]:
                    event(output, "replay_start", member=member, key=control["key"])
                    mean, sigma = backend.forecast(member, control)
                    check_replay(mean, sigma, backend.reference(control), member, method)
                    values.append([mean, sigma])
                    event(output, "replay_checked_uncommitted", member=member, key=control["key"])
                replay = {"values": values, "member": member}
                save_unit(output, name, stamp, {"mean_sigma_s": np.asarray(values)}, replay)
                event(output, "controls_committed", member=member, forecasts=len(values), unit=name)
            replays[member] = replay["values"]
    if phase == "full":
        values = np.asarray([replays[m] for m in method["population"]["members"]])
        means = values[:, :, 0].mean(axis=0)
        scales = np.sqrt((values[:, :, 1] ** 2).mean(axis=0) + values[:, :, 0].var(axis=0))
        tol = method["integrity"]
        for i, control in enumerate(selection["control_origins"]):
            reference = backend.reference(control)
            if not np.allclose(
                [means[i], scales[i]],
                [reference["y_pred"], reference["sigma_s"]],
                atol=tol["replay_mean_sigma_atol_s"],
                rtol=tol["replay_mean_sigma_rtol"],
            ):
                raise ValueError("ensemble replay mismatch")
    result = {
        "schema": "apexpinn.h2_m1_diagnostic/v1",
        "status": "PREFLIGHT_COMPLETE" if phase == "preflight" else "COMPLETE",
        "binding": binding,
        "checkpoints": checkpoints,
        "distinct_member_controls": sum(len(v) for v in replays.values()),
        "evidence": "Observed",
        "quantity": "training decomposition and frozen replay integrity",
        "population": "fixed H2/F1 training stages and selected ID/OOD controls",
        "instrument": {"method": METHOD, "optimizer_updates": 0, "new_parameter_gradients": 0},
        "limitations": "Post-result diagnosis, not held-out model improvement or normalization causality.",
    }
    if verify_inputs is not None and verify_inputs()["binding"] != binding:
        raise ValueError("post-evaluation input identity differs")
    numerical = output / ("preflight.json" if phase == "preflight" else "evaluation.json")
    write_json(numerical, result)
    files = {}
    for path in sorted((output / "units").glob("*.json")):
        files[path.relative_to(output).as_posix()] = digest(path)
        payload = path.parent / read(path)["payload"]
        files[payload.relative_to(output).as_posix()] = digest(payload)
    if (output / "trace_audit.json").exists():
        files["trace_audit.json"] = digest(output / "trace_audit.json")
    write_json(
        numerical.with_suffix(".receipt.json"),
        {"numerical_sha256": digest(numerical), "binding": binding, "files_sha256": files},
    )
    event(output, result["status"], checkpoints=len(checkpoints), controls=result["distinct_member_controls"])
    return result


def verify_numerical(output: Path, name: str) -> dict:
    path = output / name
    receipt = read(path.with_suffix(".receipt.json"))
    if digest(path) != receipt["numerical_sha256"] or receipt["binding"] != read(output / "declaration.json"):
        raise ValueError("numerical receipt identity changed")
    for relative, sha in receipt["files_sha256"].items():
        from apexpinn.cloud.transfer import safe_name

        payload = output / safe_name(relative)
        if not payload.is_file() or digest(payload) != sha:
            raise ValueError("numerical receipt payload changed")
    result = read(path)
    if result["binding"] != receipt["binding"]:
        raise ValueError("numerical result identity changed")
    return result


def render_report(output: Path) -> Path:
    """Render committed numbers only. Never construct a backend or replay models."""
    path = output / "evaluation.json"
    if not path.exists():
        path = output / "preflight.json"
    result = verify_numerical(output, path.name)
    lines = [
        "# Frozen H2 M1 diagnostic",
        "",
        f"Status: **{result['status']}**",
        "",
        "Observed saved-checkpoint training diagnostics. No retraining or optimizer updates.",
        "",
        "| Stage | Member | Stints | Laps | Saved-offset RMSE (s) | Shape RMSE (s) | Offset SSE share |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["checkpoints"]:
        share = row["offset_share_of_training_sse"]
        share = "undefined" if share is None else f"{share:.6f}"
        lines.append(
            f"| {row['stage']} | {row['member']} | {row['n_stints']} | {row['n_observed_laps']} | "
            f"{row['trained_offset_rmse_s']:.6f} | {row['profiled_offset_rmse_s']:.6f} | {share} |"
        )
    audit = output / "trace_audit.json"
    if audit.exists():
        lines += [
            "",
            "Saved loss context (`Observed`, `trace_audit.json`, archived pre-update values):",
            "",
            "| Stage | Member | Initial data denominator (s²) | Last raw data RMSE (s) |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for item in read(audit)["checkpoints"]:
            last = item["rows"][-1]
            lines.append(
                f"| {item['stage']} | {item['member']} | {item['normalizers']['data']:.6f} | "
                f"{np.sqrt(last['raw']['data']):.6f} |"
            )
        lines += [
            "",
            "Last logged losses precede the committed checkpoint. Component norms cannot establish",
            "the summed gradient, clipping activation or normalization causality.",
        ]
    lines += [
        "",
        f"Distinct replayed member/control pairs: {result['distinct_member_controls']}.",
        "",
        "Source: `" + path.name + "`, its exact binding and hash-checked `units/` payloads.",
        "Stage populations overlap and must not be pooled. Profiled offsets use training labels only.",
        result["limitations"],
        "G2 and P2 remain open. No predictor freeze or causal remedy is established.",
    ]
    report = output / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        output / "report_receipt.json", {"numerical_sha256": digest(path), "report_sha256": digest(report)}
    )
    return report
