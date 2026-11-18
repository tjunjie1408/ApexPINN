"""Artifact-only grouped-fold review. Never loads models or executes forecasts/fits."""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import ndtr, ndtri

CORE = (
    "models/ode_model.py",
    "models/ensemble.py",
    "models/stints.py",
    "physics/residuals.py",
    "train/trainer.py",
    "eval/protocol.py",
    "eval/metrics.py",
    "eval/bootstrap.py",
    "data/guards.py",
    "data/gold.py",
)
HORIZONS = (1, 3, 5, 10)
MODELS = ("M2", "B0", "B1", "B2", "B3")


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            sha.update(block)
    return sha.hexdigest()


def read_archive(path: Path, receipt: Path) -> tuple[zipfile.ZipFile, dict]:
    expected = json.loads(receipt.read_text())
    if digest(path) != expected["sha256"]:
        raise ValueError(f"archive checksum mismatch: {path}")
    archive = zipfile.ZipFile(path)
    try:
        names = archive.namelist()
        manifest = json.loads(archive.read("bundle_manifest.json"))
        if len(names) != len(set(names)) or set(names) != set(manifest["files"]) | {"bundle_manifest.json"}:
            raise ValueError("duplicate/unmanifested archive payloads")
        if manifest["files"] != expected["files"]:
            raise ValueError("internal/external manifest mismatch")
        for name, record in manifest["files"].items():
            content = archive.read(name)
            if len(content) != record["bytes"] or hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise ValueError(f"archive payload mismatch: {name}")
    except Exception:
        archive.close()
        raise
    return archive, {"path": str(path), "sha256": expected["sha256"], "payloads": len(manifest["files"])}


def key(row: dict) -> tuple:
    return tuple(row[name] for name in ("fold", "event_id", "stint_id", "t0", "horizon", "phi"))


def pair_rows(reference: list[dict], candidate: list[dict]) -> list[dict]:
    """Fail on any mismatch, including extra rows. Never repair by intersection."""
    left, right = ({key(row): row for row in rows} for rows in (reference, candidate))
    if len(left) != len(reference) or len(right) != len(candidate) or left.keys() != right.keys():
        raise ValueError("pairing requires identical unique keys")
    for identity, a in left.items():
        b = right[identity]
        if any(a[name] != b[name] for name in ("y_true", "population", "quantity", "target_stint_lap")):
            raise ValueError("paired target/population mismatch")
        if {k: v for k, v in a["conditions"].items() if k != "model"} != {
            k: v for k, v in b["conditions"].items() if k != "model"
        }:
            raise ValueError("paired conditions mismatch")
        for name in ("gold_hash", "normalization_hash", "evaluated_fold"):
            if a["instrument"][name] != b["instrument"][name]:
                raise ValueError("paired provenance mismatch")
    return [right[key(row)] for row in reference]


def distribution_scores(rows: list[dict]) -> dict[str, np.ndarray]:
    """Vectorized exact equal-weight Gaussian-mixture scores, with positive saved scales."""
    y = np.array([r["y_true"] for r in rows], dtype=np.float64)
    prediction = np.array([r["y_pred"] for r in rows], dtype=np.float64)
    means = np.array([r["member_means_s"] for r in rows], dtype=np.float64)
    scales = np.array([r["member_sigma_s"] for r in rows], dtype=np.float64)
    sigma = np.array([r["sigma_s"] for r in rows], dtype=np.float64)
    if means.ndim != 2 or scales.shape != means.shape or means.shape[0] != len(y):
        raise ValueError("mixture components must have matching row/member shapes")
    if not all(np.isfinite(a).all() for a in (y, prediction, means, scales, sigma)) or np.any(scales <= 0):
        raise ValueError("this saved-mixture review requires finite inputs and positive component scales")
    if not np.allclose(means.mean(axis=1), prediction, atol=1e-9, rtol=0):
        raise ValueError("ensemble means do not match saved forecasts")
    mixture_variance = np.mean(scales**2, axis=1) + np.var(means, axis=1)
    if not np.allclose(mixture_variance, sigma**2, atol=1e-8, rtol=1e-10):
        raise ValueError("saved uncertainty is not exact mixture variance")

    def absolute_normal(delta, scale):
        z = delta / scale
        return scale * np.sqrt(2 / np.pi) * np.exp(-0.5 * z**2) + delta * (2 * ndtr(z) - 1)

    first = absolute_normal(means - y[:, None], scales).mean(axis=1)
    second = absolute_normal(
        means[:, :, None] - means[:, None, :], np.hypot(scales[:, :, None], scales[:, None, :])
    ).mean(axis=(1, 2))
    result = {"error": prediction - y, "prediction": prediction, "crps": np.maximum(first - second / 2, 0)}

    def quantile(probability):
        component = means + scales * ndtri(probability)
        lower, upper = component.min(axis=1), component.max(axis=1)
        for _ in range(64):
            midpoint = lower + (upper - lower) / 2
            move_upper = ndtr((midpoint[:, None] - means) / scales).mean(axis=1) >= probability
            upper = np.where(move_upper, midpoint, upper)
            lower = np.where(move_upper, lower, midpoint)
        return upper

    for level in (50, 90):
        tail = (1 - level / 100) / 2
        lower, upper = quantile(tail), quantile(1 - tail)
        result[f"coverage_{level}"] = (y >= lower) & (y <= upper)
        result[f"width_{level}"] = upper - lower
    return result


def summarize(scores: dict[str, np.ndarray], indices: np.ndarray) -> dict:
    error = scores["error"][indices]
    absolute = np.abs(error)
    return {
        "n": len(indices),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(absolute.mean()),
        "bias": float(error.mean()),
        "p95_absolute_error": float(np.quantile(absolute, 0.95)),
        "max_absolute_error": float(absolute.max()),
        **{
            name: float(values[indices].mean())
            for name, values in scores.items()
            if name not in ("error", "prediction")
        },
    }


def bootstrap_reductions(
    errors: np.ndarray, races: list[str], stints: list[str], *, n_resamples: int = 2000, seed: int = 0
) -> dict:
    """Same race-then-stint RNG draws as paired_bootstrap_rel_rmse; sufficient-statistic sums."""
    if errors.ndim != 2 or errors.shape[1] < 2 or len(races) != len(errors) or len(stints) != len(errors):
        raise ValueError("aligned error rows, races and stints required")
    if n_resamples < 2:
        raise ValueError("at least two bootstrap resamples required")
    if len(set(races)) < 2 or not np.isfinite(errors).all():
        raise ValueError("bootstrap requires finite errors and at least two races")
    clusters = defaultdict(lambda: defaultdict(list))
    for i, (race, stint) in enumerate(zip(races, stints, strict=True)):
        clusters[race][stint].append(i)
    squared = errors**2
    groups = [
        np.stack([squared[clusters[race][stint]].sum(axis=0) for stint in sorted(clusters[race])])
        for race in sorted(clusters)
    ]
    rng = np.random.default_rng(seed)
    draws = np.empty((n_resamples, errors.shape[1] - 1))
    for draw in range(n_resamples):
        totals = np.zeros(errors.shape[1])
        for race_index in rng.integers(len(groups), size=len(groups)):
            group = groups[race_index]
            totals += group[rng.integers(len(group), size=len(group))].sum(axis=0)
        if np.any(totals[1:] == 0):
            raise ValueError("zero bootstrap denominator; no failed draws discarded")
        draws[draw] = 1 - np.sqrt(totals[0] / totals[1:])
    sums = squared.sum(axis=0)
    if np.any(sums[1:] == 0):
        raise ValueError("zero baseline denominator")
    return {
        "estimate": (1 - np.sqrt(sums[0] / sums[1:])).tolist(),
        "ci_low": np.quantile(draws, 0.025, axis=0).tolist(),
        "ci_high": np.quantile(draws, 0.975, axis=0).tolist(),
        "n_resamples": n_resamples,
        "seed": seed,
        "n_races": len(groups),
        "n_stints": sum(len(g) for g in groups),
        "method": "paired race-then-stint percentile bootstrap/v1; preaggregated SSE",
    }


def _saved_metrics_check(metrics: list[dict], scores: dict, rows: list[dict]) -> None:
    for metric in metrics:
        horizon = metric["conditions"]["horizon_actual_laps"]
        indices = np.array([i for i, row in enumerate(rows) if row["horizon"] == horizon])
        actual = summarize(scores, indices)[metric["quantity"]["metric"]]
        if not np.isclose(actual, metric["value"], atol=1e-9, rtol=1e-10):
            raise ValueError(f"saved {horizon}/{metric['quantity']['metric']} differs from recalculation")


def load_evidence(manifest: dict) -> tuple[list[dict], list[dict], dict]:
    all_rows, jobs, sources, core_hashes, methods = [], [], {}, {}, {}
    for entry in manifest["folds"]:
        fold, prefix = entry["fold"], entry.get("prefix", "")
        archive, proof = read_archive(Path(entry["archive"]), Path(entry["receipt"]))
        with archive:
            declaration = json.loads(archive.read(prefix + "declaration.json"))
            identity = declaration["identity"]
            methods[fold] = declaration["method"]
            core_hashes[fold] = {
                name: hashlib.sha256(archive.read(prefix + "source/src/apexpinn/" + name)).hexdigest()
                for name in CORE
            }
            job_prefix = prefix + f"jobs/M2_{fold}_mid_main/"
            forecast_bytes = archive.read(job_prefix + "forecasts.jsonl")
            rows = [json.loads(line) for line in forecast_bytes.splitlines()]
            if any(r["fold"] != fold or r["model"] != "M2" or r["phi"] != 0.06 for r in rows):
                raise ValueError("unexpected model/fold/phi")
            if "recovered_review" in entry:
                recovered_path = Path(entry["recovered_review"])
                recovery = json.loads(recovered_path.read_text())
                if recovery["status"] != "RECOVERED_EVALUATION_COMPLETE":
                    raise ValueError("incomplete F1 recovery")
                if recovery["provenance"]["forecast_sha256"] != hashlib.sha256(forecast_bytes).hexdigest():
                    raise ValueError("recovery forecasts differ")
                if recovery["provenance"]["archive_sha256"] != proof["sha256"]:
                    raise ValueError("recovery archive differs")
                metrics, diagnostics = recovery["metrics"], recovery["s4_recovery"]["diagnostics"]
                status = recovery["status"]
                sources[str(recovered_path)] = digest(recovered_path)
            else:
                job = json.loads(archive.read(job_prefix + "job.json"))
                if (
                    len(job["trials"]) != 20
                    or len(job["calibration_fits"]) != 5
                    or len(job["final_fits"]) != 5
                ):
                    raise ValueError("incomplete fit budgets")
                for name, sha in job["files"].items():
                    if hashlib.sha256(archive.read(job_prefix + name)).hexdigest() != sha:
                        raise ValueError("job file hash mismatch")
                if len({job["files"][f"final/member_{i}/model.eqx"] for i in range(5)}) != 5:
                    raise ValueError("final members are not distinct")
                if job["run_identity"] != identity:
                    raise ValueError("job/declaration identities differ")
                metrics, diagnostics, status = job["metrics"], job["diagnostics"], "NATIVE_JOB_COMPLETE"
            scores = distribution_scores(rows)
            _saved_metrics_check(metrics, scores, rows)
            trials = [json.loads(archive.read(job_prefix + f"trials/trial_{i:02d}.json")) for i in range(20)]
            if any(t["status"] != "finished" or t["trial"] != i for i, t in enumerate(trials)):
                raise ValueError("unfinished or misnumbered tuning trial")
            for stage in ("calibration", "final"):
                for member in range(5):
                    if job_prefix + f"{stage}/member_{member}/fit.json" not in archive.namelist():
                        raise ValueError("missing completed member fit record")
            if (
                len(
                    {
                        hashlib.sha256(archive.read(job_prefix + f"final/member_{i}/model.eqx")).hexdigest()
                        for i in range(5)
                    }
                )
                != 5
            ):
                raise ValueError("final member artifacts must be distinct in every fold")
            all_rows.extend(rows)
            jobs.append(
                {
                    "fold": fold,
                    "status": status,
                    "identity": identity,
                    "metrics": metrics,
                    "diagnostics": diagnostics,
                }
            )
            sources[fold] = proof
    if {r["fold"] for r in all_rows} != {f"F{i}" for i in range(1, 7)}:
        raise ValueError("all six folds required")
    numerical = [
        {k: v for k, v in method.items() if k not in ("method_id", "status", "training_location")}
        for method in methods.values()
    ]
    if any(m != numerical[0] for m in numerical[1:]) or any(
        c != next(iter(core_hashes.values())) for c in core_hashes.values()
    ):
        raise ValueError("numerical method/core source differs; do not silently pool")
    if len({job["identity"]["config_sha256"] for job in jobs}) != 1:
        raise ValueError("config differs")
    return (
        all_rows,
        jobs,
        {
            "archives": sources,
            "core_source_sha256": core_hashes,
            "methods": methods,
            "saved_metrics_recalculated": True,
            "execution_identities": {job["fold"]: job["identity"] for job in jobs},
        },
    )


def review(manifest: dict) -> dict:
    rows, jobs, provenance = load_evidence(manifest)
    rows = sorted(rows, key=key)
    if len({key(row) for row in rows}) != len(rows):
        raise ValueError("duplicate M2 keys")
    baseline_path = Path(manifest["baselines"])
    baseline_meta = json.loads(Path(manifest["baseline_metadata"]).read_text())
    if digest(baseline_path) != baseline_meta["sha256"]:
        raise ValueError("baseline export changed")
    baseline_acceptance = json.loads(Path(manifest["G1_review"]).read_text())["studies"]["mid"]
    if baseline_meta["source_sha256"] != baseline_acceptance["source_sha256"]:
        raise ValueError("baseline source differs from G1")
    provenance["baseline_export"] = baseline_meta
    provenance["input_manifest"] = manifest
    provenance["builder_sha256"] = digest(Path(__file__))
    scored = {"M2": distribution_scores(rows)}
    for model in MODELS[1:]:
        baseline = pq.read_table(baseline_path, filters=[("model", "=", model)]).to_pylist()
        aligned = pair_rows(rows, baseline)
        scored[model] = distribution_scores(aligned)
        del baseline, aligned
    for saved in baseline_acceptance["scores"]:
        indices = np.array([i for i, row in enumerate(rows) if row["horizon"] == saved["horizon"]])
        actual = summarize(scored[saved["model"]], indices)
        for name, value in saved.items():
            if name not in ("model", "horizon") and not np.isclose(
                actual[name], value, atol=1e-9, rtol=1e-10
            ):
                raise ValueError("recalculated baseline metric differs from G1")
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[("pooled", "all", row["horizon"])].append(i)
        grouped[("fold", row["fold"], row["horizon"])].append(i)
        if row["horizon"] == 5:
            grouped[("circuit", row["event_id"].split("_", 1)[1], 5)].append(i)
            grouped[("event", row["event_id"], 5)].append(i)
    metrics = [
        {
            "dimension": dim,
            "group": group,
            "horizon": horizon,
            "model": model,
            **summarize(scored[model], np.array(indices)),
        }
        for (dim, group, horizon), indices in sorted(grouped.items())
        for model in MODELS
    ]
    h5 = np.array(grouped[("pooled", "all", 5)])
    boot = bootstrap_reductions(
        np.column_stack([scored[m]["error"][h5] for m in MODELS]),
        [rows[i]["event_id"] for i in h5],
        [rows[i]["stint_id"] for i in h5],
    )
    comparisons = [
        {"baseline": name, **{k: boot[k][j] for k in ("estimate", "ci_low", "ci_high")}}
        for j, name in enumerate(MODELS[1:])
    ]
    fold_boot = []
    for fold in sorted({r["fold"] for r in rows}):
        indices = grouped[("fold", fold, 5)]
        b = bootstrap_reductions(
            np.column_stack([scored[m]["error"][indices] for m in MODELS]),
            [rows[i]["event_id"] for i in indices],
            [rows[i]["stint_id"] for i in indices],
        )
        fold_boot.extend(
            {"fold": fold, "baseline": name, **{k: b[k][j] for k in ("estimate", "ci_low", "ci_high")}}
            for j, name in enumerate(MODELS[1:])
        )
    squared = scored["M2"]["error"][h5] ** 2
    tail_n = math.ceil(0.01 * len(h5))
    ranked = h5[np.argsort(-squared, kind="stable")]
    trimmed = ranked[tail_n:]
    cases = [
        {k: rows[i][k] for k in ("fold", "event_id", "stint_id", "t0", "horizon", "y_true")}
        | {
            "predictions": {m: float(scored[m]["prediction"][i]) for m in MODELS},
            "absolute_M2_error": float(abs(scored["M2"]["error"][i])),
        }
        for i in ranked[:20]
    ]
    sensitivity = []
    for circuit in sorted({r["event_id"].split("_", 1)[1] for r in rows}):
        indices = np.array([i for i in h5 if rows[i]["event_id"].split("_", 1)[1] != circuit])
        sensitivity.extend(
            {"omitted_circuit": circuit, "model": m, **summarize(scored[m], indices)} for m in MODELS
        )
    physics = []
    for job in jobs:
        points = job["diagnostics"]["representative_stints"]
        origins = defaultdict(list)
        for point in points:
            origins[(point["stint"], point["origin"])].append(point)
        if any(len(p) != 5 or {x["member"] for x in p} != set(range(5)) for p in origins.values()):
            raise ValueError("representative diagnostics missing members")
        actual_dips = [p for p in origins.values() if p[0]["actual_full_stint_dip"]]
        physics.append(
            {
                "fold": job["fold"],
                "status": job["status"],
                "origins": len(origins),
                "member_records": len(points),
                "actual_dip_origins": len(actual_dips),
                "actual_dips_with_any_member_scenario_dip": sum(
                    any(x["predicted_past_scenario_dip"] for x in p) for p in actual_dips
                ),
                **{
                    f"max_{name}": max(p[name] for p in points)
                    for name in ("thermal_residual_rms", "wear_residual_rms", "wear_violation_share")
                },
            }
        )
    result = {
        "schema": "apexpinn.fold_review/v1",
        "scope": "M2/mid/main grouped folds F1-F6",
        "population": {
            "forecasts": len(rows),
            "h5_forecasts": len(h5),
            "scored_events": len({row["event_id"] for row in rows}),
            "scored_circuits": sorted({row["event_id"].split("_", 1)[1] for row in rows}),
        },
        "evidence": "Inferred: recalculated from immutable saved forecasts; no model execution",
        "metrics": metrics,
        "paired_h5": comparisons,
        "paired_h5_by_fold": fold_boot,
        "bootstrap": {k: v for k, v in boot.items() if k not in ("estimate", "ci_low", "ci_high")},
        "primary_inner_reference": baseline_acceptance["inner_reference"],
        "classic_inner_reference": baseline_acceptance["inner_classic_reference"],
        "tail_diagnostic": {
            "posthoc_only": True,
            "n_removed": tail_n,
            "M2_squared_error_share": float(np.sort(squared)[-tail_n:].sum() / squared.sum()),
            "same_keys_trimmed_metrics": {m: summarize(scored[m], trimmed) for m in MODELS},
        },
        "worst_h5_cases": cases,
        "leave_one_circuit_out": sensitivity,
        "physics": physics,
        "saved_S3_strata": [{"fold": j["fold"], **row} for j in jobs for row in j["diagnostics"]["strata"]],
        "provenance": provenance,
        "limits": [
            "All comparisons condition on existing fitted models; no retraining uncertainty.",
            "Race-then-stint bootstrap is the declared protocol; races at one circuit can remain dependent.",
            "Colab L4 and Kaggle T4 are different execution environments; no bitwise equivalence claim.",
            "F1 has a recovered evaluation, not a native successful job.json.",
            "ODE residuals and representative dip checks do not establish physical parameter truth.",
            "Only six M2/mid main jobs; full T13, H2, G2, predictor freeze and user P2 remain open.",
        ],
    }
    pilot_archive, pilot_proof = read_archive(
        Path(manifest["pilot_archive"]), Path(manifest["pilot_receipt"])
    )
    with pilot_archive:
        pilot = json.loads(pilot_archive.read("evaluation.json"))
        for name, sha in pilot["files_sha256"].items():
            if hashlib.sha256(pilot_archive.read(name)).hexdigest() != sha:
                raise ValueError("pilot source changed")
        raw = [json.loads(r) for r in pilot_archive.read("forecasts/test_raw/forecasts.jsonl").splitlines()]
        calibrated = [
            json.loads(r)
            for r in pilot_archive.read("forecasts/test_calibrated/forecasts.jsonl").splitlines()
        ]
        for name, pilot_rows in (("M2/raw", raw), ("M2/calibrated", calibrated)):
            _saved_metrics_check(
                [m for m in pilot["metrics"] if m["conditions"]["model"] == name],
                distribution_scores(pilot_rows),
                pilot_rows,
            )
        # Pilot method labels differ; paired means and keys must still match.
        if [key(r) for r in raw] != [key(r) for r in calibrated] or any(
            a["y_true"] != b["y_true"] or a["y_pred"] != b["y_pred"]
            for a, b in zip(raw, calibrated, strict=True)
        ):
            raise ValueError("pilot paired means/targets changed")
        result["calibration_pilot"] = {
            "archive": pilot_proof,
            "status": pilot["status"],
            "plan": pilot["plan"],
            "factors": pilot["recipe"]["factors"],
            "metrics": pilot["metrics"],
            "circuit_metrics": pilot["circuit_metrics"],
            "limits": pilot["limits"],
            "means_unchanged": True,
            "not_pooled_with_main": True,
        }
    input_archive, input_proof = read_archive(
        Path(manifest["input_archive"]), Path(manifest["input_receipt"])
    )
    result["provenance"]["original_handoff"] = input_proof
    result["failure_traces"], test_events = [], set()
    columns = [
        "stint_id",
        "stint_lap",
        "race_lap",
        "proxy_y",
        "obs_lap_time_s",
        "obs_track_status",
        "obs_is_accurate",
        "is_model_input_lap",
        "is_scored_lap",
        "exclusion_reason",
        "fold_role",
    ]
    with input_archive:
        for job in jobs:
            fold = job["fold"]
            payload = input_archive.read(f"data/gold_development_frozen_v1/phi_mid/{fold}/laps.parquet")
            if hashlib.sha256(payload).hexdigest() != job["identity"]["gold_sha256"]["mid/" + fold]:
                raise ValueError("original Gold input differs from fitted run")
            gold = pq.read_table(io.BytesIO(payload), columns=columns).to_pylist()
            test = [r for r in gold if r["fold_role"] == "test"]
            test_events.update(r["stint_id"].split(":", 1)[0] for r in test)
            for case in [c for c in cases if c["fold"] == fold]:
                stint = [r for r in test if r["stint_id"] == case["stint_id"]]
                history = [r for r in stint if r["stint_lap"] <= case["t0"] and r["is_model_input_lap"]]
                target = [r for r in stint if r["stint_lap"] == case["t0"] + 5]
                if len(target) != 1 or target[0]["proxy_y"] != case["y_true"]:
                    raise ValueError("case trace target mismatch")
                result["failure_traces"].append(
                    {"case": case, "past_input_laps": history, "target": target[0]}
                )
    result["population"]["Gold_test_events_without_scored_forecasts"] = sorted(
        test_events - {row["event_id"] for row in rows}
    )
    return result


def render(result: dict) -> str:
    def table(header, body):
        return "\n".join(
            [
                "| " + " | ".join(header) + " |",
                "| " + " | ".join("---" for _ in header) + " |",
                *["| " + " | ".join(str(x) for x in row) + " |" for row in body],
            ]
        )

    main = [m for m in result["metrics"] if m["dimension"] == "pooled" and m["horizon"] == 5]
    folds = [
        m for m in result["metrics"] if m["dimension"] == "fold" and m["horizon"] == 5 and m["model"] == "M2"
    ]
    by_model = {m["model"]: m for m in main}
    primary = next(r for r in result["paired_h5"] if r["baseline"] == result["primary_inner_reference"])
    lines = [
        "# M2/mid six-fold artifact review",
        "",
        "Generated by apexpinn.eval.fold_review. Do not edit by hand.",
        "",
        "Scope: original M2/mid/main F1-F6 results. Evidence: Inferred, recalculated from saved forecasts.",
        "No training, optimization, model loading or forecast replay was performed.",
        "",
        f"Population: {result['population']['forecasts']} forecasts, "
        f"{result['population']['scored_events']} events and "
        f"{len(result['population']['scored_circuits'])} circuits; phi = 0.06 s/lap.",
        "Gold test events with no scored forecasts: "
        + (", ".join(result["population"]["Gold_test_events_without_scored_forecasts"]) or "none"),
        "",
        "## Interpretation",
        "",
        f"M2 h5 RMSE differs from B0 by {by_model['M2']['rmse'] - by_model['B0']['rmse']:+.6f} s. "
        f"Its estimated reduction versus the declared B3 reference is {100 * primary['estimate']:.2f}%. "
        + (
            "The declared confidence interval supports a positive reduction."
            if primary["ci_low"] > 0
            else "The confidence interval does not establish a positive reduction."
        ),
        f"M2 intervals are {100 * (by_model['M2']['width_90'] / by_model['B0']['width_90'] - 1):.2f}% "
        "wider than B0 at h5. Read coverage with width and CRPS, not as accuracy alone.",
        "",
        "## Primary 5-lap comparison",
        "",
        table(
            ["Model", "N", "RMSE (s)", "MAE (s)", "CRPS (s)", "90% coverage", "90% width (s)"],
            [
                [
                    m["model"],
                    m["n"],
                    f"{m['rmse']:.4f}",
                    f"{m['mae']:.4f}",
                    f"{m['crps']:.4f}",
                    f"{100 * m['coverage_90']:.2f}%",
                    f"{m['width_90']:.4f}",
                ]
                for m in main
            ],
        ),
        "",
        "B3 is the predeclared mid inner reference; B0 is the classic inner reference. "
        "No reference is selected from these test results.",
        "",
        table(
            ["Baseline", "M2 relative RMSE reduction", "95% paired CI"],
            [
                [
                    r["baseline"],
                    f"{100 * r['estimate']:.2f}%",
                    f"[{100 * r['ci_low']:.2f}%, {100 * r['ci_high']:.2f}%]",
                ]
                for r in result["paired_h5"]
            ],
        ),
        "",
        "Positive reduction favors M2. CI: 2,000 paired race-then-stint draws, seed 0, "
        "percentile interval; fitted models held fixed.",
        "",
        "## Fold heterogeneity",
        "",
        table(
            ["Fold", "N", "RMSE (s)", "50% coverage", "90% coverage", "90% width (s)"],
            [
                [
                    r["group"],
                    r["n"],
                    f"{r['rmse']:.4f}",
                    f"{100 * r['coverage_50']:.2f}%",
                    f"{100 * r['coverage_90']:.2f}%",
                    f"{r['width_90']:.4f}",
                ]
                for r in folds
            ],
        ),
        "",
        "Pooled RMSE = sqrt(sum of squared errors / total N). It is not the average fold RMSE.",
        "Equal-fold macro RMSE (descriptive): " + f"{np.mean([r['rmse'] for r in folds]):.4f} s.",
        "",
        "### Horizon comparison",
        "",
        table(
            ["Horizon (laps)", "N", "M2 RMSE (s)", "B0 RMSE (s)", "B3 RMSE (s)"],
            [
                [
                    h,
                    by_model["M2"]["n"]
                    if h == 5
                    else next(
                        m["n"] for m in result["metrics"] if m["dimension"] == "pooled" and m["horizon"] == h
                    ),
                    *[
                        format(
                            next(
                                m["rmse"]
                                for m in result["metrics"]
                                if m["dimension"] == "pooled" and m["horizon"] == h and m["model"] == name
                            ),
                            ".4f",
                        )
                        for name in ("M2", "B0", "B3")
                    ],
                ]
                for h in HORIZONS
            ],
        ),
        "",
        "## Tail and circuit sensitivity",
        "",
        f"The largest {result['tail_diagnostic']['n_removed']} M2 h5 errors (top 1%, rounded up) account for "
        f"{100 * result['tail_diagnostic']['M2_squared_error_share']:.2f}% of M2 squared error.",
        "Trimming is a post-hoc diagnostic only. The primary results retain every scored endpoint.",
        "",
    ]
    if result["failure_traces"]:
        trace = max(result["failure_traces"], key=lambda r: r["case"]["absolute_M2_error"])
        case, history = trace["case"], trace["past_input_laps"]
        lines += [
            f"Worst h5 case: {case['stint_id']}, origin stint lap {case['t0']}; "
            f"corrected target {case['y_true']:.3f} s, M2 forecast {case['predictions']['M2']:.3f} s.",
            "Observed past input laps from the hash-matched original Gold file:",
            "",
            table(
                ["Stint lap", "Race lap", "Corrected y (s)", "Raw lap (s)", "Track status", "Accurate"],
                [
                    [
                        r["stint_lap"],
                        r["race_lap"],
                        f"{r['proxy_y']:.3f}",
                        f"{r['obs_lap_time_s']:.3f}",
                        r["obs_track_status"],
                        r["obs_is_accurate"],
                    ]
                    for r in history
                ],
            ),
            "",
            "These flags admit a very slow lap into the past-only history. "
            "The case also affects B0/B1/B3; this trace does not demonstrate future-data leakage.",
            "No row or threshold changed. A revised cleaning rule needs a separate declared method.",
            "",
        ]
    circuits = sorted(
        [m for m in result["metrics"] if m["dimension"] == "circuit" and m["model"] == "M2"],
        key=lambda m: -m["rmse"],
    )
    lines += [
        table(
            ["Circuit", "N", "RMSE (s)", "MAE (s)", "90% coverage"],
            [
                [m["group"], m["n"], f"{m['rmse']:.4f}", f"{m['mae']:.4f}", f"{100 * m['coverage_90']:.2f}%"]
                for m in circuits
            ],
        ),
        "",
        "All four horizons, B0-B3 circuit/event metrics, worst cases and "
        "leave-one-circuit sensitivities are in review.json.",
        "",
        "## Saved physics diagnostics",
        "",
        table(
            [
                "Fold",
                "Origins",
                "Member rows",
                "Max wear violation",
                "Actual dip origins",
                "Any-member scenario dip",
            ],
            [
                [
                    p["fold"],
                    p["origins"],
                    p["member_records"],
                    p["max_wear_violation_share"],
                    p["actual_dip_origins"],
                    p["actual_dips_with_any_member_scenario_dip"],
                ]
                for p in result["physics"]
            ],
        ),
        "",
        "Actual full-stint dips are retrospective diagnostic labels. "
        "Any-member past-scenario dips are not a scored ensemble dip prediction.",
        "M2 solves the ODE directly, so small residuals support implementation consistency; "
        "they do not validate the physical mechanism.",
        "",
        "## Separate clean calibration pilot",
        "",
        "The pilot tests F3, validates on F4 and calibrates on F5. "
        "It uses a different training population from original v1 F3.",
        "Raw/calibrated pilot means are identical. It is not pooled into the six-fold original study.",
        "",
    ]
    pmetrics = result["calibration_pilot"]["metrics"]
    p = {}
    for row in pmetrics:
        c = row["conditions"]
        if c["horizon_actual_laps"] == 5:
            p.setdefault(c["model"], {})[row["quantity"]["metric"]] = row["value"]
    lines += [
        table(
            ["Pilot model", "RMSE (s)", "CRPS (s)", "90% coverage", "90% width (s)"],
            [
                [
                    name,
                    f"{m['rmse']:.4f}",
                    f"{m['crps']:.4f}",
                    f"{100 * m['coverage_90']:.2f}%",
                    f"{m['width_90']:.4f}",
                ]
                for name, m in p.items()
            ],
        ),
        "",
        "## Evidence and remaining work",
        "",
        *["- " + item for item in result["limits"]],
        "- Every model/baseline endpoint was paired strictly by fold, event, stint, origin, horizon and phi; "
        "targets and preprocessing provenance match.",
        "- All ten audited core source files and numerical method fields match. "
        "Execution-only method identities remain separate.",
        "- Original job and baseline metrics were recalculated (absolute tolerance 1e-9, relative 1e-10).",
        "- No model or protocol was selected/frozen by this review. "
        "No new GPU run is required to read these artifacts.",
        "- Next: review the accuracy/calibration trade-off and failure traces before spending on more runs. "
        "Any revised quality filter or calibration method stays separate from v1.",
        "- Remaining research work includes declared M1 comparisons/ablations, phi sensitivity, H2 "
        "and G2/P2 review. Simulator and temporal holdout remain later tasks.",
        "",
        "Source archives, payload checksums, source identities and formulas are retained in review.json.",
        "",
    ]
    return "\n".join(lines)


def build_review(manifest_path: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError("use a new output directory; existing reviews are immutable")
    result = review(json.loads(manifest_path.read_text()))
    output.mkdir(parents=True)
    (output / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    render_saved_review(output)
    return result


def render_saved_review(output: Path) -> None:
    """Rebuild presentation without statistical resampling or model execution."""
    path = output / "review.json"
    result = json.loads(path.read_text())
    (output / "review.md").write_text(render(result), encoding="utf-8")
    receipt = {
        "review_sha256": digest(path),
        "renderer_sha256": digest(Path(__file__)),
        "operation": "render saved analysis; no fitting, inference or bootstrap rerun",
    }
    (output / "render_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
