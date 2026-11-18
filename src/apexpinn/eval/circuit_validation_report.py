"""Compare matched circuit forecasts with event- and stint-level bootstrap intervals."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.cloud.transfer import safe_name


def _key(row: dict) -> tuple:
    return (
        row["fold"],
        row["conditions"]["h2_role"],
        row["event_id"],
        row["stint_id"],
        row["t0"],
        row["horizon"],
        row["phi"],
    )


def _paired(records: list[dict], models: tuple[str, ...]) -> dict:
    if not models or len(set(models)) != len(models):
        raise ValueError("unique circuit validation models required")
    indices = {m: {} for m in models}
    hashes = {}
    for row in records:
        model = row["model"]
        if model not in indices or row["conditions"]["h2_role"] not in ("id", "ood"):
            raise ValueError("unexpected circuit validation model or role")
        key = _key(row)
        if key in indices[model]:
            raise ValueError("duplicate circuit validation forecast keys")
        if not np.isfinite([row["y_true"], row["y_pred"]]).all():
            raise ValueError("nonfinite circuit validation target or prediction")
        indices[model][key] = row
        lineage = model, row["fold"], row["phi"]
        value = (row["instrument"]["model_hash"], row["instrument"]["h2_partition_sha256"])
        if lineage in hashes and hashes[lineage] != value:
            raise ValueError("ID/OOD ensemble or partition identity differs")
        hashes[lineage] = value
    reference = indices[models[0]]
    if not reference or len({k[-1] for k in reference}) != 1:
        raise ValueError("one nonempty circuit validation phi population required")
    for model in models[1:]:
        if set(indices[model]) != set(reference):
            raise ValueError("circuit validation comparison keys differ; retain failed/missing forecasts")
        for key, row in reference.items():
            other = indices[model][key]
            if other["y_true"] != row["y_true"]:
                raise ValueError("paired circuit validation target differs")
            if other["instrument"]["h2_partition_sha256"] != row["instrument"]["h2_partition_sha256"]:
                raise ValueError("paired circuit validation partition differs")
    return indices


def _errors(rows: list[dict], weights: Counter | None = None) -> dict | None:
    w = np.array([1 if weights is None else weights[(r["event_id"], r["stint_id"])] for r in rows])
    if not len(rows) or w.sum() == 0:
        return None
    residual = np.array([r["y_pred"] - r["y_true"] for r in rows])
    return {
        "n": len(rows),
        "rmse_s": float(np.sqrt(np.average(residual**2, weights=w))),
        "mae_s": float(np.average(np.abs(residual), weights=w)),
    }


def _ratio(rows: list[dict], weights: Counter | None = None) -> tuple[float | None, dict]:
    scores = {
        role: _errors([r for r in rows if r["conditions"]["h2_role"] == role], weights)
        for role in ("id", "ood")
    }
    if any(s is None or not np.isfinite(s["rmse_s"]) or s["rmse_s"] <= 0 for s in scores.values()):
        return None, scores
    return scores["ood"]["rmse_s"] / scores["id"]["rmse_s"], scores


def summarize(records: list[dict], *, models: tuple[str, ...]) -> dict:
    indices = _paired(records, models)
    ratios, contrasts = [], []
    horizons = sorted({r["horizon"] for r in records})
    folds = sorted({r["fold"] for r in records})
    for horizon in horizons:
        for fold in (None, *folds):
            values = {}
            for model in models:
                rows = [
                    r
                    for r in indices[model].values()
                    if r["horizon"] == horizon and (fold is None or r["fold"] == fold)
                ]
                value, scores = _ratio(rows)
                values[model] = value
                ratios.append(
                    {
                        "model": model,
                        "horizon": horizon,
                        "fold": fold,
                        "aggregation": "origin_pooled",
                        "ratio": value,
                        "role_scores": scores,
                        "status": "DEFINED" if value is not None else "UNDEFINED",
                    }
                )
            for engine in ("M1", "M2"):
                for baseline in ("B1", "B3"):
                    if engine in values and baseline in values:
                        a, b = values[engine], values[baseline]
                        contrasts.append(
                            {
                                "engine": engine,
                                "baseline": baseline,
                                "horizon": horizon,
                                "fold": fold,
                                "comparison": "original_H2" if engine == "M1" else "secondary_engine",
                                "log_ratio_contrast": None
                                if a is None or b is None
                                else math.log(a) - math.log(b),
                            }
                        )
    equal_fold = []
    for model in models:
        for horizon in horizons:
            values = [
                r["ratio"]
                for r in ratios
                if r["model"] == model and r["horizon"] == horizon and r["fold"] is not None
            ]
            equal_fold.append(
                {
                    "model": model,
                    "horizon": horizon,
                    "aggregation": "arithmetic_mean_of_fold_ratios",
                    "value": None if any(v is None for v in values) else float(np.mean(values)),
                }
            )
    reference = list(indices[models[0]].values())
    return {
        "schema": "apexpinn.h2_metrics/v1",
        "evidence": "Observed",
        "ratios": ratios,
        "contrasts": contrasts,
        "equal_fold": equal_fold,
        "models": list(models),
        "folds": folds,
        "unique_original_stints": len({(r["event_id"], r["stint_id"]) for r in reference}),
        "fold_role_forecasts_per_model": len(reference),
        "phi": reference[0]["phi"],
        "bootstrap": "NOT RUN",
        "G2": "NOT ESTABLISHED",
        "P2": "USER DECISION PENDING",
    }


def cluster_weights(records: list[dict], rng: np.random.Generator) -> Counter:
    """One original event/stint multiplicity shared by every model, role and fold copy."""
    clusters = {}
    for row in records:
        clusters.setdefault(row["event_id"], set()).add(row["stint_id"])
    events = sorted(clusters)
    if len(events) < 2:
        raise ValueError("circuit validation bootstrap requires at least two original events")
    weights = Counter()
    for event in rng.choice(events, len(events), replace=True):
        stints = sorted(clusters[event])
        weights.update((str(event), str(stint)) for stint in rng.choice(stints, len(stints), replace=True))
    return weights


def bootstrap_contrasts(
    records: list[dict], *, models: tuple[str, ...], n_resamples: int = 2000, seed: int = 0
) -> list[dict]:
    """Pure saved-error arithmetic. Production callers must enforce remote execution."""
    indices = _paired(records, models)
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 2:
        raise ValueError("at least two bootstrap replicates required")
    reference = list(indices[models[0]].values())
    rng = np.random.default_rng(seed)
    pooled = [c for c in summarize(records, models=models)["contrasts"] if c["fold"] is None]
    cluster_keys = sorted({(r["event_id"], r["stint_id"]) for r in reference})
    cluster_index = {key: i for i, key in enumerate(cluster_keys)}
    cluster_rows = [{"event_id": event, "stint_id": stint} for event, stint in cluster_keys]
    totals = {}
    for row in records:
        key = row["model"], row["horizon"], row["conditions"]["h2_role"]
        sums, counts = totals.setdefault(key, (np.zeros(len(cluster_keys)), np.zeros(len(cluster_keys))))
        index = cluster_index[(row["event_id"], row["stint_id"])]
        sums[index] += (row["y_pred"] - row["y_true"]) ** 2
        counts[index] += 1
    values = [[] for _ in pooled]
    for _ in range(n_resamples):
        weights = cluster_weights(cluster_rows, rng)
        w = np.array([weights[key] for key in cluster_keys])
        ratios = {}
        for model in models:
            for horizon in {c["horizon"] for c in pooled}:
                errors = []
                for role in ("id", "ood"):
                    sums, counts = totals.get((model, horizon, role), (np.zeros(len(w)), np.zeros(len(w))))
                    n = float(counts @ w)
                    errors.append(float(sums @ w) / n if n else None)
                a, b = errors
                ratios[model, horizon] = (
                    math.sqrt(b / a)
                    if a is not None and b is not None and a > 0 and b > 0 and np.isfinite([a, b]).all()
                    else None
                )
        for i, contrast in enumerate(pooled):
            a = ratios[contrast["engine"], contrast["horizon"]]
            b = ratios[contrast["baseline"], contrast["horizon"]]
            values[i].append(None if a is None or b is None else math.log(a) - math.log(b))
    output = []
    for contrast, samples in zip(pooled, values, strict=True):
        valid = [v for v in samples if v is not None]
        complete = len(valid) == n_resamples
        interval = np.quantile(valid, [0.025, 0.975]).tolist() if complete else None
        output.append(
            {
                **contrast,
                "n_resamples": n_resamples,
                "valid_replicates": len(valid),
                "seed": seed,
                "ci95_per_comparison": interval,
                "status": "COMPLETE" if complete else "INCOMPLETE",
                "resampling": "global original event then stint; shared across models/roles/folds",
            }
        )
    return output


def collect(root: Path, *, bootstrap: bool = False) -> dict:
    declaration = json.loads((root / "declaration.json").read_text())
    if declaration.get("schema") != "apexpinn.h2_execution/v1":
        raise ValueError("not a circuit validation execution declaration")
    jobs, records, files = [], [], {}
    for path in sorted((root / "jobs").glob("*/job.json")):
        job = json.loads(path.read_text())
        if job.get("schema") != "apexpinn.h2_job/v1" or job["run_identity"] != declaration["identity"]:
            raise ValueError("circuit validation job identity differs")
        if not {"id.jsonl", "ood.jsonl", "id_audit.jsonl", "ood_audit.jsonl"} <= set(job["files"]):
            raise ValueError("circuit validation job omits required forecast/audit hashes")
        for name, sha in job["files"].items():
            if digest(path.parent / safe_name(name)) != sha:
                raise ValueError("circuit validation completed job payload changed")
        jobs.append(job)
        files[path.relative_to(root).as_posix()] = digest(path)
        for role in ("id", "ood"):
            role_rows = [
                json.loads(line) for line in (path.parent / f"{role}.jsonl").read_text().splitlines()
            ]
            if len(role_rows) != job["role_counts"][role]:
                raise ValueError("circuit validation forecast count differs from completed job")
            for row in role_rows:
                if (
                    row["model"] != job["model"]
                    or row["fold"] != job["fold"]
                    or row["conditions"]["h2_role"] != role
                    or row["instrument"]["model_hash"] != job["ensemble_sha256"]
                    or row["instrument"]["h2_partition_sha256"] != job["partition_sha256"]
                ):
                    raise ValueError("forecast role, model or partition differs from job")
            records += role_rows
    method = declaration["method"]
    expected = {(m, f) for m in method["models"] for f in method["folds"]}
    actual = {(j["model"], j["fold"]) for j in jobs}
    if len(actual) != len(jobs) or not actual <= expected:
        raise ValueError("duplicate or unsupported circuit validation completed jobs")
    paired_folds = {f for f in method["folds"] if all((m, f) in actual for m in method["models"])}
    selected = [r for r in records if r["fold"] in paired_folds]
    summary = summarize(selected, models=tuple(method["models"])) if selected else None
    if bootstrap:
        from apexpinn.train.circuit_validation import remote_guard

        remote_guard()
        if actual != expected:
            raise ValueError("complete validation matrix required before production bootstrap")
        summary["bootstrap"] = bootstrap_contrasts(records, models=tuple(method["models"]))
    result = {
        "schema": "apexpinn.h2_review/v1",
        "quantity": {"metric": "H2 OOD/ID RMSE ratio", "unit": "ratio"},
        "population": {
            "completed_jobs": len(actual),
            "required_jobs": len(expected),
            "paired_folds": sorted(paired_folds),
        },
        "conditions": {
            "status": "COMPLETE_COLLECTION" if actual == expected else "PARTIAL_COLLECTION",
            "G2": "NOT ESTABLISHED",
            "P2": "USER DECISION PENDING",
        },
        "instrument": {"declaration_sha256": digest(root / "declaration.json"), "jobs_sha256": files},
        "metrics": summary,
        "missing_jobs": sorted(expected - actual),
    }
    destination = root / "reviews" / identity(result)
    result_path = destination / "review.json"
    if result_path.exists():
        if json.loads(result_path.read_text()) != json.loads(json.dumps(result)):
            raise ValueError("saved circuit validation review content changed")
    else:
        write_json(result_path, result)
    lines = [
        "# H2 validation report",
        "",
        "Generated by apexpinn.eval.circuit_validation_report; do not edit by hand.",
        "",
        f"Observed source: `{result_path}`.",
        f"Collection: {len(actual)}/{len(expected)} declared jobs. G2 unestablished; P2 belongs to the user.",
        "",
        "Original H2: M1 versus B1/B3. M2 is secondary. Partial folds do not decide H2.",
        "",
        "| Model | Fold | Horizon (laps) | ID N | OOD N | ID RMSE (s) | OOD RMSE (s) | "
        "ID MAE (s) | OOD MAE (s) | OOD/ID RMSE |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if summary:
        for r in summary["ratios"]:
            a, b = r["role_scores"]["id"], r["role_scores"]["ood"]
            a, b = a or {"n": 0, "rmse_s": None, "mae_s": None}, b or {"n": 0, "rmse_s": None, "mae_s": None}
            lines.append(
                f"| {r['model']} | {r['fold'] or 'pooled'} | {r['horizon']} | {a['n']} | {b['n']} | "
                f"{a['rmse_s']} | {b['rmse_s']} | {a['mae_s']} | {b['mae_s']} | {r['ratio']} |"
            )
        lines += [
            "",
            "Contrasts below are log(OOD/ID) engine minus baseline. Negative favors the engine.",
            "",
            "| Comparison | Horizon | Log-ratio contrast | Per-comparison 95% interval |",
            "| :--- | ---: | ---: | :--- |",
        ]
        intervals = summary["bootstrap"] if isinstance(summary["bootstrap"], list) else []
        for r in summary["contrasts"]:
            if r["fold"] is not None:
                continue
            interval = next(
                (
                    x
                    for x in intervals
                    if (x["engine"], x["baseline"], x["horizon"])
                    == (r["engine"], r["baseline"], r["horizon"])
                ),
                None,
            )
            label = "NOT RUN" if interval is None else str(interval["ci95_per_comparison"])
            lines.append(
                f"| {r['engine']}/{r['baseline']} ({r['comparison']}) | {r['horizon']} | "
                f"{r['log_ratio_contrast']} | {label} |"
            )
    else:
        lines.append("No complete cross-model fold is available. Retain partial job evidence.")
    report = "\n".join(lines) + "\n"
    report_path = destination / "h2_report.md"
    if report_path.exists() and report_path.read_text(encoding="utf-8") != report:
        raise ValueError("saved circuit validation report changed")
    report_path.write_text(report, encoding="utf-8")
    write_json(
        root / "latest_review.json",
        {
            "review": result_path.relative_to(root).as_posix(),
            "sha256": digest(result_path),
            "report_sha256": digest(report_path),
        },
    )
    return result
