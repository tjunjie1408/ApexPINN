# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlflow==3.18.0", "filelock>=3.16,<4"]
# ///
"""Import a receipt-verified anchoring review into a local MLflow SQLite store."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

EXPERIMENT = "Tire forecast anchoring"


def read_review(folder: Path) -> tuple[dict, str]:
    contents = (folder / "review.json").read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    receipt = json.loads((folder / "review.receipt.json").read_bytes())
    if receipt["sha256"] != digest:
        raise ValueError("review.json differs from its receipt")
    review = json.loads(contents)
    if (
        review["schema"] != "apexpinn.anchor_sixfold_review/v1"
        or review["status"] != "COMPLETE_DESCRIPTIVE_REVIEW"
        or set(review["sources"]) != {"pilot", "extension"}
    ):
        raise ValueError("expected a completed pilot and extension anchoring review")
    return review, digest


def import_review(folder: Path, store: Path) -> dict:
    import pandas as pd
    from filelock import FileLock

    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow
    from mlflow.entities import Metric, Param
    from mlflow.tracking import MlflowClient

    folder, store = folder.resolve(), store.resolve()
    if store.is_relative_to(folder) or store.as_posix().startswith("//"):
        raise ValueError("choose a local tracking directory outside the saved review")
    review, digest = read_review(folder)
    contract = review["shared_contract"]
    rows = [row for row in review["metrics"] if row["dimension"] in {"combined_descriptive", "study"}]
    expected = {
        (scope, model, arm)
        for scope in ("pilot", "extension", "all")
        for model in contract["models"]
        for arm in contract["arms"]
    }
    if len(rows) != len(expected) or {(r["group"], r["model"], r["arm"]) for r in rows} != expected:
        raise ValueError("duplicate or missing study/model/arm comparison")
    store.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + (store / "mlflow.db").as_posix()
    run_ids = []
    with FileLock(store / "anchor-review.lock", timeout=60):
        mlflow.set_tracking_uri(uri)
        client = MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name(EXPERIMENT)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else client.create_experiment(EXPERIMENT, artifact_location=(store / "artifacts").as_uri())
        )
        for row in rows:
            scope, model, arm = row["group"], row["model"], row["arm"]
            identity = hashlib.sha256(json.dumps([digest, scope, model, arm]).encode()).hexdigest()
            matches = client.search_runs([experiment_id], f"tags.review_import_id = '{identity}'")
            if len(matches) > 1:
                raise ValueError(f"duplicate MLflow runs for {scope}/{model}/{arm}")
            run = (
                matches[0]
                if matches
                else client.create_run(
                    experiment_id,
                    run_name=f"{scope} / {model} / {arm}",
                    tags={"review_import_id": identity, "scope": review["scope"]},
                )
            )
            run_ids.append(run.info.run_id)
            if run.info.status == "FINISHED":
                continue
            params = {
                "review_sha256": digest,
                "population_keys_sha256": review["population"]["keys_sha256"],
                "scope": scope,
                "model": model,
                "arm": arm,
                "horizon": contract["horizon"],
                "phi": contract["phi"],
            }
            for study in row["studies"]:
                source = review["sources"][study]
                params[f"{study}.method"] = source["method_id"]
                params[f"{study}.binding"] = source["binding"]
                params[f"{study}.forecast_sha256"] = source["files"]["forecasts.json"]
                params[f"{study}.folds"] = ",".join(source["folds"])
            metrics = {name: value for name, value in row.items() if type(value) in (int, float)}
            if not all(math.isfinite(value) for value in metrics.values()):
                raise ValueError(f"non-finite metric in {scope}/{model}/{arm}")
            dataset = mlflow.data.from_pandas(
                pd.DataFrame([metrics]),
                source=(folder / "review.json").as_uri(),
                name=f"{scope}/{model}/{arm} saved metrics",
                digest=identity[:32],
            )
            with mlflow.start_run(run_id=run.info.run_id):
                mlflow.log_input(dataset, context="saved_review")
                client.log_batch(
                    run.info.run_id,
                    metrics=[Metric(k, v, run.info.start_time, 0) for k, v in metrics.items()],
                    params=[Param(k, str(v)) for k, v in params.items()],
                )
    return {"tracking_uri": uri, "experiment": EXPERIMENT, "review_sha256": digest, "run_ids": run_ids}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path, help="directory containing review.json and its receipt")
    parser.add_argument("--store", type=Path, required=True, help="directory for the local tracking database")
    args = parser.parse_args()
    print(json.dumps(import_review(args.review, args.store), indent=2))


if __name__ == "__main__":
    main()
