"""Post-hoc error decomposition from saved forecasts and immutable Gold observations."""

from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import ndtr

from apexpinn.eval.fold_review import digest, distribution_scores, pair_rows, read_archive, summarize


def anchor_components(forecast: dict, observations: list[dict]) -> dict:
    """Identity: error = (past mean - target) + (saved prediction - past mean)."""
    history = sorted(
        (
            r
            for r in observations
            if r["stint_id"] == forecast["stint_id"]
            and r["stint_lap"] <= forecast["t0"]
            and r["is_scored_lap"]
        ),
        key=lambda r: r["stint_lap"],
    )
    if len(history) < 3 or [r["stint_lap"] for r in history[-3:]] != list(
        range(forecast["t0"] - 2, forecast["t0"] + 1)
    ):
        raise ValueError("saved origin lacks the declared consecutive scored history")
    values = np.array([r["proxy_y"] for r in history], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("historical corrected targets must be finite")
    past_mean = float(values.mean())
    target, prediction = forecast["y_true"], forecast["y_pred"]
    gap, adjustment = past_mean - target, prediction - past_mean
    if not np.isclose(gap + adjustment, prediction - target, atol=1e-12):
        raise ValueError("anchor algebra does not reconcile")
    return {
        "n_history": len(history),
        "past_mean_s": past_mean,
        "recent_three_mean_s": float(values[-3:].mean()),
        "past_mean_minus_recent_three_s": float(past_mean - values[-3:].mean()),
        "past_mean_minus_target_s": gap,
        "saved_net_adjustment_s": adjustment,
        "error_s": prediction - target,
        "history": history,
    }


def diagnose(manifest_path: Path, review_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    review = json.loads(review_path.read_text())
    source = next(e for e in manifest["folds"] if e["fold"] == "F2")
    archive, proof = read_archive(Path(source["archive"]), Path(source["receipt"]))
    if proof["sha256"] != review["provenance"]["archives"]["F2"]["sha256"]:
        raise ValueError("diagnostic archive differs from accepted review")
    with archive:
        records = [json.loads(r) for r in archive.read("jobs/M2_F2_mid_main/forecasts.jsonl").splitlines()]
    monaco = [r for r in records if r["horizon"] == 5 and r["event_id"].endswith("_monaco")]
    if not monaco:
        raise ValueError("no Monaco h5 population")
    baseline_path = Path(manifest["baselines"])
    if digest(baseline_path) != review["provenance"]["baseline_export"]["sha256"]:
        raise ValueError("baseline export changed")
    baseline = pq.read_table(
        baseline_path,
        filters=[("event_id", "in", sorted({r["event_id"] for r in monaco})), ("horizon", "=", 5)],
    ).to_pylist()
    groups = {"M2": monaco}
    for model in ("B0", "B1", "B2", "B3"):
        groups[model] = pair_rows(monaco, [r for r in baseline if r["model"] == model])
    columns = [
        "stint_id",
        "stint_lap",
        "race_lap",
        "proxy_y",
        "obs_lap_time_s",
        "obs_track_status",
        "obs_is_accurate",
        "is_scored_lap",
        "is_model_input_lap",
        "proxy_q_clipped",
        "fold_role",
    ]
    input_archive, input_proof = read_archive(
        Path(manifest["input_archive"]), Path(manifest["input_receipt"])
    )
    if input_proof["sha256"] != review["provenance"]["original_handoff"]["sha256"]:
        raise ValueError("original handoff changed")
    by_fold = {}
    with input_archive:
        for fold in sorted({"F2"} | {c["fold"] for c in review["worst_h5_cases"]}):
            content = input_archive.read(f"data/gold_development_frozen_v1/phi_mid/{fold}/laps.parquet")
            expected = review["provenance"]["execution_identities"][fold]["gold_sha256"]["mid/" + fold]
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("Gold payload differs from run identity")
            by_fold[fold] = [
                r
                for r in pq.read_table(io.BytesIO(content), columns=columns).to_pylist()
                if r["fold_role"] == "test"
            ]
    by_stint = defaultdict(list)
    for row in by_fold["F2"]:
        by_stint[row["stint_id"]].append(row)
    components = [anchor_components(row, by_stint[row["stint_id"]]) for row in monaco]
    scores = {name: distribution_scores(rows) for name, rows in groups.items()}
    indices = np.arange(len(monaco))
    model_summary = {name: summarize(score, indices) for name, score in scores.items()}
    means = np.array([r["member_means_s"] for r in monaco])
    scales = np.array([r["member_sigma_s"] for r in monaco])
    y = np.array([r["y_true"] for r in monaco])
    target_cdf = ndtr((y[:, None] - means) / scales).mean(axis=1)
    age_rows = []
    for label, lo, hi in (("3-7", 3, 7), ("8-15", 8, 15), ("16+", 16, float("inf"))):
        selected = np.array([i for i, r in enumerate(monaco) if lo <= r["t0"] <= hi])
        if not len(selected):
            continue
        age_rows.append(
            {
                "origin_stint_lap": label,
                **summarize(scores["M2"], selected),
                **{
                    name: float(np.mean([components[i][name] for i in selected]))
                    for name in (
                        "past_mean_minus_target_s",
                        "saved_net_adjustment_s",
                        "past_mean_minus_recent_three_s",
                    )
                },
            }
        )
    cases = []
    for case in review["worst_h5_cases"]:
        record = {**case, "y_pred": case["predictions"]["M2"]}
        detail = anchor_components(record, by_fold[case["fold"]])
        cases.append({"case": case, "decomposition": detail})
    return {
        "schema": "apexpinn.saved_failure_diagnostic/v1",
        "evidence": "Inferred from saved artifacts",
        "method": "Post-hoc descriptive decomposition, not a changed predictor or acceptance test",
        "monaco": {
            "events": sorted({r["event_id"] for r in monaco}),
            "n": len(monaco),
            "stints": len({r["stint_id"] for r in monaco}),
            "models": model_summary,
            "overprediction_share": float(np.mean(scores["M2"]["error"] > 0)),
            "below_90_interval": int(np.sum(target_cdf < 0.05)),
            "above_90_interval": int(np.sum(target_cdf > 0.95)),
            "by_origin_age": age_rows,
            "decomposition_mean": {
                name: float(np.mean([r[name] for r in components]))
                for name in (
                    "past_mean_minus_target_s",
                    "saved_net_adjustment_s",
                    "past_mean_minus_recent_three_s",
                )
            },
        },
        "large_error_cases": cases,
        "sources": {
            "review_path": str(review_path),
            "review_sha256": digest(review_path),
            "F2_archive": proof,
            "original_handoff": input_proof,
            "builder_sha256": digest(Path(__file__)),
            "canonical_anchor": "src/apexpinn/models/stints.py:303; mean(y-history_shape)",
            "history_selection": "src/apexpinn/data/guards.py:105; every scored past lap",
        },
        "limits": [
            "Overlapping origins are dependent; counts are not independent experimental replicates.",
            "The decomposition is algebraic. Its terms are not independently identified causal effects.",
            "Driver pace management, traffic, trend correction and heat-proxy mismatch "
            "remain untested explanations.",
            "No rows, phi values, calibration factors, model weights or acceptance rules were changed.",
        ],
    }


def render_diagnostic(result: dict) -> str:
    monaco = result["monaco"]
    lines = [
        "# Saved forecast failure review",
        "",
        "Generated by apexpinn.eval.saved_diagnostic. Do not edit by hand.",
        "",
        "Evidence: Inferred, post-hoc analysis of the unchanged v1 saved forecasts and Gold observations.",
        "No fitting, model loading or forecast execution.",
        "",
        "## Monaco",
        "",
        f"{monaco['n']} h5 forecasts from {len(monaco['events'])} event and {monaco['stints']} stints.",
        "",
        "| Model | RMSE (s) | Bias (s) | 90% coverage | 90% width (s) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, row in monaco["models"].items():
        lines.append(
            f"| {name} | {row['rmse']:.4f} | {row['bias']:+.4f} | "
            f"{100 * row['coverage_90']:.2f}% | {row['width_90']:.4f} |"
        )
    lines += [
        "",
        f"M2 overpredicts {100 * monaco['overprediction_share']:.2f}% of endpoints. "
        f"{monaco['below_90_interval']} targets lie below its 90% interval and "
        f"{monaco['above_90_interval']} lie above it.",
        "Poor coverage accompanies a directional mean error. A global interval-width adjustment alone "
        "does not establish that this conditional failure is resolved.",
        "",
        "### Origin age",
        "",
        "Display bins below are descriptive and are not new filtering or acceptance rules.",
        "",
        "| Origin stint lap | N | Bias (s) | Past mean minus target (s) | Net saved adjustment (s) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in monaco["by_origin_age"]:
        lines.append(
            f"| {row['origin_stint_lap']} | {row['n']} | {row['bias']:+.4f} | "
            f"{row['past_mean_minus_target_s']:+.4f} | {row['saved_net_adjustment_s']:+.4f} |"
        )
    lines += [
        "",
        "The shared anchor is the mean historical residual, using all scored past laps. "
        "For fixed saved predictions, error = (past mean - target) + (prediction - past mean). "
        "The second term is the saved model's net adjustment, not a newly evaluated physical state.",
        "",
        "## Largest saved errors",
        "",
    ]
    for item in result["large_error_cases"][:3]:
        case, comp = item["case"], item["decomposition"]
        lines += [
            f"### {case['stint_id']}, origin {case['t0']}",
            "",
            f"Past mean {comp['past_mean_s']:.6f} s; target {case['y_true']:.6f} s; "
            f"saved M2 forecast {case['predictions']['M2']:.6f} s.",
            f"Error {comp['error_s']:.6f} s = historical-mean gap "
            f"{comp['past_mean_minus_target_s']:.6f} s + net adjustment "
            f"{comp['saved_net_adjustment_s']:.6f} s.",
            "Past corrected observations (stint lap: seconds): "
            + ", ".join(f"{r['stint_lap']}: {r['proxy_y']:.3f}" for r in comp["history"]),
            "",
        ]
    lines += [
        "## What the evidence supports",
        "",
        "The extreme examples are dominated by the difference between admitted historical lap times "
        "and later targets. Their small net M2 adjustments cannot offset that gap. "
        "This supports reviewing data eligibility and shared anchoring "
        "in a separately declared future method.",
        "Monaco shows a broader directional error across saved model classes. The artifact-only analysis "
        "does not identify driver behavior, traffic, fuel correction or thermal dynamics "
        "as the unique cause.",
        "Keep v1 results intact. Review the prospective experiment and budget "
        "with the user before any new fit.",
        "",
        *["- " + line for line in result["limits"]],
        "",
        "Source hashes, per-case histories and full diagnostics are in diagnostic.json.",
        "",
    ]
    return "\n".join(lines)


def build_diagnostic(manifest_path: Path, review_path: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError("use a new diagnostic output directory")
    result = diagnose(manifest_path, review_path)
    output.mkdir(parents=True)
    (output / "diagnostic.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    (output / "diagnostic.md").write_text(render_diagnostic(result), encoding="utf-8")
    return result
