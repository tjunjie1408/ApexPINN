"""Development-only Route A fit slots, split preparation, and scoring."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import yaml

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.cloud.session import check_session
from apexpinn.contracts import Decisions
from apexpinn.data.gold import (
    FoldNormalization,
    _decisions_hash,
    _normalize,
    _proxy_values,
    _valid_proxy,
    _validate_silver,
    build_gold,
    event_eligibility,
    fit_normalization,
)
from apexpinn.data.guards import audit_origins, slice_at_origin
from apexpinn.data.route_a_batch import RouteAStintBatch, route_a_batch_from_gold, stint_circuit_map
from apexpinn.data.silver import PRIMARY_KEY
from apexpinn.eval.metrics import rmse
from apexpinn.eval.prepared import PreparedEvaluation, _identity, _readonly, prepare_evaluation, run_prepared
from apexpinn.eval.protocol import (
    EvaluationFold,
    ForecastRecord,
    OriginAudit,
    ProtocolConfig,
    _fields,
    inner_circuit_split,
    score_forecasts,
    summarize_origins,
)
from apexpinn.models.ode_route_a import (
    CircuitSeverityODEModel,
    RouteAEnsemble,
    RouteAMember,
    sample_route_a_prior_physics,
)
from apexpinn.physics.residuals import COMPOUNDS, POSITIVITY_FLOOR
from apexpinn.sim.calibration import _scored_dry_development_mask
from apexpinn.train.baseline_study import frame_digest
from apexpinn.train.cloud_checkpoint import CheckpointError, require_remote_gpu, tree_digest
from apexpinn.train.physics_study import save_jsonl
from apexpinn.train.route_a_trainer import train_route_a_remote
from apexpinn.train.run_meta import run_metadata
from apexpinn.train.trainer import TrainConfig

METHOD_ID = "apexpinn.m2_route_a/v1"
MODES = ("loco", "h2_2023_to_2024", "all_dev")
H2_MODE = MODES[1]
ALL_DEV_FOLD = "all_dev"
REGULARIZERS = ("severity_reg_weight", "stint_offset_reg_weight", "delta_b_reg_weight")


class _UniqueKeysLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if type(key) is not str or key in seen:
                raise ValueError(f"Route A YAML requires unique string keys; found {key!r}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _positive_number(value) -> bool:
    return type(value) in (int, float) and np.isfinite(value) and value > 0


def _validate_fields(value, spec: dict, where: str) -> None:
    if not isinstance(value, dict) or value.keys() != spec.keys():
        raise ValueError(f"{where} has unknown or missing keys")
    for key, expected in spec.items():
        actual = value[key]
        path = f"{where}.{key}"
        if isinstance(expected, dict):
            _validate_fields(actual, expected, path)
        elif callable(expected):
            if not expected(actual):
                raise ValueError(f"invalid {path}: {actual!r}")
        elif (
            type(actual) is not type(expected)
            or actual != expected
            or (
                isinstance(expected, list)
                and any(type(a) is not type(b) for a, b in zip(actual, expected, strict=True))
            )
        ):
            raise ValueError(f"invalid {path}: expected {expected!r}, got {actual!r}")


def route_a_configurations(method: dict) -> list[dict]:
    """Generate the deterministic learning-rate trials at the declared penalty weights."""
    low, high, count = method["M2_route_a"]["learning_rate_logspace"]
    return [
        {"learning_rate": float(rate), **method["regularization"]} for rate in np.geomspace(low, high, count)
    ]


def read_route_a_method(path: Path) -> dict:
    """Validate the complete v1 method declaration before constructing any fit slot."""
    try:
        method = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeysLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid Route A YAML: {exc}") from exc

    def positive_int(value):
        return type(value) is int and value >= 1

    def learning_rate_grid(value):
        return (
            isinstance(value, list)
            and len(value) == 3
            and _positive_number(value[0])
            and _positive_number(value[1])
            and value[0] < value[1]
            and type(value[2]) is int
            and value[2] == 8
        )

    _validate_fields(
        method,
        {
            "method_id": METHOD_ID,
            "status": "prepared_not_run",
            "training_location": "kaggle_single_t4_only",
            "supported_runtimes": ["kaggle", "colab"],
            "dataset_split": "development",
            "python": "3.12",
            "float64": True,
            "decisions_config": "configs/decisions_v1.yaml",
            "phi_labels": ["mid"],
            "seed": lambda value: type(value) is int and 0 <= value < 2**32 - 1_100_000,
            "ensemble_members": 5,
            "tuning_trials": 8,
            "horizons": [1, 3, 5, 10],
            "primary_horizon": 5,
            "checkpoint_every": positive_int,
            "uncertainty": "exact_equal_weight_Gaussian_mixture_no_maximum_noise_floor",
            "regularization": dict.fromkeys(REGULARIZERS, _positive_number),
            "physics": {
                "rho_c": "floor_plus_softplus_base_and_cumulative_floor_plus_softplus_increments",
                "compound_order": list(COMPOUNDS),
                "circuit_severity": "exp_of_log_severity_centered_over_training_circuits",
                "unseen_circuit_severity": 1.0,
                "severity_penalty": "mean_squared_centered_log_severity",
                "compound_delta_b_reference": "C3",
                "compound_delta_b_reference_s": 0.0,
                "hierarchical_offset": "b_group[session_id, driver_id] + compound_delta_b[c] + u_stint[s]",
            },
            "M2_route_a": {
                "steps": positive_int,
                "warm_steps": 0,
                "ramp_steps": 0,
                "learning_rate_logspace": learning_rate_grid,
                "rtol": _positive_number,
                "atol": _positive_number,
                "grad_clip": _positive_number,
                "log_every": positive_int,
            },
            "stages": {
                "stage_1_pilot": {"mode": "loco", "fold": "F4", "phi": "mid", "fit_slots": 18},
                "stage_1b_h2_pilot": {
                    "mode": H2_MODE,
                    "phi": "mid",
                    "inner_validation_fold": "F6",
                    "fit_slots": 18,
                },
                "stage_2_expansion": {
                    "remaining_loco_folds": ["F1", "F2", "F3", "F5", "F6"],
                    "loco_fit_slots": 90,
                    "all_dev_final_fit_slots": 18,
                    "max_total_branch_fits": 144,
                    "gated_on_stage_1_pass": True,
                },
            },
        },
        "Route A method",
    )
    rates = [trial["learning_rate"] for trial in route_a_configurations(method)]
    if len(set(rates)) != method["tuning_trials"] or not np.isfinite(rates).all():
        raise ValueError("Route A requires eight distinct finite learning rates")
    return method


def plan_route_a_jobs(
    method: dict,
    decisions: Decisions,
    *,
    mode: str,
    folds: Sequence[str] | None = None,
    phis: Sequence[str] | None = None,
) -> dict:
    """Return deterministic development fit slots without loading data or requiring devices."""
    if mode not in MODES:
        raise ValueError(f"invalid Route A mode {mode!r}")
    if method["dataset_split"] != "development":
        raise ValueError("Route A requires the development dataset")
    if (
        tuple(method["horizons"]) != tuple(decisions.horizons)
        or method["primary_horizon"] != decisions.primary_horizon
    ):
        raise ValueError("Route A horizons differ from decisions")
    trial_count, ensemble_count = method["tuning_trials"], method["ensemble_members"]
    labels = tuple(method["phi_labels"] if phis is None else phis)
    if not labels or len(set(labels)) != len(labels) or not set(labels) <= set(method["phi_labels"]):
        raise ValueError("phi labels must be unique declared values")
    selected = tuple(decisions.folds if folds is None else folds)
    if mode == "loco":
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= decisions.folds.keys():
            raise ValueError("LOCO folds must be unique configured values")
        job_folds = tuple(fold for fold in decisions.folds if fold in selected)
    else:
        if folds is not None:
            raise ValueError("--fold applies only to loco")
        inner_fold = method["stages"]["stage_1b_h2_pilot"]["inner_validation_fold"]
        if inner_fold not in decisions.folds:
            raise ValueError("Route A requires the declared inner validation fold")
        job_folds = (None,)
    jobs = [{"mode": mode, "fold": fold, "phi_label": phi} for fold in job_folds for phi in labels]
    return {
        "status": "NOT RUN",
        "mode": mode,
        "jobs": jobs,
        "tuning_trials": trial_count * len(jobs),
        "calibration_fits": ensemble_count * len(jobs),
        "final_fits": ensemble_count * len(jobs),
        "total_fits": (trial_count + 2 * ensemble_count) * len(jobs),
        "execution": method["training_location"],
        "supported_runtimes": method["supported_runtimes"],
        "resume": "same output path and unchanged identity",
    }


def _save_model(path: Path, model: CircuitSeverityODEModel) -> str:
    pending = path.with_name(path.stem + ".pending.eqx")
    eqx.tree_serialise_leaves(pending, model)
    pending.replace(path)
    return digest(path)


def fit_route_a_once(
    method: dict,
    train_circuit_ids: Sequence[str],
    parameters: dict,
    seed: int,
    batch: RouteAStintBatch,
    folder: Path,
    run_id: dict,
) -> tuple[CircuitSeverityODEModel, dict]:
    """Open one immutable slot, resuming compatible running state when present."""
    require_remote_gpu()
    check_session()
    if tuple(train_circuit_ids) != batch.circuit_ids:
        raise ValueError("training circuit IDs must match the Route A batch")
    expected = {
        **run_id,
        "method_sha256_parsed": identity(method),
        "model": "M2_route_a",
        "parameters": parameters,
        "seed": seed,
        "batch_sha256": tree_digest(batch),
        "batch_index_sha256": identity([batch.circuit_ids, batch.group_keys, batch.stint_ids]),
    }
    path = folder / "fit.json"
    prior = json.loads(path.read_text()) if path.exists() else None
    if prior is not None:
        if prior["identity"] != expected:
            raise CheckpointError("fit identity changed; use a new run directory")
        if prior["status"] == "failed":
            raise RuntimeError("fit previously failed; no unbudgeted retry")
        if prior["status"] not in ("running", "finished"):
            raise CheckpointError("unrecognized fit slot status")

    key = jax.random.key(seed)
    spec = method["M2_route_a"]
    template = CircuitSeverityODEModel.init(
        train_circuit_ids,
        physics=sample_route_a_prior_physics(jax.random.fold_in(key, 101)),
        train_cfg=TrainConfig(
            n_steps=spec["steps"],
            n_warm=spec["warm_steps"],
            n_ramp=spec["ramp_steps"],
            learning_rate=parameters["learning_rate"],
            grad_clip=spec["grad_clip"],
            log_every=spec["log_every"],
            float64=method["float64"],
        ),
        rtol=spec["rtol"],
        atol=spec["atol"],
        **{name: parameters[name] for name in REGULARIZERS},
    )
    model_path = folder / "model.eqx"
    if prior is not None and prior["status"] == "finished":
        if not model_path.is_file() or digest(model_path) != prior["model_sha256"]:
            raise CheckpointError("saved fitted-model hash mismatch")
        return eqx.tree_deserialise_leaves(model_path, template), prior

    contract = {"identity": expected, "evidence": "Observed", "clock": "time.perf_counter"}
    write_json(path, {**contract, "status": "running"})
    started = time.perf_counter()
    try:
        model, trace = train_route_a_remote(
            template, batch, key, folder, expected, checkpoint_every=method["checkpoint_every"]
        )
        if not trace["complete"]:
            raise CheckpointError("Route A fit returned before reaching its final step")
        record = {
            **contract,
            "status": "finished",
            "elapsed_s": trace["recorded_elapsed_s"],
            "model_sha256": _save_model(model_path, model),
            "state_sha256": tree_digest(model),
            "trace": trace,
        }
        write_json(path, record)
        return model, record
    except (CheckpointError, OSError):
        raise
    except Exception as exc:
        write_json(
            path,
            {
                **contract,
                "status": "failed",
                "elapsed_s": time.perf_counter() - started,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise


def _all_training_normalization(silver: pd.DataFrame, decisions: Decisions) -> FoldNormalization:
    """Fit the Gold transform with the canonical eligibility rules and no excluded development fold."""
    _validate_silver(silver, decisions)
    proxy = str(decisions.heat_load_proxy["formula"])
    if decisions.heat_load_proxy.get("normalization") != "per_fold_minmax":
        raise ValueError("Route A requires the frozen Gold min/max transform")
    eligibility = event_eligibility(silver).set_index("session_id")["eligible"]
    values = _proxy_values(silver, proxy)
    use = (
        silver.session_id.map(eligibility).eq(True)
        & silver.is_scored_lap.eq(True)
        & silver.proxy_telemetry_missing.eq(False).fillna(False)
        & _valid_proxy(values)
    )
    train = silver.loc[use].assign(fitted_proxy=values.loc[use]).sort_values(list(PRIMARY_KEY))
    if train.empty:
        raise ValueError("no usable all-circuit development training rows")
    lower, upper = float(train.fitted_proxy.min()), float(train.fitted_proxy.max())
    q = _normalize(train.fitted_proxy, lower, upper)
    means = q.groupby(train.circuit_id).mean().sort_index()
    fingerprint = pd.util.hash_pandas_object(train[[*PRIMARY_KEY, "fitted_proxy"]], index=False)
    return FoldNormalization(
        test_fold=ALL_DEV_FOLD,
        proxy=proxy,
        phi=float(train.phi.iloc[0]),
        lower=lower,
        upper=upper,
        n_train=len(train),
        training_events=tuple(sorted(train.session_id.unique())),
        training_circuits=tuple(means.index),
        circuit_q_means=tuple((str(c), float(v)) for c, v in means.items()),
        training_q_mean=float(q.mean()),
        decisions_sha256=_decisions_hash(decisions),
        training_rows_sha256=hashlib.sha256(fingerprint.to_numpy().tobytes()).hexdigest(),
    )


@dataclass(frozen=True)
class _Evaluation:
    data: EvaluationFold
    config: ProtocolConfig
    prepared: PreparedEvaluation
    circuits: dict[str, str]

    def run(self, forecaster, *, model_name: str | None = None, cache: Path):
        check_session()
        config = self.config if model_name is None else replace(self.config, model_name=model_name)
        data = replace(self.data, model_hash=forecaster.state_digest())
        audit: list[OriginAudit] = []
        rows = run_prepared(forecaster, data, config, self.prepared, audit=audit, checkpoint_dir=cache)
        if not any(record.horizon == config.decisions.primary_horizon for record in rows):
            raise ValueError("no eligible Route A primary-horizon forecasts")
        return rows, audit


def _known_circuit_evaluation(data: EvaluationFold, cfg: ProtocolConfig) -> PreparedEvaluation:
    """Prepare identical 2024 known-circuit inputs for the two severity arms."""
    started = time.perf_counter()
    horizons = tuple(cfg.decisions.horizons)
    gold = data.gold
    groups = {str(key): group for key, group in gold.groupby("stint_id", sort=True)}
    candidates = audit_origins(gold, horizons=horizons, k_min=cfg.decisions.k_min)
    audit, inputs = [], {}
    for origin in candidates.itertuples(index=False):
        fold, event, stint_id, t0, horizon = (
            H2_MODE,
            origin.session_id,
            origin.stint_id,
            origin.t0,
            origin.horizon,
        )
        fields = _fields(cfg, fold, data, event, stint_id, t0, horizon)
        fields["instrument"]["evaluated_fold"] = origin.split_fold
        fields["conditions"]["evaluation_stage"] = "known_circuit_2024"
        reason = origin.reason
        if not reason:
            stint = groups[stint_id]
            circuit = str(stint.circuit_id.iloc[0])
            try:
                history, design, labels = slice_at_origin(
                    stint,
                    t0,
                    horizon,
                    k_min=cfg.decisions.k_min,
                    circuit_q_mean=data.normalization.context_q_mean(circuit),
                )
            except ValueError as exc:
                reason = f"input_quality: {exc}"
            else:
                if not np.isfinite(labels[-1]):
                    reason = "target_nonfinite"
                else:
                    template = ForecastRecord(
                        cfg.model_name,
                        fold,
                        event,
                        stint_id,
                        t0,
                        horizon,
                        t0 + horizon,
                        cfg.phi,
                        float(labels[-1]),
                        0.0,
                        1.0,
                        (0.0,),
                        (1.0,),
                        **fields,
                    )
                    frozen = replace(
                        history, tau=_readonly(history.tau), y=_readonly(history.y), q=_readonly(history.q)
                    )
                    inputs[template.key] = template, frozen, design.scenario
        fields["quantity"] = {"metric": "origin_eligibility", "unit": "boolean"}
        audit.append(OriginAudit(fold, event, stint_id, t0, horizon, not reason, reason, **fields))
    return PreparedEvaluation(
        _identity(data, cfg), tuple(audit), inputs, time.perf_counter() - started, horizons
    )


def _prepare_scoring(gold, stats, cfg, *, fold, validation_fold=None, inner=False) -> _Evaluation:
    data = EvaluationFold(gold, stats, frame_digest(gold), "input-preparation", validation_fold)
    if fold == H2_MODE:
        prepared = _known_circuit_evaluation(data, cfg)
    else:
        horizons = (cfg.decisions.primary_horizon,) if inner else None
        prepared = prepare_evaluation(fold, data, cfg, horizons=horizons)
    if not any(key[-2] == cfg.decisions.primary_horizon for key in prepared.inputs):
        raise ValueError("declared Route A evaluation population has no eligible primary-horizon origins")
    return _Evaluation(data, cfg, prepared, stint_circuit_map(gold))


def _score_member(model, evaluation: _Evaluation, folder: Path) -> float:
    rows, _ = evaluation.run(RouteAMember(model, evaluation.circuits), cache=folder / "forecast_checkpoints")
    value = rmse([row.y_true for row in rows], [row.y_pred for row in rows])
    if not np.isfinite(value):
        raise ValueError("nonfinite inner primary RMSE")
    return float(value)


def _pearson(a, b) -> float | None:
    if len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _empirical_slopes(train_gold: pd.DataFrame) -> dict:
    """Use the simulator's OLS stint/circuit support rules directly on unscaled target slopes."""
    keep = _scored_dry_development_mask(train_gold)
    slopes = defaultdict(list)
    for (_, circuit, _), stint in train_gold.loc[keep].groupby(
        ["session_id", "circuit_id", "stint_id"], observed=True
    ):
        if len(stint) < 8:
            continue
        tau = stint.stint_lap.to_numpy(dtype=float, copy=True)
        tau -= tau.mean()
        y = stint.proxy_y.to_numpy(dtype=float)
        denominator = float(tau @ tau)
        if denominator > 0:
            slope = float(tau @ (y - y.mean()) / denominator)
            if not np.isfinite(slope):
                raise ValueError("nonfinite empirical stint slope")
            slopes[str(circuit)].append(slope)
    return {
        circuit: {"median_s_per_lap": float(np.median(values)), "n_stints": len(values)}
        for circuit, values in sorted(slopes.items())
        if len(values) >= 5
    }


def _finite_json(value):
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def _support(train_gold: pd.DataFrame) -> dict:
    use = _scored_dry_development_mask(train_gold)
    if "is_model_input_lap" in train_gold:
        use &= train_gold.is_model_input_lap.eq(True)
    stints = train_gold.loc[use].drop_duplicates("stint_id")
    by_circuit = {
        str(circuit): rows.compound_c.astype(str).value_counts().sort_index().to_dict()
        for circuit, rows in stints.groupby("circuit_id", observed=True)
    }

    def connected_from_c3(groups) -> list[str]:
        edges = [set(group) for group in groups]
        seen = {"C3"} if any("C3" in edge for edge in edges) else set()
        for _ in COMPOUNDS:
            seen = seen.union(*(edge for edge in edges if seen & edge))
        return sorted(seen)

    by_group = stints.groupby(["session_id", "driver_id"], observed=True).compound_c
    return {
        "stints_by_circuit_compound": by_circuit,
        "compounds_connected_to_c3_by_circuit": connected_from_c3(by_circuit.values()),
        "compounds_connected_to_c3_by_session_driver": connected_from_c3(rows for _, rows in by_group),
        "session_driver_groups": int(by_group.ngroups),
    }


def route_a_diagnostics(ensemble: RouteAEnsemble, train_gold: pd.DataFrame, *, method: dict) -> dict:
    """Report physical constraints and a training-only circuit-slope plausibility check."""
    if len(ensemble.members) != method["ensemble_members"]:
        raise ValueError("incorrect Route A ensemble size")
    empirical = _empirical_slopes(train_gold)
    circuits = ensemble.members[0].model.train_circuit_ids
    fitted_slopes = sorted(set(circuits) & empirical.keys())
    slopes = [empirical[circuit]["median_s_per_lap"] for circuit in fitted_slopes]
    members, severities = [], []
    for member in ensemble.members:
        model, physics = member.model, member.model.physics
        if model.train_circuit_ids != circuits:
            raise ValueError("Route A ensemble training circuit identities differ")
        k, rho, gamma, h_opt, kappa, delta_b = map(
            np.asarray,
            (physics.k, physics.rho, physics.gamma, physics.h_opt, physics.kappa, physics.compound_delta_b),
        )
        increments = np.diff(rho, prepend=0.0)
        severity = dict(zip(circuits, np.asarray(model.circuit_severity).tolist(), strict=True))
        severities.append(list(severity.values()))
        finite = all(np.isfinite(x).all() for x in (k, rho, gamma, h_opt, kappa, delta_b, severities[-1]))
        collapsed = (
            not finite
            or bool(np.any(increments <= 2 * POSITIVITY_FLOOR))
            or bool(np.any(k <= POSITIVITY_FLOOR))
            or bool(np.any(gamma <= 0))
            or float(kappa) <= 0
            or bool(np.any((h_opt <= 0) | (h_opt >= 1)))
            or min(severity.values()) <= 0
        )
        members.append(
            {
                "k": k.tolist(),
                "rho": rho.tolist(),
                "rho_increments": increments.tolist(),
                "min_rho_margin_over_2x_floor": float(increments.min() - 2 * POSITIVITY_FLOOR),
                "gamma": gamma.tolist(),
                "h_opt": h_opt.tolist(),
                "kappa": float(kappa),
                "compound_delta_b": delta_b.tolist(),
                "adjacent_delta_b_steps": np.diff(delta_b).tolist(),
                "circuit_severity": severity,
                "log_severity_sum": float(jnp.sum(model.log_severity)),
                "collapsed": collapsed,
                "severity_slope_pearson_r": _pearson([severity[c] for c in fitted_slopes], slopes),
            }
        )
    mean_severity = dict(zip(circuits, np.mean(severities, axis=0).tolist(), strict=True))
    return _finite_json(
        {
            "members": members,
            "collapsed_members": sum(member["collapsed"] for member in members),
            "ensemble_mean_severity": mean_severity,
            "empirical_circuit_slopes": empirical,
            "paired_circuits": fitted_slopes,
            "severity_slope_pearson_r": _pearson([mean_severity[c] for c in fitted_slopes], slopes),
            "support": _support(train_gold),
        }
    )


def _seed_slots(method: dict, decisions: Decisions, mode: str, fold: str | None) -> dict:
    shard = (
        tuple(decisions.folds).index(fold) if fold is not None else len(decisions.folds) + MODES.index(mode)
    )
    base = method["seed"] + 10_000 * shard
    members = [base + 1_000_000 + n for n in range(method["ensemble_members"])]
    return {
        "tuning": [base + n for n in range(method["tuning_trials"])],
        "calibration": members,
        "final": members,
    }


def _select_parameters(method, batch, evaluation, job, job_identity, seeds):
    tuning = []
    for trial, (parameters, seed) in enumerate(zip(route_a_configurations(method), seeds, strict=True)):
        check_session()
        folder = job / "trials" / f"trial_{trial:02d}"
        path = folder / "trial.json"
        fit_path = folder / "fit.json"
        slot = {"trial": trial, "seed": seed, "parameters": parameters, "identity": job_identity}
        if path.exists():
            row = json.loads(path.read_text())
            if (
                any(row[name] != value for name, value in slot.items())
                or not fit_path.is_file()
                or digest(fit_path) != row["fit_record_sha256"]
            ):
                raise CheckpointError("completed trial identity changed")
            if row["model_sha256"] is not None:
                model_path = folder / "model.eqx"
                if not model_path.is_file() or digest(model_path) != row["model_sha256"]:
                    raise CheckpointError("completed trial model hash mismatch")
        else:
            started = time.perf_counter()
            try:
                model, fit = fit_route_a_once(
                    method, batch.circuit_ids, parameters, seed, batch, folder, job_identity
                )
            except (CheckpointError, OSError):
                raise
            except Exception:
                if not fit_path.is_file():
                    raise
                fit = json.loads(fit_path.read_text())
                if fit["status"] != "failed":
                    raise
                row = {**slot, "status": "failed", "error": fit["error"], "rmse_primary_s": None}
            else:
                try:
                    score = _score_member(model, evaluation, folder)
                except ValueError as exc:
                    row = {**slot, "status": "failed", "error": str(exc), "rmse_primary_s": None}
                else:
                    row = {**slot, "status": "finished", "rmse_primary_s": score}
            row.update(
                fit_recorded_s=fit["elapsed_s"],
                fit_record_sha256=digest(fit_path),
                model_sha256=fit.get("model_sha256"),
                elapsed_s=time.perf_counter() - started,
            )
            write_json(path, row)
        tuning.append(row)
    successful = [trial for trial in tuning if trial["status"] == "finished"]
    if not successful:
        raise RuntimeError("all eight Route A tuning slots failed")
    best = min(successful, key=lambda row: (row["rmse_primary_s"], row["trial"]))
    selection = {
        "trial": best["trial"],
        "parameters": best["parameters"],
        "rmse_primary_s": best["rmse_primary_s"],
        "rule": "minimum inner h5 RMSE; trial index tie-break",
        "identity": job_identity,
    }
    path = job / "selection.json"
    _write_immutable_json(path, selection)
    return selection, tuning


def _write_immutable_json(path: Path, record: dict) -> None:
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise CheckpointError(f"existing {path.name} differs from the declared record")
    else:
        write_json(path, record)


def _calibrate_members(method, parameters, batch, evaluation, job, job_identity, seeds):
    calibrations = []
    for index, seed in enumerate(seeds):
        folder = job / "calibration" / f"member_{index}"
        path = folder / "calibration.json"
        model, fit = fit_route_a_once(
            method, batch.circuit_ids, parameters, seed, batch, folder, job_identity
        )
        expected = {
            "member": index,
            "seed": seed,
            "model_sha256": fit["model_sha256"],
            "elapsed_s": fit["elapsed_s"],
        }
        if path.exists():
            record = json.loads(path.read_text())
            if any(record[name] != value for name, value in expected.items()):
                raise CheckpointError("saved calibration identity changed")
        else:
            noise = max(_score_member(model, evaluation, folder), 1e-6)
            record = {**expected, "validation_scale_s": noise}
            write_json(path, record)
        if not _positive_number(record["validation_scale_s"]):
            raise CheckpointError("invalid saved calibration noise scale")
        calibrations.append(record)
    return calibrations


def _fit_final_members(method, parameters, batch, job, job_identity, seeds, calibrations):
    models, finals = [], []
    for index, (seed, calibration) in enumerate(zip(seeds, calibrations, strict=True)):
        folder = job / "final" / f"member_{index}"
        model, fit = fit_route_a_once(
            method, batch.circuit_ids, parameters, seed, batch, folder, job_identity
        )
        noise = jnp.asarray(calibration["validation_scale_s"], dtype=model.noise_s.dtype)
        model = eqx.tree_at(lambda member: member.noise_s, model, noise)
        path = folder / "calibrated_model.eqx"
        model_hash = tree_digest(model)
        if path.exists():
            existing = eqx.tree_deserialise_leaves(path, model)
            if tree_digest(existing) != model_hash:
                raise CheckpointError("saved calibrated model differs from its fit and calibration")
            sha256 = digest(path)
        else:
            sha256 = _save_model(path, model)
        models.append(model)
        finals.append(
            {
                "member": index,
                "seed": seed,
                "model_sha256": fit["model_sha256"],
                "elapsed_s": fit["elapsed_s"],
                "state_sha256": model_hash,
                "calibrated_model_sha256": sha256,
                "centered_stint_offset_means": fit["trace"].get("centered_stint_offset_means"),
            }
        )
    if len({row["state_sha256"] for row in finals}) != method["ensemble_members"]:
        raise ValueError("Route A ensemble members must be distinct")
    return models, finals


def run_route_a_job(
    silver: pd.DataFrame,
    decisions: Decisions,
    method: dict,
    root: Path,
    *,
    mode: str,
    fold: str | None,
    phi_label: str,
    run_id: dict,
) -> dict:
    """Run one fixed-budget development job and publish a hash-bound result."""
    require_remote_gpu()
    check_session()
    if (mode == "loco") != (fold is not None):
        raise ValueError("a single configured fold is required for loco only")
    plan_route_a_jobs(
        method, decisions, mode=mode, folds=None if fold is None else (fold,), phis=(phi_label,)
    )
    if (
        silver.empty
        or not {"dataset_split", "season", "session_id", "phi"} <= set(silver)
        or not silver.dataset_split.eq("development").fillna(False).all()
        or not silver.season.isin((2023, 2024)).all()
        or not silver.session_id.isin(decisions.dev_events).all()
    ):
        raise ValueError("Route A accepts only declared 2023 and 2024 development rows")
    phi = getattr(decisions, f"phi_{phi_label}")
    if not silver.phi.eq(phi).fillna(False).all():
        raise ValueError("Route A input phi differs from the declared label")

    job = root / "jobs" / f"M2_route_a_{fold or mode}_{phi_label}"
    job_identity = {
        "run": run_id,
        "method": identity(method),
        "decisions": _decisions_hash(decisions),
        "input_frame": frame_digest(silver),
        "mode": mode,
        "fold": fold,
        "phi_label": phi_label,
    }
    result_path = job / "job.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result["identity"] != job_identity:
            raise CheckpointError("Route A job identity changed")
        for filename, expected in result["files"].items():
            if not (job / filename).is_file() or digest(job / filename) != expected:
                raise CheckpointError(f"completed Route A job payload changed: {filename}")
        return result

    training_silver = silver.loc[silver.season.eq(2023)] if mode == H2_MODE else silver
    cfg = ProtocolConfig(decisions, "M2_route_a", phi)
    if mode == "loco":
        split = inner_circuit_split(decisions, fold)
        inner_fold, validation_fold = fold, split.validation_fold
        inner_stats = fit_normalization(
            training_silver, decisions, test_fold=fold, training_circuits=split.training_circuits
        )
        outer_stats = fit_normalization(training_silver, decisions, test_fold=fold)
    else:
        inner_fold = method["stages"]["stage_1b_h2_pilot"]["inner_validation_fold"]
        validation_fold = None
        inner_stats = fit_normalization(training_silver, decisions, test_fold=inner_fold)
        outer_stats = _all_training_normalization(training_silver, decisions)
    inner_gold = build_gold(training_silver, inner_stats, decisions)
    outer_gold = build_gold(training_silver, outer_stats, decisions)
    inner_batch = route_a_batch_from_gold(inner_gold, inner_stats)
    outer_batch = route_a_batch_from_gold(outer_gold, outer_stats)
    inner_eval = _prepare_scoring(
        inner_gold, inner_stats, cfg, fold=inner_fold, validation_fold=validation_fold, inner=True
    )
    outer_eval = None
    if mode == "loco":
        outer_eval = _prepare_scoring(outer_gold, outer_stats, cfg, fold=fold)
    elif mode == H2_MODE:
        known_2024 = silver.loc[silver.season.eq(2024) & silver.circuit_id.isin(outer_batch.circuit_ids)]
        outer_eval = _prepare_scoring(
            build_gold(known_2024, outer_stats, decisions), outer_stats, cfg, fold=H2_MODE
        )

    seeds = _seed_slots(method, decisions, mode, fold)
    split_record = {
        "identity": job_identity,
        "seeds": seeds,
        "inner_normalization": json.loads(json.dumps(asdict(inner_stats))),
        "final_normalization": json.loads(json.dumps(asdict(outer_stats))),
        "inner_train_circuits": list(inner_batch.circuit_ids),
        "final_train_circuits": list(outer_batch.circuit_ids),
        "inner_validation_fold": validation_fold or inner_fold,
        "inner_origins": len(inner_eval.prepared.inputs),
        "outer_origins": len(outer_eval.prepared.inputs) if outer_eval is not None else 0,
    }
    _write_immutable_json(job / "splits.json", split_record)
    selection, trials = _select_parameters(
        method, inner_batch, inner_eval, job, job_identity, seeds["tuning"]
    )
    parameters = selection["parameters"]
    calibrations = _calibrate_members(
        method, parameters, inner_batch, inner_eval, job, job_identity, seeds["calibration"]
    )
    models, finals = _fit_final_members(
        method, parameters, outer_batch, job, job_identity, seeds["final"], calibrations
    )

    metrics, origin_metrics = [], []
    unit_metrics = {}
    if outer_eval is not None:
        ensemble = RouteAEnsemble(tuple(RouteAMember(model, outer_eval.circuits) for model in models))
        records, audit = outer_eval.run(ensemble, cache=job / "forecast_checkpoints")
        metrics = [asdict(metric) for metric in score_forecasts(records)]
        origin_metrics = [asdict(metric) for metric in summarize_origins(audit)]
        save_jsonl(job / "forecasts.jsonl", records)
        save_jsonl(job / "origin_audit.jsonl", audit)
        if mode == H2_MODE:
            unit = RouteAEnsemble(
                tuple(replace(member, force_unit_severity=True) for member in ensemble.members)
            )
            unit_records, _ = outer_eval.run(
                unit, model_name="M2_route_a/unit_severity", cache=job / "forecast_checkpoints_unit_severity"
            )
            save_jsonl(job / "forecasts_unit_severity.jsonl", unit_records)
            unit_metrics["unit_severity_metrics"] = [
                asdict(metric) for metric in score_forecasts(unit_records)
            ]
    else:
        ensemble = RouteAEnsemble(tuple(RouteAMember(model) for model in models))

    check_session()
    training_gold = outer_gold.loc[
        outer_gold.stint_id.isin(outer_batch.stint_ids) & outer_gold.is_model_input_lap.eq(True)
    ]
    diagnostics = route_a_diagnostics(ensemble, training_gold, method=method)
    write_json(job / "diagnostics.json", diagnostics)
    result = {
        "schema": "apexpinn.route_a_job/v1",
        "status": "finished",
        "evidence": "Observed",
        "identity": job_identity,
        "run_identity": run_id,
        "population": {"dataset_split": "development", "mode": mode, "fold": fold},
        "outer_evaluation": mode if outer_eval is not None else "2025_holdout_locked_not_run",
        "conditions": {
            "model": "M2_route_a",
            "phi": phi,
            "phi_label": phi_label,
            "primary_horizon": method["primary_horizon"],
            "ensemble_members": method["ensemble_members"],
            "normalization_training_circuits": list(outer_stats.training_circuits),
        },
        "instrument": {
            "runtime": run_metadata(seeds=seeds["final"], data_hash=frame_digest(outer_gold)),
            "inner_validation_fold": validation_fold or inner_fold,
        },
        "trials": trials,
        "selection": parameters,
        "calibration_fits": calibrations,
        "final_fits": finals,
        "metrics": metrics,
        "origin_metrics": origin_metrics,
        **unit_metrics,
        "diagnostics": diagnostics,
        "files": {
            path.relative_to(job).as_posix(): digest(path)
            for path in sorted(job.rglob("*"))
            if path.is_file()
            and path.name
            in {
                "splits.json",
                "trial.json",
                "fit.json",
                "selection.json",
                "calibration.json",
                "diagnostics.json",
                "model.eqx",
                "calibrated_model.eqx",
                "forecasts.jsonl",
                "forecasts_unit_severity.jsonl",
                "origin_audit.jsonl",
            }
        },
        "G2": "NOT RUN",
    }
    write_json(result_path, result)
    return json.loads(result_path.read_text())
