"""Prepare matched forecast origins for familiar and held-out circuits."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from apexpinn.data.circuit_partition import METHOD_ID, FitPopulation, role_stints, validate_partition
from apexpinn.data.guards import audit_origins, slice_at_origin
from apexpinn.eval.prepared import PreparedEvaluation, _identity, run_prepared
from apexpinn.eval.protocol import (
    EvaluationFold,
    ForecastRecord,
    OriginAudit,
    ProtocolConfig,
    _fields,
    _validate_fold,
    inner_circuit_split,
)
from apexpinn.train.baseline_study import frame_digest


@dataclass(frozen=True)
class CircuitEvaluationInputs:
    data: EvaluationFold
    config: ProtocolConfig
    prepared: PreparedEvaluation
    role: str


def prepare_role(
    fitted: FitPopulation,
    decisions,
    partition: dict,
    fold: str,
    role: str,
    model: str,
    *,
    horizons: tuple[int, ...] | None = None,
) -> CircuitEvaluationInputs:
    """Prepare labels and histories separately; this function never invokes a forecaster."""
    from apexpinn.cloud.artifacts import identity

    if decisions.status != "frozen":
        raise ValueError("circuit validation requires frozen data decisions")
    if role not in ("id", "ood", "inner_validation") or fold != fitted.outer_fold:
        raise ValueError("unsupported circuit validation evaluation role/fold")
    expected_stage = "inner_fit" if role == "inner_validation" else "final_fit"
    if fitted.stage != expected_stage:
        raise ValueError("evaluation role differs from inner/final fit stage")
    validate_partition(fitted.gold, decisions, partition)
    if fitted.partition_sha256 != identity(partition):
        raise ValueError("circuit validation partition identity changed")
    if fitted.fit_stints != role_stints(partition, fold, expected_stage, decisions):
        raise ValueError("circuit validation fit-stint identity differs from the declared role")
    selected = tuple(decisions.horizons) if horizons is None else tuple(horizons)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(decisions.horizons):
        raise ValueError("invalid circuit validation horizons")
    cfg = ProtocolConfig(decisions, model, fitted.normalization.phi)
    inner = inner_circuit_split(decisions, fold).validation_fold if role == "inner_validation" else None
    full = EvaluationFold(
        fitted.gold, fitted.normalization, frame_digest(fitted.gold), "input-preparation", inner
    )
    # Reuse existing metadata/frozen-config/outer-isolation checks without changing LOCO behavior.
    _validate_fold(fold, full, cfg)
    gold = fitted.gold.loc[fitted.gold.stint_id.isin(role_stints(partition, fold, role, decisions))].copy()
    if gold.empty:
        raise ValueError("empty circuit validation evaluation role")
    if role == "id":
        if set(gold.stint_id) & set(fitted.fit_stints):
            raise ValueError("ID stints entered training")
        if not set(gold.circuit_id) <= set(fitted.normalization.training_circuits):
            raise ValueError("ID circuits were not represented in fitting")
        if not gold.ctx_q_mean_source.eq("training_circuit").all():
            raise ValueError("ID requires fit-only known-circuit context")
    elif not gold.ctx_q_mean_source.eq("global_training_fallback").all():
        raise ValueError("unseen circuits require global fit-only context")
    expected_q = gold.circuit_id.map(fitted.normalization.context_q_mean)
    if not gold.ctx_circuit_q_mean.eq(expected_q).all():
        raise ValueError("circuit validation q context differs from fit-only statistics")
    gold["h2_role"] = role
    gold["h2_partition_sha256"] = fitted.partition_sha256
    gold["h2_method_id"] = METHOD_ID
    data = replace(full, gold=gold, gold_hash=frame_digest(gold))
    groups = {str(s): g for s, g in gold.groupby("stint_id", sort=True)}
    started = time.perf_counter()
    inputs, audit = {}, []
    for origin in audit_origins(gold, horizons=selected, k_min=decisions.k_min).itertuples(index=False):
        fields = _fields(cfg, fold, data, origin.session_id, origin.stint_id, origin.t0, origin.horizon)
        fields["conditions"].update(h2_role=role, h2_method_id=METHOD_ID, evaluation_stage="H2/" + role)
        fields["instrument"].update(
            h2_partition_sha256=fitted.partition_sha256,
            normalization_fit_rows_sha256=fitted.fit_rows_sha256,
        )
        reason = origin.reason
        if not reason:
            try:
                stint = groups[origin.stint_id]
                history, design, labels = slice_at_origin(
                    stint,
                    origin.t0,
                    origin.horizon,
                    k_min=decisions.k_min,
                    circuit_q_mean=fitted.normalization.context_q_mean(str(stint.circuit_id.iloc[0])),
                )
            except ValueError as exc:
                reason = f"input_quality: {exc}"
            else:
                if not np.isfinite(labels[-1]):
                    reason = "target_nonfinite"
                else:
                    record = ForecastRecord(
                        model,
                        fold,
                        origin.session_id,
                        origin.stint_id,
                        origin.t0,
                        origin.horizon,
                        origin.t0 + origin.horizon,
                        cfg.phi,
                        float(labels[-1]),
                        0.0,
                        1.0,
                        (0.0,),
                        (1.0,),
                        **fields,
                    )
                    for array in (history.tau, history.y, history.q):
                        array.setflags(write=False)
                    inputs[record.key] = record, history, design.scenario
        audit_fields = {**fields, "quantity": {"metric": "origin_eligibility", "unit": "boolean"}}
        audit.append(
            OriginAudit(
                fold,
                origin.session_id,
                origin.stint_id,
                origin.t0,
                origin.horizon,
                not reason,
                reason,
                **audit_fields,
            )
        )
    if not inputs:
        raise ValueError("no eligible circuit validation forecast origins")
    prepared = PreparedEvaluation(
        _identity(data, cfg), tuple(audit), inputs, time.perf_counter() - started, selected
    )
    return CircuitEvaluationInputs(data, cfg, prepared, role)


def evaluate_role(model, plan: CircuitEvaluationInputs, checkpoint_dir: Path | None = None):
    """Replay fixed inputs with the same supplied ensemble; cache keys bind role/data/weights."""
    audit = []
    model_hash = model.state_digest()
    records = run_prepared(
        model,
        replace(plan.data, model_hash=model_hash),
        plan.config,
        plan.prepared,
        audit=audit,
        checkpoint_dir=checkpoint_dir,
    )
    if model.state_digest() != model_hash:
        raise ValueError("circuit validation forecast mutated the fitted ensemble")
    return [
        replace(
            r,
            member_means_s=tuple(r.member_means_s),
            member_sigma_s=None if r.member_sigma_s is None else tuple(r.member_sigma_s),
        )
        for r in records
    ], audit
