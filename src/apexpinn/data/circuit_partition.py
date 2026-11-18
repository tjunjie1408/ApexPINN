"""Whole-stint circuit validation roles and fit-row normalization, without changing frozen LOCO helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import pandas as pd

from apexpinn.cloud.artifacts import identity
from apexpinn.contracts import Decisions
from apexpinn.data.gold import (
    FoldNormalization,
    _validate_silver,
    build_gold,
    event_eligibility,
    fit_normalization,
)
from apexpinn.data.silver import PRIMARY_KEY
from apexpinn.eval.protocol import inner_circuit_split

METHOD_ID = "apexpinn.h2_validation/v1"
SPLIT_ID = "apexpinn.h2_stint_split_proposal/v1"
PARTITION_COLUMNS = (
    *PRIMARY_KEY,
    "season",
    "circuit_id",
    "dataset_split",
    "split_fold",
    "event_is_dry",
    "is_scored_lap",
    "exclusion_reason",
    "proxy_telemetry_missing",
    "phi",
    "stint_lap",
    "compound_c",
)


def make_partition(frame: pd.DataFrame, decisions: Decisions) -> dict:
    """Rank original stint identities, never targets, model errors or forecast counts."""
    if "dataset_split" not in frame or not frame.dataset_split.eq("development").all():
        raise ValueError("circuit validation accepts development rows only")
    _validate_silver(frame, decisions)
    required = {"stint_id", "stint_lap", "compound_c", "driver_id"}
    if required - set(frame):
        raise ValueError("circuit validation requires original stint metadata")
    gates = event_eligibility(frame).sort_values("session_id").to_dict("records")
    eligible = {r["session_id"] for r in gates if r["eligible"]}
    entries = []
    for stint, group in frame.groupby("stint_id", sort=True):
        first = group.sort_values("stint_lap").iloc[0]
        if group.session_id.nunique() != 1 or group.driver_id.nunique() != 1 or first.stint_lap != 1:
            raise ValueError("stint identity or original start context is inconsistent")
        compounds = group.compound_c.dropna().unique()
        if first.session_id not in eligible:
            continue
        if len(compounds) != 1 or compounds[0] not in ("C1", "C2", "C3", "C4", "C5"):
            raise ValueError("eligible circuit validation stint has unsupported or inconsistent compound")
        event, compound = str(first.session_id), str(compounds[0])
        rank = hashlib.sha256(
            json.dumps([SPLIT_ID, 0, event, compound, str(stint)], separators=(",", ":")).encode()
        ).hexdigest()
        entries.append(
            {
                "event": event,
                "stint_id": str(stint),
                "circuit": str(first.circuit_id),
                "fold": str(first.split_fold),
                "compound": compound,
                "rank_sha256": rank,
            }
        )
    if not entries:
        raise ValueError("no eligible supported circuit validation stints")
    blocks = {}
    for row in entries:
        blocks.setdefault((row["event"], row["compound"]), []).append(row)
    for group in blocks.values():
        for i, row in enumerate(sorted(group, key=lambda r: (r["rank_sha256"], r["stint_id"]))):
            row["reserved"] = i < len(group) // 5
    return {
        "schema": "apexpinn.h2_partition/v1",
        "method_id": METHOD_ID,
        "split_id": SPLIT_ID,
        "seed": 0,
        "event_gate": gates,
        "fold_order": list(decisions.folds),
        "stints": sorted(entries, key=lambda r: (r["event"], r["stint_id"])),
    }


def validate_partition(frame: pd.DataFrame, decisions: Decisions, partition: dict) -> None:
    if make_partition(frame, decisions) != partition:
        raise ValueError("circuit validation partition does not match original metadata/event gates")


def role_stints(partition: dict, fold: str, role: str, decisions: Decisions | None = None) -> tuple[str, ...]:
    """Return one explicit role; outer circuits take precedence over reservation labels."""
    folds = tuple(partition["fold_order"])
    if decisions is not None and folds != tuple(decisions.folds):
        raise ValueError("partition fold order differs from configured circuits")
    if fold not in folds:
        raise ValueError("unknown circuit validation outer fold")
    inner = folds[(folds.index(fold) + 1) % len(folds)]
    if role not in ("id", "ood", "final_fit", "inner_fit", "inner_validation"):
        raise ValueError("unsupported circuit validation role")
    chosen = []
    for row in partition["stints"]:
        outer, reserved = row["fold"] == fold, row["reserved"]
        take = {
            "ood": outer,
            "id": not outer and reserved,
            "final_fit": not outer and not reserved,
            "inner_fit": row["fold"] not in (fold, inner) and not reserved,
            "inner_validation": row["fold"] == inner and not reserved,
        }[role]
        if take:
            chosen.append(row["stint_id"])
    return tuple(sorted(chosen))


@dataclass(frozen=True)
class FitPopulation:
    gold: pd.DataFrame
    normalization: FoldNormalization
    fit_stints: tuple[str, ...]
    fit_rows: tuple[tuple, ...]
    stage: str
    outer_fold: str
    partition_sha256: str

    @property
    def fit_rows_sha256(self) -> str:
        return identity(self.fit_rows)

    def training_frame(self) -> pd.DataFrame:
        return self.gold.loc[self.gold.stint_id.isin(self.fit_stints)].copy()


def prepare_fit(
    frame: pd.DataFrame, decisions: Decisions, partition: dict, fold: str, stage: str
) -> FitPopulation:
    """Estimate only fit-role q statistics; original event gates see every original lap."""
    validate_partition(frame, decisions, partition)
    if stage not in ("final_fit", "inner_fit"):
        raise ValueError("normalization requires a fit role")
    keys = role_stints(partition, fold, stage, decisions)
    split = inner_circuit_split(decisions, fold)
    circuits = (
        split.training_circuits
        if stage == "inner_fit"
        else tuple(sorted(set(decisions.circuit_to_fold) - set(decisions.folds[fold])))
    )
    # Mask scoring only on the normalization copy; do not remove original event-gate rows.
    normalization_input = frame.copy(deep=True)
    normalization_input.loc[~frame.stint_id.isin(keys), "is_scored_lap"] = False
    stats = fit_normalization(normalization_input, decisions, test_fold=fold, training_circuits=circuits)
    gold = build_gold(frame, stats, decisions)
    if not event_eligibility(gold).equals(event_eligibility(frame)):
        raise ValueError("circuit validation changed original event eligibility")
    fit_rows = gold.loc[gold.stint_id.isin(keys) & gold.is_model_input_lap.eq(True), list(PRIMARY_KEY)]
    fit_rows = tuple(
        tuple(r) for r in fit_rows.sort_values(list(PRIMARY_KEY)).itertuples(index=False, name=None)
    )
    if len(fit_rows) != stats.n_train:
        raise ValueError("circuit validation normalization fit-row provenance differs")
    if stage == "final_fit":
        supported = gold.loc[gold.stint_id.isin(keys) & gold.is_model_input_lap.eq(True)]
        counts = supported.groupby(["circuit_id", "stint_id"]).size()
        trained_circuits = {c for (c, _), n in counts.items() if n >= decisions.k_min}
        id_circuits = {
            r["circuit"]
            for r in partition["stints"]
            if r["stint_id"] in role_stints(partition, fold, "id", decisions)
        }
        if not id_circuits <= trained_circuits:
            raise ValueError("known-circuit ID population has no usable final-fit support")
    return FitPopulation(gold, stats, keys, fit_rows, stage, fold, identity(partition))
