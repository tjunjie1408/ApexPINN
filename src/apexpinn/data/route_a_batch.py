"""Development Gold batches with Route A circuit and driver-session indices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import pandas as pd

from apexpinn.data.guards import batch_from_gold
from apexpinn.models.stints import StintBatch

if TYPE_CHECKING:
    from apexpinn.data.gold import FoldNormalization


@dataclass(frozen=True, eq=False)
class RouteAStintBatch:
    """Padded stints with row-aligned indices into the circuit and group keys."""

    stints: StintBatch
    circuit_idx: jax.Array
    group_idx: jax.Array
    circuit_ids: tuple[str, ...]
    group_keys: tuple[tuple[str, str], ...]
    stint_ids: tuple[str, ...]
    n_groups: int


def stint_circuit_map(gold: pd.DataFrame) -> dict[str, str]:
    """Return the circuit for each stint, rejecting ambiguous assignments."""
    assignments = gold[["stint_id", "circuit_id"]]
    if assignments.isna().any().any():
        raise ValueError("stint_id and circuit_id must be present")
    unique = assignments.astype(str).drop_duplicates()
    if unique.stint_id.duplicated().any():
        raise ValueError("each stint_id must have exactly one circuit_id")
    return dict(zip(unique.stint_id, unique.circuit_id, strict=True))


def route_a_batch_from_gold(
    gold: pd.DataFrame,
    stats: FoldNormalization,
    *,
    allowed_seasons: Sequence[int] | None = None,
    allowed_circuits: Sequence[str] | None = None,
) -> RouteAStintBatch:
    """Build a hierarchical batch with the existing Gold lap and padding rules."""
    if gold.empty:
        raise ValueError("Gold must be non-empty")
    if not gold.dataset_split.eq("development").fillna(False).all():
        raise ValueError("holdout rows are forbidden; all Route A rows must be development")

    circuits = set(stats.training_circuits)
    if allowed_circuits is not None:
        circuits.intersection_update(allowed_circuits)
    if not circuits:
        raise ValueError("no allowed training circuits")
    selected = (
        gold.circuit_id.isin(circuits)
        & gold.session_id.isin(stats.training_events)
        & gold.split_fold.notna()
        & gold.split_fold.ne(stats.test_fold)
    )
    if allowed_seasons is not None:
        selected &= gold.season.isin(allowed_seasons)
    rows = gold.loc[selected]
    k_min = 3
    stints = batch_from_gold(rows, stats, k_min=k_min)

    # Replay only the retained-stint selection to recover the row IDs of the padded batch.
    clean = rows.is_scored_lap.eq(True) & rows.is_model_input_lap.eq(True)
    kept = clean.groupby(rows.stint_id, sort=True).sum()
    kept = kept.index[kept >= k_min]
    stint_ids = tuple(map(str, kept))
    circuits_by_stint = stint_circuit_map(gold)
    identities = rows.drop_duplicates("stint_id").set_index("stint_id").loc[kept]
    stint_circuits = [circuits_by_stint[stint_id] for stint_id in stint_ids]
    stint_groups = list(zip(identities.session_id.astype(str), identities.driver_id.astype(str), strict=True))
    circuit_ids = tuple(sorted(set(stint_circuits)))
    group_keys = tuple(sorted(set(stint_groups)))
    circuit_indices = {circuit: i for i, circuit in enumerate(circuit_ids)}
    group_indices = {group: i for i, group in enumerate(group_keys)}
    return RouteAStintBatch(
        stints=stints,
        circuit_idx=jnp.asarray([circuit_indices[circuit] for circuit in stint_circuits], dtype=jnp.int32),
        group_idx=jnp.asarray([group_indices[group] for group in stint_groups], dtype=jnp.int32),
        circuit_ids=circuit_ids,
        group_keys=group_keys,
        stint_ids=stint_ids,
        n_groups=len(group_keys),
    )
