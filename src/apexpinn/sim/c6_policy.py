"""Explicit 2025 C6 compound admissibility and C6-to-C5 sensitivity policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from apexpinn.physics.residuals import COMPOUNDS
from apexpinn.sim.tables import DRY_NOMINATION_KEYS

PRIMARY_STRATUM = "primary_c1_c5"
SENSITIVITY_STRATUM = "sensitivity_c6_to_c5"
VALID_MODES = (PRIMARY_STRATUM, SENSITIVITY_STRATUM)
VALID_DRY_CS = tuple(f"C{idx}" for idx in range(1, 7))
DEFAULT_HOLD_R2_POLICY_PATH = Path("configs/holdout_2025_r2_policy_v1.yaml")
DEFAULT_ALLOCATION_PATH = Path("configs/compound_allocation.yaml")


@dataclass(frozen=True)
class C6PolicyConfig:
    """Validated C6 policy fields from configs/holdout_2025_r2_policy_v1.yaml."""

    policy_id: str
    in_domain_compounds: tuple[str, ...]
    ood_compounds: tuple[str, ...]
    proxy_map: dict[str, str]
    c6_events_2025: tuple[str, ...]
    nonconsecutive_in_domain_events_2025: tuple[str, ...]
    forbid_implicit_remapping: bool


@dataclass(frozen=True)
class ResolvedAllocation:
    """Resolved event compound nominations under a declared C6 evaluation stratum."""

    event_id: str
    raw_compounds: dict[str, str]
    model_compounds: dict[str, str]
    stratum: str
    remapped_roles: dict[str, tuple[str, str]]
    is_nonconsecutive: bool


def _allocation_c_numbers(allocation: Mapping[str, str]) -> tuple[int, int, int]:
    nums: list[int] = []
    for role in DRY_NOMINATION_KEYS:
        label = str(allocation.get(role, ""))
        if label not in VALID_DRY_CS:
            raise ValueError(f"unsupported compound label {label!r} for role {role!r}")
        nums.append(int(label[1:]))
    if not nums[0] < nums[1] < nums[2]:
        raise ValueError(f"expected strictly ordered HARD < MEDIUM < SOFT, got {nums}")
    return nums[0], nums[1], nums[2]


def is_nonconsecutive_allocation(allocation: Mapping[str, str]) -> bool:
    """Return True when HARD/MEDIUM/SOFT skip at least one C-number within C1..C6."""
    hard_num, med_num, soft_num = _allocation_c_numbers(allocation)
    return (med_num - hard_num) > 1 or (soft_num - med_num) > 1


def resolve_compound_for_forecast(
    compound_c: str,
    *,
    mode: str = PRIMARY_STRATUM,
) -> tuple[str | None, str]:
    """Resolve one stint's C-label for 2025 rolling forecasting without implicit remapping."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    label = str(compound_c)
    if label in COMPOUNDS:
        if mode == PRIMARY_STRATUM:
            return label, "in_domain"
        return None, "not_c6_stint"
    if label == "C6":
        if mode == PRIMARY_STRATUM:
            return None, "excluded_ood_c6_primary"
        return "C5", "proxy_c6_to_c5"
    raise ValueError(f"unsupported compound label {compound_c!r}; expected one of {VALID_DRY_CS}")


def resolve_allocation_for_strategy(
    event_id: str,
    allocation: Mapping[str, str],
    *,
    mode: str = PRIMARY_STRATUM,
) -> ResolvedAllocation | None:
    """Resolve one event's (HARD, MEDIUM, SOFT) nomination for primary or C6-proxy strategy."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    _allocation_c_numbers(allocation)
    raw = {role: str(allocation[role]) for role in DRY_NOMINATION_KEYS}
    has_c6 = any(comp == "C6" for comp in raw.values())
    nonconsecutive = is_nonconsecutive_allocation(raw)

    if mode == PRIMARY_STRATUM:
        if has_c6:
            return None
        return ResolvedAllocation(
            event_id=str(event_id),
            raw_compounds=raw,
            model_compounds=dict(raw),
            stratum=PRIMARY_STRATUM,
            remapped_roles={},
            is_nonconsecutive=nonconsecutive,
        )

    if not has_c6:
        return None
    model_compounds = {role: ("C5" if comp == "C6" else comp) for role, comp in raw.items()}
    remapped = {role: (comp, "C5") for role, comp in raw.items() if comp == "C6"}
    return ResolvedAllocation(
        event_id=str(event_id),
        raw_compounds=raw,
        model_compounds=model_compounds,
        stratum=SENSITIVITY_STRATUM,
        remapped_roles=remapped,
        is_nonconsecutive=nonconsecutive,
    )


def load_holdout_r2_policy(
    path: str | Path = DEFAULT_HOLD_R2_POLICY_PATH,
    *,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Load and validate the 2025 C6 and R2 freeze policy against compound allocations."""
    root = Path(repo_root)
    policy_path = Path(path) if Path(path).is_absolute() else root / path
    data = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {policy_path}")
    if data.get("schema") != "apexpinn.holdout_2025_r2_policy/v1":
        raise ValueError(f"unexpected policy schema: {data.get('schema')!r}")
    if data.get("p2_rung") != "R2":
        raise ValueError(f"expected p2_rung='R2', got {data.get('p2_rung')!r}")
    if data.get("holdout_execution_status") != "SEALED_NOT_RUN":
        raise ValueError("holdout_execution_status must remain 'SEALED_NOT_RUN' prior to T18")

    c6 = data.get("c6_policy") or {}
    if c6.get("forbid_implicit_remapping") is not True:
        raise ValueError("c6_policy.forbid_implicit_remapping must be True")
    if tuple(c6.get("in_domain_compounds") or ()) != COMPOUNDS:
        raise ValueError(f"in_domain_compounds must equal {COMPOUNDS}")
    if c6.get("proxy_map") != {"C6": "C5"}:
        raise ValueError(f"c6_policy.proxy_map must be {{'C6': 'C5'}}, got {c6.get('proxy_map')!r}")

    r2 = data.get("r2_predictor") or {}
    if int(r2.get("total_members", 0)) != 30 or int(r2.get("members_per_fold", 0)) != 5:
        raise ValueError("r2_predictor must declare 6 folds x 5 members = 30 total_members")

    alloc_rel = Path(str(data.get("compound_allocation_path", DEFAULT_ALLOCATION_PATH)))
    alloc_path = alloc_rel if alloc_rel.is_absolute() else root / alloc_rel
    alloc_yaml = yaml.safe_load(alloc_path.read_text(encoding="utf-8"))
    events = (alloc_yaml or {}).get("events") or {}
    events_2025 = {eid: alloc for eid, alloc in events.items() if str(eid).startswith("2025_")}
    if len(events_2025) != 24:
        raise ValueError(f"expected 24 2025 events in {alloc_path}, found {len(events_2025)}")

    expected_c6 = sorted(
        eid
        for eid, alloc in events_2025.items()
        if any(str(alloc.get(role, "")) == "C6" for role in DRY_NOMINATION_KEYS)
    )
    expected_nonconsec = sorted(
        eid
        for eid, alloc in events_2025.items()
        if eid not in expected_c6 and is_nonconsecutive_allocation(alloc)
    )
    if sorted(c6.get("c6_events_2025") or []) != expected_c6:
        raise ValueError(f"c6_events_2025 mismatch: policy={c6.get('c6_events_2025')} vs yaml={expected_c6}")
    if sorted(c6.get("nonconsecutive_in_domain_events_2025") or []) != expected_nonconsec:
        raise ValueError(
            "nonconsecutive_in_domain_events_2025 mismatch: "
            f"policy={c6.get('nonconsecutive_in_domain_events_2025')} vs yaml={expected_nonconsec}"
        )
    return data
