"""Single-car pit-strategy simulator, relative pit-loss estimation, and table contracts."""

from __future__ import annotations

from apexpinn.sim.pit_loss import PitLossEstimate, estimate_circuit_pit_loss
from apexpinn.sim.reference_numpy import simulate_numpy
from apexpinn.sim.simulator import RaceConfig, simulate
from apexpinn.sim.strategies import (
    StrategyBatch,
    StrategySpec,
    generate_candidate_strategies,
    generate_global_candidate_strategies,
    validate_strategy,
)
from apexpinn.sim.tables import (
    DegTables,
    build_race_tables_from_b0,
    build_race_tables_from_m2,
    load_saved_m2_fold_ensemble,
    make_linear_tables,
    recover_b0_fold_parameters,
)

__all__ = [
    "DegTables",
    "PitLossEstimate",
    "RaceConfig",
    "StrategyBatch",
    "StrategySpec",
    "build_race_tables_from_b0",
    "build_race_tables_from_m2",
    "estimate_circuit_pit_loss",
    "generate_candidate_strategies",
    "generate_global_candidate_strategies",
    "load_saved_m2_fold_ensemble",
    "make_linear_tables",
    "recover_b0_fold_parameters",
    "simulate",
    "simulate_numpy",
    "validate_strategy",
]
