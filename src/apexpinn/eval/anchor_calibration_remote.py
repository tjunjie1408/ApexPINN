"""Hosted-only restoration and shape inference for the saved clean F3 ensemble."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from apexpinn.cloud.artifacts import digest
from apexpinn.eval.fold_review import key, pair_rows
from apexpinn.eval.quality_anchor_remote import require_runtime


class CleanAnchorSource:
    """Own immutable role-specific histories and lazily restored, shared model weights."""

    def __init__(self, inputs: Path, method: dict, inventory: dict):
        self.runtime = require_runtime()
        import pandas as pd

        from apexpinn.contracts import load_decisions
        from apexpinn.data.gold import FoldNormalization, build_gold
        from apexpinn.eval.prepared import prepare_evaluation
        from apexpinn.eval.protocol import EvaluationFold, ProtocolConfig

        self.inputs, self.method = inputs, method
        self.parent = inputs / "parent"
        self.declaration = json.loads((self.parent / "declaration.json").read_text())
        self.plan = self.declaration["identity"]["plan"]
        expected_versions = self.declaration["identity"]["versions"]
        if any(version(name) != expected for name, expected in expected_versions.items()):
            raise ValueError("numerical package versions differ from clean parent")
        self.runtime["packages"] = {name: version(name) for name in expected_versions}
        self.decisions = load_decisions(inputs.parents[1] / "configs/decisions_v1.yaml")
        if self.plan["outer_fold"] != "F3" or self.plan["calibration_fold"] != "F5":
            raise ValueError("wrong clean calibration roles")
        train = set(self.plan["final_circuits"])
        cal, outer = set(self.plan["calibration_circuits"]), set(self.plan["outer_circuits"])
        if train & cal or train & outer or cal & outer or cal & set(self.plan["validation_circuits"]):
            raise ValueError("clean calibration circuit roles overlap")
        stats_dict = json.loads((self.parent / "normalization.json").read_text())
        if set(stats_dict["training_circuits"]) != train:
            raise ValueError("normalization training population differs")
        stats = FoldNormalization(**{k: v for k, v in stats_dict.items() if k != "constant_range"})
        frame = pd.read_parquet(inputs / "base_gold.parquet")
        if not frame.dataset_split.eq("development").all():
            raise ValueError("temporal holdout is forbidden")
        self.cases, self.histories, self.models = {}, {}, None
        for role, fold, circuits in (("calibration", "F5", cal), ("outer_test", "F3", outer)):
            role_stats = replace(stats, test_fold=fold)
            gold = build_gold(frame.loc[frame.circuit_id.isin(circuits)].copy(), role_stats, self.decisions)
            frame_hash = pd.util.hash_pandas_object(gold, index=False).to_numpy().tobytes()
            import hashlib

            frame_hash = hashlib.sha256(frame_hash).hexdigest()
            rows_path = (
                self.parent / "forecasts" / ("calibration_raw" if role == "calibration" else "test_raw")
            )
            rows = [json.loads(line) for line in (rows_path / "forecasts.jsonl").open()]
            rows = sorted((r for r in rows if r["horizon"] == 5), key=key)
            if len(rows) != inventory["roles"][rows_path.name]["h5_origins"]:
                raise ValueError("parent reference population changed")
            if any(r["instrument"]["gold_hash"] != frame_hash for r in rows):
                raise ValueError("reconstructed role Gold differs from clean parent")
            data = EvaluationFold(gold, role_stats, frame_hash, method["parent_ensemble_sha256"])
            prepared = prepare_evaluation(
                fold, data, ProtocolConfig(self.decisions, "M2/raw", 0.06), horizons=(5,)
            )
            templates = []
            for value in prepared.inputs.values():
                template = asdict(value[0])
                template["conditions"].update(
                    data_role=role, outer_fold="F3", calibration_method="apexpinn.calibration_clean/v1"
                )
                templates.append(template)
            pair_rows(rows, templates)
            tagged = []
            for row in rows:
                history, scenario = prepared.inputs[key(row)][1:]
                self.histories[key(row)] = history, scenario
                tagged.append({**row, "compound": f"C{history.ctx.compound_idx + 1}"})
            self.cases[role] = tagged

    def _restore(self):
        import equinox as eqx
        import yaml

        from apexpinn.models.ensemble import PhysicsEnsemble, PhysicsMember
        from apexpinn.models.ode_model import ODEModel
        from apexpinn.train.cloud_checkpoint import tree_digest
        from apexpinn.train.trainer import LossWeights, TrainConfig

        spec = yaml.safe_load((self.inputs.parents[1] / "configs/t13_cloud_v1.yaml").read_text())["M2"]
        selected = json.loads((self.parent / "selection.json").read_text())["parameters"]
        models = []
        for i in range(5):
            folder = self.parent / f"members/member_{i}"
            fit = json.loads((folder / "fit.json").read_text())
            conditions = fit["conditions"]
            if (
                fit["status"] != "finished"
                or conditions["model"] != "M2"
                or conditions["variant"] != "main"
                or conditions["parameters"] != selected
            ):
                raise ValueError("wrong clean member fit")
            expected = {
                **self.declaration["identity"],
                **conditions,
                "batch_sha256": fit["identity"]["batch_sha256"],
            }
            if fit["identity"] != expected or digest(folder / "model.eqx") != fit["model_sha256"]:
                raise ValueError("clean member provenance mismatch")
            cfg = TrainConfig(
                n_steps=spec["steps"],
                learning_rate=selected["learning_rate"],
                n_warm=spec["warm_steps"],
                n_ramp=spec["ramp_steps"],
                float64=True,
            )
            template = ODEModel.init(
                train_cfg=cfg, weights=LossWeights(), rtol=spec["rtol"], atol=spec["atol"]
            )
            model = eqx.tree_deserialise_leaves(folder / "model.eqx", template)
            if tree_digest(model) != fit["state_sha256"]:
                raise ValueError("restored clean member state mismatch")
            models.append(model)
        ensemble = PhysicsEnsemble(tuple(PhysicsMember(m) for m in models))
        if ensemble.state_digest() != self.method["parent_ensemble_sha256"]:
            raise ValueError("restored clean ensemble state mismatch")
        self.models = models

    def verify_immutable(self):
        if self.models is not None:
            from apexpinn.models.ensemble import PhysicsEnsemble, PhysicsMember

            if (
                PhysicsEnsemble(tuple(PhysicsMember(m) for m in self.models)).state_digest()
                != self.method["parent_ensemble_sha256"]
            ):
                raise ValueError("clean ensemble mutated during inference")

    def __call__(self, reference: dict) -> dict:
        from apexpinn.models.ode_model import FORECAST_PAD, _pad_edge, _round_up
        from apexpinn.models.stints import forecast_q_knots

        if self.models is None:
            self._restore()
        history, scenario = self.histories[key(reference)]
        q = forecast_q_knots(history, 5, scenario)
        times = np.concatenate([history.tau, np.arange(history.t0 + 1, history.t0 + 6, dtype=float)])
        padded_q = _pad_edge(q, _round_up(len(q) - 1, FORECAST_PAD) + 1)
        padded_times = _pad_edge(times, _round_up(len(times), FORECAST_PAD))
        shapes = np.stack(
            [
                np.asarray(m.shape(history.ctx.compound_idx, padded_q, padded_times)[0])[: len(times)]
                for m in self.models
            ]
        )
        return {
            "shape": {
                "tau": history.tau.tolist(),
                "y": history.y.tolist(),
                "historical": shapes[:, : len(history.tau)].tolist(),
                "future": shapes[:, -1].tolist(),
                "noise": [float(m.noise_s) for m in self.models],
            },
            "input_audit": {
                "q": history.q.tolist(),
                "scenario_q_bar": scenario.q_bar,
                "context": asdict(history.ctx),
                "race_lap_t0": history.race_lap_t0,
            },
        }
