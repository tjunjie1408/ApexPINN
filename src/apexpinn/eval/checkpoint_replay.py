"""Restore frozen models and replay selected forecast origins on a hosted runtime."""

from __future__ import annotations

import importlib.metadata
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np

from apexpinn.cloud.artifacts import identity
from apexpinn.eval.checkpoint_diagnostics import read


def _shape_values(model, compounds, contexts, tau):
    import jax

    return jax.vmap(lambda c, ctx: model.shape(c, ctx, tau)[0])(compounds, contexts)


def require_runtime(versions: dict) -> None:
    from apexpinn.cloud.runtime import require_kaggle_environment

    require_kaggle_environment()
    import jax

    from apexpinn.train.cloud_checkpoint import require_remote_gpu

    require_remote_gpu()
    if platform.python_version_tuple()[:2] != ("3", "12") or len(jax.devices()) != 1:
        raise RuntimeError("Use Python 3.12, float64 and exactly one visible hosted T4")
    if "T4" not in jax.devices()[0].device_kind or not jax.config.x64_enabled:
        raise RuntimeError("The declared T4/float64 runtime is required; no fallback")
    for name, expected in versions.items():
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"original numerical package version differs: {name}")


class FrozenM1:
    """Own reconstructed original batches and at most one restored frozen member."""

    def __init__(self, workspace: Path, context: dict):
        self.workspace, self.context = workspace, context
        self.parent = workspace / "inputs/parent"
        self.jobdir = self.parent / "jobs/M1_F1_mid"
        self.declaration = read(self.parent / "declaration.json")
        require_runtime(self.declaration["identity"]["versions"])
        import equinox as eqx
        import pandas as pd

        from apexpinn.contracts import load_decisions

        self.decisions = load_decisions(workspace / "configs/decisions_v1.yaml")
        self.frame = pd.read_parquet(workspace / "inputs/laps.parquet")
        if not self.frame.dataset_split.eq("development").all():
            raise ValueError("temporal holdout access is forbidden")
        self.populations = {}
        self.role_frames = {}
        self.shape_kernel = eqx.filter_jit(_shape_values)
        self.model, self.offsets, self.loaded = None, None, None
        self.references = {}
        fields = context["method"]["selection"]["key_fields"]
        for role in ("id", "ood"):
            import json

            rows = [json.loads(line) for line in (self.jobdir / f"{role}.jsonl").read_text().splitlines()]
            for control in context["selection"]["control_origins"]:
                if control["role"] != role:
                    continue
                matches = [row for row in rows if [row[k] for k in fields] == control["key"]]
                if len(matches) != 1 or identity(matches[0]) != control["reference_record_sha256"]:
                    raise ValueError("selected control reference changed")
                self.references[tuple(control["key"])] = matches[0]

    def population(self, stage: str):
        """Apply saved statistics; do not estimate a new normalization or change batch order."""
        if stage not in self.populations:
            from apexpinn.data.gold import FoldNormalization, build_gold
            from apexpinn.data.guards import batch_from_gold
            from apexpinn.data.h2_split import role_stints, validate_partition
            from apexpinn.train.cloud_checkpoint import tree_digest

            tag, fit_stage = {"scale_fits": ("inner", "inner_fit"), "final_fits": ("final", "final_fit")}[
                stage
            ]
            record = read(self.jobdir / f"{tag}_normalization.json")
            partition = self.declaration["partition"]
            validate_partition(self.frame, self.decisions, partition)
            ids = tuple(record["fit_stints"])
            if ids != role_stints(partition, "F1", fit_stage, self.decisions):
                raise ValueError("saved training stint role changed")
            stats = FoldNormalization(**record["normalization"])
            gold = build_gold(self.frame, stats, self.decisions)
            training = gold.loc[gold.stint_id.isin(ids)]
            batch = batch_from_gold(training, stats)
            usable = training.loc[
                training.is_scored_lap.eq(True)
                & training.is_model_input_lap.eq(True)
                & training.circuit_id.isin(stats.training_circuits)
                & training.session_id.isin(stats.training_events)
            ]
            counts = usable.groupby("stint_id", sort=True).size()
            batch_ids = list(counts[counts >= self.decisions.k_min].index)
            expected = self.context["job"][stage][0]["fit"]["identity"]
            if (
                len(batch_ids) != batch.n_stints
                or tree_digest(batch) != expected["batch_sha256"]
                or identity(ids) != expected["h2_fit_stints_sha256"]
                or identity(record["fit_rows"]) != expected["h2_normalization_fit_rows_sha256"]
                or record["fit_rows_sha256"] != expected["h2_normalization_fit_rows_sha256"]
                or identity(asdict(stats)) != identity(expected["h2_normalization"])
            ):
                raise ValueError("reconstructed original H2 batch/normalization identity differs")
            self.populations[stage] = gold, stats, batch, batch_ids
        return self.populations[stage]

    def training_ids(self, stage: str) -> list[str]:
        return self.population(stage)[3]

    def restore(self, stage: str, member: int) -> None:
        import yaml

        from apexpinn.eval.offset_diagnostic import _restore_model

        self.model, self.offsets, self.loaded = None, None, None
        batch = self.population(stage)[2]
        folder = self.jobdir / stage / f"member_{member}"
        fit = read(folder / "fit.json")
        method = yaml.safe_load((self.workspace / "configs/t13_cloud_v1.yaml").read_text())
        model, offsets, restored = _restore_model(folder, batch, method, fit["identity"])
        if restored != self.context["job"][stage][member]["fit"]:
            raise ValueError("restored fit differs from pinned parent job")
        self.model, self.offsets, self.loaded = model, offsets, (stage, member)

    def arrays(self, stage: str, member: int, ids: list[str]) -> dict:
        if self.loaded != (stage, member):
            raise ValueError("requested shape member is not restored")
        import jax.numpy as jnp

        _, _, batch, all_ids = self.population(stage)
        indices = [all_ids.index(s) for s in ids]

        ix = jnp.asarray(indices)
        g = np.asarray(self.shape_kernel(self.model, batch.compound_idx[ix], batch.ctx[ix], batch.tau))
        return {
            "shape": g,
            "y": np.asarray(batch.y[ix]),
            "mask": np.asarray(batch.mask[ix]),
            "offsets": self.offsets[indices],
        }

    def training_noise(self, stage: str, member: int) -> dict:
        if self.loaded != (stage, member):
            raise ValueError("noise requested for an unrestored member")
        return {"noise_s": float(self.model.noise_s), "floor_s2": self.model.train_cfg.norm_floor}

    def reference(self, control: dict) -> dict:
        return self.references[tuple(control["key"])]

    def forecast(self, member: int, control: dict) -> tuple[float, float]:
        if self.loaded != ("final_fits", member):
            raise ValueError("forecast requires the matching final member")
        import equinox as eqx
        import jax.numpy as jnp

        from apexpinn.data.guards import slice_at_origin
        from apexpinn.models.stints import Scenario
        from apexpinn.train.baseline_study import frame_digest

        gold, stats, _, _ = self.population("final_fits")
        record = self.reference(control)
        if control["role"] not in self.role_frames:
            role_ids = {
                r["stint_id"]
                for r in self.declaration["partition"]["stints"]
                if (r["fold"] == "F1" if control["role"] == "ood" else r["fold"] != "F1" and r["reserved"])
            }
            role = gold.loc[gold.stint_id.isin(role_ids)].copy()
            role["h2_role"] = control["role"]
            role["h2_partition_sha256"] = self.context["job"]["partition_sha256"]
            role["h2_method_id"] = "apexpinn.h2_validation/v1"
            self.role_frames[control["role"]] = role, frame_digest(role)
        role, role_hash = self.role_frames[control["role"]]
        if role_hash != record["instrument"]["gold_hash"]:
            raise ValueError("forecast role Gold frame differs from parent")
        stint = role.loc[role.stint_id.eq(record["stint_id"])]
        history, _, labels = slice_at_origin(
            stint,
            record["t0"],
            record["horizon"],
            k_min=self.decisions.k_min,
            circuit_q_mean=stats.context_q_mean(str(stint.circuit_id.iloc[0])),
        )
        if int(history.t0 + record["horizon"]) != record["target_stint_lap"] or not np.isclose(
            labels[-1], record["y_true"], rtol=0, atol=1e-12
        ):
            raise ValueError("forecast target/history grid differs from original")
        noise = self.context["job"]["final_fits"][member]["used_noise_s"]
        calibrated = eqx.tree_at(lambda m: m.noise_s, self.model, jnp.asarray(noise))
        prediction = calibrated.forecast(history, record["horizon"], Scenario.from_history(history))
        return float(prediction.mean_s[-1]), float(prediction.sigma_s[-1])
