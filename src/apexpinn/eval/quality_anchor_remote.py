"""User-launched Colab adapter for original M2 weights and reconstructed frozen B0 slopes."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from apexpinn.cloud.artifacts import digest, identity
from apexpinn.eval.fold_review import key, pair_rows
from apexpinn.eval.quality_anchor import anchor_predictions, check_replay, recover_linear_member


def require_runtime() -> dict:
    import jax

    jax.config.update("jax_enable_x64", True)
    from apexpinn.train.cloud_checkpoint import require_colab_gpu

    require_colab_gpu()
    if platform.python_version_tuple()[:2] != ("3", "12"):
        raise RuntimeError("Use the workspace Python 3.12 interpreter")
    devices = jax.devices()
    if len(devices) != 1 or "L4" not in devices[0].device_kind:
        raise RuntimeError("Select a hosted L4 runtime for the declared pilot")
    return {
        "python": platform.python_version(),
        "devices": [d.device_kind for d in devices],
        "float64": True,
        "packages": {name: version(name) for name in ("jax", "jaxlib", "equinox", "diffrax", "optax")},
    }


def _load_models(folder: Path, declaration: dict, job: dict):
    """Deserialize model leaves and verify raw/calibrated states; no optimizer is constructed."""
    import equinox as eqx
    import jax.numpy as jnp

    from apexpinn.models.ode_model import ODEModel
    from apexpinn.train.cloud_checkpoint import tree_digest
    from apexpinn.train.trainer import LossWeights, TrainConfig

    if job["run_identity"] != declaration["identity"] or job["conditions"]["model"] != "M2":
        raise ValueError("original job and declaration identity differ")
    if job["conditions"]["variant"] != "main" or len(job["final_fits"]) != 5:
        raise ValueError("five original M2 main members required")
    spec = declaration["method"]["M2"]
    models = []
    for index, final in enumerate(job["final_fits"]):
        member = folder / "final" / f"member_{index}"
        fit = json.loads((member / "fit.json").read_text())
        conditions = fit["conditions"]
        if (
            final["member"] != index
            or conditions["model"] != "M2"
            or conditions["variant"] != "main"
            or conditions["seed"] != final["seed"]
            or fit["status"] != "finished"
            or conditions["parameters"] != job["selection"]
        ):
            raise ValueError("original member status, order or parameters differ")
        expected = {**declaration["identity"], **conditions, "batch_sha256": fit["identity"]["batch_sha256"]}
        if fit["identity"] != expected:
            raise ValueError("member provenance differs from the original job")
        for filename in ("fit.json", "model.eqx", "calibrated_model.eqx"):
            name = f"final/member_{index}/{filename}"
            if digest(member / filename) != job["files"][name]:
                raise ValueError("original model payload differs from the committed job")
        cfg = TrainConfig(
            n_steps=spec["steps"],
            learning_rate=conditions["parameters"]["learning_rate"],
            n_warm=spec["warm_steps"],
            n_ramp=spec["ramp_steps"],
            float64=True,
        )
        template = ODEModel.init(train_cfg=cfg, weights=LossWeights(), rtol=spec["rtol"], atol=spec["atol"])
        raw = eqx.tree_deserialise_leaves(member / "model.eqx", template)
        calibrated = eqx.tree_deserialise_leaves(member / "calibrated_model.eqx", template)
        if digest(member / "model.eqx") != fit["model_sha256"] or tree_digest(raw) != fit["state_sha256"]:
            raise ValueError("original raw model state mismatch")
        expected_noise = job["calibration_fits"][index]["validation_scale_s"]
        if float(calibrated.noise_s) != expected_noise:
            raise ValueError("original calibration scale mismatch")
        changed_noise = eqx.tree_at(lambda m: m.noise_s, raw, jnp.asarray(expected_noise))
        if tree_digest(calibrated) != final["state_sha256"] or tree_digest(changed_noise) != tree_digest(
            calibrated
        ):
            raise ValueError("calibrated model changed beyond its declared observation noise")
        models.append(calibrated)
    if len({tree_digest(m) for m in models}) != 5:
        raise ValueError("original M2 members are not distinct")
    return models


class RemoteShapes:
    """Own immutable histories, lazy restored weights and frozen B0 recovery."""

    def __init__(self, inputs: Path, output: Path, *, folds: tuple[str, ...] = ("F2", "F5")):
        runtime = require_runtime()
        import pandas as pd

        from apexpinn.contracts import load_decisions
        from apexpinn.data.gold import FoldNormalization, build_gold
        from apexpinn.eval.prepared import prepare_evaluation
        from apexpinn.eval.protocol import EvaluationFold, ProtocolConfig

        self.inputs = inputs
        self.output = output
        self.folds = folds
        self.decisions = load_decisions(inputs / "decisions.yaml")
        self.frames, self.histories, self.metadata, self.cases, self.models = {}, {}, {}, [], {}
        base_frame = pd.read_parquet(inputs / "base_gold.parquet")
        for fold in self.folds:
            folder = inputs / fold
            declaration = json.loads((folder / "declaration.json").read_text())
            job = self._source_record(folder, runtime)
            stats_dict = json.loads((folder / "normalization.json").read_text())
            stats = FoldNormalization(**{k: v for k, v in stats_dict.items() if k != "constant_range"})
            # Apply the archived transform, never fit a new normalization.
            # Original run_models.py used F1's parquet as its shared Silver carrier for every fold.
            gold = build_gold(base_frame, stats, self.decisions)
            frame_hash = hashlib.sha256(
                pd.util.hash_pandas_object(gold, index=False).to_numpy().tobytes()
            ).hexdigest()
            m2 = [json.loads(line) for line in (folder / "forecasts.jsonl").read_text().splitlines()]
            b0 = [json.loads(line) for line in (folder / "B0.jsonl").read_text().splitlines()]
            original = [r for r in m2 if r["horizon"] == 5]
            if not original or any(r["instrument"]["gold_hash"] != frame_hash for r in original):
                raise ValueError("reconstructed Gold frame differs from original M2 evaluation")
            data = EvaluationFold(gold, stats, frame_hash, original[0]["instrument"]["model_hash"])
            prepared = prepare_evaluation(
                fold, data, ProtocolConfig(self.decisions, "M2", 0.06), horizons=(5,)
            )
            pair_rows(original, [asdict(v[0]) for v in prepared.inputs.values()])
            paired = pair_rows(original, [r for r in b0 if r["horizon"] == 5])
            for row, baseline in zip(original, paired, strict=True):
                history, scenario = prepared.inputs[key(row)][1:]
                compound = f"C{history.ctx.compound_idx + 1}"
                self.histories[key(row)] = history, scenario
                self.cases.append(
                    {"M2": {**row, "compound": compound}, "B0": {**baseline, "compound": compound}}
                )
            self.frames[fold] = {str(k): g for k, g in gold.groupby("stint_id", sort=True)}
            self.metadata[fold] = declaration, job, stats, b0
        self.cases.sort(key=lambda case: key(case["M2"]))
        self.b0 = {}
        self.extra_histories = {}

    def _source_record(self, folder: Path, runtime: dict) -> dict:
        job = json.loads((folder / "job.json").read_text())
        if job["instrument"]["runtime"]["packages"] != runtime["packages"]:
            raise ValueError("numerical package versions differ from the original run")
        return job

    def _restore_models(self, fold: str):
        declaration, job, _, _ = self.metadata[fold]
        return _load_models(self.inputs / fold, declaration, job)

    def _history(self, row):
        from apexpinn.data.guards import slice_at_origin
        from apexpinn.models.stints import Scenario

        pilot_key = (*key(row)[:4], 5, row["phi"])
        if pilot_key in self.histories:
            return self.histories[pilot_key]
        if key(row) in self.extra_histories:
            return self.extra_histories[key(row)]
        history, _, _ = slice_at_origin(
            self.frames[row["fold"]][row["stint_id"]],
            row["t0"],
            row["horizon"],
            circuit_q_mean=self.metadata[row["fold"]][2].training_q_mean,
        )
        result = history, Scenario.from_history(history)
        self.extra_histories[key(row)] = result
        return result

    def _b0_checks(self, fold: str, compound: str, rows: list[dict], seed: dict) -> list[dict]:
        """Select original h3/h10 controls at origins distinct from the inversion source."""
        compound_idx = int(compound[1:]) - 1
        checks = []
        for horizon in (3, 10):
            validation = next(
                (
                    r
                    for r in rows
                    if r["horizon"] == horizon
                    and (r["stint_id"], r["t0"]) != (seed["stint_id"], seed["t0"])
                    and self._history(r)[0].ctx.compound_idx == compound_idx
                ),
                None,
            )
            if validation is None:
                raise ValueError("B0 recovery lacks independent origin/horizon validation")
            checks.append(validation)
        return checks

    def recover_b0(self, output: Path) -> None:
        """Recover from frozen h1 predictions, then replay the declared validation controls."""
        proof = {}
        for fold in self.folds:
            rows = sorted(self.metadata[fold][3], key=key)
            compounds = {r["M2"]["compound"] for r in self.cases if r["M2"]["fold"] == fold}
            for compound in sorted(compounds):
                compound_idx = int(compound[1:]) - 1
                seed = next(
                    (
                        r
                        for r in rows
                        if r["horizon"] == 1 and self._history(r)[0].ctx.compound_idx == compound_idx
                    ),
                    None,
                )
                if seed is None:
                    raise ValueError("no original h1 record for B0 coefficient recovery")
                history, _ = self._history(seed)
                slopes, noise = recover_linear_member(
                    history.tau,
                    history.y,
                    seed["member_means_s"],
                    seed["member_sigma_s"],
                    seed["target_stint_lap"],
                )
                checks = []
                for validation in self._b0_checks(fold, compound, rows, seed):
                    past, _ = self._history(validation)
                    prediction = anchor_predictions(
                        past.tau,
                        past.y,
                        slopes[:, None] * past.tau,
                        slopes * validation["target_stint_lap"],
                        noise,
                        past.t0,
                    )
                    differences = check_replay(
                        validation, prediction["means"]["mean_all"], prediction["control_scales"]
                    )
                    checks.append({"key": list(key(validation)), "differences_s": differences})
                self.b0[fold, compound] = slopes, noise
                proof[f"{fold}/{compound}"] = {
                    "source_h1_key": list(key(seed)),
                    "slopes": slopes.tolist(),
                    "noise_s": noise.tolist(),
                    "independent_replay": checks,
                }
            recovered_noise = [self.b0[fold, compound][1] for compound in sorted(compounds)]
            if not all(
                np.allclose(noise, recovered_noise[0], atol=1e-8, rtol=0) for noise in recovered_noise
            ):
                raise ValueError("recovered B0 member noise differs across compounds")
        from apexpinn.cloud.artifacts import write_json

        write_json(
            output / "b0_recovery.json",
            {
                "method": "algebraic inversion of frozen h1 predictions",
                "future_observed_targets_used": False,
                "records": proof,
            },
        )

    def __call__(self, case_key) -> dict:
        from apexpinn.models.ode_model import FORECAST_PAD, _pad_edge, _round_up
        from apexpinn.models.stints import forecast_q_knots

        fold = case_key[0]
        history, scenario = self.histories[case_key]
        if not self.b0:
            self.recover_b0(self.output)
        if fold not in self.models:
            self.models[fold] = self._restore_models(fold)
        q = forecast_q_knots(history, 5, scenario)
        times = np.concatenate([history.tau, np.arange(history.t0 + 1, history.t0 + 6, dtype=float)])
        padded_q = _pad_edge(q, _round_up(len(q) - 1, FORECAST_PAD) + 1)
        padded_times = _pad_edge(times, _round_up(len(times), FORECAST_PAD))
        # Identical grids/padding to ODEModel.forecast; one solve per member, reused for all anchors.
        shapes = np.stack(
            [
                np.asarray(m.shape(history.ctx.compound_idx, padded_q, padded_times)[0])[: len(times)]
                for m in self.models[fold]
            ]
        )
        common = {"tau": history.tau.tolist(), "y": history.y.tolist()}
        slopes, noise = self.b0[fold, f"C{history.ctx.compound_idx + 1}"]
        shapes = {
            "M2": {
                **common,
                "historical": shapes[:, : len(history.tau)].tolist(),
                "future": shapes[:, -1].tolist(),
                "noise": [float(m.noise_s) for m in self.models[fold]],
            },
            "B0": {
                **common,
                "historical": (slopes[:, None] * history.tau).tolist(),
                "future": (slopes * (history.t0 + 5)).tolist(),
                "noise": noise.tolist(),
            },
        }
        return {
            "shapes": shapes,
            "input_audit": {
                "stint_id": history.stint_id,
                "t0": history.t0,
                "tau": history.tau.tolist(),
                "q": history.q.tolist(),
                "scenario_q_bar": scenario.q_bar,
                "context": asdict(history.ctx),
                "race_lap_t0": history.race_lap_t0,
            },
        }

    def binding(self, manifest: dict, runtime: dict, method: dict) -> dict:
        return {
            "method": method,
            "inputs_manifest_sha256": identity(manifest),
            "runtime": runtime,
            "keys_sha256": identity([list(key(c["M2"])) for c in self.cases]),
        }
