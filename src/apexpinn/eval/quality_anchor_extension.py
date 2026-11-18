"""Sealed four-fold anchor protocol, recovered F1 restoration and preflight orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from apexpinn.cloud.artifacts import digest, identity, write_json
from apexpinn.eval.fold_review import key
from apexpinn.eval.quality_anchor import run_cases
from apexpinn.eval.quality_anchor_remote import RemoteShapes

DECLARATION_SHA256 = "a190e1443916c7900763c493a7bf025378930d76e2b6ed7f637c64d253c00dda"
METHOD_SHA256 = "2e53df2b0f55477334cf2995308655ff38009ea2629ff70dd18cbeec3715bc09"
V2_DECLARATION_SHA256 = "dbd9908136b9f75bb9deb371b07cfda7e80ca645dfa3be5763cd8094035339e1"
V2_METHOD_SHA256 = "464d912eab4b8c4d2894b29eabf0987fa78a135b2f0479c14eef88feb50f24be"
DECLARATION_INPUT = "data/quality_anchor_declaration"


def b0_validation_horizons(method: dict, fold: str, compound: str) -> tuple[int, int]:
    """Allow only the explicitly approved v2 exception; all other groups keep h3/h10."""
    overrides = method.get("B0_validation_overrides", {})
    if method["method_id"] == "apexpinn.quality_anchor_extension/v2":
        if overrides != {"F4/C5": [3, 5]}:
            raise ValueError("v2 permits only the sealed F4/C5 h3/h5 exception")
    elif method["method_id"] != "apexpinn.quality_anchor_extension/v1" or overrides:
        raise ValueError("unapproved B0 validation method/override")
    return tuple(overrides.get(f"{fold}/{compound}", [3, 10]))


def source_readiness(inputs: Path, method: dict | None = None) -> dict:
    """Report source-evidence gaps, never repair a declared validation rule automatically."""
    provenance = json.loads((inputs / "provenance.json").read_text())
    missing = [
        f"{fold}/{compound}: independent h{horizon} absent"
        for fold, entry in provenance["folds"].items()
        for compound, horizons in entry["B0_independent_control_availability"].items()
        for horizon in b0_validation_horizons(
            method or {"method_id": "apexpinn.quality_anchor_extension/v1"}, fold, compound
        )
        if horizons.get(str(horizon), 0) == 0
    ]
    return {
        "status": "BLOCKED_SOURCE_EVIDENCE" if missing else "READY_FOR_REMOTE_PREFLIGHT",
        "missing_controls": missing,
        "rule": "h3/h10 after frozen h1 inversion; v2 alone substitutes h3/h5 for F4/C5"
        if method and method["method_id"].endswith("/v2")
        else "independent h3 and h10 after frozen h1 inversion",
        "inference": "NOT RUN",
        "fits": 0,
    }


def read_declaration(folder: Path, method_path: Path) -> tuple[dict, dict]:
    """Check the original, byte-sealed declaration without changing its historical status flags."""
    method = yaml.safe_load(method_path.read_text())
    is_v2 = method["method_id"] == "apexpinn.quality_anchor_extension/v2"
    declaration_sha = V2_DECLARATION_SHA256 if is_v2 else DECLARATION_SHA256
    method_sha = V2_METHOD_SHA256 if is_v2 else METHOD_SHA256
    if digest(folder / "declaration.json") != declaration_sha:
        raise ValueError("extension declaration changed; a revision needs a separate identity")
    declared = json.loads((folder / "declaration.json").read_text())
    for name, record in declared["files"].items():
        path = folder / name
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"sealed declaration payload changed: {name}")
    if digest(method_path) != method_sha or digest(folder / "method_snapshot.yaml") != method_sha:
        raise ValueError("extension method differs from its frozen snapshot")
    if is_v2:
        read_declaration(folder / "parent_v1", folder / "parent_v1/method_snapshot.yaml")
        if declared["parent_declaration_sha256"] != DECLARATION_SHA256:
            raise ValueError("v2 parent declaration differs")
    return method, json.loads((folder / "population_inventory.json").read_text())


def order_cases(cases: list[dict], inventory: dict) -> tuple[list[dict], list[tuple]]:
    """Put declared preflight origins first while retaining the entire canonical population."""
    canonical = sorted(cases, key=lambda c: key(c["M2"]))
    keys = [key(c["M2"]) for c in canonical]
    if (
        len(set(keys)) != len(keys)
        or identity([list(k) for k in keys]) != inventory["population"]["canonical_keys_sha256"]
    ):
        raise ValueError("extension canonical origin population differs from sealed inventory")
    preflight = [tuple(k) for entry in inventory["folds"].values() for k in entry["preflight_keys"]]
    if len(set(preflight)) != 8 or not set(preflight).issubset(keys):
        raise ValueError("eight unique declared preflight origins required")
    indexed = {key(c["M2"]): c for c in canonical}
    return [indexed[k] for k in preflight] + [
        c for c in canonical if key(c["M2"]) not in preflight
    ], preflight


def run_preflight(cases, provider, output: Path, binding: dict, preflight_keys: list[tuple]) -> dict:
    """Commit only missing preflight cases; never replace the full-population replay denominator."""
    state = run_cases(cases, provider, output, binding, allowed_new_keys=set(preflight_keys))
    proof = {
        "status": "PASS_PREFLIGHT_ONLY",
        "binding": identity(binding),
        "expected_full_origins": len(cases),
        "keys": [list(k) for k in preflight_keys],
        "cache_sha256": {
            identity(k): digest(output / "origins" / (identity(k) + ".json")) for k in preflight_keys
        },
        "alternative_scoring": "NOT RUN",
    }
    write_json(output / "preflight.json", proof)
    return {**state, "preflight": proof["status"]}


def load_recovered_f1(folder: Path, declaration: dict, inventory: dict):
    """Restore exact original raw/calibrated states; retain the failed execution as historical evidence."""
    import equinox as eqx
    import jax.numpy as jnp

    from apexpinn.models.ode_model import ODEModel
    from apexpinn.train.cloud_checkpoint import tree_digest
    from apexpinn.train.trainer import LossWeights, TrainConfig

    review = json.loads((folder / "recovered_review.json").read_text())
    expected = inventory["recovery"]
    if (
        (folder / "job.json").exists()
        or digest(folder / "recovered_review.json") != expected["review_sha256"]
        or review["status"] != "RECOVERED_EVALUATION_COMPLETE"
        or review["execution"]["exit_code"] != 1
        or review["execution"]["job_record_present"] is not False
    ):
        raise ValueError("F1 recovered source is inconsistent; do not fabricate a native job")
    selection = json.loads((folder / "selection.json").read_text())
    if selection != review["execution"]["selection"]:
        raise ValueError("F1 original selection differs from recovery evidence")
    spec, models = declaration["method"]["M2"], []
    for record in inventory["original_members"]:
        member = folder / "final" / f"member_{record['member']}"
        for filename, hash_key in (
            ("fit.json", "fit_sha256"),
            ("model.eqx", "raw_model_sha256"),
            ("calibrated_model.eqx", "calibrated_model_sha256"),
        ):
            if digest(member / filename) != record[hash_key]:
                raise ValueError("F1 member payload differs from sealed inventory")
        fit = json.loads((member / "fit.json").read_text())
        conditions = fit["conditions"]
        if (
            fit["status"] != "finished"
            or conditions["model"] != "M2"
            or conditions["variant"] != "main"
            or conditions["seed"] != record["seed"]
            or conditions["parameters"] != selection["parameters"]
            or conditions["parameters"] != record["parameters"]
            or fit["identity"]
            != {**declaration["identity"], **conditions, "batch_sha256": fit["identity"]["batch_sha256"]}
        ):
            raise ValueError("F1 member identity, status or parameters differ")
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
        if (
            tree_digest(raw) != record["raw_state_sha256"]
            or tree_digest(raw) != fit["state_sha256"]
            or digest(member / "model.eqx") != fit["model_sha256"]
        ):
            raise ValueError("F1 raw model state mismatch")
        noise = float(calibrated.noise_s)
        if not np.isfinite(noise) or noise <= 0:
            raise ValueError("invalid original F1 calibration noise")
        changed = eqx.tree_at(lambda m: m.noise_s, raw, jnp.asarray(noise))
        if tree_digest(changed) != tree_digest(calibrated):
            raise ValueError("F1 calibrated model changed beyond observation noise")
        models.append(calibrated)
    ensemble = identity([tree_digest(m) + ":None" for m in models])
    if (
        len(models) != 5
        or len({tree_digest(m) for m in models}) != 5
        or ensemble != expected["recovered_ensemble_sha256"]
        or ensemble != review["s4_recovery"]["ensemble_sha256"]
    ):
        raise ValueError("F1 recovered ensemble identity mismatch")
    return models


class ExtensionShapes(RemoteShapes):
    """Reuse pilot grids and arithmetic with the declared four-fold source routes."""

    def __init__(self, inputs: Path, output: Path, method: dict, inventory: dict):
        self.method, self.inventory = method, inventory
        super().__init__(inputs, output, folds=tuple(method["folds"]))
        self.cases, self.preflight_keys = order_cases(self.cases, inventory)

    def _source_record(self, folder: Path, runtime: dict) -> dict:
        if runtime["packages"] != self.method["numerical_packages"]:
            raise ValueError("runtime packages differ from extension declaration")
        if folder.name != "F1":
            return super()._source_record(folder, runtime)
        review = json.loads((folder / "recovered_review.json").read_text())
        if review["s4_recovery"]["jax_version"] != runtime["packages"]["jax"]:
            raise ValueError("F1 known original JAX version differs")
        return review

    def _restore_models(self, fold: str):
        if fold == "F1":
            return load_recovered_f1(
                self.inputs / fold, self.metadata[fold][0], self.inventory["folds"][fold]
            )
        return super()._restore_models(fold)

    def _b0_checks(self, fold: str, compound: str, rows: list[dict], seed: dict) -> list[dict]:
        horizons = b0_validation_horizons(self.method, fold, compound)
        if horizons == (3, 10):
            return super()._b0_checks(fold, compound, rows, seed)
        rule = self.inventory["B0_validation_exceptions"][f"{fold}/{compound}"]
        if list(key(seed)) != rule["source_h1_key"]:
            raise ValueError("v2 B0 inversion seed differs from sealed key")
        indexed = {key(r): r for r in rows}
        checks = [indexed[tuple(k)] for k in rule["validation_keys"]]
        if tuple(r["horizon"] for r in checks) != horizons or any(
            (r["stint_id"], r["t0"]) == (seed["stint_id"], seed["t0"])
            or r["fold"] != fold
            or self._history(r)[0].ctx.compound_idx != int(compound[1:]) - 1
            for r in checks
        ):
            raise ValueError("v2 B0 validation key/context is inconsistent")
        return checks

    def binding(self, manifest: dict, runtime: dict, method: dict) -> dict:
        return {
            **super().binding(manifest, runtime, method),
            "keys_sha256": identity(sorted([list(key(c["M2"])) for c in self.cases])),
            "sealed_declaration_sha256": V2_DECLARATION_SHA256
            if method["method_id"].endswith("/v2")
            else DECLARATION_SHA256,
            "population": "extension_F1_F3_F4_F6_only",
        }
