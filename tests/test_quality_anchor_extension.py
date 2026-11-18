"""No-fit/no-model-inference guards for the sealed extension and recovered-source path."""

from __future__ import annotations

import ast
import copy
import json
import runpy
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from test_quality_anchor import fixture_cases

from apexpinn.cloud.artifacts import digest, identity
from apexpinn.eval.fold_review import key
from apexpinn.eval.quality_anchor import anchor_predictions, evaluate, run_cases
from apexpinn.eval.quality_anchor_extension import (
    DECLARATION_SHA256,
    ExtensionShapes,
    b0_validation_horizons,
    load_recovered_f1,
    order_cases,
    read_declaration,
    run_preflight,
    source_readiness,
)

ROOT = Path(__file__).resolve().parents[1]


def test_sealed_method_and_plan_do_not_load_models(tmp_path, capsys, monkeypatch):
    from apexpinn.eval import quality_anchor_extension

    # The public tests must not depend on ignored local research archives.
    snapshot = tmp_path / "declaration"
    snapshot.mkdir()
    method_file = ROOT / "configs/quality_anchor_extension_v1.yaml"
    (snapshot / "method_snapshot.yaml").write_bytes(method_file.read_bytes())
    inventory_fixture = {"folds": {"F1": {"native_job_present": False}}}
    (snapshot / "population_inventory.json").write_text(json.dumps(inventory_fixture))
    declared = {
        "files": {
            name: {"bytes": (snapshot / name).stat().st_size, "sha256": digest(snapshot / name)}
            for name in ("method_snapshot.yaml", "population_inventory.json")
        }
    }
    (snapshot / "declaration.json").write_text(json.dumps(declared))
    monkeypatch.setattr(quality_anchor_extension, "DECLARATION_SHA256", digest(snapshot / "declaration.json"))
    method, inventory = read_declaration(snapshot, method_file)
    assert method["expected_total_origins"] == 9153
    assert method["new_fits"] == method["optimizer_updates"] == 0
    assert method["execution_ready"] is False
    assert inventory["folds"]["F1"]["native_job_present"] is False
    main = runpy.run_path(str(ROOT / "scripts/run_quality_anchor_extension.py"))["main"]
    assert main(["--declaration", str(snapshot), "plan"]) == 0
    assert json.loads(capsys.readouterr().out)["inference"] == "NOT RUN"
    method_path = tmp_path / "method.yaml"
    method_path.write_text((ROOT / "configs/quality_anchor_extension_v1.yaml").read_text() + "\n")
    with pytest.raises(ValueError, match="frozen snapshot"):
        read_declaration(snapshot, method_path)
    assert DECLARATION_SHA256 == "a190e1443916c7900763c493a7bf025378930d76e2b6ed7f637c64d253c00dda"


def test_preflight_keeps_full_denominator_and_reuses_prefix(tmp_path):
    cases, supplied = fixture_cases()
    preflight_keys = [key(c["M2"]) for c in cases[:2]]
    calls = []

    def provider(case_key):
        calls.append(case_key)
        return supplied[case_key]

    state = run_preflight(cases, provider, tmp_path, {"fixture": "extension"}, preflight_keys)
    assert state["status"] == "PARTIAL"
    assert state["completed_origins"] == 2 and state["expected_origins"] == 6
    assert calls == preflight_keys
    assert not (tmp_path / "replay_audit.json").exists()
    assert not (tmp_path / "evaluation.json").exists()
    with pytest.raises(FileNotFoundError):
        evaluate(tmp_path)
    snapshots = {p.name: p.read_bytes() for p in (tmp_path / "origins").glob("*.json")}
    run_preflight(cases, provider, tmp_path, {"fixture": "extension"}, preflight_keys)
    assert calls == preflight_keys
    run_cases(cases, provider, tmp_path, {"fixture": "extension"})
    assert len(calls) == 6
    assert all((tmp_path / "origins" / name).read_bytes() == content for name, content in snapshots.items())


def test_preflight_order_is_not_a_population_filter():
    cases, _ = fixture_cases()
    cases = cases + copy.deepcopy(cases[:3])
    for i, case in enumerate(cases):
        for row in case.values():
            row["stint_id"] = f"fixture_{i}"
    canonical = sorted(cases, key=lambda c: key(c["M2"]))
    selected = [list(key(c["M2"])) for c in canonical[:8]][::-1]
    inventory = {
        "population": {"canonical_keys_sha256": identity([list(key(c["M2"])) for c in canonical])},
        "folds": {"fixture": {"preflight_keys": selected}},
    }
    ordered, preflight = order_cases(cases, inventory)
    assert [key(c["M2"]) for c in ordered[:8]] == preflight
    assert len(ordered) == 9
    with pytest.raises(ValueError, match="canonical origin"):
        order_cases(cases[:-1], inventory)


def test_missing_h10_blocks_without_automatic_h5_substitution(tmp_path):
    provenance = {"folds": {"F4": {"B0_independent_control_availability": {"C5": {"3": 5, "10": 0}}}}}
    (tmp_path / "provenance.json").write_text(json.dumps(provenance))
    ready = source_readiness(tmp_path)
    assert ready["status"] == "BLOCKED_SOURCE_EVIDENCE"
    assert ready["missing_controls"] == ["F4/C5: independent h10 absent"]


def test_v2_exception_is_scoped_and_does_not_open_other_missing_controls(tmp_path):
    method = {
        "method_id": "apexpinn.quality_anchor_extension/v2",
        "B0_validation_overrides": {"F4/C5": [3, 5]},
    }
    assert b0_validation_horizons(method, "F4", "C5") == (3, 5)
    assert b0_validation_horizons(method, "F6", "C5") == (3, 10)
    provenance = {"folds": {"F4": {"B0_independent_control_availability": {"C5": {"3": 5, "5": 1, "10": 0}}}}}
    (tmp_path / "provenance.json").write_text(json.dumps(provenance))
    assert source_readiness(tmp_path, method)["status"] == "READY_FOR_REMOTE_PREFLIGHT"
    assert source_readiness(tmp_path)["status"] == "BLOCKED_SOURCE_EVIDENCE"
    provenance["folds"]["F6"] = {"B0_independent_control_availability": {"C5": {"3": 10, "5": 10, "10": 0}}}
    (tmp_path / "provenance.json").write_text(json.dumps(provenance))
    assert source_readiness(tmp_path, method)["missing_controls"] == ["F6/C5: independent h10 absent"]
    method["B0_validation_overrides"]["F6/C5"] = [3, 5]
    with pytest.raises(ValueError, match="only the sealed"):
        b0_validation_horizons(method, "F6", "C5")


def test_v2_frozen_linear_fixture_recovery_checks_exact_h3_h5_without_fits(tmp_path):
    provider = ExtensionShapes.__new__(ExtensionShapes)
    provider.method = {
        "method_id": "apexpinn.quality_anchor_extension/v2",
        "B0_validation_overrides": {"F4/C5": [3, 5]},
    }
    slopes, noise = np.arange(1, 6) / 100, np.arange(1, 6) / 10

    def history(row):
        tau = np.arange(1, row["t0"] + 1, dtype=float)
        return SimpleNamespace(
            tau=tau, y=80 + 0.05 * tau, t0=row["t0"], ctx=SimpleNamespace(compound_idx=4)
        ), None

    rows = []
    for t0, horizon in ((8, 1), (9, 3), (9, 5)):
        row = {
            "fold": "F4",
            "event_id": "fixture",
            "stint_id": "fixture:1",
            "t0": t0,
            "horizon": horizon,
            "phi": 0.06,
            "target_stint_lap": t0 + horizon,
        }
        past, _ = history(row)
        prediction = anchor_predictions(
            past.tau, past.y, slopes[:, None] * past.tau, slopes * row["target_stint_lap"], noise, t0
        )
        means, scales = np.asarray(prediction["means"]["mean_all"]), np.asarray(prediction["control_scales"])
        row.update(
            member_means_s=means.tolist(),
            member_sigma_s=scales.tolist(),
            y_pred=float(means.mean()),
            sigma_s=float(np.sqrt(np.mean(scales**2) + np.var(means))),
            y_true=999999,
        )
        rows.append(row)
    rule = {"source_h1_key": list(key(rows[0])), "validation_keys": [list(key(r)) for r in rows[1:]]}
    provider.inventory = {"B0_validation_exceptions": {"F4/C5": rule}}
    provider.folds = ("F4",)
    provider.cases = [{"M2": {"fold": "F4", "compound": "C5"}}]
    provider.metadata = {"F4": (None, None, None, rows)}
    provider._history = history
    provider.b0 = {}
    provider.recover_b0(tmp_path)
    assert np.allclose(provider.b0["F4", "C5"][0], slopes, atol=1e-12, rtol=0)
    proof = json.loads((tmp_path / "b0_recovery.json").read_text())
    assert [r["key"][4] for r in proof["records"]["F4/C5"]["independent_replay"]] == [3, 5]
    assert proof["future_observed_targets_used"] is False
    with pytest.raises(ValueError, match="inversion seed"):
        provider._b0_checks("F4", "C5", rows, rows[1])
    with pytest.raises(KeyError):
        provider._b0_checks("F4", "C5", rows[:-1], rows[0])
    provider.method = {"method_id": "apexpinn.quality_anchor_extension/v1"}
    with pytest.raises(ValueError, match="independent origin/horizon"):
        provider._b0_checks("F4", "C5", rows, rows[0])


@pytest.fixture
def recovered_fixture(tmp_path, monkeypatch):
    """Serializers are arithmetic fakes; no numerical model or optimizer is constructed."""

    @dataclass
    class Saved:
        member: int
        noise_s: float

    def state(model):
        return f"fixture-{model.member}-{model.noise_s}"

    fake_jax = ModuleType("jax")
    fake_jax.__path__ = []
    fake_numpy = ModuleType("jax.numpy")
    fake_numpy.asarray = float
    fake_jax.numpy = fake_numpy
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_numpy)
    monkeypatch.setitem(
        sys.modules,
        "equinox",
        SimpleNamespace(
            tree_deserialise_leaves=lambda p, _: Saved(**json.loads(p.read_text())),
            tree_at=lambda _, m, v: replace(m, noise_s=v),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "apexpinn.models.ode_model",
        SimpleNamespace(ODEModel=SimpleNamespace(init=lambda **_: "fixture-template")),
    )
    monkeypatch.setitem(sys.modules, "apexpinn.train.cloud_checkpoint", SimpleNamespace(tree_digest=state))
    monkeypatch.setitem(
        sys.modules,
        "apexpinn.train.trainer",
        SimpleNamespace(TrainConfig=lambda **kw: kw, LossWeights=lambda: None),
    )
    declaration = {
        "identity": {"gold": "frozen"},
        "method": {"M2": {"steps": 1000, "warm_steps": 200, "ramp_steps": 500, "rtol": 1e-6, "atol": 1e-6}},
    }
    selection = {"parameters": {"learning_rate": 0.01}, "rule": "frozen"}
    ensemble_hash = identity([state(Saved(i, 0.7)) + ":None" for i in range(5)])
    review = {
        "status": "RECOVERED_EVALUATION_COMPLETE",
        "execution": {"exit_code": 1, "job_record_present": False, "selection": selection},
        "s4_recovery": {"ensemble_sha256": ensemble_hash},
    }
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    (tmp_path / "recovered_review.json").write_text(json.dumps(review))
    inventory = {
        "recovery": {
            "review_sha256": digest(tmp_path / "recovered_review.json"),
            "recovered_ensemble_sha256": ensemble_hash,
        },
        "original_members": [],
    }
    for index in range(5):
        member = tmp_path / "final" / f"member_{index}"
        member.mkdir(parents=True)
        (member / "model.eqx").write_text(json.dumps({"member": index, "noise_s": 0.1}))
        (member / "calibrated_model.eqx").write_text(json.dumps({"member": index, "noise_s": 0.7}))
        conditions = {"model": "M2", "variant": "main", "seed": index, "parameters": selection["parameters"]}
        fit = {
            "status": "finished",
            "conditions": conditions,
            "identity": {**declaration["identity"], **conditions, "batch_sha256": "frozen"},
            "state_sha256": state(Saved(index, 0.1)),
            "model_sha256": digest(member / "model.eqx"),
        }
        (member / "fit.json").write_text(json.dumps(fit))
        inventory["original_members"].append(
            {
                "member": index,
                "seed": index,
                "parameters": selection["parameters"],
                "fit_sha256": digest(member / "fit.json"),
                "raw_model_sha256": digest(member / "model.eqx"),
                "calibrated_model_sha256": digest(member / "calibrated_model.eqx"),
                "raw_state_sha256": fit["state_sha256"],
            }
        )
    return tmp_path, declaration, inventory


def test_recovered_f1_does_not_invent_native_success(recovered_fixture):
    folder, declaration, inventory = recovered_fixture
    assert len(load_recovered_f1(folder, declaration, inventory)) == 5
    assert not (folder / "job.json").exists()
    assert json.loads((folder / "recovered_review.json").read_text())["execution"]["exit_code"] == 1
    (folder / "job.json").write_text("{}")
    with pytest.raises(ValueError, match="do not fabricate"):
        load_recovered_f1(folder, declaration, inventory)


def test_recovered_f1_rejects_nonnoise_change_even_with_updated_file_hash(recovered_fixture):
    folder, declaration, inventory = recovered_fixture
    path = folder / "final/member_0/calibrated_model.eqx"
    path.write_text(json.dumps({"member": 99, "noise_s": 0.7}))
    inventory["original_members"][0]["calibrated_model_sha256"] = digest(path)
    with pytest.raises(ValueError, match="beyond observation noise"):
        load_recovered_f1(folder, declaration, inventory)


def test_extension_notebook_is_unexecuted_and_defaults_to_preflight():
    notebook = json.loads((ROOT / "notebooks/colab/quality_anchor_extension_v1.ipynb").read_text())
    assert len({c["id"] for c in notebook["cells"]}) == len(notebook["cells"])
    code = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            source = "".join(cell["source"])
            ast.parse(source)
            code.append(source)
    assert "EXECUTION_MODE = 'preflight'" in "\n".join(code)
    assert "scripts/run_quality_anchor_extension.py" in "\n".join(code)


def test_v2_notebook_selects_new_method_and_run_identity_without_execution():
    notebook = json.loads((ROOT / "notebooks/colab/quality_anchor_extension_v2.ipynb").read_text())
    code = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            source = "".join(cell["source"])
            ast.parse(source)
            code.append(source)
    source = "\n".join(code)
    assert "EXECUTION_MODE = 'preflight'" in source
    assert "RUN_ID = 'quality_anchor_extension_v2_01'" in source
    assert "quality_anchor_extension_v2_inputs.zip" in source
    calls = [line for line in source.splitlines() if "scripts/run_quality_anchor_extension.py" in line]
    assert len(calls) == 3 and all("'--method-version', 'v2'" in line for line in calls)
