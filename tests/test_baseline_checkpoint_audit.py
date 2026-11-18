"""Crafted serialized bytes, not real model objects or optimizer updates."""

from __future__ import annotations

import hashlib
import json

import pytest

from apexpinn.eval.baseline_checkpoint_audit import consolidate, verify_job


def encoded(value):
    return json.dumps(value, sort_keys=True).encode()


def crafted_job(model):
    payloads, trials, finals = {}, [], []

    def sha(value):
        return hashlib.sha256(value).hexdigest()

    for prefix, count in (("trial_fits", 20), ("final_fits", 5)):
        for index in range(count):
            tag = f"trial_{index:02d}" if prefix == "trial_fits" else f"member_{index}"
            folder = f"{prefix}/{tag}"
            identity = {"source": "fixed", "seed": index}
            binary = (model + folder).encode()
            filename = folder + ("/model.txt" if model == "B1" else "/model.eqx")
            payloads[filename] = binary
            trace = {"native_model_state_roundtrip": "PASS"}
            if model == "B3":
                trace = {"step": 500, "checkpoint_leaf_roundtrip": "PASS"}
                payloads[folder + "/checkpoints/latest.json"] = encoded({"generation": "step_500"})
                for step in (0, 500):
                    stem = folder + f"/checkpoints/step_{step}/"
                    state = binary + str(step).encode()
                    payloads[stem + "state.eqx"] = state
                    payloads[stem + "state.json"] = encoded(
                        {
                            "identity": identity,
                            "step": step,
                            "state_sha256": sha(state),
                        }
                    )
            fit = {"status": "finished", "identity": identity, "model_sha256": sha(binary), "trace": trace}
            payloads[folder + "/fit.json"] = encoded(fit)
            if prefix == "trial_fits":
                trials.append(
                    {"identity": {"trial": index}, "status": "finished", "fit_sha256": sha(encoded(fit))}
                )
            else:
                finals.append({"member": index, "fit": fit})
    payloads["forecast_cache/id/cached.json"] = b"preserved separately"
    job = {
        "schema": "apexpinn.h2_job/v1",
        "model": model,
        "fold": "F1",
        "trials": trials,
        "final_fits": finals,
        "run_identity": {"source": "fixed"},
        "files": {name: sha(value) for name, value in payloads.items()},
    }
    return job, payloads


@pytest.mark.parametrize("model", ["B1", "B3"])
def test_all_models_and_declared_checkpoint_bytes_without_loading(model):
    job, payloads = crafted_job(model)

    def read(name):
        return payloads[name]

    result = verify_job(job, read, full_caches=True)
    assert result["model_files"] == 25
    assert result["checkpoint_generations"] == (50 if model == "B3" else 0)
    assert result["per_origin_cache_integrity"] == "VERIFIED"
    assert result["native_model_loading_or_optimizer_replay"] == "NOT RUN"


def test_core_audit_cannot_claim_missing_caches_verified():
    job, payloads = crafted_job("B3")
    del payloads["forecast_cache/id/cached.json"]
    result = verify_job(job, lambda name: payloads[name], full_caches=False)
    assert result["per_origin_cache_integrity"] == "NOT FULLY IMPORTED"
    with pytest.raises(KeyError):
        verify_job(job, lambda name: payloads[name], full_caches=True)


@pytest.mark.parametrize("change", ["model", "state", "pointer", "identity", "trial_binding", "unfinished"])
def test_tampering_or_incomplete_fit_is_rejected(change):
    job, payloads = crafted_job("B3")
    if change == "model":
        payloads["trial_fits/trial_00/model.eqx"] = b"changed"
    elif change == "state":
        payloads["trial_fits/trial_00/checkpoints/step_500/state.eqx"] = b"changed"
    elif change in ("pointer", "identity"):
        path = (
            "trial_fits/trial_00/checkpoints/latest.json"
            if change == "pointer"
            else "trial_fits/trial_00/checkpoints/step_500/state.json"
        )
        value = json.loads(payloads[path])
        value["generation" if change == "pointer" else "identity"] = "step_0" if change == "pointer" else {}
        payloads[path] = encoded(value)
        job["files"][path] = hashlib.sha256(payloads[path]).hexdigest()
    elif change == "trial_binding":
        job["trials"][0]["fit_sha256"] = "different"
    else:
        job["trials"][0]["status"] = "running"
    with pytest.raises(ValueError):
        verify_job(job, lambda name: payloads[name], full_caches=True)


def review_pair():
    prior = {
        "schema": "apexpinn.h2_mixed_platform_pilot_review/v1",
        "sources_sha256": {"saved/B1_job.json": "B1", "saved/B3_job.json": "B3"},
        "metrics": {"h5": "original scientific values"},
    }
    audits = []
    for model in ("B1", "B3"):
        audits.append(
            {
                "model": model,
                "job_sha256": model,
                "model_files": 25,
                "status": "VERIFIED_CORE_ARCHIVE",
                "scope": "all_non_cache_job_payloads",
                "total_declared_job_files": 100,
                "verified_job_files": 20,
                "per_origin_cache_integrity": "NOT FULLY IMPORTED",
            }
        )
    return prior, audits


def test_addendum_preserves_metrics_and_explicit_missing_cache_scope():
    prior, audits = review_pair()
    result = consolidate(prior, audits)
    assert result["metrics_unchanged"] == prior["metrics"]
    assert result["remaining_cache_scope"]["B3"]["unverified_declared_files"] == 80
    assert (
        result["G2"] == "NOT ESTABLISHED" and result["native_model_loading_or_optimizer_replay"] == "NOT RUN"
    )


@pytest.mark.parametrize("change", ["job_identity", "overclaim"])
def test_addendum_rejects_unbound_or_overclaimed_audits(change):
    prior, audits = review_pair()
    if change == "job_identity":
        audits[0]["job_sha256"] = "unrelated job"
    else:
        audits[1]["per_origin_cache_integrity"] = "VERIFIED"
    with pytest.raises(ValueError):
        consolidate(prior, audits)
