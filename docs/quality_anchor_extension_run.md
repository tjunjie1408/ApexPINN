# Quality-anchor extension: prepared execution route

Status: **PREPARED, NOT RUN; BLOCKED_SOURCE_EVIDENCE** (2026-11-13).

This guide implements the separately [declared four-fold comparison](quality_anchor_extension_v1.md).
It does not revise the sealed method, numerical settings, original models or completed F2/F5 pilot.
The declaration-time `execution_ready: false` and `NOT_RUN` fields remain historical facts.
Operational readiness is reported separately by the CLI.

## Source gap to resolve before launch

Observed from the frozen B0 export and original Gold compound labels: F4/C5 has 12 h1
forecasts and 6 h3 forecasts, but **zero h10 forecasts**. Its saved final-fit records retain
state hashes rather than serialized coefficients. These records cannot satisfy v1's independent
h3 and h10 restoration check. Other declared fold/compound groups have both horizons.
The packaged availability ledger also excludes the h1 seed's own origin from validation counts.

The runner stops before model loading when required evidence is absent. No fallback fit, compound
exclusion, intersection pairing, tolerance relaxation or silent h5 substitution is permitted.
The user is reviewing a separately versioned h3/h5 exception. Until then, keep this bundle local
and do not allocate compute for it. An approved exception requires a new declaration and bundle.

## Prepared files

- `scripts/run_quality_anchor_extension.py`: prepare, plan, preflight, run and report commands.
- `src/apexpinn/eval/quality_anchor_extension.py`: sealed-method validation, F1 recovery and preflight.
- `notebooks/colab/quality_anchor_extension_v1.ipynb`: unexecuted thin Colab wrapper.
- `src/apexpinn/cloud/quality_handoff.py`: explicit archive preparation and source availability audit.

The bundle carries the byte-sealed declaration and population inventory, original development Gold
carrier plus per-fold archived transforms, M2 weights, fit records, frozen forecasts and all B0
horizons required for restoration. Private planning documents, credentials and optimizer files are
excluded. Original full-state checkpoints remain preserved in source archives.

F1 uses its original recovered review and selection record. Its original exit code 1 and missing
native job remain visible. No successful `job.json` is invented. Deserialization verifies member
file/state hashes, selected parameters, positive saved calibration noise, the noise-only state
change and the recovered ensemble hash. Native F3/F4/F6 restoration uses original job records.
F6's original T4 identity is retained; any later L4 replay must pass the unchanged tolerance.

## Local preparation and inspection

Use the existing project environment. The following preparation checks files and applies archived
normalization only. It does not deserialize a model, fit or perform model inference.

```powershell
.venv/Scripts/python.exe scripts/run_quality_anchor_extension.py prepare `
  --sources data/reviews/m2_mid_sixfold_20261112_final_v1/sources_manifest.json `
  --review data/reviews/m2_mid_sixfold_20261112_final_v1/review.json `
  --out data/cloud_handoffs/quality_anchor_extension_v1_20261113/quality_anchor_extension_v1_inputs.zip
.venv/Scripts/python.exe scripts/run_quality_anchor_extension.py plan
```

The prepared archive and its receipt must be checked together. `plan` inside the verified workspace
prints the delivered source-readiness ledger. The repository checkout may have no delivered inputs.

## Future hosted execution after the source gap is resolved

The notebook defaults to `EXECUTION_MODE = 'preflight'`. A user-launched hosted L4, Python 3.12,
float64 and exact declared package versions are required. Preflight orders the full 9,153-case list
with the eight sealed control origins first. It commits only those controls, with no alternative
scores, retaining 9,153 as the completion denominator. Repeating preflight verifies saved caches
without replaying compatible origins. It does not create an eight-origin completed study.

After reviewing a passed preflight, explicitly choose `EXECUTION_MODE = 'run'`. Keep the same
input ZIP, hash and RUN_ID. `MAX_NEW_ORIGINS` is an operational pause budget, never a sample filter.
Only a complete original-control replay permits evaluation of the four arms and the paired
race-to-stint bootstrap. All primary results are restricted to F1/F3/F4/F6. No pilot results are
pooled into the extension primary comparison.

Timestamped process logs live beside the `run` directory. Atomic per-origin caches, `progress.json`
and `preflight.json` are durable on Drive. A failed uncommitted origin may repeat; discarded time
is Unknown. One writer per RUN_ID is required. The export cell packages partial checkpoints or
complete results with logs and a receipt. `report` repairs rendering from a completed numerical
evaluation without inference or bootstrap.

Hosted environment installation, deserialization, preflight, bulk inference, timing and actual
scientific results are **NOT RUN** by preparation. G2/P2, holdout/C6 and the simulator remain open.
Upload, runtime allocation, execution, commits and publication remain separate user actions.
