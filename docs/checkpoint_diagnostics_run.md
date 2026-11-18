# Run the frozen H2 M1 diagnostic on Kaggle

Implementation of the [separate diagnostic declaration](checkpoint_diagnostics_v1.md).
The declaration's `design_only` and `runner_implemented: false` fields describe its original
pre-implementation snapshot. They remain unchanged. A separate execution seal binds the new adapter,
the archived original source/dependencies, selected parent files, controls and Gold carrier.
Preparation is not execution. No model is trained or updated by this diagnostic.

## Inputs and preparation

The reusable local preparation command performs file checks and saved-record arithmetic only:

```powershell
.venv/Scripts/python.exe scripts/checkpoint_diagnostics.py prepare --root . --out data/cloud_handoffs/h2_m1_diagnostic_v1_20261117_r2
```

Use the ready notebook and input ZIP from that new directory. The ZIP contains the original
H2 source snapshot, ten selected frozen checkpoints, their model/offset/optimizer state, original
normalization records, saved forecasts and the development Gold file. The public README supplies
the original package build's required metadata and is pinned in the new seal. It excludes per-origin
caches, private planning documents and credentials. The unchanged parent job retains its full
manifest; this handoff claims verification of its explicitly selected files only.

## Bounded preflight

1. Upload/attach the prepared ZIP as a private Kaggle dataset. The notebook verifies either the
   intact ZIP or Kaggle's extracted payload against independently pinned hashes.
2. Import the ready notebook. Select GPU T4 x2, enable Internet and expose only GPU 0 as prepared.
   Python 3.12 and exact parent package versions are required. Internet/phone verification remains
   an account prerequisite; do not remove dependency pins to bypass a connection failure.
3. Leave `PHASE = 'preflight'`, `ALLOW_FULL = False`, and both resume fields empty.
4. Run the notebook yourself, or use Save Version -> Save & Run All for background execution.
5. Read the numerical receipt and report, process log and final export summary. A successful
   preflight reports `PREFLIGHT_COMPLETE`, not a completed full diagnostic.

The declared preflight uses one saved final member, three fixed training stints and eight forecast
controls. Its process limit is 600 seconds after environment setup, including restore/compile/compute.
This is an operational cap (`Assumed`, declaration), not an observed duration estimate. Dependency
installation and packaging are outside the worker cap. No hardware-speed or memory claim is established.

## Full diagnostic after reviewing preflight

In the same compatible session, set `PHASE = 'full'` and `ALLOW_FULL = True`, rerun the settings cell,
then rerun the selected phase cell. Do not delete the output or change its identity. Full execution checks the matching
successful preflight before loading a model. It reuses compatible completed numerical units.

The declared full scope is ten saved checkpoints across five paired seeds and 40 distinct final-member
controls, including the preflight controls. The process cap is 1,800 seconds (`Assumed`, declaration).
These are not ten independent seeds. Scale/final populations overlap and their results remain separate.
Loss/gradient-component auditing reads archived values only. There are no new parameter gradients,
optimizer updates, fits, tuning trials, uncertainty calibration or bootstrap resamples.

Offsets are restored from full continuation state. The comparison offset is calculated analytically
from the original training labels; it is not used for held-out forecasts. Forecast controls retain
the original per-member inner-calibrated noise and exact Gaussian-mixture variance. Integrity failure
stops work without widening tolerances, changing membership or refitting. Do not use a failed check
to claim the original model is repaired.

## Logs, interruptions and export

Timestamped worker events identify model loading, shape batches and forecast checks. The sibling
`*_logs` directory contains immutable attempt logs/status. A 30-second heartbeat indicates controller
liveness only. `progress.json` identifies the latest worker event; it does not claim that uncommitted
work is externally backed up. Shape batches and each member's eight-control batch commit atomically.
An interrupted uncommitted batch may be replayed on resume; its discarded compute is unknown.

The controller requests termination at its limit, then kills a child that does not exit. Completed
units survive and the controller packages partial output when available. Export/report time is
outside this cap. An abrupt Kaggle session loss can still prevent export; a local working directory
is not durable cloud backup. Verify the saved notebook version's Outputs before replacing a session.

Download the result ZIP, `.zip.receipt.json` and `.summary.json` from `exports/`. Keep their SHA-256
and the original input ZIP. If a fresh session is required, attach the prior notebook version's
saved output ZIP as input, set its exact path in `RESUME_ARCHIVE`, and copy its summary SHA-256 into
`RESUME_SHA256`. Restore requires the intact result ZIP, a matching execution binding and a new
output directory. It never merges sessions or overwrites original research artifacts.

Numerical results and a hash-bound receipt are saved before rendering. Set `PHASE = 'report'` to
rebuild Markdown without a model backend. Set `PHASE = 'export'` to package saved files without
rendering or replay. These phases require no GPU evaluation; the notebook still uses the locked
environment. A rendering failure preserves numerical results and its traceback separately.

Completion is `COMPLETE` only when all original training rows for all ten checkpoints, full-batch
training-noise checks and all 40 replay controls reconcile. The report is a post-result diagnosis,
not a held-out quality improvement, causal normalization finding, G2 acceptance or P2 decision.
All model loading, inference and live Kaggle behavior are NOT RUN during local preparation.
