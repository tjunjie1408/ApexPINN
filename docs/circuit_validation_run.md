# H2 runner preparation and verification

Current execution route: the user selected the separately declared [F1 pilot](circuit_validation_pilot_v1.md),
M1/B1/B3 at mid phi, with eighty fit slots and explicit stop/preserve for interrupted B1 fits.
Its notebook defaults to a no-fit preflight. The original planning-only route below stays unsealed
and preserved; it is not the pilot execution handoff.

The H2 runner is authored and tested with fabricated laps and mocked fit/forecast boundaries.
The [design proposal](circuit_validation_design_v1.md) and
`configs/h2_validation_proposal_v1.yaml` remain unsealed. A thin planning notebook and verified local
input handoff are now prepared. Neither the notebook nor a real H2 experiment has been executed.
Original T13 jobs and saved numerical results remain unchanged.

## Planning notebook and input bundle

The [Colab template](../notebooks/colab/circuit_validation_v1.ipynb) defaults to `EXECUTION_MODE = "plan"`.
It restores a hash-verified archive, prints scope and fit-slot counts, and reads saved status without
installing the environment or checking/allocating a GPU. It never starts a training loop. The input
bundle keeps H2 execution disabled even if the mode variable is changed to `execute`.

Rebuild the handoff into a new local directory without model work:

```powershell
.venv/Scripts/python.exe scripts/prepare_circuit_validation.py preview --out data/cloud_handoffs/NEW_H2_PLANNING_VERSION
```

The command writes `h2_validation_v1_inputs.zip`, its SHA-256 receipt,
`h2_validation_v1_ready.ipynb` with the actual ZIP hash, and `preparation.json`. It rechecks the
frozen G0/config/development carrier, G1 review and recorded P1 decision, then verifies every ZIP
payload after unpacking into a temporary directory. Existing output directories are refused.
Use the ready notebook rather than manually copying a hash into the public template.

Delivery to Drive is a separate action. After delivery, place the ZIP and receipt under
`MyDrive/apexpinn/inputs`, open the ready notebook in Colab and use a CPU runtime for planning.
No L4 allocation is needed to inspect the plan. The notebook does not manage runtimes or avoid
Colab session limits. Its Drive mount reuses an existing mount instead of forcing a reconnect.

Inputs include current Python source, the locked environment, three method/config files, required
acceptance records and one original frozen development parquet carrier. That carrier contains all
development circuits; its filename F1 does not restrict H2 to F1's circuits. No saved model weights,
2025 carrier, private planning documents, credentials or execution seal are packaged. The original
full Gold manifest remains unchanged; other per-fold carriers are not needed by the H2 runner.

Future commands use the existing process wrapper for timestamped plain-text `.log` files plus
process JSON. Checkpoints and logs live together under `MyDrive/apexpinn/h2_runs/RUN_ID/` so an
export preserves both. A stale `running` record is not proof of process liveness or credit usage.
The report mode requires an existing H2 execution; a plan-only session normally has nothing to export.

Notebook code cells were parsed and its structure/defaults checked without executing it locally.
`nbformat` is not installed in the project environment, so the builder follows the existing JSON
notebook format and tests its required fields, unique cell IDs, empty outputs and code syntax.
Actual Colab mounting, archive restoration and report execution remain NOT RUN remotely.

## Inspect the plan locally

```powershell
.venv/Scripts/python.exe scripts/run_circuit_validation.py --plan --fold F1
.venv/Scripts/python.exe scripts/run_circuit_validation.py --plan --fold F1 --model M2
```

Planning prints the selected jobs and conditional fresh-fit count. It does not create an output
directory, load fitted models, estimate normalization or allocate a remote runtime. The proposed
F1 four-model pilot is 110 fit slots; M2 alone is 30. Neither is a GPU-hour or billing estimate.
The CLI requires an explicit mode; an omitted mode cannot accidentally start training.

The default method refuses execution before reaching the runtime/fit boundary. A future handoff
must contain a separately declared method and an exact execution seal binding code, dependencies,
development carrier, frozen config/G0/G1/P1 evidence and deterministic partition. Changing the method
status string alone is insufficient. Sealing and choosing the remote pilot budget are separate from
this implementation step.

## Boundaries implemented

| Component | Responsibility |
| :--- | :--- |
| `data/circuit_partition.py` | Deterministic whole-stint roles; original-lap event gates; fit-only q normalization and exact fit-row provenance |
| `eval/circuit_evaluation.py` | Explicit ID/OOD/inner roles, correct fit-only circuit context, unchanged origin guards and per-origin forecast caches |
| `train/circuit_validation.py` | One model/fold per execution, fixed trial ledger, selection, scale/final fits and source/role-bound completion |
| `train/circuit_baselines.py` | Persist baseline completions and B3 model/optimizer/step/key state |
| `eval/circuit_validation_report.py` | Paired population checks, absolute errors, OOD/ID ratios, linked cluster resampling and immutable review snapshots |
| `scripts/run_circuit_validation.py` | Explicit planning, sealed remote execution or saved-result report collection |

Existing physics fit/checkpoint code is reused. Existing LOCO preparation, model equations,
baseline training functions and frozen numerical source files are not edited. H2 has its own method
and completion schema; the original T13 collector cannot mistake its jobs for original matrix cells.

## Continuation and failure semantics

M1/M2 retain their existing full-state checkpoint implementation. B3 preserves its parameters,
optimizer state, seed key, step and recorded time, with batch/source/role identity. Interrupted
segments before the latest committed checkpoint have Unknown overhead. Completed fits keep their
trial slots and are loaded rather than fitted again. Failed candidates keep their slots and are
excluded from selection without replacement trials. Selection uses only inner h5 RMSE.

**B1 limitation:** the existing LightGBM fit does not expose an exact native mid-fit RNG continuation
contract. Finished native models and their metadata are reusable. An interrupted B1 fit stops with
an explicit recovery error; the runner does not silently start it again from its seed. This boundary
needs an explicit recovery-policy declaration before sealing a remote run. No claim of universal
full-state continuation is made. Real B1 save/load parity and real B3 numerical continuation remain
NOT RUN remotely; local checks replace all model fitting and optimizer updates.

Forecast caches bind role, partition, normalization, data and model identity. The same final ensemble
must score ID and OOD without mutation. The report refuses unequal cross-model keys/targets and
different ensembles across ID/OOD. It retains unavailable ratios and undefined bootstrap replicates.
Bootstrap is explicit and its production collection path requires the remote guard and complete
declared matrix. The tiny local resampling fixtures are arithmetic tests, not confidence intervals
from project data.

## Saved reports

After user-run execution, result collection uses:

```powershell
.venv/Scripts/python.exe scripts/run_circuit_validation.py --report-only --out PATH_TO_IMPORTED_H2_RUN
```

This reads saved forecasts and verifies job payloads. It does not fit or infer. Completed cross-model
folds can be summarized while other jobs remain pending; partial collection cannot decide H2.
Numerical reports and Markdown are saved under `reviews/<content-hash>/`; `latest_review.json`
identifies the latest verified snapshot. Older partial or bootstrapped reviews are preserved.
RMSE/MAE, role counts, ratios, comparison labels and any computed intervals remain inspectable.

The production `--bootstrap` option belongs to the user-launched remote runtime. No real-data
resampling or model run is authorized by rebuilding a report or reading this guide.

## Local no-fit checks

```powershell
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/test_circuit_validation.py
```

These tests cover split determinism/isolation, fit-only statistics, original event-gate denominators,
known/unseen context, future-label invariance, cache reuse/identity, trial-slot accounting, unchanged
ID/OOD ensemble identity, mocked checkpoint continuation, report versioning and linked resampling.
They do not execute real M1/M2/B1/B3 fits or optimizer updates. Full pytest, real model parity,
remote execution, G2 and P2 remain separate checks or decisions.
