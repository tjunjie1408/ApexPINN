# H2 F1 pilot v1: declared scope and execution

Declared 2026-11-15 after the user's explicit pilot/recovery choices, before any H2 model fitting.
Execution identity: `apexpinn.h2_f1_pilot/v1`. Parent mathematical protocol:
`apexpinn.h2_validation/v1`. The broader [proposal](circuit_validation_design_v1.md), its configuration
and the earlier planning-only ZIP remain unchanged. This is an engineering pilot after prior
development results were reviewed, not a newly blinded confirmation of the original hypothesis.

## Locked pilot boundary

Observed source: `configs/h2_f1_pilot_v1.yaml` and the user's recorded answers in local RECORD.md.

| Setting | Declared value |
| :--- | :--- |
| Outer fold | F1 only |
| Models | M1, B1, B3; M2 excluded |
| Trend correction | Mid phi, 0.06 s per race lap |
| Ensemble size / tuning budget | Five members / exactly twenty trial slots per model |
| Prediction horizons | 1, 3, 5, 10 laps; h5 primary |
| Reservation | Original event/compound whole-stint SHA-256 split, seed 0, floor(n/5) |
| Inner holdout | F2 circuits, excluding reserved ID stints; training excludes F1/F2 |
| Original T13 / G2 / P2 | Not completed or accepted by this pilot |

The original target, scoring/traffic gates, context, anchor, candidate grids, step budgets, seeds and
physical equations are retained. `configs/t13_cloud_v1.yaml` is bound by its existing SHA-256.
No existing S1/G0/G1/model result, threshold or prior is changed. The full all-fold H2 comparison
and original T13 matrix remain open even if this pilot completes.

Inferred budget from existing fit accounting:

| Job | Tuning fits | Fixed inner scale fits | Final members | Total slots |
| :--- | ---: | ---: | ---: | ---: |
| M1/F1/mid | 20 | 5 | 5 | 30 |
| B1/F1/mid | 20 | 0 | 5 | 25 |
| B3/F1/mid | 20 | 0 | 5 | 25 |
| Pilot | 60 | 5 | 15 | 80 |

These are model-fit slots, not GPU hours or a credit forecast. Failed attempts retain their slots;
completed fits are reused. Other folds/models are rejected before the runtime boundary. Preparation
does not launch a runtime, fit a model or upload files.

## Approved B1 interruption policy

Stop and preserve an interrupted B1 fit. Require separate, explicitly recorded recovery before any
retry. Do not silently rerun from its seed or call that checkpoint continuation. Completed native
B1 models remain reusable. The runner verifies native save/load state within the same budgeted
fit. A mismatch stops the job and retains its evidence.

B3 checkpoints retain model parameters, optimizer state, key, step and source/data/role identity.
On committing a checkpoint the runner loads its leaves back, checks their numerical digest and
continues from the restored leaves. This adds serialization checks, not optimizer updates or extra
fits. The check is persistence roundtrip, not an independently executed full-training restart oracle.
It is only real-data evidence once the corresponding user-run receipt exists.

## Sealed input handoff

Prepare a new versioned output locally with:

```powershell
.venv/Scripts/python.exe scripts/prepare_circuit_validation.py pilot --out data/cloud_handoffs/NEW_H2_F1_PILOT_VERSION
```

The package includes the declared method, exact metadata partition, an execution seal and required
code/development/prerequisite inputs. The seal binds approved scope, raw method/config/Gold bytes,
P1/S1/G0/G1 evidence, dependencies and Python source. Verification rejects changed data, source,
scope or policy. Private planning documents, credentials, model weights and 2025 observations are
excluded. The earlier planning ZIP is not overwritten.

The local `declaration/` copies retain `method.yaml`, `execution_seal.json`, `partition.json` and their
receipt. The ready notebook pins the final ZIP SHA-256; use it with the matching ZIP/receipt after
separately authorized delivery. Changing source or inputs requires a new handoff/run identity.

## User-launched Colab phases

The [pilot template](../notebooks/colab/circuit_validation_pilot_v1.ipynb) defaults to `preflight` and selects B1.
This is an operational first check of native persistence, not a change in the scientific model order
or an automatic launch. The same RUN_ID is used for all three model jobs; the output is separate
from all original and exploratory runs. Use hosted Colab L4, Python 3.12 and float64. The agent does
not allocate or control the runtime.

1. **preflight:** checks GPU/runtime, seal, accepted inputs and partition metadata. Starts zero fits,
   estimates no normalization and writes a persistent preflight receipt. This is the default when
   the user runs all cells. It does not establish baseline training or persistence parity.
2. **trial_preflight:** processes at most one pending tuning slot for the selected model. Its fit
   and inner evaluation belong to the existing twenty-slot ledger. It never starts final fits, even
   if all tuning slots are already complete. An interrupted compatible slot resumes its own state;
   B1 instead stops under the policy above. Export and review timing before a longer invocation.
3. **execute:** runs the remaining declared work for exactly one selected model/fold, reusing
   compatible completed trials, fits and forecasts. Select B1, B3 or M1 explicitly; there is no
   notebook loop that launches all eighty slots. Other models/folds are disallowed.
4. **report:** reads saved job evidence without fitting or inference. It can show a partial pilot.
   Collection completeness over three pilot jobs does not establish full H2 or G2 acceptance.

Runtime hours and current credits are Unknown until measured on the selected hosted runtime.
Trial telemetry records wall time and fit status; uncheckpointed interruption overhead stays Unknown.
Do not extrapolate the earlier inference-only calibration timing to this training budget.

## Logs, checkpoints and return path

The notebook uses `MyDrive/apexpinn/h2_runs/h2_f1_pilot_v1_run01/`, with `run/` for declarations,
trial ledgers, checkpoints, forecasts and reports, and `logs/` for timestamped plaintext process logs
and exit JSON. Progress updates are written after every completed/failed tuning slot and each final
member. Saved timestamps and steps are evidence; a stale process record is not a liveness probe.

The final cell exports that entire study folder into a new ZIP under `MyDrive/apexpinn/exports`.
Return the ZIP, its receipt and SHA-256 for verification/import. Do not replace an active session
before verifying its checkpoint export. Closing a browser does not establish that compute stopped.

Current preparation is local only. No local notebook, optimizer, model fit/inference, real-data
bootstrap or remote parity check has been run by the agent. Local validation uses fabricated data
and mocked fitting, device and persistence boundaries. User launches, successful execution, result
import and scientific acceptance remain distinct events.
