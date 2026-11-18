# Run the saved-model F3 anchor calibration

Status: **user-run F3/h5 replay and calibration complete and verified, 2026-11-15**.
Read the unchanged [method declaration](anchor_calibration_f3_v1.md) first.

Use [the Colab notebook](../notebooks/colab/anchor_calibration_f3_v1.ipynb).
Inputs were uploaded at the user's request and execution was user-launched on hosted Colab.
The verified result is recorded in the [project status](status.md) and local completion import.
The commands below retain the launch/resume lineage; they are not a pending request to rerun it.
No further remote phase is started by recording or reviewing the completed result.

## What runs

The notebook defaults to `EXECUTION_MODE = 'preflight'`. On a user-selected hosted L4 it restores
the original five clean F3 models and checks eight deterministic h5 origins from F5 and eight
from F3. It compares all component means/scales and mixture moments against the original
mean-all forecasts within 1e-8 seconds. No correction or outer-test score is calculated in preflight.
It saves timings, per-origin audit caches and `preflight.json` to Drive.

Only after that proof passes, explicitly change the mode to `run`. The runner completes the
reserved F5 origins, estimates one scale and saves its hash-bound recipe before scoring F3.
It reuses preflight caches. There are zero neural training fits and zero optimizer updates.
This pilot does estimate one scalar on reserved calibration data; it is not purely inference.
The full input population is 2,817 F5 and 2,202 F3 h5 references, observed in the sealed inventory
under `data/method_declarations/anchor_calibration_f3_v1_20261115/artifact_inventory.json`.
No all-six-fold calibration or Monaco correction is established by this F3 experiment.

## Files and persistent logs

The default Drive path is `MyDrive/apexpinn/anchor_calibration_runs/anchor_calibration_f3_v1_01/`.
Its `run/` directory contains the run declaration, `origins/`, `progress.json`, `preflight.json`,
the frozen `calibrator.json`, forecasts, numerical evaluation, report and completion receipt.
`process_logs/` contains each attempt's merged stdout/stderr text and timestamped process JSON.
New origin completions print their role, progress and wall time to that durable log and Colab.
Failure records preserve the exception text separately; the process log contains its traceback.
Notebook saving is separate from the Drive mount and the runtime's filesystem.

After preflight, inspect its per-role origin times and the process elapsed time. Initial model
restoration/JAX compilation and differing history lengths make simple linear scaling uncertain.
Do not present zero training fits as zero GPU time. The notebook does not spend another phase's
credits automatically. Keep the same inputs and RUN_ID to reuse compatible caches.

For a cooperative continuation set `MAX_NEW_ORIGINS` to a positive number while mode is `run`.
This limits newly inferred origins per invocation, not the scientific population. `None` requests
all remaining origins. An interruption can lose the in-flight origin, but completed hash-bound
origins and a committed scale recipe are reused. A changed source/method/runtime identity is
rejected; do not delete declarations or rename a new fit as a resume.

## Separate preparation and remote commands

The archive-only `prepare` command accepts the original clean-pilot and project-input ZIPs plus
their receipts, and the sealed declaration directory. It copies only the required model payloads,
original role forecasts, Gold carrier, public configuration, source and method provenance.
Private planning documents, credentials, tuning checkpoints and the old fitted calibrator are
excluded. It verifies the complete source archives before preparing the smaller handoff.

On the restored remote workspace, the notebook invokes:

```bash
.venv/bin/python scripts/run_anchor_calibration.py plan
.venv/bin/python scripts/run_anchor_calibration.py preflight --out /path/on/Drive/run
# Only when the user selects the next phase:
.venv/bin/python scripts/run_anchor_calibration.py run --out /path/on/Drive/run
```

All inference modes enforce hosted Colab L4, Python 3.12 and float64. Parent numerical source,
package versions, normalization, unique reference endpoints and circuit roles must match.
The old training CLI and `run_clean` are never invoked. The clean-pilot adapter loads the actual
five `members/member_i/model.eqx` files, not a T13 `job.json` or randomly initialized substitute.

## Export and report repair

The final notebook cell packs `run/` and `process_logs/` into a uniquely named Drive export ZIP,
prints its SHA-256 and points to its receipt. It also works after a partial run or failed attempt.
Export before ending a runtime. Import verification and scientific review remain separate steps.

If numerical evaluation succeeded but presentation failed, use mode `report` to rebuild the Markdown
and completion receipt from saved scores. This mode requires no GPU or model loading:

```bash
python scripts/run_anchor_calibration.py report --out /path/to/imported/run
```

It validates saved source hashes and never recalibrates or repeats inference. A changed existing
report is rejected. The notebook exports again after successful repair. Completion of this pilot
does not close the remaining T13 matrix, G2/P2, predictor freeze, simulator or temporal holdout.
