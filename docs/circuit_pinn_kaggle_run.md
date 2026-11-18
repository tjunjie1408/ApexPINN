# H2 M1/F1: separate Kaggle execution

Completion checkpoint, 2026-11-17: the user-returned M1 export has verified completed-job,
model/checkpoint and source evidence. Use the [saved-result review](circuit_validation_pilot_review.md)
for the current comparison and its limits. Keep this notebook and input for lineage; do not
rerun the completed fit as setup. Full H2/G2/P2 remain open.

The user requested Kaggle on 2026-11-16 after Colab credits ran low. This handoff runs only
the remaining M1/F1/mid job. It does not fit B1 or B3 again, import their checkpoints into
a new identity, or claim exact L4-to-T4 continuation. Their Colab results stay on Drive.
The parent Colab method and sealed ZIP remain unchanged. H2/G2/P2 are still open.

## Declared platform change

`configs/h2_m1_f1_kaggle_v1.yaml` retains the parent mathematical protocol, exact partition,
data, seeds, parameter candidates, normalization rules, twenty trial slots, five scale fits,
five final members, horizons and checkpoints. Its separately sealed platform execution is
`apexpinn.h2_m1_f1_kaggle/v1`, on Python 3.12, float64 and one visible T4. When two T4s are
provided, only device 0 is visible. This is a new M1 execution, not a resumed Colab fit.
Cross-device numerical identity and real Kaggle continuation remain unverified until run.

## Prepare and upload manually

```powershell
.venv/Scripts/python.exe scripts/circuit_validation_kaggle.py prepare --out data/cloud_handoffs/NEW_H2_KAGGLE_VERSION
```

Import the ready `.ipynb` into Kaggle. Add the matching ZIP and receipt as a **private** input.
Use the patched bootstrap notebook when Kaggle expands the ZIP automatically. It accepts either
the intact ZIP (checking its pinned hash) or the extracted layout (checking the pinned original
manifest and every payload hash before importing input code). Duplicate matching inputs are
rejected with paths; a missing dataset is reported separately. Existing verified inputs and
execution seals remain unchanged. Enable Internet for locked dependency download.
If Internet or phone verification is unavailable, setup cannot proceed; no offline dependency
bundle is claimed. Use a T4 GPU session. Do not choose TPU or change float64 to save memory.

The notebook defaults to `preflight`, which checks platform/seal and starts no fits. Select
`trial_preflight` next for one pending slot already inside the twenty-trial budget, then
`execute` for the remaining M1 work. The six-hour segment is a cooperative target, not a
hard wall-clock guarantee. Forecast safe points and optimizer checkpoints can pause with exit75.
An individual compilation or file operation can exceed the target. It is not an eight-hour
completion estimate. Keep the ready input identity, Python environment and T4 policy unchanged.

Use **Save Version -> Save & Run All** after choosing the intended mode and resume inputs.
This starts a separate background session, not the current interactive session. Kaggle's
[notebook documentation](https://www.kaggle.com/docs/notebooks) currently describes a twelve-hour
GPU session cap and twenty-GB output allowance. Current account quotas are not established here.

## Preserve each segment

Work runs under `/kaggle/working/h2_m1_f1_kaggle_v1_run01/`. Dependencies and restored input
code live under `/tmp`, outside the published output. Plaintext logs, full optimizer/model/RNG
checkpoints, trial ledgers, source snapshots and forecast caches are saved under the run folder.
After a command finishes or pauses, export runs on the Kaggle filesystem. It prints file counts
and produces ZIP, `.zip.receipt.json` and `.summary.json` under `/kaggle/working/exports/`.
The summary contains the resume SHA-256. An archive without its completed receipt is partial.
Export failure preserves raw run state; use `export_only` to retry without fitting.

Wait for the version output to publish. Download all three export files, verify the SHA-256,
and attach that exact ZIP as a private input for the next session. Enter its exact `/kaggle/input/`
path in `RESUME_ARCHIVE` and the summary hash in `RESUME_SHA256`. Never type a guessed hash.
Restore is allowed only into a new session. To continue an already-restored live session, clear
both resume fields; its existing identity is still verified. Do not clear state, change RUN_ID,
or launch a second writer. Closing a notebook tab alone does not preserve interactive outputs.

The snapshot exporter uses an existing compatible bundle schema, one-pass hashing, uncompressed
ZIP output and visible progress. It refuses empty/over-eight-GiB state, private documents,
symlinks, changed source files and output inside its input tree. Raw state and ZIP together
may approach sixteen GiB. A successful segment wrapper is not model completion: inspect
`run/jobs/M1_F1_mid/job.json` and its payload hashes after import.

## Existing B3 export delay

Observed Drive files on 2026-11-16 show B3 progress `JOB_COMPLETE`, twenty completed trials and
five final fits; its process receipt records exit0 at 09:10:46 UTC (17:10:46 Singapore).
The later export is separate from fitting. Its exact live bottleneck is not established.
The older exporter repeatedly checks case-folded filenames and reads files for hashes before
reading them again into a compressed ZIP on Drive. These are plausible costs, not a measured
root cause of the reported delay. Interrupting only export preserves saved run files; the
interrupted ZIP may be incomplete and must not be treated as a verified backup.

The user reports interrupting export and closing the website. This does not establish GPU-session
termination. Terminate the Colab session through Manage sessions to stop idle resource use.
Full B1/B3 payload integrity verification/import is pending; do not replace their Drive folder.
