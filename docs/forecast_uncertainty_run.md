# Run saved F1 uncertainty on Kaggle CPU

The declared run is complete. See the [verified results and continuation record](forecast_uncertainty_review.md).
The instructions below document its execution and recovery workflow.

Use the [separate declaration](forecast_uncertainty_v1.md). This notebook resamples saved forecast
errors only. It never loads a model or starts training. Select accelerator **None** to avoid
allocating a GPU for CPU arithmetic; closing the browser is not an export/backup strategy.

## Preparation and preflight

The local preparation CLI performs only file checks and original point-metric replay:

```powershell
.venv/Scripts/python.exe scripts/forecast_uncertainty.py prepare --root . --out data/cloud_handoffs/h2_f1_uncertainty_v1_20261118
```

Upload/attach the prepared ZIP as a private Kaggle dataset and import the ready notebook.
Both an intact ZIP and Kaggle's extracted input layout are verified against independent hashes.
Enable Internet. The setup creates a Python 3.12 environment with only pinned NumPy, without
installing JAX/CUDA or the full training project. Project code is imported from the sealed source.
Account/network restrictions are not fixed by changing dependency versions.

Leave `PHASE='preflight'`, `ALLOW_FULL=False`, and resume fields empty. Run the notebook yourself.
Preflight computes the first 100 of 2,000 draws, checkpoints every 50 and reports PREFLIGHT_COMPLETE
without producing preliminary intervals. Its declared 120-second cap includes worker loading,
input validation and computation after environment setup; it is not a predicted duration.

## Continue full in the same session

After inspecting/exporting preflight, set `PHASE='full'`, `ALLOW_FULL=True`, rerun the settings
cell, then the run cell. Keep OUTPUT unchanged. Setup cells and data uploads need not be repeated.
Full continues from the saved RNG stream and targets exactly 2,000 completed draws, including
the preflight's 100. Its worker cap is 600 seconds, not a measured runtime promise.

Report and ZIP/receipt/summary export are automatic. Execution COMPLETE means all requested
replicates ran; inspect `interval_status` too. INCOMPLETE_REPLICATES means at least one comparison
has undefined draws and no CI under the fixed policy. Do not repair this by dropping/redrawing
replicates or changing settings under the same identity.

## Logs, export and resume

`progress.json` reports the committed count and undefined counts by comparison. The sibling
`*_logs` folder holds immutable per-attempt process status/stdout/stderr. A heartbeat indicates
controller liveness only. Timeouts/interruptions preserve committed RNG/sample checkpoints;
available partial output is exported. Lost uncommitted work is not counted as resumed compute.

Verify the saved notebook version's Outputs and download the result ZIP, `.zip.receipt.json`
and `.summary.json` from `exports/` before replacing a session. Preserve the exact input carrier too.
In a new session, attach the prior notebook's intact result ZIP as an Input, put its path in
`RESUME_ARCHIVE` and its summary SHA-256 in `RESUME_SHA256`. Restore requires a new output directory
and the same sealed analysis binding; it never merges sessions or overwrites old research records.

Use `PHASE='report'` to rebuild Markdown from numerical receipts without sampling, or `export`
to package saved results without rendering. Numerical completion survives a renderer failure,
with its traceback retained separately. Completed analysis needs no manual report/export rerun.

Return the final three export files for independent verification. This scoped F1 result does
not close full H2/G2/P2 or authorize any M1/M2 retraining, predictor freezing or temporal holdout.
