# Quality-anchor extension v2 execution guide

Status: **PREPARED FOR USER-LAUNCHED PREFLIGHT; NOT RUN**.

The [v2 declaration](quality_anchor_extension_v2.md) permits only the user-approved F4/C5
B0 h3/h5 restoration check. The [v1 declaration](quality_anchor_extension_v1.md) and blocked v1
bundle are preserved. All other groups keep h3/h10 checks. Original models and pilot results stay
unchanged. Source availability is checked locally; numerical restoration and replay remain unverified.

## Prepared route

Use `notebooks/colab/quality_anchor_extension_v2.ipynb` with the matching
`quality_anchor_extension_v2_inputs.zip` and `.zip.receipt.json`. The input hash in the notebook
must match that receipt. The canonical notebook is unexecuted and leaves that hash blank.

The CLI selects the version explicitly before its subcommand:

```powershell
.venv/Scripts/python.exe scripts/run_quality_anchor_extension.py --method-version v2 prepare `
  --sources data/reviews/m2_mid_sixfold_20261112_final_v1/sources_manifest.json `
  --review data/reviews/m2_mid_sixfold_20261112_final_v1/review.json `
  --out data/cloud_handoffs/quality_anchor_extension_v2_20261113/quality_anchor_extension_v2_inputs.zip
.venv/Scripts/python.exe scripts/run_quality_anchor_extension.py --method-version v2 plan
```

Preparation reads archives, verifies bytes, applies archived normalization and checks population
keys. It never deserializes a real model, fits, estimates new parameters or performs model inference.
The source bundle contains the new declaration and its sealed v1 ancestry, all original member
payloads, frozen forecasts and the original Gold carrier/transforms. Private planning documents,
credentials and optimizer files are excluded. Complete original checkpoints stay in their archives.

## Hosted launch and resume

Use hosted Colab L4, Python 3.12 and float64 with the frozen numerical package versions.
The notebook defaults to `EXECUTION_MODE = 'preflight'`. This phase uses the full origin list with
the eight declared controls first and stops after those controls. It does not produce alternative
scores. Inspect `run/preflight.json`, `run/progress.json` and timestamped `process_logs`.

Only after reviewing a passed preflight, explicitly change `EXECUTION_MODE = 'run'` and rerun the
launch cell. Keep the same v2 archive, SHA-256 and RUN_ID. Compatible cached origins are verified
and reused. `MAX_NEW_ORIGINS` is a cooperative segment budget; `None` continues all remaining
origins. It never changes the scoring population. Do not reuse a v1 output folder for v2 or run
two writers against the same folder.

The F4/C5 inversion uses the sealed h1 origin. Both fixed h3/h5 checks use another origin but
share its history. They are cross-horizon consistency checks, not independent statistical samples.
The runner checks these exact keys and contexts. Missing evidence or replay mismatch stops execution;
there is no fallback fit, automatic replacement key, compound exclusion or tolerance adjustment.
Every original paired control must replay within 1e-8 seconds before alternative scoring starts.

Each completed paired origin is written atomically to Drive. Runtime replacement requires setup
again, followed by the same inputs/output identity. An interrupted uncommitted origin may repeat;
its discarded time is Unknown. The export cell packages partial or complete results plus logs in
a new ZIP with a receipt. Save both. Inspect completion artifacts rather than the notebook timer.
`report` rebuilds presentation from a completed numerical evaluation without inference or bootstrap.

Runtime and credit usage are unmeasured. No fits or optimizer updates are part of this experiment.
After an independently verified complete export, stop/delete hosted compute to stop credit use.
G2/P2, the simulator and temporal-holdout/C6 decisions remain open. Upload and launch are separate
actions; preparing this route does not authorize either.
