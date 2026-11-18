# Reviewing the completed F1 pilot

The user-returned Kaggle M1 export was imported on 2026-11-17. Its completed-job evidence
is separate from the Colab B1/B3 lineage and from the original T13 collection.
The local generated review is `data/reviews/h2_f1_pilot_20261117_v1/review.md` with
`review.json`, a hash receipt and `saved_m1_diagnostic.json`. Artifacts remain private/local
until separately authorized publication. No hypothesis acceptance or P2 decision is implied.

The reusable saved-artifact command is:

```powershell
.venv/Scripts/python.exe scripts/review_circuit_pilot.py `
  --archive data/kaggle_imports/h2_m1_f1_20261117_1be3a7c5fb91/h2_m1_1be3a7c5fb91.zip `
  --receipt data/kaggle_imports/h2_m1_f1_20261117_1be3a7c5fb91/h2_m1_1be3a7c5fb91.zip.receipt.json `
  --summary data/kaggle_imports/h2_m1_f1_20261117_1be3a7c5fb91/h2_m1_1be3a7c5fb91.summary.json `
  --colab-evidence data/colab_imports/h2_f1_evidence_20261117 `
  --parent-input data/cloud_handoffs/h2_f1_pilot_v1_20261115/h2_f1_pilot_v1_inputs.zip `
  --out data/reviews/NEW_H2_F1_REVIEW
```

It verifies the complete M1 ZIP/receipt/summary and job file hashes, source snapshots, distinct
final members and parent partition. Across the two platforms it checks numerical dependencies,
data/config/prerequisite identities, final training populations and normalization, and the exact
paired forecast keys/targets. The changed runtime-declaration code is kept visible; shared
numerical H2 fit/job functions are checked by AST against the archived Colab source.

The Colab evidence directory contains fetched declaration/job/forecast records. Its forecast
hashes match the saved job receipts. This does **not** independently verify every baseline weight,
checkpoint generation or audit file; those remain in the original Drive run and need a separate
full archive import. Do not convert this narrower comparison into a complete baseline backup claim.

## Subsequent baseline checkpoint audit

The separate 2026-11-17 addendum is in
`data/reviews/h2_baseline_checkpoint_audit_20261117_v1/review.md` with its JSON and hash receipt.
It preserves the original scientific scores rather than rewriting the initial review.
Observed source: the addendum's baseline audit records. The complete B1 archive verifies all saved
models and job payloads. B3's core archive verifies all models, optimizer/RNG generations,
checkpoint pointers, fit/trial records and final forecast/audit files. B3 per-origin forecast
caches remain on the original Drive run and are excluded from that independent core backup.
Neither audit deserializes a model or establishes a new numerical resume/replay oracle.

The reusable byte-audit command supports an existing full result archive or a downloaded job
directory. For the separately scoped B3 core archive, explicitly use `--core-only`:

```powershell
.venv/Scripts/python.exe scripts/audit_baseline_checkpoints.py `
  --archive data/cloud_handoffs/h2_b3_core_backup_20261117/h2_b3_f1_core_20261117.zip `
  --receipt data/cloud_handoffs/h2_b3_core_backup_20261117/h2_b3_f1_core_20261117.zip.receipt.json `
  --expected-job data/colab_imports/h2_f1_evidence_20261117/B3_job.json `
  --core-only --out data/reviews/NEW_B3_CHECKPOINT_AUDIT.json
```

The ordinary full-archive mode rejects missing caches; it must not be used to label the core
archive complete. The existing B1 full ZIP is retained in
`data/colab_imports/h2_b1_completion_20261117/` and on Drive. The B3 core ZIP, receipt and
scope-bearing summary are backed up privately with SHA-256 download verification.

The generated report retains ID/OOD absolute errors beside their ratio. A poor ID denominator
can make the OOD/ID ratio look favorable even when both sets have much larger absolute errors.
The saved M1 diagnostic also inspects event bias and last logged pre-update data losses.
Initialization-scaled objectives are not interchangeable with physical lap-time RMSE.
These observations describe the failure; they do not establish its cause or authorize a new fit.

The next diagnostic is now [declared separately](checkpoint_diagnostics_v1.md). It reuses the frozen M1
checkpoints for training-offset/shape decomposition, saved loss-scale interpretation and a small
fixed forecast replay. It has no new neural fits or optimizer updates. Its [runner and thin Kaggle
notebook](checkpoint_diagnostics_run.md) now have a verified [full frozen diagnostic](checkpoint_diagnostics_review.md).
Both offset and residual shape contributions remain; no training remedy is established. Preserve the negative result.
Production bootstrap intervals remain NOT RUN, full H2/G2 remain open, and P2 belongs to the user.
The separate [saved-forecast CPU notebook](forecast_uncertainty_run.md) is prepared for that uncertainty
step; it preserves the mixed-platform identities and runs no models.
Do not freeze a predictor or start the simulator merely because this pilot's training completed.
