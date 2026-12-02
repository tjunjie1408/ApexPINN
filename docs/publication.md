# Source, dataset and model publication

This is the intended release structure. No GitHub push or Hugging Face upload is performed by this
preparation. A published artifact is evidence of a release, not proof that unfinished research stages passed.

## GitHub: source and readable evidence

Keep reusable package code, CLI scripts, configurations, thin notebooks, tests
and selected generated reports/figures. Keep the README's status and limitations aligned with the
released evidence. Existing tracked scientific records stay intact; do not rewrite their history to
make the tree look smaller.

Large data/checkpoints, credentials, Terraform state, local instructions, MCP receipts, downloaded tools
and one-off verification scripts are excluded from the source release. Local exclusions and shared
ignore rules serve different purposes; do not force-add private files.

Some historical cloud input archives contain local agent instructions. Do not upload entire workstation
folders or reuse those archives as public datasets. Build a separate publication package from explicit
data/model allowlists. Preserve historical archives locally for compatible preparation and recovery.

## Hugging Face: dataset release

Use a dataset repository for the selected, versioned synthetic and derived-evaluation release. Under the
settled project release policy (`configs/release_manifest_v1.yaml`), raw or row-level Formula 1 timing
and telemetry data (`bronze`, `silver`, `gold_*`, and temporal holdout lap tables) are never pushed to
any remote repository (neither public nor private, on GitHub or Hugging Face). Upstream data-access
libraries such as FastF1 carry an MIT software license for code only; users who want raw lap and telemetry
feeds regenerate them locally via FastF1 from their own environment.

Publish only:
1. Self-generated synthetic benchmarks (`S1` records, truth metadata, and profile-likelihood tables);
2. Aggregate evaluation artifacts (`ForecastRecord` metrics, paired bootstrap summaries, `H4` rank-stability
   and simulator strategy summaries);
3. Deterministic hash manifests (`manifest.json` SHA-256 digests) paired with exact FastF1 local-rebuild
   instructions so independent users verify identical derived hashes.

Repository code, synthetic/derived dataset artifacts, and released model weights are licensed under the
**MIT** license (`LICENSE`, `CITATION.cff`).

See [dataset cards](https://huggingface.co/docs/hub/datasets-cards) and
[Hub license metadata](https://huggingface.co/docs/hub/repositories-licenses).

## Hugging Face: model release

Use a model repository for explicitly named research checkpoints and a model card. Label each model's
fold, phi, variant, ensemble member, training/calibration populations and completed evaluation scope.
Retain negative findings and calibration limitations. Do not describe a selected fold model as the
final frozen deployment predictor while T14 remains unimplemented.

An Equinox `.eqx` file requires the matching model template and static configuration to load. Include
the compatible package revision, locked environment, method/config, normalization metadata, learned
noise/calibration information and hashes for the selected weights. Preserve the associated declaration,
job record, evaluation and diagnostics as release evidence. Full optimizer checkpoints may be kept in
a separately labeled resume archive. Renaming an `.eqx` file does not create a Transformers model.

See [model cards](https://huggingface.co/docs/hub/model-cards). Public dataset/model repository names,
licenses, visibility and release scope remain user choices. No placeholder URL is a published artifact.

## Evidence needed for a showcase

Tie the GitHub revision, data revision, model files and reported metrics together with hashes and stable
release identifiers. Verify a fresh download and the documented model-load/prediction path using the
supported remote environment. Keep release verification separate from training and scientific gates.

Before describing the full pit-strategy project as complete, finish the remaining evaluation decisions,
predictor freeze, simulator/benchmarks and holdout stages documented in [project status](status.md).
Until then, the accurate portfolio scope is the completed forecasting pipeline and its recorded evidence.
