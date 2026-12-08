# Source, dataset and model publication

This is the intended release structure. Source code is synchronized on GitHub (`main`), while Zenodo
dual-DOI archiving (linking the GitHub code Release DOI with the preprint PDF DOI) and Hugging Face
dataset/model uploads remain separate user-authorized actions. A published artifact is evidence of a
release, not proof that unfinished research stages passed.

## Three-Layer Decoupling Contract (Scientific, Mapping, and Implementation)

ApexPINN strictly decouples manuscript expression from repository engineering so internal project milestones and directory refactors never distort academic terminology:

- **Scientific Layer (`paper/`):** expresses research hypotheses, physical ODE/PINN equations, baselines (`B0`-`B3`), circuit-grouped folds (`F1`-`F6`), experimental arms (`M1`, `M2`, `M2 (3-start)`, `hierarchical M2`, `M2-unit`, `M2-scaled`, `B0-unit`, `B0-scaled`), results, and limitations in clean domain terminology free of internal task codes (`G0`/`G1`, `O6`/`O8`, `P1`/`P2`, `L1`/`L2`, `S1a`-`S1d`, `S5a`/`S5b`, `T13`-`T18`, `H2`/`H4`, `R2`, `Route A`, `Stage 1/2`).
- **Mapping Layer (`docs/publication.md` and SHA-256 manifests):** serves as the explicit contract linking manuscript concepts and arm names (`Scientific Layer`) to frozen code paths, configs, artifact digests, and reproduction commands (`Implementation Layer`).
- **Implementation Layer (`src/`, `configs/`, `experiments/`, `data/`, `scripts/`):** preserves frozen code, immutable checkpoints, SHA-256 manifests, and saved evaluation JSONs untouched. Code architecture refactors only update this Mapping Layer without altering manuscript definitions.

### Model and Experimental Arm Mapping

| Manuscript Name | Repository Identifier | Physical Mechanism & Primary Code / Artifact Location |
| :--- | :--- | :--- |
| `M1` | `M1` | Collocation PINN with unconstrained per-compound rates (`src/apexpinn/models/pinn.py`) |
| `M2` (synthetic / 6-fold / 30-member) | `M2`, `M2_v1` | Adaptive Diffrax mechanistic ODE; 6-fold `phi_mid` checkpoints form the 30-member frozen ensemble (`src/apexpinn/models/ode_model.py`, `data/reviews/m2_mid_sixfold_20261112_final_v1/review.json`) |
| `M2` (3-start) | `M2v2` | Identical Diffrax ODE re-run with 3 random initializations per seed on synthetic recovery (`src/apexpinn/train/identifiability_study.py`) |
| `hierarchical M2` (`Hier. M2`) | `m2_route_a/v1` | Monotone hierarchical ODE with ordered wear `rho_C1 < ... < rho_C5`, shared compound offsets `delta_b_c`, centered stint offsets, and learned circuit severity `alpha_j` (`src/apexpinn/models/ode_route_a.py`, `src/apexpinn/physics/monotone_residuals.py`) |
| `M2-unit` | `R2_unit` | Frozen 30-member `M2` ensemble with unit circuit severity `alpha_j = 1.0`: raw anchored shapes in rolling forecasts (`alpha_j = 1.0`, no PAVA/offsets) and empirical-offset + PAVA tables in pit-strategy simulation (`src/apexpinn/models/r2_freeze.py`, `src/apexpinn/eval/holdout_2025.py`) |
| `M2-scaled` | `R2_h2` | Frozen 30-member `M2` ensemble with degradation curves scaled by prior-season empirical circuit slope ratio `alpha_j` (`src/apexpinn/models/r2_freeze.py`, `src/apexpinn/sim/calibration.py`, `src/apexpinn/eval/holdout_2025.py`) |
| `B0`-`B3` | `B0`-`B3` | Linear compound baseline (`B0`), LightGBM (`B1`), discrete Kalman (`B2`), capacity-matched MLP (`B3`) (`src/apexpinn/models/baselines.py`) |
| `B0-unit` / `B0-scaled` | `B0_unit` / `B0_h2` | Frozen `B0` slope predictions & PAVA strategy tables evaluated at unit severity `alpha_j = 1.0` vs. empirical severity `alpha_j` (`src/apexpinn/eval/holdout_2025.py`, `src/apexpinn/sim/tables.py`) |
| `learned wear-rate scaling` | `H2_wear_learned` | Prior-season `2023->2024` severity scaling entering the ODE wear derivative `dw/dtau` inside `hierarchical M2` (`data/reviews/route_a_stage1b_h2_review_20261127/review.json`) |
| `empirical full-curve scaling` | `H2_fullshape_empirical` | Post-hoc multiplication of the full degradation curve `g(tau)` by clipped empirical slope ratios `alpha_j in [0.4, 2.0]` in `M2-scaled` / `B0-scaled` (`src/apexpinn/sim/calibration.py`, `src/apexpinn/models/r2_freeze.py`) |
| `post-hoc table calibration` | `Route A` (`R2`) | Antisymmetric empirical adjacent-compound pace offsets plus weighted PAVA isotonic projection of `[30, 3, L]` simulator tables (`src/apexpinn/sim/calibration.py`, `src/apexpinn/models/r2_freeze.py`) |

### Historical Milestone, Gate & Artifact Crosswalk

Migrated from the manuscript appendix so internal engineering codes remain documented here without appearing inside scientific prose, captions, or figures:

| Repository Identifier | Manuscript Description | Primary Artifact / Code Location |
| :--- | :--- | :--- |
| `O6` | Frozen synthetic baseline policy | `configs/decisions_v1.yaml`, `experiments/s1/` |
| `O8` | Local-window (+/-10 lap) pit-strategy grid | `src/apexpinn/sim/strategies.py` |
| `G0` | Development data eligibility gate (40 races) | `experiments/g0_development_20261103/acceptance.json` |
| `G1` | 2023-2024 6-fold CV baseline benchmark (`B0`-`B3`) | `experiments/g1_real_20261103/review.json` |
| `H2_wear_learned` | 2023->2024 learned wear-rate severity transfer | `data/reviews/route_a_stage1b_h2_review_20261127/review.json` |
| `H2_fullshape_empirical` | 2025 empirical full-curve severity scaling (`M2-scaled`, `B0-scaled`) | `src/apexpinn/models/r2_freeze.py`, `src/apexpinn/eval/holdout_2025.py` |
| `H4` | Kendall `tau_K` ensemble and pit-shift rank stability | `data/reviews/simulator_route_a_v2_20261123/route_a_eval.json` |
| `L1`, `L2` | Proxy observability boundary; heat-variance limitation | `configs/decisions_v1.yaml` |
| `P1` | Physics engine selection (`M2` over collocation `M1`) | `experiments/pivots.md` |
| `P2` | Pre-holdout predictor selection (retain frozen 30-member `M2`) | `data/reviews/route_a_stage2_pooled_6fold_20261202/review.json` |
| `R2` | Zero-fit frozen 30-member `M2` ensemble (`M2-unit`, `M2-scaled`) | `src/apexpinn/models/r2_freeze.py`, `data/frozen_predictors/r2_m2_v1_route_a_20261202/` |
| `S1a`-`S1d` | Synthetic unit, recovery, profile, misspecification tests | `experiments/s1/` |
| `S5a`, `S5b` | Analytic 1-stop parity check; strategy alignment gate | `src/apexpinn/sim/`, `src/apexpinn/eval/route_a_eval.py` |
| `T13` | Partial historical physics export cells | `configs/t13_cloud_v1.yaml` |
| `T14` | Zero-fit `R2` 30-member predictor freeze (`r2_m2_v1_route_a_20261202`); archived full-development hierarchical `M2` training (`PREPARED_NOT_RUN`) | `src/apexpinn/models/r2_freeze.py`, `src/apexpinn/train/route_a_study.py` |
| `T16` | Hardware JAX vs. NumPy simulator timing benchmark | `data/reviews/benchmark_t16_20261202/benchmark.json`, `data/reviews/benchmark_t16_wsl_gpu_20261203/benchmark.json` |
| `T18` | One-shot 2025 temporal holdout evaluation | `data/reviews/holdout_2025_r2_20261202/review.json` |
| `Route A` | Post-hoc empirical offsets + PAVA table calibration | `src/apexpinn/models/r2_freeze.py`, `data/reviews/simulator_route_a_v2_20261123/route_a_eval.json` |
| `Stage 1` (`F4` pilot) | Fold-`F4` hierarchical `M2` pilot | `data/reviews/route_a_stage1_f4_review_20261125/review.json` |
| `Stage 2` | Six-fold pooled hierarchical `M2` cross-validation review | `data/reviews/route_a_stage2_pooled_6fold_20261202/review.json` |
| `m2_route_a/v1` | Monotone hierarchical `M2` (`Branch 2` in training logs) | `src/apexpinn/models/ode_route_a.py`, `configs/m2_route_a_v1.yaml` |
| Post-hoc audit | Zero-fit CRPS/PIT, Dev `M2` pooled uncertainty, ex-Lusail & flip-cost audit | `data/reviews/paper_posthoc_diagnostics_20261204/diagnostics.json`, `scripts/compute_paper_posthoc_diagnostics.py` |
| Provenance sources | All 12 cryptographic input manifests for paper artifacts | `paper/generated/provenance.json`, `paper/figures/sources.json`, `reports/figures/derived_numbers.json` |

### Figure Stem Mapping

Figure filenames preserve their original on-disk stems under `paper/figures/` so LaTeX inclusions and historical `sources.json` references remain stable while rendered panels and titles use Scientific-Layer names (`M2-unit`, `M2-scaled`, `Hier. M2`, post-hoc table calibration, six-fold CV):

| Disk Stem | Manuscript Figure | Rendered Scope |
| :--- | :--- | :--- |
| `fig_overview_pipeline` | Figure 1 | Mechanism, holdout `M2-unit` vs. `B0-unit`, calibration ablation, `M2-scaled` rank stability |
| `fig1_s1_identifiability` | Figure 2 | Synthetic parameter recovery (`M1`, `M2`, `M2` 3-start) and 6-fold CV baseline horizons |
| `fig2_strategy_route_a` | Figure 3 | Development post-hoc table calibration (`HARD` usage, ensemble/pit rank stability) |
| `fig3_stage2_loco_pooled` | Figure 4 | Six-fold CV hierarchical `M2` fold/pooled `H=5` reductions and raw strategy trade-offs |
| `fig4_route_a_factorial` | Figure 5 | Development global search ablation factorial (offsets vs. PAVA projection) |

### Zero-Fit Manuscript Regeneration Commands

```bash
uv run python scripts/compute_paper_posthoc_diagnostics.py
uv run python scripts/export_paper_artifacts.py
uv run python scripts/make_paper_figures.py
uv run python scripts/pack_paper_summaries.py
uv run python scripts/build_paper.py
uv run pytest -v tests/test_paper_pipeline.py tests/test_simulator.py tests/test_r2_freeze_and_c6.py tests/test_holdout_2025.py tests/test_route_a_eval.py tests/test_route_a_calibration.py tests/test_frozen.py tests/test_global_strategies.py tests/test_benchmark.py tests/test_pit_loss.py tests/test_contracts.py
```

### Zenodo Companion Aggregate Summary Bundle (`v1.0.0`)

Because GitHub (`github_code`) intentionally excludes untracked local review directories (`experiments/g0_*`, `experiments/g1_*`, `data/reviews/`), `scripts/pack_paper_summaries.py` packages the 10 approved, LF-normalized aggregate summary JSONs (`SHA256SUMS.txt`, `MANIFEST.json`, `README_SUMMARIES.md`) into `data/release_bundles/apexpinn_v1.0.0_paper_summaries.zip` for attachment to the Zenodo Preprint DOI alongside `paper/main.pdf`. Zero raw FastF1 timing feeds or row-level lap tables (`bronze`, `silver`, `gold_*`, `holdout_*`) are redistributed; frozen `experiments/g1_real_20261103/review.json` preserves only its two four-lap slow-outlier diagnostic cases (`posthoc_source_flag_diagnostic.cases`, mirroring `reports/eval_baselines.md`). Canonical LF SHA-256 digests are enforced via `.gitattributes` and recorded in `paper/generated/provenance.json` and `paper/figures/sources.json`.

## GitHub: source and readable evidence

Keep reusable package code, CLI scripts, configurations, thin notebooks, tests
and selected generated reports/figures under the curated allowlist in
`configs/release_manifest_v1.yaml`. Keep the README's status and limitations aligned with the
released evidence. Existing tracked scientific records stay intact; do not rewrite their history to
make the tree look smaller. Under the author's publication preference, the manuscript directory
(`paper/`) remains excluded locally via `.git/info/exclude` and from `github_code.allowed_paths`
outside public Git commits, and will be linked later via its published preprint DOI. Inside
`paper/figures/`, matching `300`-dpi PNGs, editable SVGs, and `paper/figures/*.pdf` vector assets are
retained strictly as a documented `pdflatex`-inclusion exception, while compiled `paper/main.pdf` and
all other `paper/*.pdf` files stay excluded from releases.

Large datasets, binary checkpoints, archives, credentials, Terraform state, local instructions, MCP/Colab receipts,
row-level baseline `study.json` dumps, downloaded tools and one-off verification scripts are
excluded from the source release (`validate_release_candidate_paths`, enforcing path-level allowlists and denylists). Local exclusions and shared
ignore rules serve different purposes; do not force-add private files.

Some historical cloud input archives contain local agent instructions. Do not upload entire workstation
folders or reuse those archives as public datasets. Build a separate publication package from explicit
data/model allowlists. Preserve historical archives locally for compatible preparation and recovery.

## Hugging Face: dataset release

Use a dataset repository for the selected, versioned synthetic and derived-evaluation release. Under the
settled project release policy (`configs/release_manifest_v1.yaml`), raw or row-level Formula 1 timing
and telemetry data (`bronze`, `silver`, `gold_*`, temporal holdout lap tables, and per-origin
`forecasts_*.jsonl` exports) are never pushed to any remote repository (neither public nor private,
on GitHub or Hugging Face). Upstream data-access libraries such as FastF1 carry an MIT software license
for code only; users who want raw lap and telemetry feeds regenerate them locally via FastF1 from
their own environment.

Publish only:
1. Self-generated synthetic benchmarks (`S1` records, truth metadata, and profile-likelihood tables);
2. Aggregate evaluation artifacts (acceptance/review JSONs, `ForecastRecord` metric summaries, paired
   bootstrap summaries, `H4` rank-stability and simulator strategy summaries);
3. Deterministic hash manifests (`sha256` digests in `provenance.json` / `sources.json`) paired with
   exact FastF1 local-rebuild instructions so independent users verify identical derived hashes.

Repository code, synthetic/derived dataset artifacts, and released model weights are licensed under the
**MIT** license (`LICENSE`, `CITATION.cff`).

See [dataset cards](https://huggingface.co/docs/hub/datasets-cards) and
[Hub license metadata](https://huggingface.co/docs/hub/repositories-licenses).

## Hugging Face: model release

Use a model repository for explicitly named research checkpoints and a model card. Label each model's
fold, phi, variant, ensemble member, training/calibration populations and completed evaluation scope.
Retain negative findings and calibration limitations. The archived zero-fit 30-member `R2` frozen
predictor (`r2_m2_v1_route_a_20261202`) packages saved `M2_v1/mid` weights and Route A post-hoc
calibration per the `P2 = R2` decision, while separate full-development `m2_route_a/v1` `T14` training
remains `PREPARED_NOT_RUN`.

An Equinox `.eqx` file requires the matching model template and static configuration to load. Include
the compatible package revision, locked environment, method/config, normalization metadata, learned
noise/calibration information and hashes for the selected weights. Preserve the associated declaration,
job record, evaluation and diagnostics as release evidence. Full optimizer checkpoints (`opt_state`,
`.resume.txt`) are stripped prior to release. Renaming an `.eqx` file does not create a Transformers model.

See [model cards](https://huggingface.co/docs/hub/model-cards). Public dataset/model repository names,
licenses, visibility and release scope remain user choices. No placeholder URL is a published artifact.

## Evidence needed for a showcase

Tie the GitHub revision, data revision, model files and reported metrics together with hashes and stable
release identifiers. A code-only clean-checkout smoke check on GitHub `main` (`7af8eff`, excluding
local `paper/`, `data/`, `RECORD.md`, and `AGENTS.md`) passed `uv sync --frozen`, `ruff check/format`,
`validate_release_candidate_paths` across `447` tracked files (`github_code`), and all `11` no-fit
pytest suites (`98 passed, 6 skipped, 0 failed`). Building on that baseline for `v1.0.0`, an isolated
non-Git LF source archive (`uv lock --check` OK) unpacked with the companion 10-summary bundle
(`data/release_bundles/apexpinn_v1.0.0_paper_summaries.zip`) passes `SHA256SUMS.txt` (`10/10 OK`),
reproduces all `12` LF source digests, `metrics_macros.tex`, `tables.tex`, and all `5` figure
PDF/PNG/SVG artifacts bit-for-bit against `paper/generated/provenance.json` and
`paper/figures/sources.json`, and passes `tests/test_paper_pipeline.py` (`7 passed, 3 skipped,
0 failed`). Keep release verification separate from training and scientific gates.

The zero-fit `R2` freeze (`T14`), `T15`/`T16` JAX simulator and Windows CPU / WSL2 RTX 5060 GPU
benchmarks, and one-shot `T18` 2025 temporal holdout are documented in [project status](status.md)
and [reports/holdout_2025.md](../reports/holdout_2025.md); remote datacenter GPUs, 2025 `R2_unit`
rank-stability resampling, top-$k$/regret diagnostics, and `T14` Branch 2 full-dev training remain
`NOT RUN`, while GitHub `main` source sync is active and Zenodo dual-DOI / Hugging Face publishing
await user release creation.
