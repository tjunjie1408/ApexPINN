# ApexPINN

Physics-informed forecasting of Formula 1 tire degradation from public lap-time and telemetry data.
Built with **Python 3.12, JAX, Equinox, Diffrax and Optax**.

The research question: can a model with thermal and wear dynamics improve forecasts over simpler
statistical and machine-learning baselines when only public race data is available?

**Current stage (`v1.0.0` release candidate):** synthetic identifiability (`S1`), 2023--2024 development benchmarks (`B0`--`B3`, `M2`, prospective `m2_route_a/v1`), zero-fit `R2` (`T14`) 30-member predictor freeze, JAX pit-strategy simulator (`T15`/`T16` CPU + WSL2 RTX 5060 float64 benchmarks), one-shot 2025 temporal holdout evaluation (`T18`, `20/24` eligible dry races), and clean non-Git source-archive + 10-summary companion ZIP artifact/figure regeneration are complete in their recorded scopes; Zenodo dual-DOI archiving (code release and preprint PDF + companion summary ZIP) and Hugging Face dataset/model uploads remain user-authorized release actions. Full-dev hierarchical training (`T14` Branch 2 `all_dev`), datacenter GPU timing, `R2_unit` 2025 rank-stability resampling, and top-$k$/regret diagnostics remain `NOT RUN`.

## Workflow

```mermaid
flowchart LR
    A[Public race data] --> B[Bronze / Silver / Gold]
    B --> C[Baselines B0-B3]
    B --> D[PINN M1 / ODE M2]
    C --> E[Held-out forecast evaluation]
    D --> E
    E --> F[Zero-fit R2 freeze & JAX simulator]
    F --> G[One-shot 2025 holdout T18]
```

- **Data:** compare versioned lap-eligibility and anchoring rules on matched forecast origins.
  Record the retained population and circuit-level coverage alongside forecast error. Circuit-grouped
  splits and training-only normalization keep held-out observations out of preprocessing.
- **Models:** a collocation PINN, a differentiable ODE model and four non-physics baselines.
- **Evaluation:** rolling forecast origins, multiple horizons, exact Gaussian-mixture uncertainty,
  calibration diagnostics and descriptive comparisons with matched baseline populations.
- **Execution:** user-launched remote GPU jobs, full-state checkpoint continuation, persistent logs
  and hash-verified input/result bundles. Local work is limited to preparation and no-fit checks.

## Evidence and limitations

| Component | Recorded status | Evidence |
| :--- | :--- | :--- |
| Synthetic identifiability study | Complete and frozen; unfavorable outcomes retained | [Identifiability report](reports/s1_identifiability.md) |
| Development data pipeline | Accepted in its recorded scope | [Data report](reports/data_report.md) |
| Real B0-B3 benchmark | PASS | [Baseline evaluation](reports/eval_baselines.md) |
| Development physics & Route A review | 6-fold `M2/mid`, pooled `m2_route_a/v1` (`HOLD_FOR_USER_REVIEW`), `P2 = R2` | [Consolidated evidence](reports/forecast_evidence_v1.md) |
| Zero-fit `R2` freeze, `T16` simulator & `T18` 2025 holdout | Complete (CPU + WSL2 RTX 5060 benchmark; 2025 holdout `20/24` dry, zero fit); remote datacenter GPUs & `R2_unit` rank resampling `NOT RUN` | [Simulator benchmark](reports/benchmark.md), [2025 holdout](reports/holdout_2025.md) |
| GitHub and Hugging Face release | Release manifest `v1.0.0` (`staged_for_v1_release`, `.gitattributes` LF policy, `CITATION.cff` `v1.0.0`); `paper/` remains outside GitHub `main` and `docs/publication.md` maps Scientific-to-Implementation names; `scripts/pack_paper_summaries.py` packages the 10 LF-normalized aggregate summary JSONs into `apexpinn_v1.0.0_paper_summaries.zip` for Zenodo Preprint attachment; Zenodo dual-DOI and Hugging Face uploads remain user-authorized | [Publication plan & Mapping Layer](docs/publication.md) |

![Partial F1-F3 forecast comparison](reports/figures/review_20261107_v1/03_original_accuracy.png)

This saved figure is a **partial F1-F3 review snapshot**, not the full study. It preserves unfavorable
comparator results. Its [source hashes and visual provenance](reports/figures/review_20261107_v1/sources.json)
are retained with the figure; later F4/F5 runs are outside this snapshot.

Public telemetry provides an energy-index proxy, not direct tire force, slip, temperature or wear
measurements. A good forecast does not establish parameter identifiability or an optimal pit strategy.
Physics-model superiority and the full G2 gate are not established.

## Start here

Install the locked development environment with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --frozen
```

Run the explicitly no-fit release/paper contract and transport checks:

```bash
uv run --no-sync pytest -q -p no:cacheprovider tests/test_paper_pipeline.py tests/test_kaggle_handoff.py
```

Training is remote and user-launched. Do not execute the full test suite or training notebooks locally;
some historical tests run optimizer updates. See [reproduction and execution boundaries](docs/reproduction.md).

- [Compare saved evaluations in MLflow](docs/tracking.md)
- [Documentation index](docs/README.md)
- [Notebook selection](notebooks/README.md)
- [Kaggle F6 setup and resume](notebooks/kaggle/README.md)
- [Colab training and result transfer](notebooks/colab/README.md)

## Repository layout

| Directory | Responsibility |
| :--- | :--- |
| `src/apexpinn/` | Data pipeline, physics, models, training, evaluation and artifact transport |
| `scripts/` | Reusable CLI entry points and versioned handoff builders |
| `configs/` | Scientific decisions and separately declared execution protocols |
| `tests/` | Behavioral and scientific contract checks; inspect fitting scope before running |
| `notebooks/` | Thin wrappers for user-launched remote execution |
| `reports/` | Generated scientific reports, figures and source provenance |
| `data/`, `checkpoints/` | Local data/model artifacts, excluded from new Git additions |
| `experiments/` | Scientific run records; existing tracked evidence is preserved |

Large datasets, checkpoints, credentials and workstation state do not belong in the source release.
Hugging Face dataset/model repositories and their release links have not been created by this preparation.
