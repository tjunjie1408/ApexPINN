# Compare saved forecasts with MLflow

Use the anchoring review importer to compare saved point forecasts and prediction intervals in a
local MLflow experiment. The input is the numerical six-fold review and its SHA-256 receipt.
The command reads saved metrics directly. It requires Python 3.12 and uv. Script dependencies are
isolated from the training environment.

```powershell
$store = Join-Path $env:LOCALAPPDATA 'ApexPINN/tracking'
uv run --script scripts/track_anchor_review.py data/reviews/quality_anchor_sixfold_v1_20261115 --store $store
```

Open the resulting database with the matching MLflow UI. In PowerShell on Windows:

```powershell
$uri = 'sqlite:///' + (Join-Path $store 'mlflow.db').Replace('\', '/')
uvx --from mlflow==3.18.0 mlflow ui --backend-store-uri $uri --host 127.0.0.1
```

Select **Tire forecast anchoring**. Each run corresponds to one study scope, model and anchoring
rule. Filter on the `scope` parameter to compare the pilot, extension or pooled descriptive summary
(`all`). Inspect RMSE and MAE in seconds, interval coverage as a fraction, interval width in seconds,
and the numbers of forecast origins, events and stints. Original study intervals and detailed
circuit, fold and compound breakdowns remain in the source review.

The input dataset on each run describes the saved metrics row used by the importer. Parameters
record the review checksum, population key digest and each contributing study's method, folds,
binding and forecast-file SHA-256. These provenance fields come from the receipt-verified review.
The importer does not regenerate the original forecasts or rerun their original verification.

Repeating the command against the same store reuses completed runs. If an import stops midway,
repeat it to finish the same comparison. A different review checksum creates distinct runs.
