# ProjectOps Pulse CI/CD/CT Design

ProjectOps Pulse turns the TensorFlow project-management forecasting artifact into a small continuous-learning product.

## Product Idea

Maintainers need a lightweight planning console, not only a model notebook. The app answers three operational questions:

1. Which forecasting model is currently trustworthy against a naive baseline?
2. What is the next-month issue-closure forecast?
3. How does the forecast move under planning pressure such as issue load, contributor capacity, label complexity, and release pressure?

The current champion is ARIMA because it is the only candidate that beats the naive-last baseline on both MAE and R2 in the committed walk-forward benchmark.

## Pipeline

```mermaid
flowchart LR
  A["Prediction CSVs"] --> B["CT benchmark script"]
  B --> C["Champion selection"]
  C --> D["web/data/benchmark.json"]
  C --> E["benchmark_report.md"]
  D --> F["Static smoke test"]
  F --> G["GitHub Pages artifact"]
  G --> H["Free web demo"]
```

## CI

`node web/smoke-test.mjs` validates the static app shell, responsive CSS presence, core renderer functions, and benchmark payload consistency.

## CD

The default deployment target is GitHub Pages because it is free for public repositories and does not require an external token. The workflow uploads the `web/` directory as a Pages artifact and deploys it from `main`.

## CT

`scripts/benchmark_ct.py --strict` recomputes metrics from `outputs/timeseries_predictions.csv` and `outputs/frozen_holdout_predictions.csv`. The guardrail passes only when a candidate model beats `naive_last` on both MAE and R2. The workflow runs on pull requests, pushes to `main`, manual dispatch, and a weekly schedule.

## Vercel Alternative

`vercel.json` is included for teams that prefer Vercel. Import the repository, keep the default build command from `vercel.json`, and set the output directory to `web` if the dashboard does not auto-detect it.
