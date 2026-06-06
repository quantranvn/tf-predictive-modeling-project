# ProjectOps Pulse

ProjectOps Pulse is an operational webapp built on top of the TensorFlow predictive-modeling artifact. It keeps the research code intact and adds a CI/CD/CT layer around a deployable planning dashboard.

## What Changed

- Added a static webapp in `web/` for issue-throughput forecasting and planning scenarios.
- Added `scripts/benchmark_ct.py` to recompute model metrics, select a champion, and generate the app payload.
- Added `web/smoke-test.mjs` for dependency-free app checks.
- Added `.github/workflows/ci-cd-ct.yml` for continuous integration, GitHub Pages deployment, and weekly continuous-training guardrails.
- Added `vercel.json` as a free Vercel deployment alternative.

## Current Benchmark

The CT benchmark selects `ARIMA` as the champion because it beats the `naive_last` baseline on both MAE and R2.

| Model | MAE | R2 | Gate |
| --- | ---: | ---: | --- |
| ARIMA | 51.20 | 0.622 | pass |
| Naive Last | 54.70 | 0.570 | baseline |
| Walk-forward Lasso | 74.76 | 0.502 | watch |
| Random Forest | 70.76 | 0.492 | watch |

## Run Locally

```bash
python scripts/benchmark_ct.py --strict
node web/smoke-test.mjs
python -m http.server 8080 -d web
```

Open `http://localhost:8080`.

## Free Deployment

### GitHub Pages

Merge the branch to `main`. The workflow builds the benchmark payload, runs smoke checks, uploads the `web/` artifact, and deploys GitHub Pages from the Actions artifact.

Expected public URL after Pages is enabled:

`https://quantranvn.github.io/tf-predictive-modeling-project/`

### Vercel

Import the repository in Vercel. The included `vercel.json` uses:

- Build command: `python3 scripts/benchmark_ct.py --strict && node web/smoke-test.mjs`
- Output directory: `web`

## Next Optimization Loop

The next modeling improvement should add a rolling ensemble candidate that combines ARIMA with naive-last using recent error-weighted blending. The CT gate can then promote it only if it beats the current ARIMA champion in walk-forward validation.
