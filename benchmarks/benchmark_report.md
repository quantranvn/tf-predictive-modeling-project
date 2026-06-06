# ProjectOps Pulse CT Benchmark

Generated: `2026-06-06T00:00:00Z`
Window: `2020-11` to `2024-02` (40 months)

## Champion

- Model: `ARIMA`
- Latest forecast: `136.88` closed issues
- MAE: `51.20`
- R2: `0.622`
- MAE lift over naive-last: `6.4%`
- Guardrail: `pass`

## Leaderboard

| Model | Scope | MAE | MSE | R2 | Gate |
| --- | --- | ---: | ---: | ---: | --- |
| ARIMA | walk-forward | 51.20 | 6857.08 | 0.622 | pass |
| Naive Last | baseline | 54.70 | 7792.30 | 0.570 | pass |
| Random Forest | walk-forward | 70.76 | 9219.57 | 0.492 | watch |
| Walk-forward Lasso | walk-forward | 74.76 | 9026.01 | 0.502 | watch |
| Holt-Winters | walk-forward | 75.35 | 10090.85 | 0.444 | watch |
| XGBoost | walk-forward | 76.90 | 11695.07 | 0.355 | watch |
| LightGBM | walk-forward | 78.82 | 10457.86 | 0.424 | watch |
| Prophet | walk-forward | 91.29 | 14820.56 | 0.183 | watch |
| SARIMAX | walk-forward | 98.05 | 21335.65 | -0.176 | watch |
| Naive Seasonal | baseline | 173.84 | 39897.17 | -1.199 | watch |
| Frozen Lasso | holdout | 45.15 | 3169.72 | -0.810 | watch |
