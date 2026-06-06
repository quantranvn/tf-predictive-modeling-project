#!/usr/bin/env python3
"""Continuous-training benchmark for ProjectOps Pulse.

The script intentionally uses only the Python standard library so it can run in
GitHub Actions, Vercel builds, and small local environments without dependency
resolution. It recomputes walk-forward metrics from committed prediction CSVs,
selects a champion against a naive-last baseline, and writes the web payload.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_CSV = ROOT / "outputs" / "timeseries_predictions.csv"
FROZEN_CSV = ROOT / "outputs" / "frozen_holdout_predictions.csv"
WEB_PAYLOAD = ROOT / "web" / "data" / "benchmark.json"
REPORT_PATH = ROOT / "benchmarks" / "benchmark_report.md"

DISPLAY = {
    "lasso_wf": ("Walk-forward Lasso", "LS", "walk-forward"),
    "naive_last": ("Naive Last", "NL", "baseline"),
    "naive_seasonal": ("Naive Seasonal", "NS", "baseline"),
    "arima": ("ARIMA", "AR", "walk-forward"),
    "sarimax": ("SARIMAX", "SX", "walk-forward"),
    "holt_winters": ("Holt-Winters", "HW", "walk-forward"),
    "rf_wf": ("Random Forest", "RF", "walk-forward"),
    "xgb_wf": ("XGBoost", "XG", "walk-forward"),
    "lgbm_wf": ("LightGBM", "LG", "walk-forward"),
    "prophet": ("Prophet", "PR", "walk-forward"),
    "frozen_model": ("Frozen Lasso", "FL", "holdout"),
}

EXCLUDE_FROM_CHAMPION = {"naive_last", "naive_seasonal", "frozen_model"}


def as_float(value: str) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def compute_metrics(rows: Iterable[Dict[str, str]], actual_col: str, pred_col: str) -> Optional[Dict[str, float]]:
    pairs: List[Tuple[float, float]] = []
    for row in rows:
        actual = as_float(row.get(actual_col))
        pred = as_float(row.get(pred_col))
        if actual is not None and pred is not None:
            pairs.append((actual, pred))
    if not pairs:
        return None

    errors = [actual - pred for actual, pred in pairs]
    mse = sum(error * error for error in errors) / len(errors)
    mae = sum(abs(error) for error in errors) / len(errors)
    mean_actual = sum(actual for actual, _ in pairs) / len(pairs)
    sst = sum((actual - mean_actual) ** 2 for actual, _ in pairs)
    ssr = sum(error * error for error in errors)
    r2 = 1 - (ssr / sst) if sst else 0.0
    return {"mse": mse, "mae": mae, "r2": r2, "n": float(len(pairs))}


def model_record(key: str, metrics: Dict[str, float], baseline: Dict[str, float]) -> Dict[str, object]:
    name, short_name, scope = DISPLAY.get(key, (key, key[:2].upper(), "candidate"))
    gate_passed = metrics["mae"] <= baseline["mae"] and metrics["r2"] >= baseline["r2"]
    if key == "naive_last":
        gate_passed = True
    if key in {"naive_seasonal", "frozen_model"}:
        gate_passed = False
    return {
        "key": key,
        "name": name,
        "shortName": short_name,
        "scope": scope,
        "mse": metrics["mse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
        "gatePassed": gate_passed,
    }


def select_champion(models: List[Dict[str, object]]) -> Dict[str, object]:
    eligible = [model for model in models if model["key"] not in EXCLUDE_FROM_CHAMPION]
    gated = [model for model in eligible if model["gatePassed"]]
    pool = gated or eligible
    return min(pool, key=lambda model: (float(model["mae"]), -float(model["r2"])))


def compact_prediction(row: Dict[str, str], keys: Iterable[str]) -> Dict[str, object]:
    compact: Dict[str, object] = {"date": row["date"], "actual": as_float(row["actual"])}
    for key in keys:
        compact[key] = as_float(row.get(key))
    return compact


def build_payload() -> Dict[str, object]:
    rows = read_csv_rows(PREDICTIONS_CSV)
    if not rows:
        raise ValueError("No prediction rows found")

    metric_keys = [key for key in rows[0].keys() if key not in {"date", "actual"}]
    metrics = {key: compute_metrics(rows, "actual", key) for key in metric_keys}
    metrics = {key: value for key, value in metrics.items() if value is not None}
    if "naive_last" not in metrics:
        raise ValueError("naive_last baseline is required")

    frozen_rows = read_csv_rows(FROZEN_CSV) if FROZEN_CSV.exists() else []
    if frozen_rows:
        frozen_metrics = compute_metrics(frozen_rows, "actual", "frozen_model_pred")
        if frozen_metrics:
            metrics["frozen_model"] = frozen_metrics

    baseline = metrics["naive_last"]
    models = [model_record(key, value, baseline) for key, value in metrics.items()]
    champion = select_champion(models)
    latest = rows[-1]
    latest_forecast = as_float(latest.get(str(champion["key"])))
    latest_actual = as_float(latest.get("actual"))
    improvement = ((baseline["mae"] - float(champion["mae"])) / baseline["mae"]) * 100

    champion_payload = dict(champion)
    champion_payload.update(
        {
            "latestForecast": latest_forecast,
            "latestActual": latest_actual,
            "improvementVsNaiveMaePct": improvement,
        }
    )

    chart_keys = [str(champion["key"]), "naive_last", "lasso_wf", "rf_wf"]
    prediction_rows = [compact_prediction(row, chart_keys) for row in rows]

    return {
        "generatedAt": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "source": {
            "predictions": str(PREDICTIONS_CSV.relative_to(ROOT)).replace("\\", "/"),
            "frozenHoldout": str(FROZEN_CSV.relative_to(ROOT)).replace("\\", "/"),
        },
        "window": {"start": rows[0]["date"], "end": rows[-1]["date"], "months": len(rows)},
        "champion": champion_payload,
        "guardrail": {
            "baseline": "naive_last",
            "baselineMae": baseline["mae"],
            "baselineR2": baseline["r2"],
            "maeMargin": baseline["mae"] - float(champion["mae"]),
            "r2Margin": float(champion["r2"]) - baseline["r2"],
            "passed": bool(champion["gatePassed"]),
        },
        "models": models,
        "predictions": prediction_rows,
    }


def write_outputs(payload: Dict[str, object]) -> None:
    WEB_PAYLOAD.parent.mkdir(parents=True, exist_ok=True)
    WEB_PAYLOAD.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    champion = payload["champion"]
    guardrail = payload["guardrail"]
    models = sorted(payload["models"], key=lambda model: (not model["gatePassed"], model["mae"]))
    lines = [
        "# ProjectOps Pulse CT Benchmark",
        "",
        f"Generated: `{payload['generatedAt']}`",
        f"Window: `{payload['window']['start']}` to `{payload['window']['end']}` ({payload['window']['months']} months)",
        "",
        "## Champion",
        "",
        f"- Model: `{champion['name']}`",
        f"- Latest forecast: `{champion['latestForecast']:.2f}` closed issues",
        f"- MAE: `{champion['mae']:.2f}`",
        f"- R2: `{champion['r2']:.3f}`",
        f"- MAE lift over naive-last: `{champion['improvementVsNaiveMaePct']:.1f}%`",
        f"- Guardrail: `{'pass' if guardrail['passed'] else 'fail'}`",
        "",
        "## Leaderboard",
        "",
        "| Model | Scope | MAE | MSE | R2 | Gate |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for model in models:
        lines.append(
            f"| {model['name']} | {model['scope']} | {model['mae']:.2f} | {model['mse']:.2f} | {model['r2']:.3f} | {'pass' if model['gatePassed'] else 'watch'} |"
        )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="fail if no candidate beats the naive-last guardrail")
    args = parser.parse_args()

    payload = build_payload()
    write_outputs(payload)

    champion = payload["champion"]
    guardrail = payload["guardrail"]
    print(
        f"Champion={champion['name']} MAE={champion['mae']:.2f} R2={champion['r2']:.3f} gate={'pass' if guardrail['passed'] else 'fail'}"
    )

    if args.strict and not guardrail["passed"]:
        print("CT guardrail failed: no model beat naive_last on MAE and R2", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
