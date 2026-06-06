import { readFileSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..");
const required = [
  "web/index.html",
  "web/styles.css",
  "web/app.js",
  "web/data/benchmark.json",
  "scripts/benchmark_ct.py"
];

for (const path of required) {
  if (!existsSync(resolve(root, path))) {
    throw new Error(`Missing required file: ${path}`);
  }
}

const html = readFileSync(resolve(root, "web/index.html"), "utf8");
if (!html.includes('id="app"') || !html.includes('app.js')) {
  throw new Error("HTML shell does not mount the app bundle");
}

const css = readFileSync(resolve(root, "web/styles.css"), "utf8");
if (!css.includes(".dashboard") || !css.includes("@media")) {
  throw new Error("CSS is missing dashboard or responsive rules");
}

const js = readFileSync(resolve(root, "web/app.js"), "utf8");
if (!js.includes("scenarioForecast") || !js.includes("lineChart")) {
  throw new Error("App bundle is missing core rendering functions");
}

const benchmark = JSON.parse(readFileSync(resolve(root, "web/data/benchmark.json"), "utf8"));
if (!benchmark.champion || benchmark.champion.key !== "arima") {
  throw new Error("Expected ARIMA to be the champion under the current CT guardrail");
}
if (!benchmark.guardrail?.passed) {
  throw new Error("CT guardrail should pass for the committed benchmark data");
}
if (!Array.isArray(benchmark.predictions) || benchmark.predictions.length < 12) {
  throw new Error("Benchmark payload needs at least 12 prediction rows for the chart");
}

console.log(`Smoke checks passed: ${benchmark.champion.name} champion over ${benchmark.window.months} months`);
