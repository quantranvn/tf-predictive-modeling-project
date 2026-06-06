const DATA_URL = "data/benchmark.json";
const app = document.querySelector("#app");

const format = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });
const pct = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

const state = {
  model: "arima",
  load: 100,
  capacity: 100,
  complexity: 100,
  release: 100
};

async function main() {
  try {
    const response = await fetch(DATA_URL, { cache: "no-store" });
    if (!response.ok) throw new Error(`Benchmark payload returned ${response.status}`);
    const data = await response.json();
    state.model = data.champion.key;
    render(data);
  } catch (error) {
    app.innerHTML = `<main class="error-state"><h1>ProjectOps Pulse</h1><p>${escapeHtml(error.message)}</p></main>`;
  }
}

function render(data) {
  const champion = data.champion;
  const latest = data.predictions[data.predictions.length - 1];
  const scenario = scenarioForecast(champion.latestForecast);
  const selected = state.model;
  const selectedMeta = data.models.find((model) => model.key === selected) || champion;

  app.innerHTML = `
    <header class="topbar">
      <div class="brand">
        <h1>ProjectOps Pulse</h1>
        <p class="subtitle">TensorFlow monthly issue throughput, continuously benchmarked.</p>
      </div>
      <div class="status-row">
        <span class="badge ok">CT gate passing</span>
        <span class="badge">Champion ${escapeHtml(champion.name)}</span>
        <span class="badge warn">${escapeHtml(data.window.end)} window</span>
      </div>
    </header>
    <main class="dashboard">
      <section class="panel score-panel">
        <div class="panel-header">
          <h2>Champion Forecast</h2>
          <span class="fineprint">${escapeHtml(champion.name)}</span>
        </div>
        <div class="score-main">
          <div class="forecast-value"><strong>${format.format(champion.latestForecast)}</strong><span>closed issues</span></div>
          <div class="metric-grid">
            ${metric("MAE", champion.mae, "issues")}
            ${metric("R2", champion.r2, "score")}
            ${metric("MAE lift", champion.improvementVsNaiveMaePct, "%")}
            ${metric("Latest actual", latest.actual, "issues")}
          </div>
        </div>
      </section>

      <section class="panel chart-panel">
        <div class="panel-header">
          <h2>Walk-forward Trace</h2>
          <div class="chart-actions">
            ${modelButtons(data, selected)}
          </div>
        </div>
        <div class="chart-stage">
          <div class="chart-wrap">${lineChart(data.predictions, selected)}</div>
          <div class="legend">
            <span class="legend-item"><span class="swatch actual"></span>Actual</span>
            <span class="legend-item"><span class="swatch model"></span>${escapeHtml(selectedMeta.name)}</span>
            <span class="legend-item"><span class="swatch naive"></span>Naive last</span>
          </div>
        </div>
      </section>

      <section class="panel scenario-panel">
        <div class="panel-header">
          <h2>Planning Scenario</h2>
          <span class="fineprint">next month</span>
        </div>
        <div class="scenario-body">
          ${slider("load", "Issue load", state.load)}
          ${slider("capacity", "Contributor capacity", state.capacity)}
          ${slider("complexity", "Label complexity", state.complexity)}
          ${slider("release", "Release pressure", state.release)}
          <div class="scenario-result">
            <div class="result-cell"><div class="label">Adjusted forecast</div><div class="value">${format.format(scenario.forecast)}</div></div>
            <div class="result-cell"><div class="label">Delta</div><div class="value">${scenario.delta >= 0 ? "+" : ""}${format.format(scenario.delta)}</div></div>
          </div>
        </div>
      </section>

      <section class="panel leaderboard-panel">
        <div class="panel-header">
          <h2>Benchmark Leaderboard</h2>
          <span class="fineprint">${data.window.months} monthly tests</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Model</th><th>Scope</th><th>MAE</th><th>MSE</th><th>R2</th><th>Gate</th></tr></thead>
            <tbody>${leaderboardRows(data.models)}</tbody>
          </table>
        </div>
      </section>

      <section class="panel delivery-panel">
        <div class="panel-header">
          <h2>Delivery Rail</h2>
          <span class="fineprint">${escapeHtml(data.generatedAt.slice(0, 10))}</span>
        </div>
        <div class="delivery-list">
          ${deliveryItem("CI", "Static smoke checks", "Node standard-library test")}
          ${deliveryItem("CD", "GitHub Pages artifact", "Free deployment on main")}
          ${deliveryItem("CT", "Scheduled benchmark", "Champion must beat naive guardrail")}
          ${deliveryItem("DR", "Benchmark report", "Uploaded from each workflow run")}
        </div>
      </section>
    </main>
  `;

  bindEvents(data);
}

function metric(label, value, unit) {
  const suffix = unit === "%" ? "%" : "";
  const shown = unit === "%" ? pct.format(value) : format.format(value);
  return `<div class="metric"><div class="label">${label}</div><div class="value">${shown}${suffix}</div></div>`;
}

function modelButtons(data, selected) {
  const candidates = [data.champion.key, "naive_last", "lasso_wf", "rf_wf"];
  return candidates
    .filter((key, index, array) => array.indexOf(key) === index)
    .map((key) => {
      const meta = data.models.find((model) => model.key === key);
      const label = meta ? meta.shortName : key;
      return `<button class="icon-button" data-model="${key}" aria-label="${escapeHtml(meta ? meta.name : key)}" title="${escapeHtml(meta ? meta.name : key)}" aria-pressed="${selected === key}">${escapeHtml(label)}</button>`;
    })
    .join("");
}

function slider(key, label, value) {
  return `
    <div class="control">
      <label for="${key}"><span>${label}</span><output>${value}</output></label>
      <input id="${key}" data-scenario="${key}" type="range" min="60" max="150" step="1" value="${value}" />
    </div>`;
}

function scenarioForecast(baseForecast) {
  const demand = 1 + (state.load - 100) / 220 + (state.complexity - 100) / 360 + (state.release - 100) / 310;
  const capacity = 1 + (state.capacity - 100) / 240;
  const forecast = Math.max(0, baseForecast * demand / Math.max(0.25, capacity));
  return { forecast, delta: forecast - baseForecast };
}

function leaderboardRows(models) {
  return models
    .slice()
    .sort((a, b) => Number(b.gatePassed) - Number(a.gatePassed) || a.mae - b.mae)
    .map((model) => `
      <tr>
        <td class="model-name">${escapeHtml(model.name)}</td>
        <td>${escapeHtml(model.scope)}</td>
        <td class="number">${format.format(model.mae)}</td>
        <td class="number">${format.format(model.mse)}</td>
        <td class="number">${format.format(model.r2)}</td>
        <td><span class="gate ${model.gatePassed ? "pass" : "fail"}">${model.gatePassed ? "pass" : "watch"}</span></td>
      </tr>`)
    .join("");
}

function deliveryItem(icon, title, meta) {
  return `<div class="delivery-item"><div class="delivery-icon">${icon}</div><div><div class="delivery-title">${title}</div><div class="delivery-meta">${meta}</div></div></div>`;
}

function lineChart(rows, selected) {
  const width = 880;
  const height = 320;
  const margin = { top: 18, right: 24, bottom: 40, left: 52 };
  const values = rows.flatMap((row) => [row.actual, row[selected], row.naive_last]).filter((value) => Number.isFinite(value));
  const minY = Math.max(0, Math.floor(Math.min(...values) / 50) * 50 - 50);
  const maxY = Math.ceil(Math.max(...values) / 50) * 50 + 50;
  const x = (index) => margin.left + (index / Math.max(1, rows.length - 1)) * (width - margin.left - margin.right);
  const y = (value) => height - margin.bottom - ((value - minY) / Math.max(1, maxY - minY)) * (height - margin.top - margin.bottom);
  const path = (key) => rows.map((row, index) => `${x(index)},${y(row[key])}`).join(" ");
  const ticks = Array.from({ length: 5 }, (_, index) => minY + ((maxY - minY) / 4) * index);
  const labelStep = Math.max(1, Math.ceil(rows.length / 6));

  return `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Actual and predicted closed issues over time">
      <rect x="0" y="0" width="${width}" height="${height}" fill="#ffffff"></rect>
      ${ticks.map((tick) => `<line x1="${margin.left}" x2="${width - margin.right}" y1="${y(tick)}" y2="${y(tick)}" stroke="#d9e0e7" stroke-width="1"/><text x="${margin.left - 10}" y="${y(tick) + 4}" text-anchor="end" font-size="11" fill="#64727f">${Math.round(tick)}</text>`).join("")}
      <polyline points="${path("actual")}" fill="none" stroke="#17212b" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"></polyline>
      <polyline points="${path(selected)}" fill="none" stroke="#2f7d6d" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"></polyline>
      <polyline points="${path("naive_last")}" fill="none" stroke="#b66d12" stroke-width="2" stroke-dasharray="7 6" stroke-linejoin="round" stroke-linecap="round"></polyline>
      ${rows.map((row, index) => `<circle cx="${x(index)}" cy="${y(row[selected])}" r="3" fill="#2f7d6d"><title>${escapeHtml(row.date)} ${format.format(row[selected])}</title></circle>`).join("")}
      ${rows.map((row, index) => index % labelStep === 0 || index === rows.length - 1 ? `<text x="${x(index)}" y="${height - 12}" text-anchor="middle" font-size="11" fill="#64727f">${escapeHtml(row.date)}</text>` : "").join("")}
    </svg>`;
}

function bindEvents(data) {
  document.querySelectorAll("[data-model]").forEach((button) => {
    button.addEventListener("click", () => {
      state.model = button.dataset.model;
      render(data);
    });
  });

  document.querySelectorAll("[data-scenario]").forEach((input) => {
    input.addEventListener("input", () => {
      state[input.dataset.scenario] = Number(input.value);
      render(data);
    });
  });
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[char]));
}

main();
