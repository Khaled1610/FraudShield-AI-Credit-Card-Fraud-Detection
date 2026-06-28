/* ═══════════════════════════════════════════════════════════
   app.js  –  Credit Card Fraud Detection Dashboard
   ═══════════════════════════════════════════════════════════ */

"use strict";

// ─── State ─────────────────────────────────────────────────────────
const state = {
  modelStats:   null,
  charts:       {},
  batchBlob:    null,
  currentPage:  "dashboard",
};

// ─── V-feature defaults (mean ≈ 0 for PCA features) ────────────────
const V_DEFAULTS = Object.fromEntries(
  Array.from({length: 28}, (_, i) => [`V${i+1}`, 0])
);

// ─── Utilities ──────────────────────────────────────────────────────
const $  = (sel, ctx = document) => ctx.querySelector(sel);
const $$ = (sel, ctx = document) => [...ctx.querySelectorAll(sel)];

function animateCounter(el, target, decimals = 2, suffix = "") {
  const start = 0;
  const duration = 1200;
  const startTime = performance.now();
  const update = (now) => {
    const progress = Math.min((now - startTime) / duration, 1);
    const ease = 1 - Math.pow(1 - progress, 3);
    const val = start + (target - start) * ease;
    el.textContent = val.toFixed(decimals) + suffix;
    if (progress < 1) requestAnimationFrame(update);
  };
  requestAnimationFrame(update);
}

function formatPct(val) { return (val * 100).toFixed(2) + "%"; }

// ─── Navigation ─────────────────────────────────────────────────────
function navigate(page) {
  $$(".nav-item").forEach(el => el.classList.toggle("active", el.dataset.page === page));
  $$(".page-section").forEach(el => el.classList.toggle("active", el.id === `page-${page}`));
  state.currentPage = page;

  // Lazy-load charts on first visit
  if (page === "analytics" && !state.charts["roc"]) loadAnalyticsCharts();
}

// ─── Loading overlay ─────────────────────────────────────────────────
function hideOverlay() {
  setTimeout(() => {
    const overlay = $("#loading-overlay");
    overlay.style.transition = "opacity 0.6s";
    overlay.style.opacity    = "0";
    setTimeout(() => overlay.classList.add("hidden"), 600);
  }, 800);
}

// ─── 1. Dashboard ────────────────────────────────────────────────────
async function loadDashboard() {
  try {
    const res  = await fetch("/api/model-stats");
    const data = await res.json();
    state.modelStats = data;

    // Update stat cards
    const map = {
      "stat-accuracy":    [data.accuracy,    2, ""],
      "stat-auc":         [data.auc,         4, ""],
      "stat-precision":   [data.precision_1, 4, ""],
      "stat-recall":      [data.recall_1,    4, ""],
      "stat-f1":          [data.f1_1,        4, ""],
    };
    for (const [id, [val, dec, suf]] of Object.entries(map)) {
      const el = $(`#${id}`);
      if (el) animateCounter(el, val, dec, suf);
    }

    if (data.is_synthetic) {
      const banner = $("#synthetic-banner");
      if (banner) banner.style.display = "flex";
    }

    hideOverlay();
    loadDashboardMiniCharts();
  } catch (err) {
    console.error("Dashboard load error:", err);
    hideOverlay();
  }
}

function loadDashboardMiniCharts() {
  fetch("/api/charts/confusion-matrix").then(r => r.json()).then(data => {
    const cm = data.matrix;
    const ctx = $("#cm-mini");
    if (!ctx) return;
    new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["TN", "FP", "FN", "TP"],
        datasets: [{
          data: [cm[0][0], cm[0][1], cm[1][0], cm[1][1]],
          backgroundColor: [
            "rgba(52,211,153,0.7)",
            "rgba(248,113,113,0.5)",
            "rgba(251,191,36,0.5)",
            "rgba(34,211,238,0.7)",
          ],
          borderColor: [
            "rgba(52,211,153,1)",
            "rgba(248,113,113,1)",
            "rgba(251,191,36,1)",
            "rgba(34,211,238,1)",
          ],
          borderWidth: 1,
          borderRadius: 6,
        }],
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: {
          y: { grid: { color: "rgba(255,255,255,0.04)" }, ticks: { color: "#64748b", font: { size: 11 } } },
          x: { grid: { display: false }, ticks: { color: "#64748b", font: { size: 11 } } },
        },
      },
    });
  });
}

// ─── 2. Single Prediction ────────────────────────────────────────────
function buildSingleForm() {
  const grid = $("#single-form-grid");
  if (!grid) return;

  // Time + Amount first
  ["Time", "Amount"].forEach(name => {
    grid.insertAdjacentHTML("beforeend", `
      <div class="form-group">
        <label for="f_${name}">${name}</label>
        <input type="number" id="f_${name}" name="${name}" step="any"
               value="${name === 'Time' ? '72220' : '148.44'}" placeholder="0">
      </div>`);
  });

  // V1–V28
  for (let i = 1; i <= 28; i++) {
    grid.insertAdjacentHTML("beforeend", `
      <div class="form-group">
        <label for="f_V${i}">V${i}</label>
        <input type="number" id="f_V${i}" name="V${i}" step="any" value="0" placeholder="0">
      </div>`);
  }
}

async function runSinglePrediction() {
  const btn = $("#btn-predict-single");
  const resultEl = $("#single-result");

  // Gather form values
  const payload = {};
  $$("#single-form-grid input").forEach(inp => {
    payload[inp.name] = parseFloat(inp.value) || 0;
  });

  // Loading state
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span> Analyzing …`;

  try {
    const res  = await fetch("/api/predict/single", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (data.error) throw new Error(data.error);

    const isFraud = data.label === 1;
    resultEl.innerHTML = `
      <div class="result-verdict ${isFraud ? 'fraud' : 'legit'}">
        <div class="verdict-icon">${isFraud ? "🚨" : "✅"}</div>
        <div class="verdict-label">${data.label_text}</div>
        <div class="verdict-confidence">Confidence: ${data.confidence}%</div>
      </div>
      <div class="proba-bar-group" style="margin-top:8px;">
        <div class="proba-row">
          <div class="proba-header">
            <span style="color:var(--green)">✓ Legitimate</span>
            <span>${data.proba_legit}%</span>
          </div>
          <div class="proba-bar-track">
            <div class="proba-bar-fill legit" style="width:${data.proba_legit}%"></div>
          </div>
        </div>
        <div class="proba-row">
          <div class="proba-header">
            <span style="color:var(--red)">⚠ Fraud</span>
            <span>${data.proba_fraud}%</span>
          </div>
          <div class="proba-bar-track">
            <div class="proba-bar-fill fraud" style="width:${data.proba_fraud}%"></div>
          </div>
        </div>
      </div>
      <div style="padding:14px;background:rgba(255,255,255,0.03);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:4px;">
        <div style="font-size:11px;color:var(--muted);margin-bottom:8px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;">Raw Probabilities</div>
        <div style="display:flex;gap:12px;font-family:'JetBrains Mono',monospace;font-size:13px;">
          <span style="color:var(--green)">P(0) = ${(data.proba_legit/100).toFixed(4)}</span>
          <span style="color:var(--red)">P(1) = ${(data.proba_fraud/100).toFixed(4)}</span>
        </div>
      </div>`;
  } catch (err) {
    resultEl.innerHTML = `<div class="alert alert-warning"><span>⚠</span><span>${err.message}</span></div>`;
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<span class="btn-icon">⚡</span> Predict Transaction`;
  }
}

function fillSampleRow(type) {
  // First row of CSV: index 0 (non-fraud), last row index -1 (use fraud-like values from CSV row 5)
  const samples = {
    fraud: {
      Time: 85285, V1: -6.713, V2: 3.921, V3: -9.747, V4: 5.148, V5: -5.152,
      V6: -2.099, V7: -5.938, V8: 3.579, V9: -4.685, V10: -8.538,
      V11: 6.349, V12: -8.682, V13: 0.251, V14: -11.608, V15: -0.352,
      V16: -5.364, V17: -11.939, V18: -3.584, V19: 0.897, V20: 0.136,
      V21: 0.954, V22: -0.451, V23: 0.127, V24: -0.339, V25: 0.394,
      V26: 1.075, V27: 1.650, V28: -0.395, Amount: 252.92,
    },
    legit: {
      Time: 72209, V1: -0.471, V2: 0.959, V3: 1.658, V4: -0.094, V5: -0.171,
      V6: -0.702, V7: 0.570, V8: 0.101, V9: -0.579, V10: -0.127,
      V11: 1.380, V12: 0.388, V13: -0.687, V14: 0.470, V15: 0.198,
      V16: 0.364, V17: -0.536, V18: 0.150, V19: 0.230, V20: 0.064,
      V21: -0.169, V22: -0.493, V23: -0.001, V24: 0.500, V25: -0.271,
      V26: 0.043, V27: 0.258, V28: 0.112, Amount: 3.58,
    },
  };
  const s = samples[type];
  Object.entries(s).forEach(([k, v]) => {
    const el = $(`#f_${k}`);
    if (el) el.value = v;
  });
}

// ─── 3. Batch Prediction ─────────────────────────────────────────────
function setupBatchUpload() {
  const area     = $("#upload-area");
  const fileInp  = $("#batch-file");
  const results  = $("#batch-results");

  if (!area) return;

  area.addEventListener("click", () => fileInp.click());
  area.addEventListener("dragover", e => { e.preventDefault(); area.classList.add("drag-over"); });
  area.addEventListener("dragleave", () => area.classList.remove("drag-over"));
  area.addEventListener("drop", e => {
    e.preventDefault();
    area.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) processBatchFile(file);
  });
  fileInp.addEventListener("change", () => {
    if (fileInp.files[0]) processBatchFile(fileInp.files[0]);
  });
}

async function processBatchFile(file) {
  const area    = $("#upload-area");
  const results = $("#batch-results");
  const btn     = $("#btn-download");

  area.innerHTML = `
    <div class="upload-icon">⏳</div>
    <h3>Processing ${file.name} …</h3>
    <p>${(file.size / 1024).toFixed(1)} KB  ·  CSV</p>
    <div class="spinner" style="margin:16px auto 0;display:block;width:30px;height:30px;"></div>`;

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/predict/batch", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || "Server error");
    }

    const total      = parseInt(res.headers.get("X-Total")       || "0");
    const fraudCount = parseInt(res.headers.get("X-Fraud-Count") || "0");
    const legitCount = parseInt(res.headers.get("X-Legit-Count") || "0");
    const fraudRate  = parseFloat(res.headers.get("X-Fraud-Rate") || "0");

    const blob = await res.blob();
    state.batchBlob = blob;

    area.innerHTML = `
      <div class="upload-icon">✅</div>
      <h3>File processed successfully!</h3>
      <p>${file.name}  ·  ${total} transactions analyzed</p>
      <span class="upload-hint" style="cursor:pointer;" onclick="document.getElementById('batch-file').click()">Upload another file</span>`;

    // Show results
    results.classList.add("visible");
    const s = results.querySelector(".batch-summary");
    s.innerHTML = `
      ${miniStat("Total", total, "🔢", "stat-cyan")}
      ${miniStat("Legitimate", legitCount, "✅", "stat-green")}
      ${miniStat("Fraud", fraudCount, "🚨", "stat-red")}
      ${miniStat("Fraud Rate", fraudRate + "%", "📊", "stat-amber")}`;

    btn.style.display = "flex";
    btn.onclick = () => {
      const url  = URL.createObjectURL(state.batchBlob);
      const a    = document.createElement("a");
      a.href     = url;
      a.download = "fraud_predictions.csv";
      a.click();
      URL.revokeObjectURL(url);
    };
  } catch (err) {
    area.innerHTML = `
      <div class="upload-icon">❌</div>
      <h3>Error processing file</h3>
      <p style="color:var(--red)">${err.message}</p>
      <span class="upload-hint" style="cursor:pointer;" onclick="location.reload()">Try again</span>`;
  }
}

function miniStat(label, value, icon, cls) {
  return `
    <div class="stat-card ${cls}">
      <div class="accent-bar"></div>
      <div class="stat-icon">${icon}</div>
      <div class="stat-label">${label}</div>
      <div class="stat-value" style="font-size:22px">${value}</div>
    </div>`;
}

// ─── 4. Analytics Charts ─────────────────────────────────────────────
function destroyChart(key) {
  if (state.charts[key]) {
    state.charts[key].destroy();
    delete state.charts[key];
  }
}

async function loadAnalyticsCharts() {
  await Promise.all([
    loadFeatureImportanceChart(),
    loadROCChart(),
    loadConfusionMatrix(),
  ]);
}

async function loadFeatureImportanceChart() {
  const res  = await fetch("/api/charts/feature-importance");
  const data = await res.json();
  const ctx  = $("#chart-feat-imp");
  if (!ctx) return;
  destroyChart("feat");

  const colors = data.labels.map((_, i) => {
    const hue = 200 + i * 12;
    return `hsla(${hue},80%,60%,0.8)`;
  });

  state.charts["feat"] = new Chart(ctx, {
    type: "bar",
    data: {
      labels: data.labels,
      datasets: [{
        label: "Importance",
        data: data.values,
        backgroundColor: colors,
        borderColor: colors.map(c => c.replace("0.8", "1")),
        borderWidth: 1,
        borderRadius: 6,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` ${(ctx.raw * 100).toFixed(3)}%`,
          },
        },
      },
      scales: {
        x: {
          grid: { color: "rgba(255,255,255,0.05)" },
          ticks: { color: "#64748b", font: { size: 11 } },
        },
        y: {
          grid: { display: false },
          ticks: { color: "#94a3b8", font: { size: 12, weight: "500" } },
        },
      },
    },
  });
}

async function loadROCChart() {
  const res  = await fetch("/api/charts/roc");
  const data = await res.json();
  const ctx  = $("#chart-roc");
  if (!ctx) return;
  destroyChart("roc");

  state.charts["roc"] = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.fpr,
      datasets: [
        {
          label: `ROC Curve (AUC = ${data.auc})`,
          data: data.tpr,
          borderColor: "#818cf8",
          backgroundColor: "rgba(129,140,248,0.1)",
          fill: true,
          tension: 0.3,
          pointRadius: 0,
          borderWidth: 2.5,
        },
        {
          label: "Random Classifier",
          data: data.fpr,
          borderColor: "rgba(100,116,139,0.5)",
          borderDash: [6, 4],
          pointRadius: 0,
          borderWidth: 1.5,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: "#94a3b8", font: { size: 12 } } },
        tooltip: { mode: "index" },
      },
      scales: {
        x: {
          title: { display: true, text: "False Positive Rate", color: "#64748b" },
          grid: { color: "rgba(255,255,255,0.05)" },
          ticks: { color: "#64748b", font: { size: 10 }, maxTicksLimit: 6 },
        },
        y: {
          title: { display: true, text: "True Positive Rate", color: "#64748b" },
          grid: { color: "rgba(255,255,255,0.05)" },
          ticks: { color: "#64748b", font: { size: 10 } },
        },
      },
    },
  });
}

async function loadConfusionMatrix() {
  const res  = await fetch("/api/charts/confusion-matrix");
  const data = await res.json();
  const cm   = data.matrix;
  const ctx  = $("#chart-cm");
  if (!ctx) return;
  destroyChart("cm");

  const labels = ["Non-Fraud (0)", "Fraud (1)"];
  const flat   = [cm[0][0], cm[0][1], cm[1][0], cm[1][1]];
  const maxVal = Math.max(...flat);

  state.charts["cm"] = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["TN\n(Non-Fraud pred. Non-Fraud)", "FP\n(Non-Fraud pred. Fraud)",
               "FN\n(Fraud pred. Non-Fraud)", "TP\n(Fraud pred. Fraud)"],
      datasets: [{
        label: "Count",
        data: flat,
        backgroundColor: [
          "rgba(52,211,153,0.75)",
          "rgba(248,113,113,0.55)",
          "rgba(251,191,36,0.55)",
          "rgba(34,211,238,0.75)",
        ],
        borderColor: ["#34d399","#f87171","#fbbf24","#22d3ee"],
        borderWidth: 1,
        borderRadius: 8,
      }],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: { label: ctx => ` ${ctx.raw.toLocaleString()} transactions` },
        },
      },
      scales: {
        y: {
          grid: { color: "rgba(255,255,255,0.05)" },
          ticks: { color: "#64748b", font: { size: 11 } },
        },
        x: {
          grid: { display: false },
          ticks: { color: "#94a3b8", font: { size: 10 } },
        },
      },
    },
  });
}

// ─── Init ────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  // Navigation
  $$(".nav-item").forEach(el => {
    el.addEventListener("click", () => navigate(el.dataset.page));
  });

  // Build single-transaction form
  buildSingleForm();

  // Sample fill buttons
  const btnFraud = $("#btn-sample-fraud");
  const btnLegit = $("#btn-sample-legit");
  if (btnFraud) btnFraud.addEventListener("click", () => fillSampleRow("fraud"));
  if (btnLegit) btnLegit.addEventListener("click", () => fillSampleRow("legit"));

  // Predict button
  const btnPredict = $("#btn-predict-single");
  if (btnPredict) btnPredict.addEventListener("click", runSinglePrediction);

  // Batch upload
  setupBatchUpload();

  // Load dashboard data
  loadDashboard();
});
