let dashboardCache = null;

async function initDashboard() {
  const res = await fetch("/api/dashboard");
  const data = await res.json();
  dashboardCache = data;

  // Populate KPIs
  document.getElementById("kpi-total").textContent = data.total_projects.toLocaleString();
  document.getElementById("kpi-high").textContent = data.high_risk_count.toLocaleString();
  document.getElementById("kpi-medium").textContent = data.medium_risk_count.toLocaleString();
  document.getElementById("kpi-f1").textContent = `${data.best_model} (${data.best_macro_f1})`;

  // Populate dropdowns
  fillSelect("state", data.dropdowns.states);
  fillSelect("sector", data.dropdowns.sectors);
  fillSelect("agency", data.dropdowns.agencies);

  // Auto-fill state court pendency when state changes
  const stateSelect = document.getElementById("state");
  const updatePendency = () => {
    const val = data.dropdowns.state_pendency_map[stateSelect.value] ?? data.dropdowns.default_pendency;
    document.getElementById("state_pending_cases").value = Math.round(val);
  };
  stateSelect.addEventListener("change", updatePendency);
  updatePendency();

  // Charts
  renderRiskChart(data);
  renderFeatureChart(data.feature_importance);

  // Tables
  renderModelTable(data.model_comparison);
  renderSampleCases(data.sample_cases);

  document.getElementById("risk-filter").addEventListener("change", (e) => {
    const filter = e.target.value;
    const filtered = filter === "All"
      ? data.sample_cases
      : data.sample_cases.filter((c) => c.predicted_risk === filter);
    renderSampleCases(filtered);
  });
}

function fillSelect(id, items) {
  const el = document.getElementById(id);
  el.innerHTML = items.map((item) => `<option value="${item}">${item}</option>`).join("");
}

function renderRiskChart(data) {
  new Chart(document.getElementById("riskChart"), {
    type: "doughnut",
    data: {
      labels: ["Low Risk", "Medium Risk", "High Risk"],
      datasets: [{
        data: [data.low_risk_count, data.medium_risk_count, data.high_risk_count],
        backgroundColor: ["#10b981", "#f59e0b", "#ef4444"],
        borderWidth: 0
      }]
    },
    options: { plugins: { legend: { labels: { color: "#e2e8f0" } } } }
  });
}

function renderFeatureChart(features) {
  new Chart(document.getElementById("featureChart"), {
    type: "bar",
    data: {
      labels: features.map((f) => f.feature),
      datasets: [{
        label: "Importance",
        data: features.map((f) => f.importance),
        backgroundColor: "#3b82f6"
      }]
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "#334155" } },
        y: { ticks: { color: "#e2e8f0" }, grid: { display: false } }
      }
    }
  });
}

function renderModelTable(models) {
  const tbody = document.getElementById("model-table-body");
  tbody.innerHTML = models.map((m) => `
    <tr>
      <td><strong>${m.model}</strong></td>
      <td>${(m.accuracy * 100).toFixed(1)}%</td>
      <td><strong>${m.macro_f1}</strong></td>
      <td>${m.f1_low}</td>
      <td>${m.f1_medium}</td>
      <td>${m.f1_high}</td>
    </tr>
  `).join("");
}

function renderSampleCases(cases) {
  const tbody = document.getElementById("sample-table-body");
  tbody.innerHTML = cases.map((c) => `
    <tr>
      <td>${String(c.project_name || "Project").slice(0, 42)}</td>
      <td>${c.state}</td>
      <td>${c.sector}</td>
      <td>${Number(c.orig_cost_cr).toFixed(1)}</td>
      <td>${Number(c.physical_progress_pct).toFixed(1)}%</td>
      <td><span class="risk-pill risk-${c.actual_risk}">${c.actual_risk}</span></td>
      <td><span class="risk-pill risk-${c.predicted_risk}">${c.predicted_risk}</span></td>
      <td>${c.prob_high}%</td>
    </tr>
  `).join("");
}

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    state: document.getElementById("state").value,
    sector: document.getElementById("sector").value,
    agency: document.getElementById("agency").value,
    physical_progress_pct: parseFloat(document.getElementById("physical_progress_pct").value),
    project_age_months: parseFloat(document.getElementById("project_age_months").value),
    planned_duration_months: parseFloat(document.getElementById("planned_duration_months").value),
    orig_cost_cr: parseFloat(document.getElementById("orig_cost_cr").value),
    cost_overrun_pct: parseFloat(document.getElementById("cost_overrun_pct").value),
    expenditure_ratio: parseFloat(document.getElementById("expenditure_ratio").value),
    state_pending_cases: parseFloat(document.getElementById("state_pending_cases").value),
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const out = await res.json();

  document.getElementById("prediction-output").innerHTML = `
    <div style="margin-bottom: 0.75rem;">
      <span style="color:#94a3b8; font-size:0.85rem;">Predicted Delay Risk:</span><br/>
      <span class="risk-pill risk-${out.predicted_risk}" style="margin-top:0.4rem;">${out.predicted_risk.toUpperCase()} RISK</span>
    </div>
    <div class="prob-bar-wrap">
      ${["Low", "Medium", "High"].map((lvl) => `
        <div class="prob-row">
          <span style="width:65px;">${lvl}</span>
          <div class="prob-track">
            <div class="prob-fill" style="width:${out.probabilities[lvl]}%; background:var(--${lvl.toLowerCase()});"></div>
          </div>
          <span style="width:45px; text-align:right;">${out.probabilities[lvl]}%</span>
        </div>
      `).join("")}
    </div>
    <h3 style="font-size:0.95rem; margin:1rem 0 0.4rem; color:#e2e8f0;">Key Risk Drivers & Bottlenecks</h3>
    <ul class="drivers-list">
      ${out.bottlenecks.map((b) => `<li>${b}</li>`).join("")}
    </ul>
  `;
});

initDashboard();