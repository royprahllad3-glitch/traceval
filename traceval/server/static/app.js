const state = {
  runs: [],
  activeRun: null,
  selectedTaskId: null,
  selectedTrialIndex: 0,
  filter: "all",
};

const $ = (id) => document.getElementById(id);

function pct(val) {
  return `${(Number(val || 0) * 100).toFixed(1)}%`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function passBadgeClass(rate) {
  if (rate >= 0.99) return "badge-green";
  if (rate > 0) return "badge-yellow";
  return "badge-red";
}

async function fetchJson(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Request failed");
  return data;
}

async function loadRuns(selectRunId = null) {
  state.runs = await fetchJson("/api/runs");
  renderRunsSidebar();
  populateDiffSelectors();
  if (state.runs.length > 0) {
    const targetId = selectRunId || state.runs[0].run_id;
    await selectRun(targetId);
  }
}

function renderRunsSidebar() {
  const container = $("runs-list");
  if (!state.runs.length) {
    container.innerHTML = `<div class="empty-state">No runs yet. Click + Run Evaluation.</div>`;
    return;
  }
  container.innerHTML = state.runs
    .map((r) => {
      const active = state.activeRun && state.activeRun.run_id === r.run_id ? "active" : "";
      return `
        <div class="run-item ${active}" data-run-id="${r.run_id}">
          <div class="run-item-top">
            <span>${escapeHtml(r.model_id)}</span>
            <span class="badge ${passBadgeClass(r.pass_at_1)}">${pct(r.pass_at_1)}</span>
          </div>
          <div class="run-item-meta">
            <span>${escapeHtml(r.suite)} • k=${r.trials_per_task}</span>
            <span>pass^k ${pct(r.pass_pow_k)}</span>
          </div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".run-item").forEach((el) => {
    el.addEventListener("click", () => selectRun(el.dataset.runId));
  });
}

async function selectRun(runId) {
  state.activeRun = await fetchJson(`/api/runs/${runId}`);
  renderRunsSidebar();
  renderRunHeader();
  renderKPIs();

  const aggs = state.activeRun.task_aggregates || [];
  if (aggs.length) {
    if (!aggs.some((a) => a.task_id === state.selectedTaskId)) {
      state.selectedTaskId = aggs[0].task_id;
      state.selectedTrialIndex = 0;
    }
  } else {
    state.selectedTaskId = null;
  }
  renderTasksTable();
  renderTraceInspector();
}

function renderRunHeader() {
  const r = state.activeRun;
  $("run-title").textContent = `${r.model_id} — ${r.suite} suite`;
  $("run-subtitle").textContent = r.notes || `Run ID ${r.run_id} • ${r.total_tasks} tasks × ${r.trials_per_task} trials`;
  $("topbar-badges").innerHTML = `
    <span class="badge badge-accent">${escapeHtml(r.provider)}</span>
    <span class="badge badge-neutral">${r.total_tokens.toLocaleString()} tokens</span>
    <span class="badge badge-neutral">$${r.total_cost_usd.toFixed(4)}</span>
  `;
}

function renderKPIs() {
  const r = state.activeRun;
  const k = r.trials_per_task;
  const cards = [
    { label: "pass@1", value: pct(r.pass_at_1), sub: `${r.passed_trials}/${r.total_trials} trials passed` },
    { label: `pass@${k}`, value: pct(r.pass_at_k), sub: "≥1 trial succeeds" },
    { label: `pass^${k}`, value: pct(r.pass_pow_k), sub: "All trials succeed (consistency)" },
    { label: "Avg Composite Score", value: r.avg_score.toFixed(3), sub: `95% CI [${r.score_ci_low.toFixed(3)}, ${r.score_ci_high.toFixed(3)}]` },
    { label: "Trajectory Efficiency", value: pct(r.avg_efficiency), sub: `${r.avg_turns.toFixed(1)} avg turns` },
    { label: "Avg Latency", value: `${Math.round(r.avg_latency_ms)} ms`, sub: `Total $${r.total_cost_usd.toFixed(4)}` },
  ];
  $("kpi-grid").innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(c.label)}</div>
        <div class="kpi-value">${escapeHtml(c.value)}</div>
        <div class="kpi-sub">${escapeHtml(c.sub)}</div>
      </div>`
    )
    .join("");
}

function renderTasksTable() {
  const r = state.activeRun;
  if (!r) return;
  const tbody = $("tasks-tbody");
  const filtered = (r.task_aggregates || []).filter((agg) => {
    if (state.filter === "passed") return agg.pass_rate === 1;
    if (state.filter === "flaky") return agg.pass_rate > 0 && agg.pass_rate < 1;
    if (state.filter === "failed") return agg.pass_rate === 0;
    return true;
  });

  tbody.innerHTML = filtered
    .map((agg) => {
      const trials = r.results.filter((x) => x.task_id === agg.task_id);
      const dots = trials
        .map(
          (t) =>
            `<span class="trial-dot ${t.passed ? "pass" : "fail"}" title="Trial ${t.trial_index + 1}">${
              t.passed ? "✓" : "✗"
            }</span>`
        )
        .join("");
      const sel = state.selectedTaskId === agg.task_id ? "selected" : "";
      return `
        <tr class="${sel}" data-task-id="${agg.task_id}">
          <td>
            <div style="font-weight:600">${escapeHtml(agg.task_title)}</div>
            <div class="muted small">${escapeHtml(agg.task_id)}</div>
          </td>
          <td><span class="badge badge-neutral">${escapeHtml(agg.difficulty)}</span></td>
          <td><div class="trial-dots">${dots}</div></td>
          <td>${pct(agg.pass_at_k)}</td>
          <td>${pct(agg.pass_pow_k)}</td>
          <td><span class="badge ${passBadgeClass(agg.pass_rate)}">${agg.avg_score.toFixed(3)}</span></td>
          <td>${pct(agg.avg_efficiency)}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.selectedTaskId = tr.dataset.taskId;
      state.selectedTrialIndex = 0;
      renderTasksTable();
      renderTraceInspector();
    });
  });
}

function renderTraceInspector() {
  const r = state.activeRun;
  if (!r || !state.selectedTaskId) return;
  const trials = r.results.filter((x) => x.task_id === state.selectedTaskId);
  if (!trials.length) return;
  const trial = trials[Math.min(state.selectedTrialIndex, trials.length - 1)];

  $("trace-title").textContent = `${trial.task_id}: ${trial.task_title}`;
  $("trace-meta").textContent = `Status: ${trial.status} • Score: ${trial.composite_score.toFixed(3)} • ${trial.turns_used} turns • ${trial.tool_call_count} tool calls • ${trial.total_tokens} tokens`;

  $("trial-tabs").innerHTML = trials
    .map(
      (t, i) => `
      <button class="pill ${i === state.selectedTrialIndex ? "active" : ""}" data-trial-idx="${i}">
        Trial ${i + 1} ${t.passed ? "✓" : "✗"}
      </button>`
    )
    .join("");

  $("trial-tabs").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedTrialIndex = Number(btn.dataset.trialIdx);
      renderTraceInspector();
    });
  });

  const gradersHtml = (trial.grader_results || [])
    .map(
      (g) => `
      <div class="grader-row">
        <div>
          <div style="font-weight:600; font-size:13px">${escapeHtml(g.grader_name)} <span class="badge badge-neutral">${escapeHtml(g.grader_type)}</span></div>
          <div class="muted small">${escapeHtml(g.reason)}</div>
        </div>
        <span class="badge ${g.passed ? "badge-green" : "badge-red"}">${g.score.toFixed(2)}</span>
      </div>`
    )
    .join("");

  const stepsHtml = (trial.steps || [])
    .map((s) => {
      const callsHtml = (s.tool_calls || [])
        .map((tc) => {
          const res = (s.tool_results || []).find((x) => x.call_id === tc.id);
          const errClass = res && res.is_error ? "error" : "";
          return `
            <div class="tool-block"><strong>→ ${escapeHtml(tc.name)}</strong>(${escapeHtml(JSON.stringify(tc.arguments))})</div>
            ${res ? `<div class="tool-block ${errClass}"><strong>← output</strong> (${res.latency_ms}ms): ${escapeHtml(JSON.stringify(res.output, null, 2))}</div>` : ""}
          `;
        })
        .join("");

      return `
        <div class="step-card">
          <div class="step-header">
            <span>Turn ${s.turn}</span>
            <span class="muted small">${s.latency_ms}ms • ${s.usage.total_tokens} tok</span>
          </div>
          ${s.assistant_content ? `<div style="font-size:13px">${escapeHtml(s.assistant_content)}</div>` : ""}
          ${callsHtml}
        </div>
      `;
    })
    .join("");

  $("trace-body").innerHTML = `
    <div class="sub-section">
      <div class="sub-title">Multi-Layer Grader Breakdown</div>
      ${gradersHtml}
    </div>
    <div class="sub-section">
      <div class="sub-title">Execution Trajectory (${trial.steps.length} turns)</div>
      ${stepsHtml || '<div class="muted">No steps recorded.</div>'}
    </div>
    <div class="sub-section">
      <div class="sub-title">Environment State Snapshot (Before vs After)</div>
      <div class="state-grid">
        <div>
          <div class="muted small" style="margin-bottom:4px">Initial State</div>
          <pre class="state-pre">${escapeHtml(JSON.stringify(trial.initial_env_state, null, 2))}</pre>
        </div>
        <div>
          <div class="muted small" style="margin-bottom:4px">Final State</div>
          <pre class="state-pre">${escapeHtml(JSON.stringify(trial.final_env_state, null, 2))}</pre>
        </div>
      </div>
    </div>
  `;
}

function populateDiffSelectors() {
  const opts = state.runs
    .map((r) => `<option value="${r.run_id}">${escapeHtml(r.model_id)} (${r.suite} • ${pct(r.pass_at_1)} • ${r.run_id})</option>`)
    .join("");
  $("diff-baseline").innerHTML = opts;
  $("diff-candidate").innerHTML = opts;
  if (state.runs.length >= 2) {
    $("diff-baseline").selectedIndex = state.runs.length - 1;
    $("diff-candidate").selectedIndex = 0;
  }
}

async function computeDiff() {
  const base = $("diff-baseline").value;
  const cand = $("diff-candidate").value;
  if (!base || !cand) return;
  const d = await fetchJson(`/api/diff?baseline=${encodeURIComponent(base)}&candidate=${encodeURIComponent(cand)}`);
  const renderItems = (items, cls, sign) =>
    items
      .map(
        (i) => `
      <div class="diff-item">
        <span><strong>${escapeHtml(i.task_id)}</strong> — ${escapeHtml(i.task_title)}</span>
        <span class="badge ${cls}">${i.baseline_score.toFixed(3)} → ${i.candidate_score.toFixed(3)} (${sign}${i.score_delta.toFixed(3)})</span>
      </div>`
      )
      .join("");

  $("diff-results").innerHTML = `
    <div class="diff-summary-row">
      <span class="badge ${d.pass_at_1_delta >= 0 ? "badge-green" : "badge-red"}">Δ pass@1: ${(d.pass_at_1_delta * 100).toFixed(1)}%</span>
      <span class="badge ${d.pass_pow_k_delta >= 0 ? "badge-green" : "badge-red"}">Δ pass^k: ${(d.pass_pow_k_delta * 100).toFixed(1)}%</span>
      <span class="badge ${d.avg_score_delta >= 0 ? "badge-green" : "badge-red"}">Δ Score: ${d.avg_score_delta >= 0 ? "+" : ""}${d.avg_score_delta.toFixed(3)}</span>
      <span class="badge badge-neutral">Regressions: ${d.regressions.length}</span>
      <span class="badge badge-neutral">Improvements: ${d.improvements.length}</span>
    </div>
    ${d.regressions.length ? `<div class="sub-title" style="color:var(--red)">Regressions</div>${renderItems(d.regressions, "badge-red", "")}` : ""}
    ${d.improvements.length ? `<div class="sub-title" style="color:var(--green);margin-top:8px">Improvements</div>${renderItems(d.improvements, "badge-green", "+")}` : ""}
    ${!d.regressions.length && !d.improvements.length ? `<div class="muted">No score regressions or improvements across shared tasks.</div>` : ""}
  `;
}

function wireEvents() {
  document.querySelectorAll(".filter-pills .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-pills .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.filter = btn.dataset.filter;
      renderTasksTable();
    });
  });

  $("btn-toggle-diff").addEventListener("click", () => {
    $("diff-panel").classList.toggle("hidden");
    if (!$("diff-panel").classList.contains("hidden") && state.runs.length >= 2) {
      computeDiff();
    }
  });
  $("btn-run-diff").addEventListener("click", computeDiff);

  $("btn-launch-modal").addEventListener("click", () => $("launch-modal").classList.remove("hidden"));
  $("btn-close-modal").addEventListener("click", () => $("launch-modal").classList.add("hidden"));
  $("btn-cancel-modal").addEventListener("click", () => $("launch-modal").classList.add("hidden"));

  $("form-provider").addEventListener("change", (e) => {
    const defaults = {
      mock: "mock-frontier",
      openai: "gpt-4o-mini",
      anthropic: "claude-3-5-sonnet-latest",
      gemini: "gemini-2.5-flash",
      ollama: "llama3.1:8b",
    };
    $("form-model").value = defaults[e.target.value] || "mock-frontier";
  });

  $("launch-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = $("launch-error");
    errEl.classList.add("hidden");
    const submitBtn = $("btn-submit-run");
    submitBtn.disabled = true;
    submitBtn.textContent = "Running...";

    const fd = new FormData(e.target);
    const body = {
      suite: fd.get("suite"),
      provider: fd.get("provider"),
      model_id: fd.get("model_id"),
      trials_per_task: Number(fd.get("trials_per_task")),
      concurrency: Number(fd.get("concurrency")),
      use_judge: fd.get("use_judge") === "on",
      notes: fd.get("notes") || "",
    };

    try {
      const created = await fetchJson("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      $("launch-modal").classList.add("hidden");
      await loadRuns(created.run_id);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Run Evaluation";
    }
  });
}

wireEvents();
loadRuns();
