"""FastAPI local Web UI for browsing fin-extract eval runs, diffs, and tool traces."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ValidationError

from fin_extract.evals.reporter import load_run_result
from fin_extract.llm.client import ExtractionResult
from fin_extract.schemas.registry import get_schema

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>fin-extract — Eval &amp; Benchmark Viewer</title>
<style>
  :root { --bg:#0d1017; --panel:#151924; --panel2:#1b2030; --border:#272e40; --text:#e8ecf4; --muted:#95a0b5; --accent:#5b8cff; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); display:flex; min-height:100vh; }
  aside { width:270px; background:var(--panel); border-right:1px solid var(--border); padding:20px 14px; display:flex; flex-direction:column; gap:10px; }
  main { flex:1; padding:24px 28px; overflow:auto; }
  h1 { font-size:1.1rem; margin:0 0 4px; display:flex; align-items:center; gap:8px; }
  h2 { font-size:1.1rem; margin:22px 0 10px; }
  .sub { color:var(--muted); font-size:0.82rem; }
  .run-item { padding:10px 12px; border-radius:8px; border:1px solid var(--border); background:var(--panel2); cursor:pointer; transition:border-color .15s; }
  .run-item:hover, .run-item.active { border-color:var(--accent); }
  .run-item .rid { font-weight:600; font-size:0.88rem; }
  .run-item .rmeta { font-size:0.76rem; color:var(--muted); margin-top:3px; }
  .toolbar { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-bottom:16px; }
  select, input, button { background:var(--panel2); color:var(--text); border:1px solid var(--border); border-radius:7px; padding:7px 10px; font-size:0.85rem; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; cursor:pointer; font-weight:600; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:18px; }
  .kpi { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
  .kpi .klabel { font-size:0.75rem; color:var(--muted); text-transform:uppercase; }
  .kpi .kval { font-size:1.15rem; font-weight:600; margin-top:4px; }
  table { width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; font-size:0.85rem; }
  th, td { padding:9px 11px; border-bottom:1px solid var(--border); text-align:left; }
  th { background:var(--panel2); color:var(--muted); font-weight:600; }
  .bar-wrap { display:flex; align-items:center; gap:8px; min-width:105px; }
  .bar { height:7px; background:var(--accent); border-radius:4px; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; background:#23293c; font-size:0.76rem; }
  .pill.tool { background:#1d3357; color:#8bb8ff; }
  details.rec { background:var(--panel); border:1px solid var(--border); border-radius:10px; margin-bottom:10px; }
  details.rec summary { padding:11px 14px; cursor:pointer; display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .rec-body { padding:0 14px 14px; border-top:1px solid var(--border); }
  .chip { padding:2px 8px; border-radius:6px; font-weight:700; font-size:0.8rem; }
  .chip.ok { background:rgba(34,197,94,.18); color:var(--ok); }
  .chip.warn { background:rgba(245,158,11,.18); color:var(--warn); }
  .chip.bad { background:rgba(239,68,68,.18); color:var(--bad); }
  tr.mismatch td { background:rgba(239,68,68,.09); }
  .badge { display:inline-block; margin:4px 6px 0 0; padding:3px 8px; border-radius:6px; font-size:0.75rem; }
  .badge.pass { background:rgba(34,197,94,.15); color:var(--ok); }
  .badge.fail { background:rgba(239,68,68,.18); color:var(--bad); }
  pre { background:#090b10; padding:10px; border-radius:8px; overflow:auto; font-size:0.77rem; color:#cbd5e1; }
  .empty { padding:40px; text-align:center; color:var(--muted); border:1px dashed var(--border); border-radius:12px; }
  .hitl-box { margin-top:12px; padding:12px; border:1px solid var(--border); border-radius:8px; background:var(--panel2); }
  .hitl-box textarea { width:100%; min-height:220px; background:#090b10; color:#e8ecf4; border:1px solid var(--border); border-radius:6px; padding:10px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:0.78rem; line-height:1.45; }
  .hitl-actions { display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; align-items:center; }
  .hitl-status { margin-top:8px; font-size:0.82rem; }
  .hitl-status.ok { color:var(--ok); }
  .hitl-status.err { color:var(--bad); }
  button.secondary { background:#23293c; border-color:var(--border); color:var(--text); cursor:pointer; }
  button.success { background:#15803d; border-color:#16a34a; color:#fff; cursor:pointer; font-weight:600; }
</style>
</head>
<body>
<aside>
  <h1>fin-extract UI</h1>
  <div class="sub">Benchmark Runs</div>
  <div id="runs-list"></div>
  <div class="sub" style="margin-top:14px;">Single Extractions</div>
  <div id="ext-list"></div>
</aside>
<main>
  <div id="content"><div class="empty">Select a benchmark run from the sidebar or run <code>fin-extract eval configs/benchmark.yaml</code>.</div></div>
</main>
<script>
let allRuns = [];
let allExtractions = [];
let currentRun = null;
let editorStore = {};

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderHitlEditor(editorKey, meta) {
  editorStore[editorKey] = meta;
  const initialJson = JSON.stringify(meta.payload || {}, null, 2);
  return `
    <details class="hitl-box">
      <summary style="cursor:pointer;font-weight:600;font-size:0.86rem;">✏️ Human-in-the-Loop Correction (Edit, Validate &amp; Save Ground Truth)</summary>
      <div style="margin-top:10px;">
        <textarea id="ta-${esc(editorKey)}">${esc(initialJson)}</textarea>
        <div class="hitl-actions">
          <button class="secondary" onclick="hitlValidate('${esc(editorKey)}')">Validate &amp; Check Math</button>
          <button class="success" onclick="hitlSave('${esc(editorKey)}', true)">Save as Ground Truth (Eval Set)</button>
          <button class="secondary" onclick="hitlSave('${esc(editorKey)}', false)">Save Corrected Copy Only</button>
        </div>
        <div id="inv-${esc(editorKey)}" style="margin-top:6px;"></div>
        <div id="st-${esc(editorKey)}" class="hitl-status"></div>
      </div>
    </details>`;
}

async function hitlValidate(editorKey) {
  const meta = editorStore[editorKey];
  const st = document.getElementById('st-' + editorKey);
  const invEl = document.getElementById('inv-' + editorKey);
  let payload;
  try {
    payload = JSON.parse(document.getElementById('ta-' + editorKey).value);
  } catch (e) {
    st.className = 'hitl-status err';
    st.textContent = 'Invalid JSON syntax: ' + e.message;
    invEl.innerHTML = '';
    return;
  }
  const res = await fetch('/api/validate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ schema_name: meta.schema_name, payload }),
  });
  const data = await res.json();
  if (data.valid) {
    const passed = (data.invariants || []).filter(c => c.passed).length;
    const total = (data.invariants || []).length;
    st.className = 'hitl-status ok';
    st.textContent = `✓ Schema valid! Accounting invariants: ${passed}/${total} passed.`;
    invEl.innerHTML = (data.invariants || []).map(c =>
      `<span class="badge ${c.passed?'pass':'fail'}" title="${esc(c.message)}">${c.passed?'✓':'✗'} ${esc(c.name)}</span>`
    ).join('');
  } else {
    st.className = 'hitl-status err';
    st.textContent = '✗ Validation failed: ' + JSON.stringify(data.errors);
    invEl.innerHTML = '';
  }
}

async function hitlSave(editorKey, saveToEvalSet) {
  const meta = editorStore[editorKey];
  const st = document.getElementById('st-' + editorKey);
  const invEl = document.getElementById('inv-' + editorKey);
  let payload;
  try {
    payload = JSON.parse(document.getElementById('ta-' + editorKey).value);
  } catch (e) {
    st.className = 'hitl-status err';
    st.textContent = 'Invalid JSON syntax: ' + e.message;
    return;
  }
  const res = await fetch('/api/corrections', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      case_id: meta.case_id,
      case_name: meta.case_name,
      schema_name: meta.schema_name,
      document_path: meta.document_path,
      corrected_data: payload,
      save_to_eval_set: saveToEvalSet,
      extraction_id: meta.extraction_id || null,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    st.className = 'hitl-status err';
    st.textContent = '✗ Could not save: ' + (data.detail ? JSON.stringify(data.detail) : res.statusText);
    return;
  }
  const passed = (data.invariants || []).filter(c => c.passed).length;
  const total = (data.invariants || []).length;
  invEl.innerHTML = (data.invariants || []).map(c =>
    `<span class="badge ${c.passed?'pass':'fail'}" title="${esc(c.message)}">${c.passed?'✓':'✗'} ${esc(c.name)}</span>`
  ).join('');
  st.className = 'hitl-status ok';
  st.textContent = saveToEvalSet
    ? `✓ Saved ground truth to ${data.expected_path} & updated manifest.json (${passed}/${total} invariants passed).`
    : `✓ Saved corrected copy to ${data.correction_path} (${passed}/${total} invariants passed).`;
}

async function loadRuns() {
  const [runsRes, extRes] = await Promise.all([fetch('/api/runs'), fetch('/api/extractions')]);
  allRuns = await runsRes.json();
  allExtractions = await extRes.json();

  const listEl = document.getElementById('runs-list');
  if (!allRuns.length) {
    listEl.innerHTML = '<div class="sub">No benchmark runs yet.</div>';
  } else {
    listEl.innerHTML = allRuns.map(r => `
      <div class="run-item ${currentRun && currentRun.run_id === r.run_id ? 'active' : ''}" onclick="selectRun('${esc(r.run_id)}')">
        <div class="rid">${esc(r.run_id)}</div>
        <div class="rmeta">${esc(r.name)}</div>
        <div class="rmeta">Top: ${(r.top_score*100).toFixed(1)}% · ${r.records_count} cells · $${r.total_cost_usd.toFixed(4)}</div>
      </div>
    `).join('');
  }

  const extEl = document.getElementById('ext-list');
  if (!allExtractions.length) {
    extEl.innerHTML = '<div class="sub">No single extractions yet.</div>';
  } else {
    extEl.innerHTML = allExtractions.map(e => `
      <div class="run-item" onclick="selectExtraction('${esc(e.id)}')">
        <div class="rid">${esc(e.file_name)}</div>
        <div class="rmeta">${esc(e.schema_name)} · ${esc(e.model)}</div>
        <div class="rmeta">${e.schema_valid ? '✓ Valid' : '✗ Invalid'} · ${e.invariants_passed}/${e.invariants_total} inv · ${e.latency_ms.toFixed(0)}ms</div>
      </div>
    `).join('');
  }

  if (!currentRun && allRuns.length) {
    selectRun(allRuns[0].run_id);
  } else if (!currentRun && allExtractions.length) {
    selectExtraction(allExtractions[0].id);
  }
}

async function selectExtraction(extId) {
  currentRun = null;
  const res = await fetch('/api/extractions/' + encodeURIComponent(extId));
  const ext = await res.json();
  const invPassed = (ext.invariants || []).filter(c => c.passed).length;
  document.getElementById('content').innerHTML = `
    <h1 style="font-size:1.4rem;">Single Extraction: ${esc(ext.source_path.split('/').pop())}</h1>
    <div class="sub">${esc(ext.schema_name)} · ${esc(ext.model)} · ${esc(ext.prompt_id)} · ${esc(ext.mode)}</div>
    <div class="kpis" style="margin-top:16px;">
      <div class="kpi"><div class="klabel">Schema Valid</div><div class="kval">${ext.schema_valid ? '✓ Passed' : '✗ Failed'}</div></div>
      <div class="kpi"><div class="klabel">Invariants</div><div class="kval">${invPassed}/${(ext.invariants||[]).length}</div></div>
      <div class="kpi"><div class="klabel">Tool Calls / Turns</div><div class="kval">${(ext.tool_calls||[]).length} / ${ext.turns}</div></div>
      <div class="kpi"><div class="klabel">Latency / Cost</div><div class="kval">${ext.latency_ms.toFixed(0)} ms · $${ext.cost_usd.toFixed(4)}</div></div>
    </div>
    ${ext.validation_error ? `<pre style="color:#fca5a5;">${esc(ext.validation_error)}</pre>` : ''}
    <h2>Accounting Invariants</h2>
    <div>${(ext.invariants||[]).map(c => `<span class="badge ${c.passed?'pass':'fail'}" title="${esc(c.message)}">${c.passed?'✓':'✗'} ${esc(c.name)}</span>`).join('') || '<span class="sub">None</span>'}</div>
    <h2>Extracted JSON</h2>
    <pre>${esc(JSON.stringify(ext.parsed_data, null, 2))}</pre>
    ${renderHitlEditor('ext_' + extId, {
      case_id: ext.source_path.split('/').pop().replace(/\\.[^.]+$/, ''),
      case_name: ext.source_path.split('/').pop(),
      schema_name: ext.schema_name,
      document_path: ext.source_path,
      payload: ext.parsed_data || {},
      extraction_id: extId,
    })}
    ${(ext.tool_calls||[]).length ? `<h2>Tool-Call Trace (${ext.tool_calls.length})</h2><pre>${esc(JSON.stringify(ext.tool_calls, null, 2))}</pre>` : ''}
  `;
}

async function selectRun(runId) {
  const res = await fetch('/api/runs/' + encodeURIComponent(runId));
  currentRun = await res.json();
  document.querySelectorAll('.run-item').forEach(el => {
    el.classList.toggle('active', el.querySelector('.rid').textContent === runId);
  });
  renderRun(currentRun);
}

function renderRun(run) {
  const best = run.leaderboard[0];
  const totalCost = run.leaderboard.reduce((a, b) => a + b.total_cost_usd, 0);
  const avgLat = run.leaderboard.length ? run.leaderboard.reduce((a, b) => a + b.avg_latency_ms, 0) / run.leaderboard.length : 0;
  const schemas = [...new Set(run.records.map(r => r.schema_name))];
  const models = [...new Set(run.records.map(r => r.extraction.model))];

  const compareOpts = allRuns.filter(r => r.run_id !== run.run_id)
    .map(r => `<option value="${esc(r.run_id)}">${esc(r.run_id)} (${(r.top_score*100).toFixed(1)}%)</option>`).join('');

  document.getElementById('content').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
      <div>
        <h1 style="font-size:1.4rem;">${esc(run.name)}</h1>
        <div class="sub">Run <code>${esc(run.run_id)}</code> · ${esc(run.created_at)}</div>
      </div>
      <div class="toolbar" style="margin:0;">
        ${compareOpts ? `<select id="cmp-select"><option value="">Compare with run...</option>${compareOpts}</select><button class="primary" onclick="runCompare()">Compare</button>` : ''}
        <a href="/api/runs/${esc(run.run_id)}/report" target="_blank"><button>Open Static HTML</button></a>
      </div>
    </div>

    <div id="compare-box" style="margin-top:14px;"></div>

    <div class="kpis" style="margin-top:16px;">
      <div class="kpi"><div class="klabel">Top Combo</div><div class="kval">${best ? esc(best.model) + ' (' + (best.overall_score*100).toFixed(1) + '%)' : 'N/A'}</div></div>
      <div class="kpi"><div class="klabel">Evaluated Cells</div><div class="kval">${run.records.length}</div></div>
      <div class="kpi"><div class="klabel">Total Cost</div><div class="kval">$${totalCost.toFixed(4)}</div></div>
      <div class="kpi"><div class="klabel">Mean Latency</div><div class="kval">${avgLat.toFixed(0)} ms</div></div>
    </div>

    <h2>Model × Prompt Leaderboard</h2>
    <table>
      <thead><tr><th>Model</th><th>Prompt</th><th>Mode</th><th>PDF</th><th>Overall</th><th>Valid</th><th>Scalar</th><th>List F1</th><th>Invariants</th><th>Tools</th><th>Avg ms</th><th>Cost</th></tr></thead>
      <tbody>
        ${run.leaderboard.map(r => `
          <tr>
            <td><strong>${esc(r.model)}</strong></td>
            <td><span class="pill">${esc(r.prompt_id)}</span></td>
            <td><span class="pill ${r.mode === 'tool_assisted' ? 'tool' : ''}">${esc(r.mode)}</span></td>
            <td>${esc(r.pdf_mode)}</td>
            <td><div class="bar-wrap"><div class="bar" style="width:${(r.overall_score*100).toFixed(1)}%"></div><span>${(r.overall_score*100).toFixed(1)}%</span></div></td>
            <td>${(r.schema_valid_rate*100).toFixed(0)}%</td>
            <td>${(r.scalar_accuracy*100).toFixed(1)}%</td>
            <td>${(r.list_f1*100).toFixed(1)}%</td>
            <td>${(r.invariant_pass_rate*100).toFixed(1)}%</td>
            <td>${r.avg_tool_calls.toFixed(1)}</td>
            <td>${r.avg_latency_ms.toFixed(0)}</td>
            <td>$${r.total_cost_usd.toFixed(4)}</td>
          </tr>`).join('')}
      </tbody>
    </table>

    <h2>Document Diffs &amp; Tool Traces</h2>
    <div class="toolbar">
      <select id="f-schema" onchange="renderRecords()"><option value="">All Schemas</option>${schemas.map(s => `<option value="${esc(s)}">${esc(s)}</option>`).join('')}</select>
      <select id="f-model" onchange="renderRecords()"><option value="">All Models</option>${models.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join('')}</select>
      <label class="sub"><input type="checkbox" id="f-fail" onchange="renderRecords()" /> Failures only (&lt;100%)</label>
    </div>
    <div id="records-box"></div>
  `;
  renderRecords();
}

function renderRecords() {
  if (!currentRun) return;
  const fSchema = document.getElementById('f-schema').value;
  const fModel = document.getElementById('f-model').value;
  const fFail = document.getElementById('f-fail').checked;

  const filtered = currentRun.records.filter(r =>
    (!fSchema || r.schema_name === fSchema) &&
    (!fModel || r.extraction.model === fModel) &&
    (!fFail || r.score.overall_score < 0.999)
  );

  document.getElementById('records-box').innerHTML = filtered.map((rec, idx) => {
    const cls = rec.score.overall_score >= 0.9 ? 'ok' : (rec.score.overall_score >= 0.6 ? 'warn' : 'bad');
    const edKey = 'rec_' + idx + '_' + rec.case_id.replace(/[^a-zA-Z0-9_]/g, '_');
    return `
      <details class="rec">
        <summary>
          <span class="chip ${cls}">${(rec.score.overall_score*100).toFixed(1)}%</span>
          <strong>${esc(rec.case_name)}</strong>
          <span class="sub">${esc(rec.schema_name)} · ${esc(rec.extraction.model)} · ${esc(rec.extraction.prompt_id)} · ${esc(rec.extraction.mode)} · ${rec.extraction.latency_ms.toFixed(0)}ms · ${rec.extraction.tool_calls.length} tools</span>
        </summary>
        <div class="rec-body">
          ${rec.extraction.validation_error ? `<pre style="color:#fca5a5;">${esc(rec.extraction.validation_error)}</pre>` : ''}
          <div>${rec.score.invariants.map(c => `<span class="badge ${c.passed?'pass':'fail'}" title="${esc(c.message)}">${c.passed?'✓':'✗'} ${esc(c.name)}</span>`).join('')}</div>
          <h4 style="color:var(--muted);margin:12px 0 6px;">Scalar Field Diffs</h4>
          <table>
            <thead><tr><th>Field</th><th>Expected</th><th>Predicted</th><th>Reason</th></tr></thead>
            <tbody>${rec.score.field_diffs.map(d => `<tr class="${d.matched?'':'mismatch'}"><td>${esc(d.field)}</td><td><code>${esc(d.expected)}</code></td><td><code>${esc(d.actual)}</code></td><td>${esc(d.reason)}</td></tr>`).join('')}</tbody>
          </table>
          ${rec.score.list_metrics.length ? `
          <h4 style="color:var(--muted);margin:12px 0 6px;">Line Items / Transactions</h4>
          <table>
            <thead><tr><th>Field</th><th>Matched</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
            <tbody>${rec.score.list_metrics.map(m => `<tr><td>${esc(m.field)}</td><td>${m.matched_count}/${m.expected_count} (pred ${m.predicted_count})</td><td>${(m.precision*100).toFixed(1)}%</td><td>${(m.recall*100).toFixed(1)}%</td><td><strong>${(m.f1*100).toFixed(1)}%</strong></td></tr>`).join('')}</tbody>
          </table>` : ''}
          ${rec.extraction.parsed_data ? `<details style="margin-top:10px;"><summary class="sub">Extracted JSON</summary><pre>${esc(JSON.stringify(rec.extraction.parsed_data, null, 2))}</pre></details>` : ''}
          ${renderHitlEditor(edKey, {
            case_id: rec.case_id,
            case_name: rec.case_name,
            schema_name: rec.schema_name,
            document_path: rec.document_path,
            payload: rec.extraction.parsed_data || {},
          })}
          ${rec.extraction.tool_calls.length ? `<details style="margin-top:10px;"><summary class="sub">Tool-Call Trace (${rec.extraction.tool_calls.length})</summary><pre>${esc(JSON.stringify(rec.extraction.tool_calls, null, 2))}</pre></details>` : ''}
        </div>
      </details>`;
  }).join('') || '<div class="empty">No matching records.</div>';
}

async function runCompare() {
  const other = document.getElementById('cmp-select').value;
  if (!other || !currentRun) return;
  const res = await fetch(`/api/compare?run_a=${encodeURIComponent(other)}&run_b=${encodeURIComponent(currentRun.run_id)}`);
  const data = await res.json();
  document.getElementById('compare-box').innerHTML = `
    <h2>Comparison: ${esc(data.run_a)} → ${esc(data.run_b)}</h2>
    <table>
      <thead><tr><th>Model / Prompt / Mode</th><th>Score A</th><th>Score B</th><th>Delta</th><th>Latency Δ</th><th>Cost Δ</th></tr></thead>
      <tbody>${data.rows.map(r => `
        <tr>
          <td>${esc(r.label)}</td>
          <td>${r.score_a !== null ? (r.score_a*100).toFixed(1)+'%' : '—'}</td>
          <td>${r.score_b !== null ? (r.score_b*100).toFixed(1)+'%' : '—'}</td>
          <td style="color:${r.score_delta >= 0 ? 'var(--ok)' : 'var(--bad)'};font-weight:600;">${r.score_delta !== null ? (r.score_delta*100 >= 0 ? '+' : '') + (r.score_delta*100).toFixed(1)+'%' : '—'}</td>
          <td>${r.latency_delta_ms !== null ? (r.latency_delta_ms >= 0 ? '+' : '') + r.latency_delta_ms.toFixed(0)+' ms' : '—'}</td>
          <td>${r.cost_delta_usd !== null ? (r.cost_delta_usd >= 0 ? '+' : '') + '$'+r.cost_delta_usd.toFixed(4) : '—'}</td>
        </tr>`).join('')}</tbody>
    </table>`;
}

loadRuns();
</script>
</body>
</html>
"""


class ValidateRequest(BaseModel):
    schema_name: str
    payload: dict[str, Any]


class CorrectionRequest(BaseModel):
    case_id: str
    case_name: str | None = None
    schema_name: str
    document_path: str
    corrected_data: dict[str, Any]
    save_to_eval_set: bool = True
    extraction_id: str | None = None


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return slug or "corrected"


def create_app(
    runs_dir: str | Path = "runs",
    eval_dir: str | Path = "data/eval_set",
) -> FastAPI:
    """Create the FastAPI app serving the local fin-extract eval viewer."""
    base_dir = Path(runs_dir)
    eval_base = Path(eval_dir)
    app = FastAPI(title="fin-extract Web UI", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _DASHBOARD_HTML

    @app.get("/api/runs")
    async def list_runs() -> list[dict[str, Any]]:
        if not base_dir.exists():
            return []
        summaries: list[dict[str, Any]] = []
        for child in sorted(base_dir.iterdir(), reverse=True):
            res_file = child / "results.json"
            if not child.is_dir() or not res_file.exists():
                continue
            try:
                run = load_run_result(res_file)
                top = run.leaderboard[0].overall_score if run.leaderboard else 0.0
                total_cost = sum(r.total_cost_usd for r in run.leaderboard)
                summaries.append(
                    {
                        "run_id": run.run_id,
                        "name": run.name,
                        "created_at": run.created_at,
                        "top_score": top,
                        "total_cost_usd": round(total_cost, 6),
                        "records_count": len(run.records),
                    }
                )
            except Exception:
                continue
        return summaries

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        res_file = base_dir / run_id / "results.json"
        if not res_file.exists():
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return load_run_result(res_file).model_dump()

    @app.get("/api/runs/{run_id}/report", response_class=HTMLResponse)
    async def get_static_report(run_id: str) -> str:
        report_file = base_dir / run_id / "report.html"
        if not report_file.exists():
            raise HTTPException(status_code=404, detail=f"HTML report for {run_id!r} not found")
        return report_file.read_text(encoding="utf-8")

    @app.get("/api/compare")
    async def compare_runs(
        run_a: str = Query(...),
        run_b: str = Query(...),
    ) -> dict[str, Any]:
        file_a = base_dir / run_a / "results.json"
        file_b = base_dir / run_b / "results.json"
        if not file_a.exists() or not file_b.exists():
            raise HTTPException(status_code=404, detail="One or both run IDs not found")

        ra = load_run_result(file_a)
        rb = load_run_result(file_b)
        map_a = {(r.model, r.prompt_id, r.mode, r.pdf_mode): r for r in ra.leaderboard}
        map_b = {(r.model, r.prompt_id, r.mode, r.pdf_mode): r for r in rb.leaderboard}
        rows = []
        for key in sorted(set(map_a) | set(map_b)):
            a, b = map_a.get(key), map_b.get(key)
            rows.append(
                {
                    "label": f"{key[0]} | {key[1]} | {key[2]} ({key[3]})",
                    "score_a": a.overall_score if a else None,
                    "score_b": b.overall_score if b else None,
                    "score_delta": round(b.overall_score - a.overall_score, 4) if (a and b) else None,
                    "latency_delta_ms": round(b.avg_latency_ms - a.avg_latency_ms, 2) if (a and b) else None,
                    "cost_delta_usd": round(b.total_cost_usd - a.total_cost_usd, 6) if (a and b) else None,
                }
            )
        return {"run_a": run_a, "run_b": run_b, "rows": rows}

    @app.get("/api/extractions")
    async def list_extractions() -> list[dict[str, Any]]:
        ext_dir = base_dir / "extractions"
        if not ext_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for f in sorted(ext_dir.glob("*.json"), reverse=True):
            try:
                ext = ExtractionResult.model_validate_json(f.read_text(encoding="utf-8"))
                items.append(
                    {
                        "id": f.stem,
                        "file_name": Path(ext.source_path).name,
                        "schema_name": ext.schema_name,
                        "model": ext.model,
                        "prompt_id": ext.prompt_id,
                        "mode": ext.mode,
                        "schema_valid": ext.schema_valid,
                        "invariants_passed": sum(1 for c in ext.invariants if c.passed),
                        "invariants_total": len(ext.invariants),
                        "latency_ms": ext.latency_ms,
                        "cost_usd": ext.cost_usd,
                    }
                )
            except Exception:
                continue
        return items

    @app.get("/api/extractions/{ext_id}")
    async def get_extraction(ext_id: str) -> dict[str, Any]:
        target = base_dir / "extractions" / f"{ext_id}.json"
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Extraction {ext_id!r} not found")
        return ExtractionResult.model_validate_json(target.read_text(encoding="utf-8")).model_dump()

    @app.post("/api/validate")
    async def validate_payload(req: ValidateRequest) -> dict[str, Any]:
        try:
            schema_cls = get_schema(req.schema_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            model = schema_cls.model_validate(req.payload)
        except ValidationError as exc:
            return {
                "valid": False,
                "errors": [
                    {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]}
                    for e in exc.errors()
                ],
                "invariants": [],
            }
        checks = [c.model_dump() for c in model.check_invariants()]
        return {"valid": True, "errors": [], "invariants": checks}

    @app.post("/api/corrections")
    async def save_correction(req: CorrectionRequest) -> dict[str, Any]:
        try:
            schema_cls = get_schema(req.schema_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            validated = schema_cls.model_validate(req.corrected_data)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=[
                    {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]}
                    for e in exc.errors()
                ],
            ) from exc

        normalized_json = validated.model_dump_json(indent=2)
        normalized_dict = json.loads(normalized_json)
        invariants = validated.check_invariants()

        # 1. Always save a timestamped corrected snapshot under runs/corrections/
        corr_dir = base_dir / "corrections"
        corr_dir.mkdir(parents=True, exist_ok=True)
        slug = _safe_slug(req.case_id)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        corr_path = corr_dir / f"{slug}_{ts}.json"
        corr_path.write_text(normalized_json, encoding="utf-8")

        # 2. If correcting a saved single extraction, update it in place so the UI reflects the fix
        if req.extraction_id:
            ext_file = base_dir / "extractions" / f"{req.extraction_id}.json"
            if ext_file.exists():
                ext_obj = ExtractionResult.model_validate_json(ext_file.read_text(encoding="utf-8"))
                ext_obj.parsed_data = normalized_dict
                ext_obj.schema_valid = True
                ext_obj.validation_error = None
                ext_obj.invariants = invariants
                ext_file.write_text(ext_obj.model_dump_json(indent=2), encoding="utf-8")

        expected_path_str: str | None = None
        manifest_updated = False

        # 3. Optionally promote to data/eval_set/expected/ and update manifest.json
        if req.save_to_eval_set:
            exp_dir = eval_base / "expected"
            exp_dir.mkdir(parents=True, exist_ok=True)
            exp_file = exp_dir / f"{slug}.json"
            exp_file.write_text(normalized_json, encoding="utf-8")
            expected_path_str = str(exp_file)

            manifest_file = eval_base / "manifest.json"
            if manifest_file.exists():
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            else:
                manifest = {"cases": []}

            cases = manifest.setdefault("cases", [])
            rel_expected = f"expected/{slug}.json"
            doc_resolved = Path(req.document_path).resolve()
            try:
                rel_doc = os.path.relpath(doc_resolved, eval_base.resolve())
            except ValueError:
                rel_doc = str(doc_resolved)

            matched_case = None
            for c in cases:
                if c.get("id") == req.case_id:
                    matched_case = c
                    break
                try:
                    if (eval_base / c.get("document", "")).resolve() == doc_resolved:
                        matched_case = c
                        break
                except Exception:
                    continue

            if matched_case is not None:
                matched_case["expected"] = rel_expected
            else:
                cases.append(
                    {
                        "id": slug,
                        "name": req.case_name or Path(req.document_path).name,
                        "schema": req.schema_name,
                        "document": rel_doc,
                        "expected": rel_expected,
                        "tags": [Path(req.document_path).suffix.lstrip("."), req.schema_name, "hitl"],
                    }
                )

            manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            manifest_updated = True

        return {
            "saved": True,
            "correction_path": str(corr_path),
            "expected_path": expected_path_str,
            "manifest_updated": manifest_updated,
            "invariants": [c.model_dump() for c in invariants],
        }

    return app
