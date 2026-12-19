import json
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.inference import (
    load_bundle,
    load_scenarios_df,
    get_ui_schema,
    score_from_form,
    parse_case_text,
)

PORT = 8501


def load_runtime_state():
    """Loads saved joblib underwriting models and form schemas for both loan products."""
    bundles = {}
    scenarios = {}
    ui_schemas = {}
    for prefix in ('hc', 'kiva'):
        b = load_bundle(prefix)
        s_df = load_scenarios_df(prefix)
        bundles[prefix] = b
        scenarios[prefix] = s_df
        ui_schemas[prefix] = get_ui_schema(b, s_df)

    payload = {
        'ui_schema': ui_schemas,
        'hc': {
            'name': 'Retail Bank Loan Underwriting',
            'subtitle': 'Calibrated Fair GLM (Home Credit Default Risk, lambda=25)',
            'prefix': 'hc',
            'cutoff_pct': round(bundles['hc']['thresholds_80']['Fair GLM + Guard (Platt)'] * 100.0, 2),
        },
        'kiva': {
            'name': 'Microfinance Loan Screening',
            'subtitle': 'Calibrated Fair GLM (Kiva Microfinance, lambda=3)',
            'prefix': 'kiva',
            'cutoff_pct': round(bundles['kiva']['thresholds_80']['Fair GLM + Guard (Platt)'] * 100.0, 2),
        },
    }
    return payload, bundles, scenarios


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>FairLend Underwriting — Automated Credit Decision Portal</title>
<style>
  :root {
    --bg: #f1f5f9;
    --surface: #ffffff;
    --surface-alt: #f8fafc;
    --navy: #0f172a;
    --navy-mid: #1e3a5f;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --text: #0f172a;
    --muted: #64748b;
    --primary: #0f4c81;
    --primary-hover: #0a365c;
    --approve: #059669;
    --approve-bg: #ecfdf5;
    --approve-border: #a7f3d0;
    --decline: #dc2626;
    --decline-bg: #fef2f2;
    --decline-border: #fecaca;
    --amber: #b45309;
    --amber-bg: #fffbeb;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 14px rgba(15, 23, 42, 0.04);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    font-variant-numeric: tabular-nums;
  }
  header {
    background: linear-gradient(120deg, var(--navy) 0%, var(--navy-mid) 100%);
    color: #fff;
    padding: 18px 28px;
    border-bottom: 3px solid #0ea5e9;
  }
  .header-inner {
    max-width: 1380px; margin: 0 auto;
    display: flex; flex-wrap: wrap; gap: 16px; align-items: center; justify-content: space-between;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-mark {
    width: 38px; height: 38px; border-radius: 9px; background: #0ea5e9; color: #082f49;
    display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 1.05rem;
  }
  header h1 { margin: 0; font-size: 1.32rem; font-weight: 700; letter-spacing: -0.01em; }
  header p { margin: 2px 0 0; font-size: 0.85rem; color: #cbd5e1; }
  .ds-switch { display: flex; gap: 8px; flex-wrap: wrap; }
  .ds-btn {
    background: rgba(255,255,255,0.10); color: #e2e8f0; border: 1px solid rgba(255,255,255,0.22);
    padding: 9px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.86rem;
    transition: all 0.15s ease;
  }
  .ds-btn:hover { background: rgba(255,255,255,0.18); }
  .ds-btn.active { background: #ffffff; color: var(--navy); border-color: #ffffff; }

  main { max-width: 1380px; margin: 0 auto; padding: 22px 24px 56px; }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px; box-shadow: var(--shadow); margin-bottom: 18px;
  }
  .card-title {
    margin: 0 0 4px; font-size: 1.06rem; font-weight: 700; color: var(--navy);
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  }
  .card-sub { margin: 0 0 14px; font-size: 0.86rem; color: var(--muted); }

  .case-box {
    display: grid; grid-template-columns: 1fr auto; gap: 12px; align-items: stretch;
  }
  @media (max-width: 760px) { .case-box { grid-template-columns: 1fr; } }
  textarea#case-text {
    width: 100%; min-height: 66px; resize: vertical; padding: 11px 14px;
    border-radius: 8px; border: 1px solid var(--border-strong); background: var(--surface-alt);
    font-family: inherit; font-size: 0.92rem; color: var(--text);
  }
  textarea#case-text:focus, input:focus, select:focus {
    outline: 2px solid #0ea5e9; outline-offset: 1px; border-color: #0ea5e9; background: #fff;
  }
  .btn {
    border: 1px solid var(--border-strong); background: var(--surface); color: var(--navy);
    padding: 9px 15px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.86rem;
    transition: all 0.15s ease;
  }
  .btn:hover { background: var(--surface-alt); border-color: var(--primary); }
  .btn-primary { background: var(--primary); color: #fff; border-color: var(--primary); }
  .btn-primary:hover { background: var(--primary-hover); border-color: var(--primary-hover); }

  .sample-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; }
  .pill {
    font-size: 0.78rem; padding: 4px 10px; border-radius: 999px; cursor: pointer;
    background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; font-weight: 600;
  }
  .pill:hover { background: #dbeafe; }
  .parsed-strip {
    margin-top: 10px; padding: 8px 12px; border-radius: 8px; font-size: 0.82rem;
    background: #f0fdf4; border: 1px solid #bbf7d0; color: #166534; display: none;
  }

  .workbench { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 18px; align-items: start; }
  @media (max-width: 1020px) { .workbench { grid-template-columns: 1fr; } }

  .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 11px; }
  .field label {
    display: block; font-size: 0.78rem; font-weight: 600; color: var(--muted); margin-bottom: 4px;
  }
  .field input, .field select {
    width: 100%; padding: 8px 10px; border-radius: 7px; border: 1px solid var(--border-strong);
    background: var(--surface-alt); color: var(--text); font-size: 0.9rem;
  }
  .section-hdr {
    margin: 16px 0 9px; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--primary); font-weight: 700; border-bottom: 1px solid var(--border); padding-bottom: 4px;
  }

  .verdict-banner {
    border-radius: 10px; padding: 16px 18px; margin-bottom: 14px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  .verdict-banner.approve { background: var(--approve-bg); border: 1px solid var(--approve-border); }
  .verdict-banner.decline { background: var(--decline-bg); border: 1px solid var(--decline-border); }
  .verdict-tag { font-size: 1.35rem; font-weight: 800; letter-spacing: -0.01em; }
  .verdict-banner.approve .verdict-tag { color: var(--approve); }
  .verdict-banner.decline .verdict-tag { color: var(--decline); }
  .verdict-prob { text-align: right; }
  .verdict-prob .big { font-size: 1.5rem; font-weight: 800; color: var(--navy); }
  .verdict-prob .sub { font-size: 0.78rem; color: var(--muted); }

  .meter-wrap { margin: 10px 0 16px; }
  .meter-track {
    position: relative; height: 12px; border-radius: 999px; background: #e2e8f0; overflow: visible;
  }
  .meter-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }
  .meter-cutoff {
    position: absolute; top: -4px; width: 3px; height: 20px; background: var(--navy);
    border-radius: 2px;
  }
  .meter-labels {
    display: flex; justify-content: space-between; font-size: 0.76rem; color: var(--muted); margin-top: 5px;
  }

  .compliance-box {
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    background: var(--surface-alt); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; margin-bottom: 14px; font-size: 0.84rem;
  }
  .derived-strip {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px;
  }
  .ratio-chip {
    background: #f8fafc; border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 10px; font-size: 0.8rem; color: var(--navy);
  }

  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th, td { padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: left; }
  th { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: var(--surface-alt); }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; }
  .badge.ok { background: var(--approve-bg); color: var(--approve); border: 1px solid var(--approve-border); }
  .badge.bad { background: var(--decline-bg); color: var(--decline); border: 1px solid var(--decline-border); }
  .code-sub { display: block; font-family: Consolas, monospace; font-size: 0.72rem; color: var(--muted); }

  .toggle-row {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    margin-top: 16px; padding-top: 12px; border-top: 1px solid var(--border);
  }
  .switch-lbl { display: flex; align-items: center; gap: 8px; font-size: 0.85rem; font-weight: 600; color: var(--navy); cursor: pointer; }
  #bench-panel { display: none; margin-top: 12px; background: var(--surface-alt); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="brand">
      <div class="brand-mark">FL</div>
      <div>
        <h1>FairLend Credit Underwriting System</h1>
        <p id="product-sub">Calibrated Fair GLM Decision Engine &bull; Single-Threshold Fairness &amp; Adverse-Action Explainability</p>
      </div>
    </div>
    <div class="ds-switch">
      <button id="btn-hc" class="ds-btn active" onclick="setDataset('hc')">Retail Bank Loan (Home Credit)</button>
      <button id="btn-kiva" class="ds-btn" onclick="setDataset('kiva')">Microfinance Loan (Kiva)</button>
    </div>
  </div>
</header>

<main>
  <!-- QUICK LIVE TEST CASE INPUT -->
  <section class="card">
    <div class="card-title">
      <span>Quick Applicant Case Input (Live Verbal / Text Scenario)</span>
      <span style="font-size:0.78rem; color:var(--muted); font-weight:500;">Paste or type any condition &rarr; auto-fills form &amp; runs decision</span>
    </div>
    <div class="case-box">
      <textarea id="case-text" placeholder="Example: A 26-year-old male driver earning 95,000 requesting a 650,000 loan for 500,000 goods, annuity 32,000, employed 1 year, low external score 0.25, no car"></textarea>
      <div style="display:flex; flex-direction:column; gap:8px;">
        <button class="btn btn-primary" onclick="parseAndEvaluate()">Parse &amp; Evaluate Case</button>
        <button class="btn" onclick="clearCaseText()">Clear Text</button>
      </div>
    </div>
    <div id="example-pills" class="sample-pills"></div>
    <div id="parsed-strip" class="parsed-strip"></div>
  </section>

  <!-- MAIN WORKBENCH: APPLICATION FORM + DECISION OUTPUT -->
  <div class="workbench">
    <!-- LEFT: APPLICATION FORM -->
    <section class="card">
      <div class="card-title">
        <span>Loan Application Form</span>
        <div style="display:flex; gap:8px;">
          <button class="btn" onclick="resetToMedian()">Reset Default</button>
        </div>
      </div>
      <p class="card-sub">Select a saved applicant profile or edit individual attributes directly.</p>

      <div class="form-grid" style="grid-template-columns: 1.5fr 1fr; margin-bottom:10px;">
        <div class="field">
          <label for="preset-select">Saved Applicant Case Preset</label>
          <select id="preset-select" onchange="applyPresetAndScore()"></select>
        </div>
        <div class="field">
          <label for="audit-gender">Protected Gender (Audit Only — Excluded)</label>
          <select id="audit-gender" onchange="scoreLiveApplicant()">
            <option value="0">Female (0)</option>
            <option value="1">Male (1)</option>
          </select>
        </div>
      </div>
      <div id="preset-desc" style="font-size:0.8rem; color:var(--muted); margin-bottom:10px;"></div>

      <div class="section-hdr">Financial &amp; Credit History Attributes</div>
      <div id="sim-inputs" class="form-grid"></div>

      <div class="section-hdr">Borrower &amp; Loan Classification</div>
      <div id="sim-cats" class="form-grid"></div>

      <div style="margin-top:16px; display:flex; gap:10px; flex-wrap:wrap;">
        <button class="btn btn-primary" onclick="scoreLiveApplicant()">Run Credit Decision</button>
        <button class="btn" onclick="flipGenderAudit()">Flip Audit Gender (Counterfactual Check)</button>
      </div>
    </section>

    <!-- RIGHT: UNDERWRITING VERDICT & REASONS -->
    <section class="card">
      <div class="card-title">
        <span>Underwriting Verdict &amp; Adverse-Action Notice</span>
        <span id="product-badge" style="font-size:0.78rem; color:var(--primary); font-weight:700;"></span>
      </div>

      <div id="verdict-banner" class="verdict-banner approve">
        <div>
          <div style="font-size:0.76rem; font-weight:700; color:var(--muted); text-transform:uppercase;">Policy Determination</div>
          <div id="verdict-tag" class="verdict-tag">Evaluating...</div>
          <div id="verdict-sub" style="font-size:0.82rem; color:var(--muted);"></div>
        </div>
        <div class="verdict-prob">
          <div id="verdict-prob-val" class="big">--%</div>
          <div class="sub">Repayment Confidence</div>
        </div>
      </div>

      <div class="meter-wrap">
        <div class="meter-track">
          <div id="meter-fill" class="meter-fill" style="width:0%; background:var(--approve);"></div>
          <div id="meter-cutoff" class="meter-cutoff" style="left:88%;"></div>
        </div>
        <div class="meter-labels">
          <span>0% (High Risk)</span>
          <span id="cutoff-label">Policy Cutoff: 88.1%</span>
          <span>100% (Prime)</span>
        </div>
      </div>

      <div id="derived-strip" class="derived-strip"></div>

      <div class="compliance-box">
        <div>
          <strong>Fairness Audit (Equalized Odds GLM):</strong>
          <span id="cf-text">Female Score = Male Score (0.0000% Disparity)</span>
        </div>
        <span class="badge ok">Single Threshold Compliant</span>
      </div>

      <div class="section-hdr">Key Decision Reasons (Adverse-Action Explanations)</div>
      <div style="overflow-x:auto;"><table id="sim-reasons"></table></div>

      <div class="toggle-row">
        <label class="switch-lbl">
          <input id="bench-toggle" type="checkbox" onchange="toggleBenchmarks()" />
          <span>Show Benchmark Comparison (Plain LR &amp; XGBoost)</span>
        </label>
        <span style="font-size:0.76rem; color:var(--muted);">Auditor Check</span>
      </div>
      <div id="bench-panel">
        <div style="font-size:0.8rem; color:var(--muted); margin-bottom:8px;">Compare our Fairness-Penalized GLM against an unconstrained Linear Regression baseline and black-box XGBoost on this identical applicant:</div>
        <div style="overflow-x:auto;"><table id="sim-models-table"></table></div>
      </div>
    </section>
  </div>

  <!-- BOTTOM: RECENT TESTED CASES LOG -->
  <section class="card">
    <div class="card-title">
      <span>Evaluated Cases Log (Current Session)</span>
      <button class="btn" onclick="clearHistory()">Clear Log</button>
    </div>
    <p class="card-sub">Every applicant evaluated during your live demo appears here so cases can be compared side-by-side.</p>
    <div style="overflow-x:auto;">
      <table id="history-table">
        <thead><tr><th>#</th><th>Product</th><th>Case Summary / Label</th><th>Gender (Audit)</th><th>Fair GLM Decision</th><th>Confidence</th><th>Top Driver</th><th>Benchmarks (Plain LR / XGB)</th></tr></thead>
        <tbody id="history-body"><tr><td colspan="8" style="color:var(--muted);">Evaluate a case above to log decisions here.</td></tr></tbody>
      </table>
    </div>
  </section>
</main>

<script>
let DATA = null;
let CURRENT_DS = 'hc';
let CURRENT_PRESET = 'MEDIAN';
let CURRENT_CASE_LABEL = 'Dataset Median Applicant';
let SESSION_HISTORY = [];

const EXAMPLE_CASES = {
  hc: [
    {
      label: 'High-Risk Male Driver',
      text: '26-year-old male driver earning 95,000 requesting a 650,000 loan for 500,000 goods, annuity 32,000, employed 1 year, low external score 0.25, no car'
    },
    {
      label: 'Prime Female Applicant',
      text: '40-year-old female accountant earning 280,000 requesting 350,000 loan for 350,000 goods, annuity 18,000, employed 10 years, strong credit score 0.78, owns car, higher education'
    },
    {
      label: 'Borderline Thin-File Case',
      text: '24-year-old male laborer earning 110,000 applying for 350,000 loan for 320,000 goods, annuity 22,000, employed 0.5 years, external score 1=0.30, external score 2=0.35, external score 3=0.34, incomplete higher'
    }
  ],
  kiva: [
    {
      label: 'Large Irregular Micro-Loan',
      text: 'Female borrower requesting $2,200 loan for 30 months in Retail with irregular repayment, rural 90%, MPI 0.30'
    },
    {
      label: 'Small Education Monthly Loan',
      text: 'Male borrower requesting $250 loan for 10 months in Education with monthly repayment, East Asia, rural 30%, MPI 0.04'
    },
    {
      label: 'South Asia Agriculture Loan',
      text: 'Female farmer requesting $1,200 loan for 18 months in Agriculture with bullet repayment, Pakistan, rural 80%, MPI 0.28'
    }
  ]
};

function setDataset(ds) {
  CURRENT_DS = ds;
  CURRENT_PRESET = 'MEDIAN';
  document.getElementById('btn-hc').classList.toggle('active', ds === 'hc');
  document.getElementById('btn-kiva').classList.toggle('active', ds === 'kiva');
  document.getElementById('case-text').value = '';
  document.getElementById('parsed-strip').style.display = 'none';
  renderProductUI();
}

function renderProductUI() {
  if (!DATA) return;
  const meta = DATA[CURRENT_DS];
  const schema = DATA.ui_schema[CURRENT_DS];
  document.getElementById('product-sub').textContent = meta.subtitle + ' • 80% Policy Cutoff: ' + meta.cutoff_pct + '%';
  document.getElementById('product-badge').textContent = meta.name;

  // Example pills
  const pills = EXAMPLE_CASES[CURRENT_DS].map((ex, idx) =>
    `<button class="pill" onclick="useExample(${idx})">${ex.label}</button>`
  ).join('');
  document.getElementById('example-pills').innerHTML = '<span style="font-size:0.78rem;color:var(--muted);font-weight:600;">Quick Professor Tests:</span>' + pills;

  // Preset select
  const pSel = document.getElementById('preset-select');
  pSel.innerHTML = schema.presets.map(p => `<option value="${p.id}">${p.label}</option>`).join('');
  pSel.value = CURRENT_PRESET;

  // Numeric fields
  let nh = '';
  schema.numeric_fields.forEach(f => {
    if (f.is_binary) {
      nh += `<div class="field"><label>${f.label}</label><select id="num-${f.key}" onchange="onManualEdit()"><option value="0">No (0)</option><option value="1">Yes (1)</option></select></div>`;
    } else {
      const minAttr = (f.min !== undefined) ? `min="${f.min}"` : '';
      const maxAttr = (f.max !== undefined) ? `max="${f.max}"` : '';
      nh += `<div class="field"><label>${f.label}</label><input id="num-${f.key}" type="number" step="${f.step}" ${minAttr} ${maxAttr} onchange="onManualEdit()" /></div>`;
    }
  });
  document.getElementById('sim-inputs').innerHTML = nh;

  // Category dropdowns
  let ch = '';
  schema.category_groups.forEach(cg => {
    const opts = cg.options.map(o => `<option value="${o.col}">${o.label}</option>`).join('');
    ch += `<div class="field"><label>${cg.label}</label><select id="cat-${cg.prefix}" onchange="onManualEdit()">${opts}</select></div>`;
  });
  document.getElementById('sim-cats').innerHTML = ch;

  applyPresetAndScore(false);
}

function useExample(idx) {
  const ex = EXAMPLE_CASES[CURRENT_DS][idx];
  document.getElementById('case-text').value = ex.text;
  parseAndEvaluate(ex.label);
}

function clearCaseText() {
  document.getElementById('case-text').value = '';
  document.getElementById('parsed-strip').style.display = 'none';
}

function onManualEdit() {
  CURRENT_CASE_LABEL = 'Custom Edited Application';
}

function applyPresetAndScore(logEntry = true) {
  const schema = DATA.ui_schema[CURRENT_DS];
  const pid = document.getElementById('preset-select').value;
  CURRENT_PRESET = pid;
  const preset = schema.presets.find(p => p.id === pid) || schema.presets[0];
  CURRENT_CASE_LABEL = preset.label;
  document.getElementById('preset-desc').textContent = preset.summary || '';
  document.getElementById('audit-gender').value = String(preset.values.gender || 0);

  schema.numeric_fields.forEach(f => {
    const el = document.getElementById('num-' + f.key);
    if (el && preset.values.numeric[f.key] !== undefined) el.value = String(preset.values.numeric[f.key]);
  });
  schema.category_groups.forEach(cg => {
    const el = document.getElementById('cat-' + cg.prefix);
    const val = preset.values.categories[cg.prefix];
    if (el && val) el.value = val;
  });

  scoreLiveApplicant(logEntry);
}

function resetToMedian() {
  document.getElementById('preset-select').value = 'MEDIAN';
  document.getElementById('parsed-strip').style.display = 'none';
  applyPresetAndScore(false);
}

function flipGenderAudit() {
  const sel = document.getElementById('audit-gender');
  sel.value = sel.value === '0' ? '1' : '0';
  scoreLiveApplicant(false);
}

function toggleBenchmarks() {
  const on = document.getElementById('bench-toggle').checked;
  document.getElementById('bench-panel').style.display = on ? 'block' : 'none';
}

function parseAndEvaluate(overrideLabel = null) {
  const text = document.getElementById('case-text').value.trim();
  if (!text) return;
  CURRENT_CASE_LABEL = overrideLabel || (text.length > 60 ? text.slice(0, 60) + '...' : text);
  fetch('/api/parse_case', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dataset: CURRENT_DS, text }),
  })
    .then(r => r.json())
    .then(parsed => {
      if (parsed.error) return;
      // Reset to median first so unspecified fields don't carry over from an unrelated prior case
      document.getElementById('preset-select').value = 'MEDIAN';
      CURRENT_PRESET = 'MEDIAN';
      const schema = DATA.ui_schema[CURRENT_DS];
      const basePreset = schema.presets[0];
      schema.numeric_fields.forEach(f => {
        const el = document.getElementById('num-' + f.key);
        if (el) el.value = String(basePreset.values.numeric[f.key]);
      });
      schema.category_groups.forEach(cg => {
        const el = document.getElementById('cat-' + cg.prefix);
        if (el && basePreset.values.categories[cg.prefix]) el.value = basePreset.values.categories[cg.prefix];
      });

      Object.entries(parsed.numeric || {}).forEach(([k, v]) => {
        const el = document.getElementById('num-' + k);
        if (el) el.value = String(v);
      });
      Object.entries(parsed.categories || {}).forEach(([k, v]) => {
        const el = document.getElementById('cat-' + k);
        if (el) el.value = String(v);
      });
      if (parsed.gender !== null && parsed.gender !== undefined) {
        document.getElementById('audit-gender').value = String(parsed.gender);
      }

      const strip = document.getElementById('parsed-strip');
      if ((parsed.matched_notes || []).length > 0) {
        strip.innerHTML = '<strong>Extracted Conditions:</strong> ' + parsed.matched_notes.join(' &bull; ');
        strip.style.display = 'block';
      } else {
        strip.innerHTML = 'No explicit numeric parameters matched; scoring baseline profile. Try keywords like <em>income 95k, loan 650k, age 26, score 0.25</em>.';
        strip.style.display = 'block';
      }
      if (!CURRENT_CASE_LABEL || CURRENT_CASE_LABEL === 'Dataset Median Applicant') {
        CURRENT_CASE_LABEL = text.length > 60 ? text.slice(0, 60) + '...' : text;
      }
      scoreLiveApplicant(true);
      CURRENT_CASE_LABEL = 'Custom Case';
    });
}

function scoreLiveApplicant(addToHistory = true) {
  if (!DATA) return;
  const schema = DATA.ui_schema[CURRENT_DS];
  const numeric = {};
  schema.numeric_fields.forEach(f => {
    const el = document.getElementById('num-' + f.key);
    if (el) numeric[f.key] = parseFloat(el.value || 0);
  });
  const categories = {};
  schema.category_groups.forEach(cg => {
    const el = document.getElementById('cat-' + cg.prefix);
    if (el) categories[cg.prefix] = el.value;
  });

  const payload = {
    dataset: CURRENT_DS,
    preset_id: document.getElementById('preset-select').value,
    gender: parseInt(document.getElementById('audit-gender').value || '0', 10),
    numeric,
    categories,
  };

  fetch('/api/score', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
    .then(r => r.json())
    .then(res => {
      if (res.error) return;
      const primary = res.models[0];
      const plain = res.models.find(m => m.model.includes('Plain')) || res.models[2];
      const xgb = res.models.find(m => m.model.includes('XGBoost')) || res.models[3];
      const isApp = primary.decision === 'APPROVED';

      const banner = document.getElementById('verdict-banner');
      banner.className = 'verdict-banner ' + (isApp ? 'approve' : 'decline');
      document.getElementById('verdict-tag').textContent = isApp ? 'LOAN APPROVED' : 'LOAN DECLINED — ADVERSE ACTION';
      const gapPct = ((primary.prob - primary.threshold) * 100).toFixed(2);
      document.getElementById('verdict-sub').textContent = isApp
        ? `Exceeds minimum policy approval threshold by +${gapPct} percentage points`
        : `Below minimum policy approval threshold by ${gapPct} percentage points`;
      document.getElementById('verdict-prob-val').textContent = `${(primary.prob * 100).toFixed(2)}%`;

      const fill = document.getElementById('meter-fill');
      fill.style.width = `${Math.min(100, Math.max(0, primary.prob * 100))}%`;
      fill.style.background = isApp ? 'var(--approve)' : 'var(--decline)';
      document.getElementById('meter-cutoff').style.left = `${(primary.threshold * 100).toFixed(1)}%`;
      document.getElementById('cutoff-label').textContent = `Policy Cutoff: ${(primary.threshold * 100).toFixed(1)}%`;

      const dEntries = Object.entries(res.derived || {});
      document.getElementById('derived-strip').innerHTML = dEntries.map(([k, v]) =>
        `<div class="ratio-chip"><strong>${k}:</strong> ${v}</div>`
      ).join('');

      document.getElementById('cf-text').textContent =
        `${res.gender_audit} ${(primary.prob*100).toFixed(2)}% vs ${res.counterfactual_gender} ${(primary.prob*100).toFixed(2)}% (Disparity: ${(res.counterfactual_diff*100).toFixed(4)}%)`;

      // Adverse Action Reasons
      const allDrivers = [
        ...(res.neg_drivers || []),
        ...(res.pos_drivers || []),
      ];
      allDrivers.sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));
      let rh = '<thead><tr><th>Decision Factor</th><th>Effect on Odds</th><th>Direction</th></tr></thead><tbody>';
      allDrivers.slice(0, 7).forEach(d => {
        const badge = d.contrib >= 0 ? '<span class="badge ok">Supports Approval</span>' : '<span class="badge bad">Risk Factor</span>';
        const sign = d.contrib >= 0 ? '+' : '';
        rh += `<tr><td><strong>${d.label || d.feature}</strong><span class="code-sub">${d.feature}</span></td><td><strong>${sign}${d.contrib.toFixed(3)}</strong></td><td>${badge}</td></tr>`;
      });
      document.getElementById('sim-reasons').innerHTML = rh + '</tbody>';

      // Benchmark comparison toggle table
      let mh = '<thead><tr><th>Model</th><th>Score</th><th>80% Cutoff</th><th>Verdict</th></tr></thead><tbody>';
      res.models.forEach((m, idx) => {
        const badge = m.decision === 'APPROVED' ? '<span class="badge ok">APPROVED</span>' : '<span class="badge bad">DECLINED</span>';
        const bg = idx === 0 ? 'style="background:#eff6ff; font-weight:600;"' : '';
        mh += `<tr ${bg}><td>${m.model}</td><td>${(m.prob*100).toFixed(2)}%</td><td>${(m.threshold*100).toFixed(2)}%</td><td>${badge}</td></tr>`;
      });
      document.getElementById('sim-models-table').innerHTML = mh + '</tbody>';

      if (addToHistory) {
        const topDriver = allDrivers[0] ? `${allDrivers[0].label || allDrivers[0].feature} (${allDrivers[0].contrib >= 0 ? '+' : ''}${allDrivers[0].contrib.toFixed(2)})` : '-';
        SESSION_HISTORY.unshift({
          product: CURRENT_DS === 'hc' ? 'Retail Bank' : 'Microfinance',
          label: CURRENT_CASE_LABEL || 'Custom Case',
          gender: res.gender_audit,
          decision: primary.decision,
          prob: (primary.prob * 100).toFixed(2) + '%',
          topDriver,
          bench: `${plain.decision} / ${xgb.decision}`,
        });
        renderHistory();
      }
    });
}

function renderHistory() {
  const tbody = document.getElementById('history-body');
  if (SESSION_HISTORY.length === 0) {
    tbody.innerHTML = '<tr><td colspan="8" style="color:var(--muted);">Evaluate a case above to log decisions here.</td></tr>';
    return;
  }
  tbody.innerHTML = SESSION_HISTORY.slice(0, 15).map((h, i) => {
    const b = h.decision === 'APPROVED' ? '<span class="badge ok">APPROVED</span>' : '<span class="badge bad">DECLINED</span>';
    return `<tr><td>${SESSION_HISTORY.length - i}</td><td>${h.product}</td><td>${h.label}</td><td>${h.gender}</td><td>${b}</td><td><strong>${h.prob}</strong></td><td>${h.topDriver}</td><td>${h.bench}</td></tr>`;
  }).join('');
}

function clearHistory() {
  SESSION_HISTORY = [];
  renderHistory();
}

fetch('/api/data').then(r => r.json()).then(d => { DATA = d; renderProductUI(); });
</script>
</body>
</html>
"""


class UnderwritingHandler(BaseHTTPRequestHandler):
    payload_bytes = None
    bundles = None
    scenarios = None

    def _send_json(self, code, data_bytes):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data_bytes)))
        self.end_headers()
        self.wfile.write(data_bytes)

    def do_GET(self):
        parsed = urlparse(self.path).path
        if parsed == '/' or parsed == '/index.html':
            body = HTML_PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed == '/api/data':
            self._send_json(200, self.payload_bytes)
        else:
            self.send_error(404, 'Not found')

    def do_POST(self):
        parsed = urlparse(self.path).path
        try:
            length = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(length).decode('utf-8') if length > 0 else '{}'
            body = json.loads(raw)
            prefix = 'hc' if str(body.get('dataset', 'hc')).lower() == 'hc' else 'kiva'

            if parsed == '/api/score':
                res = score_from_form(self.bundles[prefix], self.scenarios[prefix], body)
                self._send_json(200, json.dumps(res).encode('utf-8'))
            elif parsed == '/api/parse_case':
                res = parse_case_text(self.bundles[prefix], body.get('text', ''))
                self._send_json(200, json.dumps(res).encode('utf-8'))
            else:
                self.send_error(404, 'Not found')
        except Exception as exc:
            err_bytes = json.dumps({'error': str(exc)}).encode('utf-8')
            self._send_json(400, err_bytes)

    def log_message(self, format, *args):
        return


class ExclusiveHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    payload, bundles, scenarios = load_runtime_state()
    UnderwritingHandler.payload_bytes = json.dumps(payload, allow_nan=False).encode('utf-8')
    UnderwritingHandler.bundles = bundles
    UnderwritingHandler.scenarios = scenarios
    try:
        server = ExclusiveHTTPServer(('127.0.0.1', PORT), UnderwritingHandler)
    except OSError as exc:
        print(f"Port {PORT} is already in use by another process ({exc}). Stop the existing server before starting app.py.")
        return
    print(f"FairLend Underwriting Portal running at http://localhost:{PORT}", flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
