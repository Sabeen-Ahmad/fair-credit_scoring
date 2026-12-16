import json
import math
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
TABLES_DIR = BASE_DIR / 'reports' / 'tables'
FIGURES_DIR = BASE_DIR / 'reports' / 'figures'
PORT = 8501


def load_dashboard_payload():
    summary = pd.read_csv(TABLES_DIR / 'model_comparison_summary.csv').to_dict(orient='records')
    kiva_sweep = pd.read_csv(TABLES_DIR / 'kiva_threshold_sweep.csv').to_dict(orient='records')
    hc_sweep = pd.read_csv(TABLES_DIR / 'hc_threshold_sweep.csv').to_dict(orient='records')
    kiva_pareto = pd.read_csv(TABLES_DIR / 'kiva_pareto_epsilon_sweep.csv').to_dict(orient='records')
    hc_pareto = pd.read_csv(TABLES_DIR / 'hc_pareto_epsilon_sweep.csv').to_dict(orient='records')
    kiva_proxy = pd.read_csv(TABLES_DIR / 'kiva_proxy_features.csv').head(12).to_dict(orient='records')
    hc_proxy = pd.read_csv(TABLES_DIR / 'hc_proxy_features.csv').head(12).to_dict(orient='records')
    kiva_audit = pd.read_csv(TABLES_DIR / 'kiva_data_quality_audit.csv').to_dict(orient='records')
    hc_audit = pd.read_csv(TABLES_DIR / 'home_credit_data_quality_audit.csv').to_dict(orient='records')
    kiva_or = pd.read_csv(TABLES_DIR / 'kiva_odds_ratios_and_compression.csv').head(12).to_dict(orient='records')
    hc_or = pd.read_csv(TABLES_DIR / 'hc_odds_ratios_and_compression.csv').head(12).to_dict(orient='records')
    bal_path = TABLES_DIR / 'class_balance_audit.csv'
    class_balance = pd.read_csv(bal_path).to_dict(orient='records') if bal_path.exists() else []
    scen_path = TABLES_DIR / 'scenario_test_results.csv'
    scenario_results = pd.read_csv(scen_path).to_dict(orient='records') if scen_path.exists() else []
    with open(TABLES_DIR / 'simulator_feature_stats.json', 'r', encoding='utf-8') as fp:
        sim_stats = json.load(fp)

    def _get_meta(ds_name, default_th):
        sub = [r for r in summary if r.get('Dataset') == ds_name]
        proxy_auc = float(sub[0]['Proxy_Audit_AUC']) if sub and 'Proxy_Audit_AUC' in sub[0] else 0.0
        guard_rows = [r for r in sub if 'Platt' in str(r.get('Model', '')) or 'Guard' in str(r.get('Model', ''))]
        opt_th = float(guard_rows[-1]['Threshold']) if guard_rows else default_th
        return proxy_auc, opt_th

    kiva_proxy_auc, kiva_opt_th = _get_meta('Kiva Microfinance', 0.3)
    hc_proxy_auc, hc_opt_th = _get_meta('Home Credit Default Risk', 0.5)

    return {
        'summary': summary,
        'class_balance': class_balance,
        'scenario_results': scenario_results,
        'kiva': {
            'name': 'Kiva Microfinance',
            'prefix': 'kiva',
            'rows': '561,212 x 223',
            'proxy_auc': round(kiva_proxy_auc, 4) if kiva_proxy_auc else 0.7902,
            'optimal_th': sim_stats.get('kiva', {}).get('fair_th', kiva_opt_th),
            'sweep': kiva_sweep,
            'pareto': kiva_pareto,
            'proxy': kiva_proxy,
            'audit': kiva_audit,
            'odds_ratios': kiva_or,
        },
        'hc': {
            'name': 'Home Credit Default Risk',
            'prefix': 'hc',
            'rows': '307,507 x 239',
            'proxy_auc': round(hc_proxy_auc, 4) if hc_proxy_auc else 0.8254,
            'optimal_th': sim_stats.get('hc', {}).get('fair_th', hc_opt_th),
            'sweep': hc_sweep,
            'pareto': hc_pareto,
            'proxy': hc_proxy,
            'audit': hc_audit,
            'odds_ratios': hc_or,
        },
        'simulator': sim_stats,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Fair Credit Scoring — Research Showcase & Live Simulator</title>
<style>
  :root {
    --bg: #0b1120;
    --card: #111a2e;
    --card-2: #16223b;
    --border: #243352;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border-bottom: 1px solid var(--border);
    padding: 20px 28px; display: flex; flex-wrap: wrap; gap: 16px;
    align-items: center; justify-content: space-between;
  }
  header h1 { margin: 0; font-size: 1.45rem; letter-spacing: -0.02em; }
  header p { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
  .ds-switch { display: flex; gap: 8px; }
  .btn {
    background: var(--card-2); color: var(--text); border: 1px solid var(--border);
    padding: 9px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem;
    transition: all 0.15s ease;
  }
  .btn:hover { border-color: var(--accent); }
  .btn.active { background: var(--accent); color: #082f49; border-color: var(--accent); }
  nav.tabs {
    display: flex; flex-wrap: wrap; gap: 8px; padding: 14px 28px;
    background: #0e1628; border-bottom: 1px solid var(--border);
  }
  .tab-btn {
    background: transparent; color: var(--muted); border: 1px solid transparent;
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.9rem;
  }
  .tab-btn.active { background: var(--card-2); color: var(--accent); border-color: var(--border); }
  main { max-width: 1360px; margin: 0 auto; padding: 24px 28px 60px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px;
  }
  .kpi .label { font-size: 0.78rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.05em; }
  .kpi .val { font-size: 1.6rem; font-weight: 700; margin: 6px 0 2px; }
  .kpi .sub { font-size: 0.82rem; color: var(--muted); }
  .good { color: var(--green); }
  .bad { color: var(--red); }
  .warn { color: var(--amber); }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px; margin-bottom: 20px;
  }
  .card h2 { margin: 0 0 8px; font-size: 1.15rem; }
  .card p.desc { margin: 0 0 14px; color: var(--muted); font-size: 0.9rem; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
  th, td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; background: #0f172a; }
  tr:hover td { background: rgba(56, 189, 248, 0.05); }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 700;
  }
  .badge.fair { background: rgba(34, 197, 94, 0.16); color: var(--green); }
  .badge.unfair { background: rgba(239, 68, 68, 0.16); color: var(--red); }
  .badge.warn { background: rgba(245, 158, 11, 0.16); color: var(--amber); }
  img.fig {
    width: 100%; border-radius: 10px; background: #fff; padding: 6px;
    border: 1px solid var(--border); display: block;
  }
  .slider-row {
    display: flex; align-items: center; gap: 16px; background: var(--card-2);
    padding: 14px 18px; border-radius: 10px; border: 1px solid var(--border); margin-bottom: 16px;
  }
  input[type=range] { flex: 1; accent-color: var(--accent); cursor: pointer; }
  .sim-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }
  .sim-field {
    background: var(--card-2); padding: 12px; border-radius: 8px; border: 1px solid var(--border);
  }
  .sim-field label { display: block; font-size: 0.82rem; font-weight: 600; margin-bottom: 6px; }
  .sim-field input, .sim-field select {
    width: 100%; padding: 7px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: #0b1120; color: var(--text); font-size: 0.9rem;
  }
  .score-box {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px;
    margin-top: 16px;
  }
  .step-pill {
    display: inline-block; background: rgba(56, 189, 248, 0.15); color: var(--accent);
    padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.78rem; margin-right: 6px;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>Fair Credit Scoring — Interactive Thesis &amp; Demo Showcase</h1>
    <p>Proxy Leakage Audit &bull; FPR-Guarded Fair GLM &bull; Threshold Profit Sweep &bull; Home Credit &amp; XGBoost/SHAP Validation</p>
  </div>
  <div class="ds-switch">
    <button id="btn-kiva" class="btn active" onclick="setDataset('kiva')">Kiva Microfinance (561k)</button>
    <button id="btn-hc" class="btn" onclick="setDataset('hc')">Home Credit Default Risk (307k)</button>
  </div>
</header>

<nav class="tabs">
  <button class="tab-btn active" onclick="showTab('overview', this)">1. Executive Overview</button>
  <button class="tab-btn" onclick="showTab('threshold', this)">2. FPR Guard &amp; Threshold Sweep</button>
  <button class="tab-btn" onclick="showTab('proxy', this)">3. Proxy Audit &amp; XGBoost/LightGBM</button>
  <button class="tab-btn" onclick="showTab('explain', this)">4. Explainability &amp; Live Scorer</button>
  <button class="tab-btn" onclick="showTab('viva', this)">5. 9-Step Viva Walkthrough</button>
</nav>

<main>
  <!-- TAB 1: OVERVIEW -->
  <section id="tab-overview" class="tab-panel active">
    <div id="kpi-container" class="kpi-grid"></div>

    <div class="card">
      <h2>Cross-Dataset Model Comparison (Baseline vs Fair GLM vs XGBoost &amp; LightGBM)</h2>
      <p class="desc">Demonstrating how FPR-Guarded Fair GLM achieves EOD &le; 0.05 with controlled False Positive Rate, competitive Bank Profit, and full Odds Ratio explainability.</p>
      <div style="overflow-x:auto">
        <table id="summary-table"></table>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2 id="eda-title">Step 1 &amp; 2: Gender Repayment Gap (EDA)</h2>
        <img id="eda-img" class="fig" alt="EDA Bias Chart" />
      </div>
      <div class="card">
        <h2 id="audit-title">Step 1: Data Cleaning &amp; Quality Audit</h2>
        <div style="overflow-x:auto">
          <table id="audit-table"></table>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Train-Only 50/50 Balancing vs Real Val/Test Splits</h2>
        <p class="desc">Random undersampling balances the training split (50% positive / 50% negative) while keeping Validation &amp; Test untouched for realistic Bank Profit &amp; calibration.</p>
        <img id="balance-img" class="fig" alt="Class Balance Chart" />
      </div>
      <div class="card">
        <h2>Class Balance &amp; Split Distribution Audit</h2>
        <div style="overflow-x:auto">
          <table id="balance-table"></table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: FPR GUARD & THRESHOLD SWEEP -->
  <section id="tab-threshold" class="tab-panel">
    <div class="card">
      <h2>Step 6: Interactive Decision Threshold &amp; Bank Profit Simulator</h2>
      <p class="desc">Slide the decision threshold from 0.3 to 0.7 to observe the live trade-off between False Positive Rate (FPR), Equalized Odds Difference (EOD), and Bank Profit / 1k Loans.</p>
      <div class="slider-row">
        <strong>Decision Threshold:</strong>
        <input id="th-slider" type="range" min="0.3" max="0.7" step="0.1" value="0.5" oninput="renderThresholdPanel()" />
        <span id="th-val" class="val" style="font-size:1.25rem; font-weight:700; color:var(--accent);">0.5</span>
      </div>
      <div style="overflow-x:auto">
        <table id="th-table"></table>
      </div>
    </div>

    <div class="card">
      <h2>FPR Control, Fairness (EOD &le; 0.05), Bank Profit &amp; Pareto Frontier</h2>
      <img id="sweep-img" class="fig" alt="FPR and Threshold Sweep" />
    </div>
  </section>

  <!-- TAB 3: PROXY AUDIT & NON-LINEAR COMPARISON -->
  <section id="tab-proxy" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2 id="proxy-title">Step 4: Proxy Leakage Audit (Reverse Model)</h2>
        <p class="desc">Dropping gender is NOT enough: a Decision Tree trained without gender still predicts it accurately from proxy features.</p>
        <img id="proxy-img" class="fig" alt="Proxy Leakage Chart" />
      </div>
      <div class="card">
        <h2>Top Proxy Features Leaking Gender</h2>
        <div style="overflow-x:auto">
          <table id="proxy-table"></table>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Step 8: GLM vs Fair GLM vs XGBoost &amp; LightGBM Across Both Datasets</h2>
      <p class="desc">GBDTs (XGBoost &amp; LightGBM) gain small AUC at the expense of higher EOD bias and black-box opacity.</p>
      <img class="fig" src="/figures/model_comparison_kiva_hc.png" alt="Cross-Dataset Model Comparison" />
    </div>
  </section>

  <!-- TAB 4: EXPLAINABILITY & LIVE SCORER -->
  <section id="tab-explain" class="tab-panel">
    <div class="card">
      <h2>Step 9: Live Fair Credit Scorer &amp; Adverse-Action Simulator</h2>
      <p class="desc">Adjust key applicant attributes below (standardized against the real dataset distribution) to compare Baseline GLM vs Fair GLM + FPR Guard and inspect Odds Ratio reasons.</p>
      <div id="sim-inputs" class="sim-grid"></div>
      <div style="margin-top:14px; display:flex; gap:10px; align-items:center;">
        <button class="btn active" onclick="scoreApplicant()">Score Applicant Now</button>
        <button class="btn" onclick="resetSimulator()">Reset to Dataset Median</button>
      </div>
      <div id="sim-output" class="score-box"></div>
      <div id="sim-reasons" style="margin-top:16px;"></div>
    </div>

    <div class="card">
      <h2>Loan Applicant Scenario Stress Test (Testing Dataset)</h2>
      <p class="desc">Testing curated loan applicant conditions (prime, low repayment capacity, borderline, thin-file, anomaly-flagged, and Female vs Male counterfactual/proxy pairs) on the balanced-trained models.</p>
      <img id="scen-img" class="fig" alt="Scenario Testing Chart" style="margin-bottom:16px;" />
      <div style="overflow-x:auto">
        <table id="scen-table"></table>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Top 10 Fair GLM Odds Ratios (e<sup>w</sup>)</h2>
        <img id="or-img" class="fig" alt="Odds Ratios Top 10" />
      </div>
      <div class="card">
        <h2>Weight Compression &amp; De-biasing (Baseline vs Fair GLM)</h2>
        <img id="comp-img" class="fig" alt="Coefficient Compression" />
      </div>
    </div>

    <div class="card">
      <h2>SHAP Global Attribution: Black-Box XGBoost vs Fair GLM</h2>
      <img id="shap-img" class="fig" alt="SHAP Summary" />
    </div>
  </section>

  <!-- TAB 5: VIVA WALKTHROUGH -->
  <section id="tab-viva" class="tab-panel">
    <div class="card">
      <h2>9-Step Research Pipeline &amp; Viva Defense Cheat-Sheet</h2>
      <table>
        <thead><tr><th>Step</th><th>Stage</th><th>Key Verified Result &amp; Takeaway</th></tr></thead>
        <tbody>
          <tr><td><span class="step-pill">Step 1</span></td><td>Multi-Table Data Cleaning</td><td>Integrated 4 Kiva tables (561,212 &times; 307) &amp; cleaned Home Credit (307,507 &times; 239; fixed 55,374 <code>DAYS_EMPLOYED=365243</code> anomalies).</td></tr>
          <tr><td><span class="step-pill">Step 2-3</span></td><td>Baseline GLM</td><td>Unconstrained Logistic Regression exposes natural bias: Kiva <code>EOD = 0.0640</code>, Home Credit <code>EOD = 0.0915</code> (both &gt; 0.05).</td></tr>
          <tr><td><span class="step-pill">Step 4</span></td><td>Proxy Leakage Audit</td><td>Dropping gender fails because remaining features predict gender with <code>AUC = 0.7966</code> (Kiva) and <code>0.8254</code> (Home Credit).</td></tr>
          <tr><td><span class="step-pill">Step 5</span></td><td>Fair GLM (In-Processing)</td><td>Fairlearn <code>ExponentiatedGradient</code> + <code>EqualizedOdds</code> achieves <code>EOD = 0.0047</code>, but unweighted training causes extreme leniency (<code>FPR = 0.6118</code> Kiva, <code>0.9865</code> HC).</td></tr>
          <tr><td><span class="step-pill">Step 6</span></td><td>FPR Guard &amp; Threshold Sweep</td><td>Asymmetric penalty (<code>fp_penalty=10.0</code>) + threshold sweep controls FPR (<code>0.2465</code> @0.3 / <code>0.0926</code> @0.5 Kiva) while preserving <code>EOD = 0.0190</code> and maximizing Bank Profit (<code>157.12 / 1k</code>).</td></tr>
          <tr><td><span class="step-pill">Step 7</span></td><td>Home Credit Validation</td><td>Validated on real loan defaults: FPR-Guarded Fair GLM cuts FPR from <code>0.9865 &rarr; 0.4034</code> (@0.5), keeps <code>EOD = 0.0176</code>, and beats Baseline Profit (<code>104.51 vs 100.92</code>).</td></tr>
          <tr><td><span class="step-pill">Step 8</span></td><td>XGBoost &amp; LightGBM</td><td>Tree models gain +1.5% AUC on HC (<code>0.7644</code>) but suffer worse bias (<code>EOD = 0.0952</code>) and black-box opacity, justifying Fair GLM for banking.</td></tr>
          <tr><td><span class="step-pill">Step 9</span></td><td>Odds Ratios &amp; SHAP</td><td>Fair GLM compresses proxy country/currency weights near zero and outputs regulatory Odds Ratios (e<sup>w</sup>) for adverse-action notices.</td></tr>
        </tbody>
      </table>
    </div>
    <div class="card">
      <h2>Examiner Q&amp;A Defense</h2>
      <p><strong>Q1: How did you handle class imbalance in the datasets?</strong><br/>We balance the <strong>training split (`X_train`) to 50/50</strong> using random undersampling of the majority class, while keeping <strong>Validation and Test splits untouched</strong> at the real-world default rate (~7–8%) so Bank Profit, Precision, and Calibration remain realistic. Post-hoc Platt calibration fitted on Validation corrects prior shift, and our curated Scenario Testing Dataset verifies risk sensitivity and counterfactual fairness across applicant profiles.</p>
      <p><strong>Q2: How to launch notebooks or re-run the pipeline?</strong><br/>Run <code>.venv\Scripts\python.exe src\run_full_pipeline.py</code> to regenerate all tables/figures, or open <code>notebooks/00_eda.ipynb</code> through <code>07_explainability_artifacts.ipynb</code> in JupyterLab / PyCharm.</p>
    </div>
  </section>
</main>

<script>
let DATA = null;
let CURRENT_DS = 'kiva';

function showTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
}

function setDataset(ds) {
  CURRENT_DS = ds;
  document.getElementById('btn-kiva').classList.toggle('active', ds === 'kiva');
  document.getElementById('btn-hc').classList.toggle('active', ds === 'hc');
  renderAll();
}

function fmt(v, d=4) { return (typeof v === 'number') ? v.toFixed(d) : v; }

function renderAll() {
  if (!DATA) return;
  const ds = DATA[CURRENT_DS];
  const prefix = ds.prefix;

  // 1. KPIs
  const dsName = ds.name;
  const rows = DATA.summary.filter(r => r.Dataset === dsName);
  const base = rows.find(r => r.Model === 'Plain LR (Unweighted)') || rows.find(r => r.Model === 'Baseline GLM') || rows[0];
  const unw = rows.find(r => r.Model === 'Fair GLM (L-BFGS-B)') || rows.find(r => r.Model === 'Fair GLM (Unweighted)') || rows[0];
  const guard = rows.find(r => r.Model === 'Fair GLM + Guard (Platt @80%)') || rows.find(r => r.Model === 'Fair GLM + FPR Guard') || rows[rows.length - 1];

  document.getElementById('kpi-container').innerHTML = `
    <div class="kpi"><div class="label">Dataset Scale</div><div class="val">${ds.rows}</div><div class="sub">${ds.name}</div></div>
    <div class="kpi"><div class="label">Proxy Leakage AUC</div><div class="val warn">${ds.proxy_auc.toFixed(4)}</div><div class="sub">Predicts gender without gender col</div></div>
    <div class="kpi"><div class="label">Baseline EOD &rarr; Guarded EOD</div><div class="val good">${base.EOD.toFixed(4)} &rarr; ${guard.EOD.toFixed(4)}</div><div class="sub">Target &le; 0.05 achieved</div></div>
    <div class="kpi"><div class="label">Plain/Unw FPR &rarr; Guarded FPR</div><div class="val good">${unw.FPR.toFixed(4)} &rarr; ${guard.FPR.toFixed(4)}</div><div class="sub">Matched-approval risk control</div></div>
    <div class="kpi"><div class="label">Fair GLM Bank Profit / 1k</div><div class="val">${guard['Bank Profit / 1k'].toFixed(2)}</div><div class="sub">vs Plain ${base['Bank Profit / 1k'].toFixed(2)} (@th=${guard.Threshold})</div></div>
  `;

  // 2. Summary Table
  let sh = '<thead><tr><th>Dataset</th><th>Model</th><th>Th</th><th>ROC-AUC</th><th>ECE</th><th>FPR</th><th>TPR</th><th>EOD</th><th>DPD</th><th>Profit/1k</th><th>Status</th></tr></thead><tbody>';
  DATA.summary.forEach(r => {
    const eodBadge = r.EOD <= 0.05 ? '<span class="badge fair">Fair</span>' : '<span class="badge unfair">Unfair</span>';
    const fprFlag = r.FPR > 0.5 ? ' <span class="badge warn">High FPR</span>' : '';
    const isGuard = r.Model.includes('Platt') || r.Model === 'Fair GLM + FPR Guard';
    const highlight = isGuard ? 'style="background:rgba(34,197,94,0.08);font-weight:600;"' : '';
    sh += `<tr ${highlight}><td>${r.Dataset}</td><td>${r.Model}</td><td>${r.Threshold}</td><td>${fmt(r['ROC-AUC'])}</td><td>${fmt(r.ECE)}</td><td>${fmt(r.FPR)}${fprFlag}</td><td>${fmt(r.TPR)}</td><td>${fmt(r.EOD)}</td><td>${fmt(r.DPD)}</td><td>${fmt(r['Bank Profit / 1k'], 2)}</td><td>${eodBadge}</td></tr>`;
  });
  document.getElementById('summary-table').innerHTML = sh + '</tbody>';

  // 3. EDA, Balance & Audit
  document.getElementById('eda-img').src = `/figures/${prefix}_eda_bias.png`;
  document.getElementById('balance-img').src = `/figures/${prefix}_class_balance.png`;
  let bh = '<thead><tr><th>Split</th><th>Total</th><th>Target=0</th><th>Target=1</th><th>Ratio</th></tr></thead><tbody>';
  (DATA.class_balance || []).filter(b => b.Dataset === dsName).forEach(b => {
    bh += `<tr><td>${b.Split}</td><td>${Number(b.Total).toLocaleString()}</td><td>${Number(b.Target_0).toLocaleString()} (${b.Target_0_Pct}%)</td><td>${Number(b.Target_1).toLocaleString()} (${b.Target_1_Pct}%)</td><td><strong>${b.Imbalance_Ratio}:1</strong></td></tr>`;
  });
  document.getElementById('balance-table').innerHTML = bh + '</tbody>';

  let ah = '<thead><tr><th>Source Table</th><th>Quality Check</th><th>Result</th></tr></thead><tbody>';
  ds.audit.forEach(a => {
    ah += `<tr><td>${a['Source Table']}</td><td>${a['Quality Check']}</td><td><strong>${a.Result}</strong></td></tr>`;
  });
  document.getElementById('audit-table').innerHTML = ah + '</tbody>';

  // 4. Threshold slider & chart
  document.getElementById('th-slider').value = Math.min(0.7, Math.max(0.3, Math.round(ds.optimal_th * 10) / 10));
  renderThresholdPanel();
  document.getElementById('sweep-img').src = `/figures/${prefix}_fpr_threshold_sweep.png`;

  // 5. Proxy Audit
  document.getElementById('proxy-title').textContent = `Step 4: Proxy Leakage Audit (Reverse AUC = ${ds.proxy_auc.toFixed(4)})`;
  document.getElementById('proxy-img').src = `/figures/${prefix}_proxy_leakage.png`;
  let ph = '<thead><tr><th>Rank</th><th>Proxy Feature</th><th>Importance</th></tr></thead><tbody>';
  ds.proxy.forEach((p, i) => {
    ph += `<tr><td>#${i+1}</td><td><code>${p.Feature}</code></td><td>${fmt(p.Importance)}</td></tr>`;
  });
  document.getElementById('proxy-table').innerHTML = ph + '</tbody>';

  // 6. Scenario Testing, Explainability images & simulator
  document.getElementById('scen-img').src = `/figures/${prefix}_scenario_testing.png`;
  let sch = '<thead><tr><th>ID</th><th>Applicant Condition</th><th>Gender</th><th>Plain LR</th><th>Fair GLM+Guard</th><th>XGBoost</th><th>Decision</th><th>Top Risk Drivers</th></tr></thead><tbody>';
  (DATA.scenario_results || []).filter(s => s.Dataset === dsName).forEach(s => {
    const decBadge = s.Fair_GLM_Decision === 'APPROVED' ? '<span class="badge fair">APPROVED</span>' : '<span class="badge unfair">DECLINED</span>';
    sch += `<tr><td><code>${s.scenario_id}</code></td><td><strong>${s.scenario_name}</strong><br/><span style="color:var(--muted);font-size:0.78rem;">${s.condition_summary}</span></td><td>${s.gender}</td><td>${(s.Plain_LR_Prob*100).toFixed(1)}%</td><td><strong>${(s.Fair_GLM_Guard_Prob*100).toFixed(1)}%</strong></td><td>${(s.XGBoost_Prob*100).toFixed(1)}%</td><td>${decBadge}</td><td style="font-size:0.78rem;">${s.Top_Risk_Drivers}</td></tr>`;
  });
  document.getElementById('scen-table').innerHTML = sch + '</tbody>';

  document.getElementById('or-img').src = `/figures/${prefix}_odds_ratios_top10.png`;
  document.getElementById('comp-img').src = `/figures/${prefix}_coef_compression.png`;
  document.getElementById('shap-img').src = `/figures/${prefix}_shap_summary.png`;
  renderSimulatorInputs();
}

function renderThresholdPanel() {
  const th = parseFloat(document.getElementById('th-slider').value);
  document.getElementById('th-val').textContent = th.toFixed(1);
  const ds = DATA[CURRENT_DS];
  const rows = ds.sweep.filter(r => Math.abs(r.Threshold - th) < 0.01);
  let html = '<thead><tr><th>Model</th><th>FPR</th><th>TPR</th><th>Approval Rate</th><th>EOD (&le;0.05)</th><th>DPD</th><th>Bank Profit / 1k</th></tr></thead><tbody>';
  rows.forEach(r => {
    const fair = r.EOD <= 0.05 ? '<span class="badge fair">Fair</span>' : '<span class="badge unfair">Unfair</span>';
    html += `<tr><td><strong>${r.Model}</strong></td><td>${fmt(r.FPR)}</td><td>${fmt(r.TPR)}</td><td>${fmt(r['Approval Rate'])}</td><td>${fmt(r.EOD)} ${fair}</td><td>${fmt(r.DPD)}</td><td><strong>${fmt(r['Bank Profit / 1k'], 2)}</strong></td></tr>`;
  });
  document.getElementById('th-table').innerHTML = html + '</tbody>';
}

function renderSimulatorInputs() {
  const sim = DATA.simulator[CURRENT_DS];
  let html = '';
  sim.features.forEach((f, i) => {
    if (f.is_binary) {
      html += `<div class="sim-field"><label>${f.feature} (OR=${f.fair_odds_ratio.toFixed(2)})</label>
        <select id="sim-f-${i}"><option value="0" ${f.median===0?'selected':''}>No (0)</option><option value="1" ${f.median===1?'selected':''}>Yes (1)</option></select></div>`;
    } else {
      const step = (f.p90 - f.p10) > 20 ? 1 : 0.01;
      html += `<div class="sim-field"><label>${f.feature} (OR=${f.fair_odds_ratio.toFixed(2)})</label>
        <input id="sim-f-${i}" type="number" step="${step}" value="${Number(f.median.toFixed(3))}" /></div>`;
    }
  });
  document.getElementById('sim-inputs').innerHTML = html;
  scoreApplicant();
}

function resetSimulator() { renderSimulatorInputs(); }

function sigmoid(z) { return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z)))); }

function scoreApplicant() {
  const sim = DATA.simulator[CURRENT_DS];
  const ds = DATA[CURRENT_DS];
  const baseRate = sim.base_rate || 0.5;
  const baseLogOdds = Math.log(baseRate / (1 - baseRate));
  let zBase = (typeof sim.baseline_intercept === 'number') ? sim.baseline_intercept : baseLogOdds;
  let zFair = (typeof sim.fair_intercept === 'number') ? sim.fair_intercept : baseLogOdds;
  const contribs = [];

  sim.features.forEach((f, i) => {
    const val = parseFloat(document.getElementById('sim-f-' + i).value || 0);
    const stdVal = (val - f.mean) / (f.std || 1);
    const cBase = stdVal * f.baseline_coef;
    const cFair = stdVal * f.fair_coef;
    zBase += cBase;
    zFair += cFair;
    contribs.push({ feature: f.feature, val, cFair, or: f.fair_odds_ratio });
  });

  const pBase = sigmoid(zBase);
  let pFairRaw = sigmoid(zFair);
  let pFair = pFairRaw;
  if (typeof sim.platt_coef === 'number' && typeof sim.platt_intercept === 'number') {
    const eps = 1e-6;
    const pc = Math.max(eps, Math.min(1 - eps, pFairRaw));
    const logit = Math.log(pc / (1 - pc));
    pFair = sigmoid(sim.platt_coef * logit + sim.platt_intercept);
  }
  const th = (typeof sim.fair_th === 'number') ? sim.fair_th : ds.optimal_th;
  const decision = pFair >= th ? '<span class="good">APPROVED</span>' : '<span class="bad">DECLINED (Adverse Action)</span>';

  document.getElementById('sim-output').innerHTML = `
    <div class="kpi"><div class="label">Plain LR Prob</div><div class="val">${(pBase*100).toFixed(1)}%</div><div class="sub">Balanced-trained score</div></div>
    <div class="kpi"><div class="label">Fair GLM + Guard (Platt) Prob</div><div class="val" style="color:var(--accent)">${(pFair*100).toFixed(1)}%</div><div class="sub">80%-approval cutoff = ${(th*100).toFixed(1)}%</div></div>
    <div class="kpi"><div class="label">Final Credit Decision</div><div class="val">${decision}</div><div class="sub">Fair &amp; FPR-controlled policy</div></div>
  `;

  contribs.sort((a, b) => Math.abs(b.cFair) - Math.abs(a.cFair));
  let rh = '<table><thead><tr><th>Feature</th><th>Applicant Input</th><th>Fair Log-Odds Contribution</th><th>Model Odds Ratio (e<sup>w</sup>)</th><th>Impact</th></tr></thead><tbody>';
  contribs.slice(0, 6).forEach(c => {
    const dir = c.cFair >= 0 ? '<span class="badge fair">Positive (+)</span>' : '<span class="badge unfair">Risk Driver (-)</span>';
    rh += `<tr><td><code>${c.feature}</code></td><td>${c.val}</td><td>${c.cFair >= 0 ? '+' : ''}${c.cFair.toFixed(3)}</td><td>${c.or.toFixed(2)}</td><td>${dir}</td></tr>`;
  });
  document.getElementById('sim-reasons').innerHTML = rh + '</tbody></table>';
}

fetch('/api/data').then(r => r.json()).then(d => { DATA = d; renderAll(); });
</script>
</body>
</html>
"""


class ShowcaseHandler(BaseHTTPRequestHandler):
    payload_bytes = None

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
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(self.payload_bytes)))
            self.end_headers()
            self.wfile.write(self.payload_bytes)
        elif parsed.startswith('/figures/'):
            fname = Path(parsed).name
            fpath = FIGURES_DIR / fname
            if fpath.exists() and fpath.is_file():
                data = fpath.read_bytes()
                ctype = mimetypes.guess_type(str(fpath))[0] or 'image/png'
                self.send_response(200)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404, 'Figure not found')
        else:
            self.send_error(404, 'Not found')

    def log_message(self, format, *args):
        return


def main():
    payload = load_dashboard_payload()
    ShowcaseHandler.payload_bytes = json.dumps(payload).encode('utf-8')
    server = ThreadingHTTPServer(('127.0.0.1', PORT), ShowcaseHandler)
    print(f"Fair Credit Scoring Showcase running at http://localhost:{PORT}", flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
