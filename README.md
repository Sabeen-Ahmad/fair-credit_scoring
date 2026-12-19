# Fairness-Penalized Generalized Linear Model for Fair Credit Scoring

An end-to-end, reproducible algorithmic-fairness credit scoring framework (**CS-871 Machine Learning, SEECS NUST**) implementing a **differentiable Equalized Odds Fair GLM (`L-BFGS-B`)**, **False-Positive-Rate (FPR) Guard**, **train-only 50/50 class balancing with Validation Platt Recalibration**, **Reverse-Engineered Proxy Leakage Auditing**, **Test-Set Error Analysis**, **3-Seed Stability Validation**, and **interactive web (`app.py`) + terminal (`predict_loan.py`) runtime loan scoring** across two real-world lending datasets:

1. **Kiva Microfinance (`561,212` loans × `223` features)** — 4-table integration (`92.71%` funded / `7.29%` unfunded; post-outcome `lender_count` excluded).
2. **Home Credit Default Risk (`307,507` loans × `239` features)** — true bank loan repayment vs. default validation (`55,374` `DAYS_EMPLOYED == 365243` placeholder anomalies cleaned + financial ratios added).

---

## How the Implementation Works (Pipeline Architecture)

1. **Leak-Free Preprocessing & 60/20/20 Stratified Split (`src/data.py`)**
   - Splits each dataset **60% Train / 20% Validation / 20% Held-out Test** stratified jointly on `(target, gender)`.
   - Removes post-origination leakage (`lender_count` on Kiva) and anomalous values (`DAYS_EMPLOYED == 365243` on Home Credit) while adding domain financial ratios (`CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_TERM`, `DAYS_EMPLOYED_RATIO`).

2. **Train-Only 50/50 Class Balancing + Real Evaluation (`undersample_training_data` in `src/data.py`)**
   - Applies 50/50 random undersampling **only on `X_train`** (`336,726 → 49,068` on Kiva; `184,503 → 29,790` on Home Credit; see `reports/tables/class_balance_audit.csv`).
   - **Validation and Held-Out Test remain untouched** at real-world class proportions so ECE, precision, and Bank Profit reflect true lending economics.

3. **Reverse-Engineered Proxy Leakage Audit (`src/nonlinear_models.py`)**
   - Drops `gender` completely and trains a `DecisionTreeClassifier(max_depth=7)` to predict `gender` from operational/financial attributes alone.
   - Achieves **Proxy Audit ROC-AUC = `0.7899` (Kiva)** and **`0.8214` (Home Credit)**, demonstrating empirically why "fairness through unawareness" (simply deleting the protected column) fails.

4. **Differentiable Fair GLM + FPR Guard (`src/fair_glm.py`)**
   - Optimizes a single deterministic logistic model $p_i = \sigma(w^\top x_i + b)$ via SciPy **`L-BFGS-B`** (`max_iter=500`, `l2_alpha=1e-3`) using exact analytic gradients:
     $$\mathcal{L} = \mathcal{L}_{\text{log}} + \lambda\Big[(\text{TPR}_1 - \text{TPR}_0)^2 + (\text{FPR}_1 - \text{FPR}_0)^2\Big] + \mu\,\max(0, \bar{F} - c)^2 + \alpha_{\text{L2}}\|w\|_2^2$$
   - $\text{TPR}_g$ and $\text{FPR}_g$ are soft predicted-probability group rates; $\lambda \in \{0, 0.1, 1, 3, 10, 25\}$ is selected strictly on **Validation** keeping $\ge 98\%$ of `Plain LR` ROC-AUC (`λ = 3.0` on Kiva, `λ = 25.0` on Home Credit for seed `42`).
   - An FPR guard ($\mu = 15, c = 0.25$) prevents achieving fairness via indiscriminate approval.

5. **Validation Platt Recalibration (`fit_platt_calibrator` in `src/fair_glm.py`)**
   - Corrects the Bayes prior shift introduced by 50/50 undersampling and FPR regularization using logistic recalibration fitted strictly on Validation, reducing Expected Calibration Error (`ECE`) from **`0.3449 → 0.0030` (Home Credit)** and **`0.2949 → 0.0269` (Kiva)**.

6. **Matched-Approval Evaluation, Bootstrap CIs, 3-Seed & Error Analysis (`src/metrics.py`, `src/error_analysis.py`, `src/multi_seed.py`)**
   - All models (`Plain LR`, `Cost-Matched LR`, `Fair GLM`, `Fair GLM + Guard (Platt)`, `Fairlearn EG`, `XGBoost`, `LightGBM`) select thresholds strictly on Validation at matched `70%`, `80%`, and `90%` approval rates, evaluated with `300`-resample paired bootstrap 95% CIs, `42/43/44` multi-seed stability, and Test-Set Error Analysis (`TP/FP/TN/FN` + decision reallocation).

---

## Key Verified Results

### 1. Matched 80% Approval Comparison (Validation-Derived Cutoffs, Held-Out Test, Seed 42)
From `reports/tables/hc_matched_approval.csv`, `kiva_matched_approval.csv`, `hc_bootstrap_ci.csv`, and `kiva_bootstrap_ci.csv`:

| Dataset | Model | 80% Cutoff | ROC-AUC | ECE | FPR | TPR | EOD (`<=0.05`) | Boot 95% CI (EOD) | Bank Profit / 1k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Home Credit** | Plain LR | 0.388 | 0.7460 | 0.3423 | 0.5051 | 0.8287 | 0.0801 *(Boot 0.0850)* | [0.0724, 0.1053] | 111.58 |
| **Home Credit** | Fair GLM (L-BFGS-B) | 0.391 | 0.7440 | 0.3449 | 0.5055 | 0.8273 | **0.0219** *(Fair)* | [0.0160, 0.0314] | 111.29 |
| **Home Credit** | **Fair GLM + Guard (Platt)** | **0.881** | **0.7440** | **0.0030** | 0.5065 | 0.8281 | **0.0238** *(Fair, Sig Drop)* | [0.0181, 0.0359] | **111.36** |
| **Home Credit** | Fairlearn EG | 0.065 | 0.7453 | 0.7449 | 0.5049 | 0.8282 | 0.0532 | [0.0475, 0.0698] | 111.51 |
| **Home Credit** | XGBoost | 0.384 | 0.7602 | 0.3349 | 0.4834 | 0.8309 | 0.0794 | [0.0738, 0.1041] | 113.75 |
| **Kiva** | Plain LR | 0.384 | 0.8359 | 0.2829 | 0.3435 | 0.8351 | 0.1324 *(Boot 0.1331)* | [0.1276, 0.1398] | 129.83 |
| **Kiva** | Fair GLM (L-BFGS-B) | 0.408 | 0.8315 | 0.2949 | 0.3559 | 0.8339 | **0.0632** *(Sig Drop)* | [0.0571, 0.0686] | 128.70 |
| **Kiva** | **Fair GLM + Guard (Platt)** | **0.901** | **0.8332** | **0.0269** | 0.3498 | 0.8342 | **0.0638** *(0.0358 @90%)* | [0.0583, 0.0692] | **129.20** |
| **Kiva** | Fairlearn EG | 0.081 | 0.8229 | 0.6399 | 0.3863 | 0.8308 | 0.1416 | [0.1201, 0.1619] | 125.90 |
| **Kiva** | XGBoost | 0.350 | 0.8884 | 0.2327 | 0.2613 | 0.8423 | 0.1243 | [0.1192, 0.1431] | 137.15 |

*Note: On Home Credit, `Fair GLM + Guard (Platt)` holds `EOD <= 0.05` across all three matched approval rates (`70%`: `0.0243`, `80%`: `0.0238`, `90%`: `0.0167`). Expected Bank Profit / 1k uses `TP = +0.20` and `FP = -1.00`.*

### 2. 3-Seed Stability (`Seeds 42, 43, 44 @ 80% Approval`, `reports/tables/multi_seed_stability.csv`)

| Dataset | Model | Selected $\lambda$ | ROC-AUC (mean ± SD) | EOD (mean ± SD) | ECE (mean ± SD) | Bank Profit / 1k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Home Credit** | Plain LR | 25,25,3 | 0.7441 ± 0.0022 | 0.0718 ± 0.0099 | 0.3417 ± 0.0011 | 111.66 ± 0.16 |
| **Home Credit** | **Fair GLM + Guard (Platt)** | **25,25,3** | **0.7418 ± 0.0029** | **0.0209 ± 0.0072** | **0.0028 ± 0.0005** | **111.29 ± 0.07** |
| **Home Credit** | XGBoost | 25,25,3 | 0.7584 ± 0.0019 | 0.0762 ± 0.0090 | 0.3343 ± 0.0014 | 113.51 ± 0.39 |
| **Kiva** | Plain LR | 3,3,3 | 0.8370 ± 0.0010 | 0.1306 ± 0.0043 | 0.2824 ± 0.0005 | 129.85 ± 0.06 |
| **Kiva** | **Fair GLM + Guard (Platt)** | **3,3,3** | **0.8333 ± 0.0005** | **0.0642 ± 0.0015** | **0.0268 ± 0.0002** | **129.51 ± 0.34** |
| **Kiva** | XGBoost | 3,3,3 | 0.8900 ± 0.0017 | 0.1158 ± 0.0074 | 0.2322 ± 0.0004 | 137.39 ± 0.31 |

### 3. Test-Set Error Analysis & Kiva Leak Ablation
- **Decision Reallocation (`reports/tables/hc_decision_reallocation.csv` & `kiva_decision_reallocation.csv`):** Holding total approval at ~80%, switching from `Plain LR` to `Fair GLM + Guard (Platt)` rescues **`753` qualified Male borrowers (`TP`)** on Home Credit (reducing Male False Negative Rate from `22.3% → 18.8%`) and **`1,398` qualified Male loans** on Kiva (`FNR 26.83% → 21.57%`) with near-zero change in total defaults approved.
- **Kiva `lender_count` Ablation (`reports/tables/kiva_lender_count_ablation.csv`):** Removing the post-outcome `lender_count` column drops unconstrained balanced LR AUC from `0.9412` (leaky) to `0.8359` (clean pre-origination), exposing true baseline bias (`EOD = 0.2243 @0.5`, `0.1324 @80%`).
- **Scenario & Proxy Stress Tests (`reports/tables/scenario_test_results.csv`):** Counterfactual gender flips yield `0.000000` difference, and on proxy-loaded Home Credit profiles (`HC-06F` vs `HC-06M` with identical income/scores), `Plain LR` shifts **`-12.06` pts** (`0.6177 → 0.4971`) while `Fair GLM + Guard (Platt)` shifts **`-0.34` pts** (`0.9364 → 0.9330`, both `APPROVED`).

---

## Interactive Web Dashboard (`app.py`) & Terminal CLI (`predict_loan.py`)

Both tools load persisted model bundles (`models/hc_bundle.joblib`, `models/kiva_bundle.joblib`) via shared helpers in `src/inference.py` for **real-time multi-model scoring, adverse-action reason codes, and gender counterfactual auditing**:

### Option A — Interactive Web UI (`http://localhost:8501`)
```powershell
.venv\Scripts\python.exe app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser:
- **Tab 1 — Live Runtime Loan Scorer:** Select any curated scenario preset or edit income, credit, goods price, annuity, external credit scores, age, employment years, occupation/education (or Kiva loan amount, term, MPI, sector, repayment interval) to score all 4 models live (`Fair GLM + Guard Platt`, `Fair GLM`, `Plain LR`, `XGBoost`), inspect Fair GLM reason codes, and run a 1-click Female ↔ Male counterfactual check.
- **Tabs 2–5:** Explore Class Balance audits, Matched Approval (`70/80/90%`), Bootstrap CIs, 3-Seed Stability (`42/43/44`), Error Analysis (`TP/FP/TN/FN` & reallocation), Proxy Audit, Odds Ratios, SHAP, and the Viva Cheat Sheet.

### Option B — Terminal CLI (`predict_loan.py`)
```powershell
# Interactive menu (pick scenario or enter custom conditions)
.venv\Scripts\python.exe predict_loan.py

# Direct CLI examples
.venv\Scripts\python.exe predict_loan.py --dataset hc --preset HC-04M
.venv\Scripts\python.exe predict_loan.py --dataset hc --preset HC-01F --set AMT_INCOME_TOTAL=45000 --set EXT_SOURCE_2=0.18 --set EXT_SOURCE_3=0.15 --gender 1
.venv\Scripts\python.exe predict_loan.py --dataset kiva --preset KV-02F
```

---

## Project Structure & Reproducibility

```text
fair-credit-scoring/
├── app.py                        # Interactive HTTP showcase & live POST /api/score backend
├── predict_loan.py               # Interactive & CLI runtime loan decision auditor
├── src/
│   ├── data.py                   # Multi-table cleaning, quality audit, train-only 50/50 undersampling
│   ├── fair_glm.py               # Penalized Fair GLM (L-BFGS-B), FPR guard, Platt calibration, Fairlearn EG
│   ├── nonlinear_models.py       # Reverse proxy leakage Decision Tree audit, XGBoost, LightGBM
│   ├── metrics.py                # ECE, EOD, DPD, Bank Profit/1k, matched approval, 300-boot paired CIs
│   ├── error_analysis.py         # Gender-split TP/FP/TN/FN, decision reallocation, proxy-shrinkage Spearman check
│   ├── inference.py              # Shared joblib model bundle loader & live applicant scorer
│   ├── plotting.py               # Publication figures saved under reports/figures/
│   ├── run_full_pipeline.py      # Full end-to-end training, evaluation, error analysis & bundle saving
│   ├── multi_seed.py             # 3-seed stability evaluation (seeds 42, 43, 44)
│   └── scenario_testing.py       # Curated 20-applicant scenario stress tests
├── notebooks/                    # Simple-English walkthrough notebooks (00_eda.ipynb .. 07_explainability_artifacts.ipynb)
├── models/                       # Saved compressed joblib inference bundles (hc_bundle.joblib, kiva_bundle.joblib)
└── reports/
    ├── tables/                   # All verified CSV outputs & simulator stats JSON
    └── figures/                  # All high-resolution PNG evaluation figures
```

### Reproducing Everything From Scratch
```powershell
# 1. Process raw datasets (requires Kaggle raw CSVs under data/raw/)
.venv\Scripts\python.exe src\data.py

# 2. Run full modeling, bootstrap CIs, error analysis & save models/
.venv\Scripts\python.exe src\run_full_pipeline.py

# 3. Run 3-seed stability validation (seeds 42, 43, 44)
.venv\Scripts\python.exe src\multi_seed.py

# 4. Run 20-applicant scenario stress test
.venv\Scripts\python.exe src\scenario_testing.py
```

---

## Viva Q&A Quick Reference
1. **Why 50/50 train balancing + Platt scaling?** Undersampling touches only `X_train` so minority default patterns are learned cleanly, while Validation and Test remain real (~92:8). Validation Platt scaling removes the resulting Bayes prior shift (`ECE = 0.0030` on Home Credit, `0.0269` on Kiva).
2. **Why Fair GLM over XGBoost?** XGBoost gains ~`0.016` ROC-AUC on Home Credit (`0.7602` vs `0.7440`) but violates `EOD <= 0.05` at matched approval (`0.0794` vs **`0.0238`**), lacks global fixed odds ratios for ECOA/EU AI Act adverse-action notices, and exhibits much larger proxy shifts.
3. **Why test both Kiva and Home Credit?** Kiva measures crowdfunding completion (`92.71%`) rather than repayment (`EOD = 0.0642 ± 0.0015` at 80%, `0.0358` at 90%), whereas Home Credit provides real loan default labels confirming `EOD <= 0.05` across `70%`, `80%`, and `90%` approval (`0.0209 ± 0.0072` over 3 seeds at 80%).
