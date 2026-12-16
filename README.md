# Fair Credit Scoring: Proxy Leakage Audit, FPR-Guarded Fair GLM & Multi-Dataset Validation

An end-to-end, reproducible fairness-aware credit scoring framework validating **in-processing fairness** (`Fairlearn` Exponentiated Gradient with Equalized Odds), **Proxy Leakage Auditing**, **False Positive Rate (FPR) Risk Control**, **Decision Threshold & Bank Profit Optimization**, **Non-Linear Benchmarking (XGBoost & LightGBM)**, and **Regulatory Explainability (Odds Ratios, Weight Compression & SHAP)** across two real-world lending datasets:

1. **Kiva Microfinance** (`561,212` loans × `307` features — 4-table integration)
2. **Home Credit Default Risk** (`307,507` loans × `239` features — real loan repayment vs default validation)

---

## Key Results Summary

### 1. Cross-Dataset Model Comparison (`reports/tables/model_comparison_summary.csv`)

| Dataset | Model | Threshold | ROC-AUC | PR-AUC | FPR | TPR | EOD (≤ 0.05) | DPD | Bank Profit / 1k | Interpretability |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Kiva** | Baseline GLM | 0.5 | 0.9412 | 0.9941 | 0.1437 | 0.8999 | 0.0640 *(Unfair)* | 0.1434 | 156.40 | High (Odds Ratios) |
| **Kiva** | Fair GLM (Unweighted) | 0.5 | 0.9104 | 0.9894 | **0.6118** *(Risk!)* | 0.9921 | 0.0047 | 0.0450 | 139.39 | High (Odds Ratios) |
| **Kiva** | **Fair GLM + FPR Guard** | **0.3** | **0.9309** | 0.9923 | **0.2465** *(0.0926 @0.5)* | 0.9442 | **0.0190** *(Fair)* | 0.0931 | **157.12** | **High (Odds Ratios)** |
| **Kiva** | XGBoost | 0.5 | 0.9745 | 0.9979 | 0.0865 | 0.9138 | 0.0493 | 0.1348 | 163.15 | Low (Black-Box) |
| **Kiva** | LightGBM | 0.5 | 0.9756 | 0.9980 | 0.0851 | 0.9150 | 0.0501 *(>0.05)* | 0.1358 | 163.46 | Low (Black-Box) |
| **Home Credit** | Baseline GLM | 0.5 | 0.7481 | 0.9673 | 0.3249 | 0.6915 | 0.0915 *(Unfair)* | 0.1028 | 100.92 | High (Odds Ratios) |
| **Home Credit** | Fair GLM (Unweighted) | 0.5 | 0.7337 | 0.9637 | **0.9865** *(Risk!)* | 0.9986 | 0.0051 | 0.0005 | 103.96 | High (Odds Ratios) |
| **Home Credit** | **Fair GLM + FPR Guard** | **0.5** | **0.7358** | 0.9639 | **0.4034** *(0.2568 @0.6)* | 0.7456 | **0.0176** *(Fair)* | **0.0277** | **104.51** | **High (Odds Ratios)** |
| **Home Credit** | XGBoost | 0.5 | 0.7635 | 0.9696 | 0.3269 | 0.7160 | 0.0944 *(Unfair)* | 0.1064 | 105.25 | Low (Black-Box) |
| **Home Credit** | LightGBM | 0.5 | 0.7644 | 0.9699 | 0.3307 | 0.7235 | 0.0952 *(Unfair)* | 0.1076 | 106.31 | Low (Black-Box) |

*Note: Expected Bank Profit / 1k uses `TP = +0.20` (net interest margin) and `FP = -1.00` (principal loss given default).*

---

## 9-Step Workflow & Project Structure

| Step | Stage | Code / Notebook | Key Outputs & Artifacts |
| :---: | :--- | :--- | :--- |
| **1** | **Multi-Table Data Cleaning & Audit** | `src/data.py`, `notebooks/00_eda.ipynb` | `data/processed/kiva_clean.parquet`, `home_credit_clean.parquet`, `reports/tables/*_data_quality_audit.csv`, `reports/figures/*_eda_bias.png` |
| **2–3** | **Unconstrained Baseline GLM** | `src/fair_glm.py`, `notebooks/01_baseline.ipynb` | Proves natural algorithmic bias even after removing `gender` (`EOD = 0.0640` Kiva, `0.0915` Home Credit) |
| **4** | **Proxy Leakage Audit (Reverse Model)** | `src/nonlinear_models.py`, `notebooks/02_proxy_audit.ipynb` | `Proxy AUC = 0.7966` (Kiva), `0.8254` (Home Credit); `reports/figures/*_proxy_leakage.png`, `reports/tables/*_proxy_features.csv` |
| **5** | **In-Processing Fair GLM** | `src/fair_glm.py`, `notebooks/03_fair_glm.ipynb` | Fairlearn `ExponentiatedGradient` + `EqualizedOdds`; achieves `EOD = 0.0047`, exposes leniency FPR spike (`0.6118` Kiva, `0.9865` HC) |
| **6** | **FPR Guard & Threshold Sweep (`0.3`–`0.7`)** | `src/fair_glm.py`, `src/metrics.py`, `notebooks/04_fpr_threshold_sweep.ipynb` | `fp_penalty=10.0` loss guard + threshold sweep + Pareto $\epsilon$ sweep; `reports/figures/*_fpr_threshold_sweep.png`, `reports/tables/*_threshold_sweep.csv` |
| **7** | **Home Credit Default Risk Validation** | `src/run_full_pipeline.py`, `notebooks/05_home_credit_validation.ipynb` | Validates full framework on real default outcomes (`307,507` loans, `55,374` `DAYS_EMPLOYED==365243` anomalies cleaned) |
| **8** | **Non-Linear Comparison (XGBoost & LightGBM)** | `src/nonlinear_models.py`, `notebooks/06_nonlinear_comparison.ipynb` | Shows GBDTs gain small AUC (`+1.5%` on HC) at the cost of higher bias (`EOD ~0.095`) and black-box opacity; `reports/figures/model_comparison_kiva_hc.png` |
| **9** | **Explainability & Thesis Artifacts** | `src/plotting.py`, `notebooks/07_explainability_artifacts.ipynb` | Top 10 Odds Ratios ($e^w$), Baseline vs Fair GLM weight compression, and SHAP attribution comparison; `reports/figures/*_odds_ratios_top10.png`, `*_coef_compression.png`, `*_shap_summary.png` |

---

## Reproducing the Entire Pipeline

```powershell
# 1. Process raw datasets & build data quality audits
.venv\Scripts\python.exe src/data.py

# 2. Run full modeling, threshold sweep, Pareto sweep, XGBoost/LightGBM & SHAP pipeline
.venv\Scripts\python.exe src/run_full_pipeline.py
```

All generated tables are saved under `reports/tables/` and all publication-ready figures under `reports/figures/`.
