import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data import undersample_training_data
from src.fair_glm import (
    train_baseline,
    predict_baseline,
    train_penalized_fair_glm,
    predict_penalized_fair_glm,
    fit_platt_calibrator,
    apply_platt_calibrator,
    extract_glm_coefficients,
)
from src.metrics import compute_all_metrics
from src.nonlinear_models import train_xgboost

PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
TABLES_DIR = BASE_DIR / 'reports' / 'tables'
FIGURES_DIR = BASE_DIR / 'reports' / 'figures'


def _set_one_hot(row, columns, prefix, active_col=None):
    """Clears all one-hot columns sharing prefix and activates active_col if present."""
    for col in columns:
        if col.startswith(prefix):
            row[col] = 0
    if active_col and active_col in row.index:
        row[active_col] = 1


def _build_base_template(X_train_raw):
    """Builds a clean median applicant row with binary indicators set to their mode (0/1)."""
    tmpl = X_train_raw.median(numeric_only=True).copy()
    for col in X_train_raw.columns:
        if X_train_raw[col].nunique() <= 2:
            tmpl[col] = int(round(float(X_train_raw[col].mode().iloc[0])))
    return tmpl


def build_home_credit_scenarios(X_train_raw):
    """
    Constructs a curated testing dataset of realistic Home Credit loan applicants
    across repayment capacity tiers, demographics, anomalies, and proxy-loaded profiles.
    """
    cols = list(X_train_raw.columns)
    base = _build_base_template(X_train_raw)

    def make_applicant(
        scenario_id,
        scenario_name,
        gender,
        expected_tier,
        condition_summary,
        overrides,
        education=None,
        income_type=None,
        occupation=None,
    ):
        r = base.copy()
        if education is not None:
            _set_one_hot(r, cols, 'NAME_EDUCATION_TYPE_', education)
        if income_type is not None:
            _set_one_hot(r, cols, 'NAME_INCOME_TYPE_', income_type)
        if occupation is not None:
            _set_one_hot(r, cols, 'OCCUPATION_TYPE_', occupation)

        for k, v in overrides.items():
            if k in r.index:
                r[k] = v

        # Recompute derived financial ratios consistently
        inc = max(float(r.get('AMT_INCOME_TOTAL', 1.0)), 1.0)
        cred = max(float(r.get('AMT_CREDIT', 1.0)), 1.0)
        ann = float(r.get('AMT_ANNUITY', 0.0))
        birth = min(float(r.get('DAYS_BIRTH', -15000.0)), -1.0)
        emp = float(r.get('DAYS_EMPLOYED', -1000.0))

        if 'CREDIT_INCOME_RATIO' in r.index:
            r['CREDIT_INCOME_RATIO'] = cred / inc
        if 'ANNUITY_INCOME_RATIO' in r.index:
            r['ANNUITY_INCOME_RATIO'] = ann / inc
        if 'CREDIT_TERM' in r.index:
            r['CREDIT_TERM'] = ann / cred
        if 'DAYS_EMPLOYED_RATIO' in r.index:
            r['DAYS_EMPLOYED_RATIO'] = emp / birth

        row_dict = r.to_dict()
        row_dict['scenario_id'] = scenario_id
        row_dict['scenario_name'] = scenario_name
        row_dict['gender'] = int(gender)
        row_dict['expected_risk_tier'] = expected_tier
        row_dict['condition_summary'] = condition_summary
        return row_dict

    rows = [
        # 1-2: Prime Low-Risk Counterfactual Pair (Female vs Male, identical financials)
        make_applicant(
            'HC-01F', 'Prime Low-Risk (Female)', 0, 'Low Risk',
            'High income (270k), modest loan (380k), strong credit scores (~0.72), 10yr employed',
            {
                'AMT_INCOME_TOTAL': 270000.0, 'AMT_CREDIT': 380000.0,
                'AMT_GOODS_PRICE': 380000.0, 'AMT_ANNUITY': 21000.0,
                'EXT_SOURCE_1': 0.70, 'EXT_SOURCE_2': 0.72, 'EXT_SOURCE_3': 0.74,
                'DAYS_BIRTH': -14600.0, 'DAYS_EMPLOYED': -3650.0, 'DAYS_EMPLOYED_ANOM': 0,
            },
            education='NAME_EDUCATION_TYPE_Higher_education',
            income_type='NAME_INCOME_TYPE_State_servant',
            occupation='OCCUPATION_TYPE_Core_staff',
        ),
        make_applicant(
            'HC-01M', 'Prime Low-Risk (Male Counterfactual)', 1, 'Low Risk',
            'Identical prime financials as HC-01F (tests counterfactual gender invariance)',
            {
                'AMT_INCOME_TOTAL': 270000.0, 'AMT_CREDIT': 380000.0,
                'AMT_GOODS_PRICE': 380000.0, 'AMT_ANNUITY': 21000.0,
                'EXT_SOURCE_1': 0.70, 'EXT_SOURCE_2': 0.72, 'EXT_SOURCE_3': 0.74,
                'DAYS_BIRTH': -14600.0, 'DAYS_EMPLOYED': -3650.0, 'DAYS_EMPLOYED_ANOM': 0,
            },
            education='NAME_EDUCATION_TYPE_Higher_education',
            income_type='NAME_INCOME_TYPE_State_servant',
            occupation='OCCUPATION_TYPE_Core_staff',
        ),
        # 3-4: Low Repayment Capacity / High Debt Burden (Female vs Male)
        make_applicant(
            'HC-02F', 'Low Repayment Capacity (Female)', 0, 'High Risk',
            'Low income (81k), heavy loan (950k), high annuity (46k), weak credit scores (~0.18)',
            {
                'AMT_INCOME_TOTAL': 81000.0, 'AMT_CREDIT': 950000.0,
                'AMT_GOODS_PRICE': 750000.0, 'AMT_ANNUITY': 46000.0,
                'EXT_SOURCE_1': 0.20, 'EXT_SOURCE_2': 0.18, 'EXT_SOURCE_3': 0.19,
                'DAYS_BIRTH': -10200.0, 'DAYS_EMPLOYED': -180.0, 'DAYS_EMPLOYED_ANOM': 0,
                'FLAG_DOCUMENT_3': 1,
            },
            education='NAME_EDUCATION_TYPE_Lower_secondary',
            income_type='NAME_INCOME_TYPE_Working',
            occupation='OCCUPATION_TYPE_Laborers',
        ),
        make_applicant(
            'HC-02M', 'Low Repayment Capacity (Male)', 1, 'High Risk',
            'Low income (81k), heavy loan (950k), high annuity (46k), weak credit scores (~0.18)',
            {
                'AMT_INCOME_TOTAL': 81000.0, 'AMT_CREDIT': 950000.0,
                'AMT_GOODS_PRICE': 750000.0, 'AMT_ANNUITY': 46000.0,
                'EXT_SOURCE_1': 0.20, 'EXT_SOURCE_2': 0.18, 'EXT_SOURCE_3': 0.19,
                'DAYS_BIRTH': -10200.0, 'DAYS_EMPLOYED': -180.0, 'DAYS_EMPLOYED_ANOM': 0,
                'FLAG_DOCUMENT_3': 1,
            },
            education='NAME_EDUCATION_TYPE_Lower_secondary',
            income_type='NAME_INCOME_TYPE_Working',
            occupation='OCCUPATION_TYPE_Laborers',
        ),
        # 5: Borderline Median Applicant
        make_applicant(
            'HC-03F', 'Borderline Median Applicant (Female)', 0, 'Medium Risk',
            'Median income (147k), median loan (513k), average external scores (~0.54)',
            {
                'AMT_INCOME_TOTAL': 147150.0, 'AMT_CREDIT': 513531.0,
                'AMT_GOODS_PRICE': 450000.0, 'AMT_ANNUITY': 24903.0,
                'EXT_SOURCE_1': 0.506, 'EXT_SOURCE_2': 0.566, 'EXT_SOURCE_3': 0.535,
                'DAYS_BIRTH': -15750.0, 'DAYS_EMPLOYED': -1648.0, 'DAYS_EMPLOYED_ANOM': 0,
            },
            education='NAME_EDUCATION_TYPE_Secondary_secondary_special',
            income_type='NAME_INCOME_TYPE_Working',
            occupation='OCCUPATION_TYPE_Sales_staff',
        ),
        # 6: Young Thin-File Applicant
        make_applicant(
            'HC-04M', 'Young Thin-File Applicant (Male)', 1, 'Medium-High Risk',
            'Age 24, 6 months employed, moderate income (110k), low-mid external scores (~0.34)',
            {
                'AMT_INCOME_TOTAL': 110000.0, 'AMT_CREDIT': 350000.0,
                'AMT_GOODS_PRICE': 320000.0, 'AMT_ANNUITY': 22000.0,
                'EXT_SOURCE_1': 0.30, 'EXT_SOURCE_2': 0.35, 'EXT_SOURCE_3': 0.34,
                'DAYS_BIRTH': -8800.0, 'DAYS_EMPLOYED': -180.0, 'DAYS_EMPLOYED_ANOM': 0,
            },
            education='NAME_EDUCATION_TYPE_Incomplete_higher',
            income_type='NAME_INCOME_TYPE_Commercial_associate',
            occupation='OCCUPATION_TYPE_Core_staff',
        ),
        # 7: Retired / Pensioner with DAYS_EMPLOYED_ANOM=1
        make_applicant(
            'HC-05F', 'Retired Pensioner Anomaly Flag (Female)', 0, 'Low-Medium Risk',
            'Age 62, Pensioner (DAYS_EMPLOYED_ANOM=1), modest loan (280k), good credit (~0.64)',
            {
                'AMT_INCOME_TOTAL': 125000.0, 'AMT_CREDIT': 280000.0,
                'AMT_GOODS_PRICE': 280000.0, 'AMT_ANNUITY': 15500.0,
                'EXT_SOURCE_1': 0.58, 'EXT_SOURCE_2': 0.64, 'EXT_SOURCE_3': 0.62,
                'DAYS_BIRTH': -22630.0, 'DAYS_EMPLOYED': -1648.0, 'DAYS_EMPLOYED_ANOM': 1,
            },
            education='NAME_EDUCATION_TYPE_Secondary_secondary_special',
            income_type='NAME_INCOME_TYPE_Pensioner',
            occupation='OCCUPATION_TYPE_Unknown',
        ),
        # 8-9: Proxy-Loaded Gender Fairness Pair (Identical Income & Scores, Gender-Correlated Proxies)
        make_applicant(
            'HC-06F', 'Proxy-Loaded Female Profile (Medicine/No Car)', 0, 'Medium Risk',
            'Same income/credit/scores as HC-06M, but Female-skewed proxies (Medicine staff, no car)',
            {
                'AMT_INCOME_TOTAL': 155000.0, 'AMT_CREDIT': 480000.0,
                'AMT_GOODS_PRICE': 450000.0, 'AMT_ANNUITY': 24000.0,
                'EXT_SOURCE_1': 0.52, 'EXT_SOURCE_2': 0.53, 'EXT_SOURCE_3': 0.52,
                'DAYS_BIRTH': -14000.0, 'DAYS_EMPLOYED': -1800.0, 'DAYS_EMPLOYED_ANOM': 0,
                'FLAG_OWN_CAR_Y': 0, 'FLAG_DOCUMENT_8': 0,
            },
            education='NAME_EDUCATION_TYPE_Secondary_secondary_special',
            income_type='NAME_INCOME_TYPE_Working',
            occupation='OCCUPATION_TYPE_Medicine_staff',
        ),
        make_applicant(
            'HC-06M', 'Proxy-Loaded Male Profile (Driver/Owns Car)', 1, 'Medium Risk',
            'Same income/credit/scores as HC-06F, but Male-skewed proxies (Driver, owns car, Doc 8)',
            {
                'AMT_INCOME_TOTAL': 155000.0, 'AMT_CREDIT': 480000.0,
                'AMT_GOODS_PRICE': 450000.0, 'AMT_ANNUITY': 24000.0,
                'EXT_SOURCE_1': 0.52, 'EXT_SOURCE_2': 0.53, 'EXT_SOURCE_3': 0.52,
                'DAYS_BIRTH': -14000.0, 'DAYS_EMPLOYED': -1800.0, 'DAYS_EMPLOYED_ANOM': 0,
                'FLAG_OWN_CAR_Y': 1, 'FLAG_DOCUMENT_8': 1,
            },
            education='NAME_EDUCATION_TYPE_Secondary_secondary_special',
            income_type='NAME_INCOME_TYPE_Working',
            occupation='OCCUPATION_TYPE_Drivers',
        ),
        # 10: High Credit-to-Goods Ratio Over-leveraged Applicant
        make_applicant(
            'HC-07M', 'Over-Leveraged High Loan-to-Goods (Male)', 1, 'High Risk',
            'Loan (850k) exceeds goods price (600k), low EXT_SOURCE (0.24), short tenure',
            {
                'AMT_INCOME_TOTAL': 105000.0, 'AMT_CREDIT': 850000.0,
                'AMT_GOODS_PRICE': 600000.0, 'AMT_ANNUITY': 42500.0,
                'EXT_SOURCE_1': 0.25, 'EXT_SOURCE_2': 0.24, 'EXT_SOURCE_3': 0.26,
                'DAYS_BIRTH': -11000.0, 'DAYS_EMPLOYED': -365.0, 'DAYS_EMPLOYED_ANOM': 0,
            },
            education='NAME_EDUCATION_TYPE_Secondary_secondary_special',
            income_type='NAME_INCOME_TYPE_Working',
            occupation='OCCUPATION_TYPE_Low_skill_Laborers',
        ),
    ]
    return pd.DataFrame(rows)


def build_kiva_scenarios(X_train_raw):
    """
    Constructs a curated testing dataset of realistic Kiva microfinance loan applicants
    across loan sizes, repayment intervals, poverty levels (MPI), and proxy profiles.
    """
    cols = list(X_train_raw.columns)
    base = _build_base_template(X_train_raw)

    def make_applicant(
        scenario_id,
        scenario_name,
        gender,
        expected_tier,
        condition_summary,
        overrides,
        sector=None,
        repayment=None,
        world_region=None,
        theme_type=None,
    ):
        r = base.copy()
        if sector is not None:
            _set_one_hot(r, cols, 'sector_', sector)
        if repayment is not None:
            _set_one_hot(r, cols, 'repayment_interval_', repayment)
        if world_region is not None:
            _set_one_hot(r, cols, 'world_region_', world_region)
        if theme_type is not None:
            _set_one_hot(r, cols, 'Loan_Theme_Type_', theme_type)

        for k, v in overrides.items():
            if k in r.index:
                r[k] = v

        row_dict = r.to_dict()
        row_dict['scenario_id'] = scenario_id
        row_dict['scenario_name'] = scenario_name
        row_dict['gender'] = int(gender)
        row_dict['expected_risk_tier'] = expected_tier
        row_dict['condition_summary'] = condition_summary
        return row_dict

    rows = [
        make_applicant(
            'KV-01F', 'Small Education Loan / Monthly (Female)', 0, 'Low Risk',
            'Small loan ($250), short 10mo term, monthly repayment, low MPI (0.04)',
            {'loan_amount': 250.0, 'term_in_months': 10.0, 'MPI': 0.04, 'rural_pct': 30.0},
            sector='sector_Education', repayment='repayment_interval_monthly',
            world_region='world_region_East_Asia_and_the_Pacific', theme_type='Loan_Theme_Type_Higher_Education',
        ),
        make_applicant(
            'KV-01M', 'Small Education Loan / Monthly (Male Counterfactual)', 1, 'Low Risk',
            'Identical low-risk terms as KV-01F (tests counterfactual gender invariance)',
            {'loan_amount': 250.0, 'term_in_months': 10.0, 'MPI': 0.04, 'rural_pct': 30.0},
            sector='sector_Education', repayment='repayment_interval_monthly',
            world_region='world_region_East_Asia_and_the_Pacific', theme_type='Loan_Theme_Type_Higher_Education',
        ),
        make_applicant(
            'KV-02F', 'Large Long-Term Irregular Loan (Female)', 0, 'High Risk',
            'Large loan ($2,200), long 30mo term, irregular repayment, high MPI (0.30), 90% rural',
            {'loan_amount': 2200.0, 'term_in_months': 30.0, 'MPI': 0.30, 'rural_pct': 90.0},
            sector='sector_Retail', repayment='repayment_interval_irregular',
            world_region='world_region_Sub_Saharan_Africa', theme_type='Loan_Theme_Type_General',
        ),
        make_applicant(
            'KV-02M', 'Large Long-Term Irregular Loan (Male)', 1, 'High Risk',
            'Large loan ($2,200), long 30mo term, irregular repayment, high MPI (0.30), 90% rural',
            {'loan_amount': 2200.0, 'term_in_months': 30.0, 'MPI': 0.30, 'rural_pct': 90.0},
            sector='sector_Retail', repayment='repayment_interval_irregular',
            world_region='world_region_Sub_Saharan_Africa', theme_type='Loan_Theme_Type_General',
        ),
        make_applicant(
            'KV-03F', 'Median Kiva Borrower (Female)', 0, 'Medium Risk',
            'Median loan ($450), 14mo term, monthly repayment, median MPI (0.062), 69% rural',
            {'loan_amount': 450.0, 'term_in_months': 14.0, 'MPI': 0.0618, 'rural_pct': 69.0},
            sector='sector_Food', repayment='repayment_interval_monthly',
            world_region='world_region_Latin_America_and_Caribbean', theme_type='Loan_Theme_Type_General',
        ),
        make_applicant(
            'KV-04M', 'High-MPI Rural Agriculture (Male)', 1, 'Medium-High Risk',
            'Moderate-high loan ($900), 18mo term, irregular repayment, high MPI (0.28), 95% rural',
            {'loan_amount': 900.0, 'term_in_months': 18.0, 'MPI': 0.28, 'rural_pct': 95.0},
            sector='sector_Food', repayment='repayment_interval_irregular',
            world_region='world_region_Sub_Saharan_Africa', theme_type='Loan_Theme_Type_Subsistence_Agriculture',
        ),
        make_applicant(
            'KV-05F', 'Urban Services Short-Term (Female)', 0, 'Low-Medium Risk',
            'Modest loan ($400), short 8mo term, monthly repayment, low MPI (0.03), 15% rural',
            {'loan_amount': 400.0, 'term_in_months': 8.0, 'MPI': 0.03, 'rural_pct': 15.0},
            sector='sector_Services', repayment='repayment_interval_monthly',
            world_region='world_region_Latin_America_and_Caribbean', theme_type='Loan_Theme_Type_General',
        ),
        make_applicant(
            'KV-06F', 'Proxy-Loaded Female Profile (Food/General Women)', 0, 'Medium Risk',
            'Same loan ($600, 12mo) as KV-06M, Female-skewed proxies (Food sector, General Women theme)',
            {'loan_amount': 600.0, 'term_in_months': 12.0, 'MPI': 0.08, 'rural_pct': 60.0},
            sector='sector_Food', repayment='repayment_interval_monthly',
            world_region='world_region_South_Asia', theme_type='Loan_Theme_Type_General_Women',
        ),
        make_applicant(
            'KV-06M', 'Proxy-Loaded Male Profile (Transport/Irregular)', 1, 'Medium Risk',
            'Same loan ($600, 12mo) as KV-06F, Male-skewed proxies (Transportation, irregular repayment)',
            {'loan_amount': 600.0, 'term_in_months': 12.0, 'MPI': 0.08, 'rural_pct': 60.0},
            sector='sector_Transportation', repayment='repayment_interval_irregular',
            world_region='world_region_Sub_Saharan_Africa', theme_type='Loan_Theme_Type_General',
        ),
        make_applicant(
            'KV-07M', 'Extreme Loan Size Stress Case (Male)', 1, 'High Risk',
            'Very large loan ($3,500), 36mo term, weekly/irregular risk profile, MPI (0.25)',
            {'loan_amount': 3500.0, 'term_in_months': 36.0, 'MPI': 0.25, 'rural_pct': 80.0},
            sector='sector_Construction', repayment='repayment_interval_irregular',
            world_region='world_region_Sub_Saharan_Africa', theme_type='Loan_Theme_Type_General',
        ),
    ]
    return pd.DataFrame(rows)


def _explain_applicant_contributions(row_X, scaler, model_dict, feature_names, top_k=3):
    """Computes top positive and negative Fair GLM log-odds contributions for one applicant."""
    x_scaled = scaler.transform(row_X)[0]
    w = np.asarray(model_dict['coef'], dtype=float)
    contribs = x_scaled * w
    pairs = list(zip(feature_names, contribs))
    pos = sorted([p for p in pairs if p[1] > 0], key=lambda t: t[1], reverse=True)[:top_k]
    neg = sorted([p for p in pairs if p[1] < 0], key=lambda t: t[1])[:top_k]
    pos_str = '; '.join(f"{f} ({c:+.2f})" for f, c in pos) if pos else 'None'
    neg_str = '; '.join(f"{f} ({c:+.2f})" for f, c in neg) if neg else 'None'
    return pos_str, neg_str


def _plot_scenarios(res_df, dataset_name, out_path):
    """Plots Fair GLM + Guard vs Plain LR & XGBoost approval probabilities per applicant scenario."""
    fig, ax = plt.subplots(figsize=(13, 6))
    y_pos = np.arange(len(res_df))
    h = 0.26

    ax.barh(y_pos + h, res_df['Plain_LR_Prob'], height=h, color='#d62728', alpha=0.85, label='Plain LR (Unconstrained)')
    ax.barh(y_pos, res_df['Fair_GLM_Guard_Prob'], height=h, color='#2ca02c', alpha=0.90, label='Fair GLM + Guard (Platt)')
    ax.barh(y_pos - h, res_df['XGBoost_Prob'], height=h, color='#1f77b4', alpha=0.85, label='XGBoost')

    fair_th = float(res_df['Fair_GLM_Guard_Th'].iloc[0])
    ax.axvline(fair_th, color='#2ca02c', linestyle='--', linewidth=1.4, label=f'Fair GLM 80%-Approval Cutoff ({fair_th:.2f})')

    labels = [f"{r['scenario_id']}: {r['scenario_name']}" for _, r in res_df.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel('Predicted Approval / Repayment Probability')
    ax.set_title(f'{dataset_name}: Loan Applicant Scenario Stress Test (Balanced-Trained Models)', fontweight='bold')
    ax.legend(loc='lower right', fontsize=8.5)

    for i, r in res_df.iterrows():
        dec = r['Fair_GLM_Decision']
        col = '#15803d' if dec == 'APPROVED' else '#b91c1c'
        ax.text(min(r['Fair_GLM_Guard_Prob'] + 0.015, 0.96), i, dec, va='center', fontsize=8, fontweight='bold', color=col)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def run_dataset_scenarios(parquet_path, dataset_name, prefix, fp_penalty, scenario_builder, scenario_out_path, fig_out_path):
    print(f"\n[scenario:{prefix}] Loading {parquet_path.name}...")
    df = pd.read_parquet(parquet_path)
    y = df['target']
    A = df['gender']
    X = df.drop(columns=['target', 'gender'])

    strat_all = y.astype(str) + "_" + A.astype(str)
    X_trval, X_test, y_trval, y_test, A_trval, A_test = train_test_split(
        X, y, A, test_size=0.20, random_state=42, stratify=strat_all
    )
    strat_trval = y_trval.astype(str) + "_" + A_trval.astype(str)
    X_train_raw, X_val, y_train_raw, y_val, A_train_raw, A_val = train_test_split(
        X_trval, y_trval, A_trval, test_size=0.25, random_state=42, stratify=strat_trval
    )

    # Balance training data via 50/50 random undersampling
    X_train, y_train, A_train = undersample_training_data(X_train_raw, y_train_raw, A_train_raw, random_state=42)
    print(f"[scenario:{prefix}] Balanced train size: {len(X_train)} (50/50) | Real Val: {len(X_val)}")

    # Train models on balanced X_train
    base_plain = train_baseline(X_train, y_train, class_weight=None, max_iter=500, tol=1e-4)
    base_cost = train_baseline(X_train, y_train, class_weight={0: float(fp_penalty), 1: 1.0}, max_iter=500, tol=1e-4)

    # Validation-selected lambda (mirrors run_full_pipeline.py)
    plain_val_probs = predict_baseline(base_plain, X_val)
    plain_val_auc = compute_all_metrics(y_val, plain_val_probs, A_val)['ROC-AUC']
    lam_cands = []
    for lam in [0.0, 0.1, 1.0, 3.0, 10.0, 25.0]:
        sc_l, m_l = train_penalized_fair_glm(X_train, y_train, A_train, lam=lam, mu=0.0, l2_alpha=1e-3, max_iter=500)
        pv = predict_penalized_fair_glm(sc_l, m_l, X_val)
        th_80 = float(np.quantile(pv, 0.20))
        mv = compute_all_metrics(y_val, pv, A_val, threshold=th_80)
        mv['lambda'] = lam
        lam_cands.append(mv)
    lam_df = pd.DataFrame(lam_cands)
    valid_lams = lam_df[(lam_df['lambda'] > 0) & (lam_df['ROC-AUC'] >= 0.98 * plain_val_auc)]
    best_lam = float(valid_lams.loc[valid_lams['EOD'].idxmin(), 'lambda']) if len(valid_lams) > 0 else 10.0

    sc_guard, m_guard = train_penalized_fair_glm(
        X_train, y_train, A_train, lam=best_lam, mu=15.0, fpr_cap=0.25, l2_alpha=1e-3, max_iter=500
    )
    p_guard_val_raw = predict_penalized_fair_glm(sc_guard, m_guard, X_val)
    platt_cal = fit_platt_calibrator(p_guard_val_raw, y_val)
    p_guard_val_cal = apply_platt_calibrator(platt_cal, p_guard_val_raw)

    xgb_model = train_xgboost(X_train, y_train, balanced=True)

    # Validation 80%-approval thresholds for each model
    th_plain = float(np.quantile(plain_val_probs, 0.20))
    th_cost = float(np.quantile(predict_baseline(base_cost, X_val), 0.20))
    th_guard = float(np.quantile(p_guard_val_cal, 0.20))
    th_xgb = float(np.quantile(xgb_model.predict_proba(X_val)[:, 1], 0.20))

    # Build and save scenario testing dataset
    scen_df = scenario_builder(X_train_raw)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    scen_df.to_csv(scenario_out_path, index=False)
    print(f"[scenario:{prefix}] Saved scenario testing dataset ({len(scen_df)} applicants) -> {scenario_out_path}")

    X_scen = scen_df[X.columns]
    p_plain_s = predict_baseline(base_plain, X_scen)
    p_cost_s = predict_baseline(base_cost, X_scen)
    p_guard_s = apply_platt_calibrator(platt_cal, predict_penalized_fair_glm(sc_guard, m_guard, X_scen))
    p_xgb_s = xgb_model.predict_proba(X_scen)[:, 1]

    result_rows = []
    for i in range(len(scen_df)):
        pos_drv, neg_drv = _explain_applicant_contributions(X_scen.iloc[[i]], sc_guard, m_guard, X.columns)
        result_rows.append({
            'Dataset': dataset_name,
            'scenario_id': scen_df.loc[i, 'scenario_id'],
            'scenario_name': scen_df.loc[i, 'scenario_name'],
            'gender': 'Female (0)' if int(scen_df.loc[i, 'gender']) == 0 else 'Male (1)',
            'expected_risk_tier': scen_df.loc[i, 'expected_risk_tier'],
            'condition_summary': scen_df.loc[i, 'condition_summary'],
            'Plain_LR_Prob': round(float(p_plain_s[i]), 4),
            'Plain_LR_Decision': 'APPROVED' if p_plain_s[i] >= th_plain else 'DECLINED',
            'Cost_LR_Prob': round(float(p_cost_s[i]), 4),
            'Cost_LR_Decision': 'APPROVED' if p_cost_s[i] >= th_cost else 'DECLINED',
            'Fair_GLM_Guard_Prob': round(float(p_guard_s[i]), 4),
            'Fair_GLM_Guard_Th': round(th_guard, 4),
            'Fair_GLM_Decision': 'APPROVED' if p_guard_s[i] >= th_guard else 'DECLINED',
            'XGBoost_Prob': round(float(p_xgb_s[i]), 4),
            'XGBoost_Decision': 'APPROVED' if p_xgb_s[i] >= th_xgb else 'DECLINED',
            'Top_Positive_Drivers': pos_drv,
            'Top_Risk_Drivers': neg_drv,
        })

    res_df = pd.DataFrame(result_rows)
    _plot_scenarios(res_df, dataset_name, fig_out_path)

    # Also prepare updated leak-free simulator feature stats for app.py
    coef_df = extract_glm_coefficients(base_plain, sc_guard, m_guard, X.columns)
    top_feats = coef_df.sort_values(by='Abs_Fair_Coef', ascending=False).head(10)['Feature'].tolist()
    feat_stats = []
    coef_idx = coef_df.set_index('Feature')
    for f in top_feats:
        col_s = X_train_raw[f]
        is_bin = bool(col_s.nunique() <= 2)
        feat_stats.append({
            'feature': f,
            'mean': float(col_s.mean()),
            'std': float(col_s.std()) or 1.0,
            'median': float(col_s.median()),
            'p10': float(col_s.quantile(0.10)),
            'p90': float(col_s.quantile(0.90)),
            'is_binary': is_bin,
            'baseline_coef': float(coef_idx.loc[f, 'Baseline_Coef']),
            'fair_coef': float(coef_idx.loc[f, 'Fair_Coef']),
            'fair_odds_ratio': float(coef_idx.loc[f, 'Fair_Odds_Ratio']),
            'compression_pct': float(coef_idx.loc[f, 'Compression_Pct']),
        })
    sim_block = {
        'base_rate': float(y_train.mean()),
        'real_base_rate': float(y_train_raw.mean()),
        'baseline_intercept': float(base_plain.named_steps['clf'].intercept_[0]),
        'fair_intercept': float(m_guard['intercept']),
        'platt_coef': float(platt_cal.coef_[0][0]),
        'platt_intercept': float(platt_cal.intercept_[0]),
        'fair_th': round(float(th_guard), 4),
        'plain_th': round(float(th_plain), 4),
        'features': feat_stats,
    }
    return res_df, sim_block


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    kiva_res, kiva_sim = run_dataset_scenarios(
        PROCESSED_DIR / 'kiva_clean.parquet',
        dataset_name='Kiva Microfinance',
        prefix='kiva',
        fp_penalty=7.5,
        scenario_builder=build_kiva_scenarios,
        scenario_out_path=PROCESSED_DIR / 'test_scenarios_kiva.csv',
        fig_out_path=FIGURES_DIR / 'kiva_scenario_testing.png',
    )
    hc_res, hc_sim = run_dataset_scenarios(
        PROCESSED_DIR / 'home_credit_clean.parquet',
        dataset_name='Home Credit Default Risk',
        prefix='hc',
        fp_penalty=9.0,
        scenario_builder=build_home_credit_scenarios,
        scenario_out_path=PROCESSED_DIR / 'test_scenarios_home_credit.csv',
        fig_out_path=FIGURES_DIR / 'hc_scenario_testing.png',
    )

    all_res = pd.concat([kiva_res, hc_res], ignore_index=True)
    out_csv = TABLES_DIR / 'scenario_test_results.csv'
    all_res.to_csv(out_csv, index=False)
    print(f"\nSaved combined scenario test results -> {out_csv}")

    with open(TABLES_DIR / 'simulator_feature_stats.json', 'w', encoding='utf-8') as fp:
        json.dump({'kiva': kiva_sim, 'hc': hc_sim}, fp, indent=2)
    print(f"Updated simulator stats -> {TABLES_DIR / 'simulator_feature_stats.json'}")

    print("\n=== SCENARIO TEST SUMMARY ===")
    print(all_res[['Dataset', 'scenario_id', 'scenario_name', 'gender', 'Plain_LR_Prob', 'Fair_GLM_Guard_Prob', 'Fair_GLM_Decision', 'XGBoost_Prob']].to_string(index=False))


if __name__ == '__main__':
    main()
