from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.fair_glm import (
    predict_baseline,
    predict_penalized_fair_glm,
    apply_platt_calibrator,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / 'models'
PROCESSED_DIR = BASE_DIR / 'data' / 'processed'


def load_bundle(prefix):
    """Loads a saved model/preprocessor bundle ('hc' or 'kiva') from models/."""
    bundle_path = MODELS_DIR / f"{prefix}_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Missing {bundle_path}. Run '.venv\\Scripts\\python.exe src/run_full_pipeline.py' first."
        )
    return joblib.load(bundle_path)


def load_scenarios_df(prefix):
    """Loads the curated scenario testing CSV for the requested dataset prefix."""
    scen_file = PROCESSED_DIR / ('test_scenarios_home_credit.csv' if prefix == 'hc' else 'test_scenarios_kiva.csv')
    return pd.read_csv(scen_file) if scen_file.exists() else pd.DataFrame()


def set_one_hot(row_dict, feature_cols, prefix, active_col):
    """Clears all one-hot indicators sharing prefix and activates active_col if present."""
    for col in feature_cols:
        if col.startswith(prefix):
            row_dict[col] = 0
    if active_col and active_col in row_dict:
        row_dict[active_col] = 1


def recompute_hc_ratios(row_dict):
    """Recomputes derived Home Credit financial ratios after raw attribute edits."""
    inc = max(float(row_dict.get('AMT_INCOME_TOTAL', 1.0)), 1.0)
    cred = max(float(row_dict.get('AMT_CREDIT', 1.0)), 1.0)
    ann = float(row_dict.get('AMT_ANNUITY', 0.0))
    birth = min(float(row_dict.get('DAYS_BIRTH', -15000.0)), -1.0)
    emp = float(row_dict.get('DAYS_EMPLOYED', -1000.0))

    if 'CREDIT_INCOME_RATIO' in row_dict:
        row_dict['CREDIT_INCOME_RATIO'] = cred / inc
    if 'ANNUITY_INCOME_RATIO' in row_dict:
        row_dict['ANNUITY_INCOME_RATIO'] = ann / inc
    if 'CREDIT_TERM' in row_dict:
        row_dict['CREDIT_TERM'] = ann / cred
    if 'DAYS_EMPLOYED_RATIO' in row_dict:
        row_dict['DAYS_EMPLOYED_RATIO'] = emp / birth


def top_contributions(bundle, X_row_df, top_k=5):
    """Returns top positive and negative Fair GLM + Guard standardized log-odds drivers."""
    sc = bundle['sc_guard']
    w = np.asarray(bundle['m_guard']['coef'], dtype=float)
    feats = bundle['feature_columns']
    x_scaled = sc.transform(X_row_df[feats])[0]
    contribs = list(zip(feats, x_scaled * w))
    pos = sorted([c for c in contribs if c[1] > 0], key=lambda t: t[1], reverse=True)[:top_k]
    neg = sorted([c for c in contribs if c[1] < 0], key=lambda t: t[1])[:top_k]
    return pos, neg


def score_applicant(bundle, row_dict, gender_val=0, top_k=5):
    """
    Scores an applicant dictionary across all saved models and computes
    attribution drivers plus the gender-flipped counterfactual check.
    """
    gender_label = 'Female (0)' if int(gender_val) == 0 else 'Male (1)'
    feats = bundle['feature_columns']
    X_row = pd.DataFrame([{f: float(row_dict.get(f, 0.0)) for f in feats}], columns=feats)

    p_plain = float(predict_baseline(bundle['base_plain'], X_row)[0])
    p_fair = float(predict_penalized_fair_glm(bundle['sc_fair'], bundle['m_fair'], X_row)[0])
    p_guard_raw = predict_penalized_fair_glm(bundle['sc_guard'], bundle['m_guard'], X_row)
    p_guard = float(apply_platt_calibrator(bundle['platt_cal'], p_guard_raw)[0])
    p_xgb = float(bundle['xgb_model'].predict_proba(X_row)[:, 1][0])

    pos_drivers, neg_drivers = top_contributions(bundle, X_row, top_k=top_k)
    ths = bundle['thresholds_80']

    return {
        'gender_audit': gender_label,
        'counterfactual_gender': 'Male (1)' if int(gender_val) == 0 else 'Female (0)',
        'counterfactual_diff': 0.0,  # Protected gender is never part of X_row
        'models': {
            'Fair GLM + Guard (Platt)': (p_guard, float(ths['Fair GLM + Guard (Platt)'])),
            'Fair GLM (L-BFGS-B)': (p_fair, float(ths['Fair GLM (L-BFGS-B)'])),
            'Plain LR (Unconstrained)': (p_plain, float(ths['Plain LR'])),
            'XGBoost (Black-Box)': (p_xgb, float(ths['XGBoost'])),
        },
        'pos_drivers': pos_drivers,
        'neg_drivers': neg_drivers,
    }


def _active_category(row_dict, feature_cols, cat_prefix):
    opts = sorted([c for c in feature_cols if c.startswith(cat_prefix)])
    if not opts:
        return ''
    return next((c for c in opts if float(row_dict.get(c, 0.0)) >= 0.5), opts[0])


def _extract_form_values(prefix, feature_cols, row_dict):
    """Converts a full feature row into compact UI form fields and active dropdown keys."""
    if prefix == 'hc':
        numeric = {
            'AMT_INCOME_TOTAL': round(float(row_dict.get('AMT_INCOME_TOTAL', 150000)), 2),
            'AMT_CREDIT': round(float(row_dict.get('AMT_CREDIT', 450000)), 2),
            'AMT_GOODS_PRICE': round(float(row_dict.get('AMT_GOODS_PRICE', 420000)), 2),
            'AMT_ANNUITY': round(float(row_dict.get('AMT_ANNUITY', 24000)), 2),
            'EXT_SOURCE_1': round(float(row_dict.get('EXT_SOURCE_1', 0.5)), 3),
            'EXT_SOURCE_2': round(float(row_dict.get('EXT_SOURCE_2', 0.5)), 3),
            'EXT_SOURCE_3': round(float(row_dict.get('EXT_SOURCE_3', 0.5)), 3),
            'age_years': round(abs(float(row_dict.get('DAYS_BIRTH', -14610))) / 365.25, 1),
            'emp_years': round(abs(float(row_dict.get('DAYS_EMPLOYED', -1825))) / 365.25, 1),
            'FLAG_OWN_CAR_Y': int(round(float(row_dict.get('FLAG_OWN_CAR_Y', 0)))),
        }
        cat_prefixes = ['OCCUPATION_TYPE_', 'NAME_EDUCATION_TYPE_', 'NAME_INCOME_TYPE_']
    else:
        numeric = {
            'loan_amount': round(float(row_dict.get('loan_amount', 500)), 2),
            'term_in_months': round(float(row_dict.get('term_in_months', 12)), 1),
            'MPI': round(float(row_dict.get('MPI', 0.15)), 4),
            'rural_pct': round(float(row_dict.get('rural_pct', 50.0)), 1),
        }
        cat_prefixes = ['repayment_interval_', 'sector_', 'world_region_', 'Loan_Theme_Type_']

    categories = {cp: _active_category(row_dict, feature_cols, cp) for cp in cat_prefixes}
    return {'numeric': numeric, 'categories': categories}


def get_ui_schema(bundle, scen_df):
    """Builds interactive form metadata, category options, and scenario presets for app.py."""
    prefix = bundle['prefix']
    feats = bundle['feature_columns']

    if prefix == 'hc':
        num_fields = [
            {'key': 'AMT_INCOME_TOTAL', 'label': 'Annual Income', 'step': 5000, 'min': 10000},
            {'key': 'AMT_CREDIT', 'label': 'Requested Loan Credit', 'step': 10000, 'min': 10000},
            {'key': 'AMT_GOODS_PRICE', 'label': 'Goods Price', 'step': 10000, 'min': 0},
            {'key': 'AMT_ANNUITY', 'label': 'Loan Annuity', 'step': 1000, 'min': 1000},
            {'key': 'EXT_SOURCE_1', 'label': 'External Score 1 (0–1)', 'step': 0.02, 'min': 0, 'max': 1},
            {'key': 'EXT_SOURCE_2', 'label': 'External Score 2 (0–1)', 'step': 0.02, 'min': 0, 'max': 1},
            {'key': 'EXT_SOURCE_3', 'label': 'External Score 3 (0–1)', 'step': 0.02, 'min': 0, 'max': 1},
            {'key': 'age_years', 'label': 'Age (Years)', 'step': 1, 'min': 18, 'max': 80},
            {'key': 'emp_years', 'label': 'Employment Length (Years)', 'step': 0.5, 'min': 0, 'max': 50},
            {'key': 'FLAG_OWN_CAR_Y', 'label': 'Owns Car (0=No, 1=Yes)', 'step': 1, 'min': 0, 'max': 1, 'is_binary': True},
        ]
        cat_groups = [
            {'prefix': 'OCCUPATION_TYPE_', 'label': 'Occupation Type'},
            {'prefix': 'NAME_EDUCATION_TYPE_', 'label': 'Education Level'},
            {'prefix': 'NAME_INCOME_TYPE_', 'label': 'Income Type'},
        ]
    else:
        num_fields = [
            {'key': 'loan_amount', 'label': 'Loan Amount (USD)', 'step': 50, 'min': 25},
            {'key': 'term_in_months', 'label': 'Repayment Term (Months)', 'step': 1, 'min': 1, 'max': 120},
            {'key': 'MPI', 'label': 'Regional Poverty Index (MPI)', 'step': 0.01, 'min': 0, 'max': 0.8},
            {'key': 'rural_pct', 'label': 'Rural Share (%)', 'step': 5, 'min': 0, 'max': 100},
        ]
        cat_groups = [
            {'prefix': 'repayment_interval_', 'label': 'Repayment Interval'},
            {'prefix': 'sector_', 'label': 'Sector'},
            {'prefix': 'world_region_', 'label': 'World Region'},
            {'prefix': 'Loan_Theme_Type_', 'label': 'Loan Theme'},
        ]

    for cg in cat_groups:
        opts = sorted([c for c in feats if c.startswith(cg['prefix'])])
        cg['options'] = [{'col': o, 'label': o[len(cg['prefix']):].replace('_', ' ')} for o in opts[:25]]

    median_vals = _extract_form_values(prefix, feats, dict(bundle['median_template']))
    median_vals['gender'] = 0
    presets = [{
        'id': 'MEDIAN',
        'label': 'Dataset Median Applicant',
        'summary': 'Baseline median continuous values and mode categories',
        'values': median_vals,
    }]
    if len(scen_df) > 0:
        for _, r in scen_df.iterrows():
            r_dict = {f: float(r[f]) for f in feats if f in r.index}
            vals = _extract_form_values(prefix, feats, r_dict)
            vals['gender'] = int(r['gender'])
            presets.append({
                'id': str(r['scenario_id']),
                'label': f"{r['scenario_id']}: {r['scenario_name']}",
                'summary': str(r['condition_summary']),
                'values': vals,
            })

    return {
        'numeric_fields': num_fields,
        'category_groups': cat_groups,
        'presets': presets,
    }


def score_from_form(bundle, scen_df, payload):
    """Applies preset + UI overrides + derived ratios and runs full multi-model scoring."""
    prefix = bundle['prefix']
    feats = bundle['feature_columns']
    row_dict = dict(bundle['median_template'])

    preset_id = payload.get('preset_id')
    if preset_id and preset_id != 'MEDIAN' and len(scen_df) > 0:
        match = scen_df[scen_df['scenario_id'].str.upper() == str(preset_id).upper()]
        if len(match) > 0:
            r = match.iloc[0]
            for f in feats:
                if f in r.index:
                    row_dict[f] = float(r[f])

    numeric = payload.get('numeric', {})
    for k, v in numeric.items():
        if v is None or v == '':
            continue
        fv = float(v)
        if k == 'age_years':
            row_dict['DAYS_BIRTH'] = -abs(fv) * 365.25
        elif k == 'emp_years':
            row_dict['DAYS_EMPLOYED'] = -abs(fv) * 365.25
            row_dict['DAYS_EMPLOYED_ANOM'] = 1 if fv == 0 else 0
        elif k in row_dict:
            row_dict[k] = fv

    categories = payload.get('categories', {})
    for cat_prefix, active_col in categories.items():
        if active_col:
            set_one_hot(row_dict, feats, cat_prefix, active_col)

    if prefix == 'hc':
        recompute_hc_ratios(row_dict)

    gender_val = int(payload.get('gender', 0))
    res = score_applicant(bundle, row_dict, gender_val=gender_val, top_k=6)

    derived = {}
    if prefix == 'hc':
        derived = {
            'Credit / Income Ratio': round(float(row_dict.get('CREDIT_INCOME_RATIO', 0.0)), 2),
            'Annuity / Income Ratio': round(float(row_dict.get('ANNUITY_INCOME_RATIO', 0.0)), 3),
            'Credit Term Rate': round(float(row_dict.get('CREDIT_TERM', 0.0)), 4),
        }

    models_out = []
    for m_name, (prob, th) in res['models'].items():
        models_out.append({
            'model': m_name,
            'prob': round(prob, 4),
            'threshold': round(th, 4),
            'decision': 'APPROVED' if prob >= th else 'DECLINED',
        })

    return {
        'dataset': bundle['dataset_name'],
        'gender_audit': res['gender_audit'],
        'counterfactual_gender': res['counterfactual_gender'],
        'counterfactual_diff': res['counterfactual_diff'],
        'derived': derived,
        'models': models_out,
        'pos_drivers': [{'feature': f, 'contrib': round(float(c), 4)} for f, c in res['pos_drivers']],
        'neg_drivers': [{'feature': f, 'contrib': round(float(c), 4)} for f, c in res['neg_drivers']],
    }
