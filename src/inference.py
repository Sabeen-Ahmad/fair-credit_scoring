import re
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
        cg['options'] = [{'col': o, 'label': o[len(cg['prefix']):].replace('_', ' ')} for o in opts]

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
        'pos_drivers': [
            {'feature': f, 'label': friendly_feature_label(f), 'contrib': round(float(c), 4)}
            for f, c in res['pos_drivers']
        ],
        'neg_drivers': [
            {'feature': f, 'label': friendly_feature_label(f), 'contrib': round(float(c), 4)}
            for f, c in res['neg_drivers']
        ],
    }


_FRIENDLY_MAP = {
    'EXT_SOURCE_1': 'External Credit Bureau Score #1',
    'EXT_SOURCE_2': 'External Credit Bureau Score #2',
    'EXT_SOURCE_3': 'External Credit Bureau Score #3',
    'AMT_INCOME_TOTAL': 'Declared Annual Income',
    'AMT_CREDIT': 'Requested Loan Principal',
    'AMT_GOODS_PRICE': 'Financed Goods / Asset Value',
    'AMT_ANNUITY': 'Annual Loan Installment (Annuity)',
    'CREDIT_INCOME_RATIO': 'Loan-to-Income Leverage Ratio',
    'ANNUITY_INCOME_RATIO': 'Annual Debt-Service-to-Income Ratio',
    'CREDIT_TERM': 'Implicit Amortization Rate (Annuity/Credit)',
    'DAYS_BIRTH': 'Applicant Age / Credit History Maturity',
    'DAYS_EMPLOYED': 'Employment Tenure Length',
    'DAYS_EMPLOYED_RATIO': 'Career Stability Ratio (Tenure/Age)',
    'DAYS_EMPLOYED_ANOM': 'Unverified / Retired Employment Flag',
    'FLAG_OWN_CAR_Y': 'Vehicle Ownership Asset',
    'FLAG_OWN_REALTY_Y': 'Real Estate / Property Ownership',
    'FLAG_DOCUMENT_3': 'Submitted Primary Supporting Document #3',
    'FLAG_DOCUMENT_8': 'Submitted Supporting Document #8',
    'OBS_30_CNT_SOCIAL_CIRCLE': 'Social Network Minor Delinquency Count (30d)',
    'OBS_60_CNT_SOCIAL_CIRCLE': 'Social Network Delinquency Count (60d)',
    'DEF_30_CNT_SOCIAL_CIRCLE': 'Social Network Defaults (30d)',
    'REGION_RATING_CLIENT': 'Regional Credit Risk Tier',
    'REGION_RATING_CLIENT_W_CITY': 'City-Adjusted Regional Risk Tier',
    'loan_amount': 'Requested Microfinance Loan Amount (USD)',
    'term_in_months': 'Microfinance Repayment Term (Months)',
    'MPI': 'Regional Multidimensional Poverty Index (MPI)',
    'rural_pct': 'Rural Borrower Concentration (%)',
}


def friendly_feature_label(feat):
    """Translates raw column/one-hot identifiers into plain-English banking explanations."""
    if feat in _FRIENDLY_MAP:
        return _FRIENDLY_MAP[feat]
    prefixes = [
        ('OCCUPATION_TYPE_', 'Occupation: '),
        ('NAME_EDUCATION_TYPE_', 'Education Level: '),
        ('NAME_INCOME_TYPE_', 'Income Source: '),
        ('NAME_FAMILY_STATUS_', 'Marital Status: '),
        ('repayment_interval_', 'Repayment Schedule: '),
        ('sector_', 'Business Sector: '),
        ('world_region_', 'World Region: '),
        ('country_', 'Country: '),
        ('currency_', 'Loan Currency: '),
        ('Loan_Theme_Type_', 'Loan Program Theme: '),
        ('WALLSMATERIAL_MODE_', 'Housing Construction: '),
    ]
    for pref, title in prefixes:
        if feat.startswith(pref):
            return title + feat[len(pref):].replace('_', ' ')
    return feat.replace('_', ' ').title()


def _scale_num(num_str, suffix):
    val = float(num_str.replace(',', ''))
    if suffix:
        s = suffix.lower()
        if s == 'k':
            val *= 1000.0
        elif s == 'm':
            val *= 1_000_000.0
    return val


def _match_category_option(feature_cols, cat_prefix, text_low, aliases=None):
    opts = sorted([c for c in feature_cols if c.startswith(cat_prefix)])
    if not opts:
        return None
    if aliases:
        for kw, target_suffix in aliases:
            if kw in text_low:
                cand = f"{cat_prefix}{target_suffix}"
                if cand in opts:
                    return cand
    # Fallback: direct substring match against normalized option suffix (longest match first)
    scored = []
    for opt in opts:
        raw_name = opt[len(cat_prefix):].replace('_', ' ').lower()
        tokens = [t for t in raw_name.split() if len(t) >= 3]
        if raw_name in text_low:
            scored.append((len(raw_name) + 100, opt))
        elif tokens and all(t in text_low for t in tokens):
            scored.append((len(raw_name) + 10, opt))
    if scored:
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]
    return None


def parse_case_text(bundle, text):
    """
    Parses a natural-language or key-value applicant case description into
    structured form fields (numeric, categories, gender) for live scoring.
    """
    prefix = bundle['prefix']
    feats = bundle['feature_columns']
    t_raw = (text or '').strip()
    t = t_raw.lower()

    numeric = {}
    categories = {}
    matched_notes = []
    gender = None

    if re.search(r'\b(female|woman|girl|she|her)\b', t):
        gender = 0
        matched_notes.append('Audit Gender = Female (0)')
    elif re.search(r'\b(male|man|boy|he|his)\b', t):
        gender = 1
        matched_notes.append('Audit Gender = Male (1)')

    if prefix == 'hc':
        m = re.search(r'(?:annual\s+)?income(?:\s+(?:is|of|around))?\s*[:=]?\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*([km])?\b|\bearns?\s+\$?\s*(\d[\d,]*(?:\.\d+)?)\s*([km])?\b', t)
        if m:
            val = _scale_num(m.group(1) or m.group(3), m.group(2) or m.group(4))
            numeric['AMT_INCOME_TOTAL'] = val
            matched_notes.append(f"Annual Income = {val:,.0f}")

        m = re.search(r'(?:credit(?!\s+score)|loan|apply(?:ing)?|request(?:s|ing|ed)?|borrow(?:s|ing)?)(?:\s+(?:for|a|an|the|amount|principal|of))*\s*[:=]?\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*([km])?\b|\$?\s*(\d[\d,]*(?:\.\d+)?)\s*([km])?\s*loan\b', t)
        if m:
            val = _scale_num(m.group(1) or m.group(3), m.group(2) or m.group(4))
            numeric['AMT_CREDIT'] = val
            matched_notes.append(f"Loan Credit = {val:,.0f}")

        m = re.search(r'goods?(?:\s+(?:price|value|worth|of|for))?\s*[:=]?\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*([km])?\b|\$?\s*(\d[\d,]*(?:\.\d+)?)\s*([km])?\s*goods?\b', t)
        if m:
            val = _scale_num(m.group(1) or m.group(3), m.group(2) or m.group(4))
            numeric['AMT_GOODS_PRICE'] = val
            matched_notes.append(f"Goods Price = {val:,.0f}")

        m = re.search(r'(?:annuity|installment|emi)(?:\s+(?:is|of))?\s*[:=]?\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*([km])?\b', t)
        if m:
            val = _scale_num(m.group(1), m.group(2))
            numeric['AMT_ANNUITY'] = val
            matched_notes.append(f"Annuity = {val:,.0f}")

        # Individual external credit scores (e.g. ext_source_3=0.22 or score 2: 0.7)
        specific_scores = {}
        for idx, val_str, pct in re.findall(r'(?:ext[_\s]*source[_\s]*|external\s+score\s*|credit\s+score\s*)([123])\s*[:=is]?\s*(0?\.\d+|1(?:\.0+)?|\d{1,3})\s*(%)?', t):
            sv = float(val_str)
            if pct or sv > 1.0:
                sv = min(1.0, sv / 100.0)
            specific_scores[int(idx)] = round(sv, 3)

        if specific_scores:
            for idx, sv in specific_scores.items():
                numeric[f'EXT_SOURCE_{idx}'] = sv
                matched_notes.append(f"EXT_SOURCE_{idx} = {sv:.2f}")
        else:
            m = re.search(r'(?:ext(?:ernal)?|credit)\s+scores?(?:\s+(?:are|is|of|around|at))?\s*[:=]?\s*(0?\.\d+|1(?:\.0+)?)', t)
            if m:
                sv = min(1.0, max(0.0, float(m.group(1))))
                numeric['EXT_SOURCE_1'] = numeric['EXT_SOURCE_2'] = numeric['EXT_SOURCE_3'] = sv
                matched_notes.append(f"All External Scores = {sv:.2f}")
            elif re.search(r'\b(low|poor|weak|bad)\s+(?:external\s+|credit\s+)?scores?\b|\bpoor\s+credit\b', t):
                numeric['EXT_SOURCE_1'] = numeric['EXT_SOURCE_2'] = numeric['EXT_SOURCE_3'] = 0.22
                matched_notes.append("External Scores = 0.22 (Low/Poor)")
            elif re.search(r'\b(high|strong|prime|excellent|good)\s+(?:external\s+|credit\s+)?scores?\b|\bstrong\s+credit\b', t):
                numeric['EXT_SOURCE_1'] = numeric['EXT_SOURCE_2'] = numeric['EXT_SOURCE_3'] = 0.78
                matched_notes.append("External Scores = 0.78 (Strong/Prime)")

        m = re.search(r'\bage\s*[:=is]?\s*(\d{2})\b|\b(\d{2})[-\s]+(?:year|yr)[-\s]*old\b', t)
        if m:
            age_val = int(m.group(1) or m.group(2))
            if 18 <= age_val <= 85:
                numeric['age_years'] = age_val
                matched_notes.append(f"Age = {age_val}y")

        if re.search(r'\b(unemployed|retired|pensioner|no\s+employment|0\s+years?\s+employ)', t):
            numeric['emp_years'] = 0.0
            matched_notes.append("Employment = 0y (Retired/Unemployed)")
        else:
            m = re.search(r'(?:employ(?:ed|ment)(?:\s+(?:for|length|tenure|of))?|tenure(?:\s+of)?)\s*[:=is]?\s*([\d.]+)\s*(years?|yrs?|y|months?|mos?)\b|([\d.]+)\s*(years?|yrs?)\s+employ', t)
            if m:
                num_s = m.group(1) or m.group(3)
                unit = (m.group(2) or m.group(4) or 'years').lower()
                emp_val = float(num_s) / 12.0 if unit.startswith('m') else float(num_s)
                numeric['emp_years'] = round(emp_val, 1)
                matched_notes.append(f"Employment = {numeric['emp_years']}y")

        if re.search(r'\b(no\s+car|without\s+(?:a\s+)?car|car\s*[:=]\s*0|doesn\'?t\s+own\s+(?:a\s+)?car)\b', t):
            numeric['FLAG_OWN_CAR_Y'] = 0
            matched_notes.append("Owns Car = No")
        elif re.search(r'\b(owns?\s+(?:a\s+)?car|has\s+(?:a\s+)?car|with\s+car|car\s+owner|car\s*[:=]\s*1)\b', t):
            numeric['FLAG_OWN_CAR_Y'] = 1
            matched_notes.append("Owns Car = Yes")

        occ = _match_category_option(feats, 'OCCUPATION_TYPE_', t, aliases=[
            ('driver', 'Drivers'),
            ('medicine', 'Medicine_staff'),
            ('nurse', 'Medicine_staff'),
            ('doctor', 'Medicine_staff'),
            ('low skill', 'Low_skill_Laborers'),
            ('low-skill', 'Low_skill_Laborers'),
            ('labor', 'Laborers'),
            ('accountant', 'Accountants'),
            ('manager', 'Managers'),
            ('sales', 'Sales_staff'),
            ('core staff', 'Core_staff'),
            ('security', 'Security_staff'),
            ('tech', 'High_skill_tech_staff'),
            ('it staff', 'High_skill_tech_staff'),
            ('cleaning', 'Cleaning_staff'),
            ('chef', 'Cooking_staff'),
            ('cook', 'Cooking_staff'),
        ])
        if occ:
            categories['OCCUPATION_TYPE_'] = occ
            matched_notes.append("Occupation = " + occ.replace('OCCUPATION_TYPE_', '').replace('_', ' '))

        edu = _match_category_option(feats, 'NAME_EDUCATION_TYPE_', t, aliases=[
            ('incomplete higher', 'Incomplete_higher'),
            ('lower secondary', 'Lower_secondary'),
            ('higher education', 'Higher_education'),
            ('university', 'Higher_education'),
            ('bachelor', 'Higher_education'),
            ('academic', 'Academic_degree'),
            ('phd', 'Academic_degree'),
            ('secondary', 'Secondary_secondary_special'),
            ('high school', 'Secondary_secondary_special'),
        ])
        if edu:
            categories['NAME_EDUCATION_TYPE_'] = edu
            matched_notes.append("Education = " + edu.replace('NAME_EDUCATION_TYPE_', '').replace('_', ' '))

        inc_t = _match_category_option(feats, 'NAME_INCOME_TYPE_', t, aliases=[
            ('pensioner', 'Pensioner'),
            ('retired', 'Pensioner'),
            ('state servant', 'State_servant'),
            ('government', 'State_servant'),
            ('commercial', 'Commercial_associate'),
            ('business', 'Commercial_associate'),
            ('working', 'Working'),
            ('salaried', 'Working'),
        ])
        if inc_t:
            categories['NAME_INCOME_TYPE_'] = inc_t
            matched_notes.append("Income Type = " + inc_t.replace('NAME_INCOME_TYPE_', '').replace('_', ' '))

    else:
        m = re.search(r'(?:loan(?:\s+amount)?|apply(?:ing)?|request(?:s|ing|ed)?|borrow(?:s|ing)?)(?:\s+(?:for|a|an|of))*\s*[:=]?\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*([km])?\b|\$\s*(\d[\d,]*(?:\.\d+)?)\s*([km])?\s*loan\b', t)
        if m:
            val = _scale_num(m.group(1) or m.group(3), m.group(2) or m.group(4))
            numeric['loan_amount'] = val
            matched_notes.append(f"Loan Amount = ${val:,.0f}")

        m = re.search(r'(?:term(?:\s+of)?|for)\s*[:=]?\s*(\d+)\s*[-\s]?(?:months?|mos?\b)|(\d+)\s*[-\s]?(?:month|mo)\b', t)
        if m:
            term_v = int(m.group(1) or m.group(2))
            numeric['term_in_months'] = term_v
            matched_notes.append(f"Term = {term_v} months")

        m = re.search(r'mpi(?:\s+(?:of|is|=|:))?\s*(0?\.\d+)', t)
        if m:
            mpi_v = float(m.group(1))
            numeric['MPI'] = mpi_v
            matched_notes.append(f"MPI Poverty = {mpi_v:.3f}")
        elif 'high poverty' in t:
            numeric['MPI'] = 0.45
            matched_notes.append("MPI Poverty = 0.45 (High Poverty)")
        elif 'low poverty' in t:
            numeric['MPI'] = 0.05
            matched_notes.append("MPI Poverty = 0.05 (Low Poverty)")

        m = re.search(r'rural(?:\s+share)?(?:\s+of|\s*[:=is])?\s*([\d.]+)\s*%?|([\d.]+)\s*%\s*rural', t)
        if m:
            rv = min(100.0, float(m.group(1) or m.group(2)))
            numeric['rural_pct'] = rv
            matched_notes.append(f"Rural Share = {rv:.0f}%")
        elif 'urban' in t:
            numeric['rural_pct'] = 15.0
            matched_notes.append("Rural Share = 15% (Urban)")
        elif 'rural' in t:
            numeric['rural_pct'] = 85.0
            matched_notes.append("Rural Share = 85% (Rural)")

        rep = _match_category_option(feats, 'repayment_interval_', t, aliases=[
            ('irregular', 'irregular'),
            ('monthly', 'monthly'),
            ('bullet', 'bullet'),
            ('weekly', 'weekly'),
        ])
        if rep:
            categories['repayment_interval_'] = rep
            matched_notes.append("Schedule = " + rep.replace('repayment_interval_', '').title())

        sec = _match_category_option(feats, 'sector_', t, aliases=[
            ('farmer', 'Agriculture'),
            ('farming', 'Agriculture'),
            ('crop', 'Agriculture'),
            ('shop', 'Retail'),
            ('store', 'Retail'),
            ('school', 'Education'),
            ('tuition', 'Education'),
            ('college', 'Education'),
            ('bakery', 'Food'),
            ('grocery', 'Food'),
        ])
        if sec:
            categories['sector_'] = sec
            matched_notes.append("Sector = " + sec.replace('sector_', '').replace('_', ' '))

        reg = _match_category_option(feats, 'world_region_', t, aliases=[
            ('sub-saharan', 'Sub_Saharan_Africa'),
            ('africa', 'Sub_Saharan_Africa'),
            ('south asia', 'South_Asia'),
            ('pakistan', 'South_Asia'),
            ('india', 'South_Asia'),
            ('east asia', 'East_Asia_and_the_Pacific'),
            ('philippines', 'East_Asia_and_the_Pacific'),
            ('latin america', 'Latin_America_and_the_Caribbean'),
            ('middle east', 'Arab_States'),
        ])
        if reg:
            categories['world_region_'] = reg
            matched_notes.append("Region = " + reg.replace('world_region_', '').replace('_', ' '))

    return {
        'numeric': numeric,
        'categories': categories,
        'gender': gender,
        'matched_notes': matched_notes,
    }
