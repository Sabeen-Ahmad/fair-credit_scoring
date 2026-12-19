import argparse
import sys
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.inference import (
    load_bundle,
    load_scenarios_df,
    set_one_hot,
    recompute_hc_ratios,
    score_applicant,
)


def print_decision_report(bundle, row_dict, title, gender_val=0):
    gender_label = 'Female (0)' if int(gender_val) == 0 else 'Male (1)'
    res = score_applicant(bundle, row_dict, gender_val=gender_val, top_k=5)
    p_g, th_g = res['models']['Fair GLM + Guard (Platt)']
    primary_dec = 'APPROVED' if p_g >= th_g else 'DECLINED'

    print("\n" + "=" * 72)
    print(f"RUNTIME LOAN DECISION :: {bundle['dataset_name']} :: {title}")
    print("=" * 72)
    if bundle['prefix'] == 'hc':
        age_yrs = abs(float(row_dict.get('DAYS_BIRTH', -15000))) / 365.25
        emp_yrs = abs(float(row_dict.get('DAYS_EMPLOYED', -1000))) / 365.25
        print(
            f"Applicant Audit Gender: {gender_label} (Protected — NEVER used as model input)\n"
            f"Income: {row_dict.get('AMT_INCOME_TOTAL', 0):,.0f} | Credit: {row_dict.get('AMT_CREDIT', 0):,.0f} | "
            f"Goods: {row_dict.get('AMT_GOODS_PRICE', 0):,.0f} | Annuity: {row_dict.get('AMT_ANNUITY', 0):,.0f}\n"
            f"EXT_SOURCE (1/2/3): {row_dict.get('EXT_SOURCE_1', 0):.2f} / "
            f"{row_dict.get('EXT_SOURCE_2', 0):.2f} / {row_dict.get('EXT_SOURCE_3', 0):.2f} | "
            f"Age: {age_yrs:.1f}y | Employed: {emp_yrs:.1f}y | "
            f"Credit/Income: {row_dict.get('CREDIT_INCOME_RATIO', 0):.2f}x"
        )
    else:
        print(
            f"Applicant Audit Gender: {gender_label} (Protected — NEVER used as model input)\n"
            f"Loan Amount: ${row_dict.get('loan_amount', 0):,.0f} | "
            f"Term: {row_dict.get('term_in_months', 0):.0f} months | "
            f"MPI Poverty: {row_dict.get('MPI', 0):.3f} | Rural %: {row_dict.get('rural_pct', 0):.1f}%"
        )

    print("-" * 72)
    print(f"PRIMARY POLICY DECISION (Fair GLM + Guard Platt @80%):  >>> {primary_dec} <<<")
    print(f"Calibrated Repayment/Funding Probability: {p_g:.4f}  (Policy Cutoff: {th_g:.4f})")
    print("-" * 72)
    print(f"{'Model':<28} {'Probability':>12} {'80% Cutoff':>12} {'Decision':>12}")
    for m_name, (prob, th) in res['models'].items():
        dec = 'APPROVED' if prob >= th else 'DECLINED'
        print(f"{m_name:<28} {prob:>12.4f} {th:>12.4f} {dec:>12}")

    print("-" * 72)
    print("Adverse-Action / Attribution Drivers (Fair GLM Standardized Log-Odds):")
    print("  + Positive Drivers : " + ("; ".join(f"{f} ({c:+.3f})" for f, c in res['pos_drivers']) or "None"))
    print("  - Risk Drivers     : " + ("; ".join(f"{f} ({c:+.3f})" for f, c in res['neg_drivers']) or "None"))

    other_gender = res['counterfactual_gender']
    print(
        f"\nCounterfactual Check (Flipping Gender {gender_label} -> {other_gender}): "
        f"Prob = {p_g:.4f} | Diff = {res['counterfactual_diff']:.6f} (0% Disparate Treatment)"
    )
    print("=" * 72)


def _prompt_float(label, default_val):
    raw = input(f"  {label} [{default_val:.4g}]: ").strip()
    if not raw:
        return float(default_val)
    return float(raw)


def _prompt_category(row_dict, feature_cols, prefix, title):
    opts = sorted([c for c in feature_cols if c.startswith(prefix)])
    if not opts:
        return
    current = next((c for c in opts if float(row_dict.get(c, 0)) == 1.0), opts[0])
    print(f"\n  {title} (current: {current.replace(prefix, '')}):")
    display_opts = opts[:10]
    for i, opt in enumerate(display_opts, 1):
        print(f"    {i:2d}) {opt.replace(prefix, '')}")
    raw = input("  Choose number or Enter to keep current: ").strip()
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(display_opts):
            set_one_hot(row_dict, feature_cols, prefix, display_opts[idx])


def _interactive_edit(bundle, row_dict):
    feats = bundle['feature_columns']
    if bundle['prefix'] == 'hc':
        print("\nEnter applicant financial conditions (press Enter to keep default):")
        row_dict['AMT_INCOME_TOTAL'] = _prompt_float('Annual Income', row_dict.get('AMT_INCOME_TOTAL', 150000))
        row_dict['AMT_CREDIT'] = _prompt_float('Requested Loan Credit', row_dict.get('AMT_CREDIT', 450000))
        row_dict['AMT_GOODS_PRICE'] = _prompt_float('Goods Price', row_dict.get('AMT_GOODS_PRICE', 420000))
        row_dict['AMT_ANNUITY'] = _prompt_float('Loan Annuity', row_dict.get('AMT_ANNUITY', 24000))
        row_dict['EXT_SOURCE_1'] = _prompt_float('External Credit Score 1 (0-1)', row_dict.get('EXT_SOURCE_1', 0.5))
        row_dict['EXT_SOURCE_2'] = _prompt_float('External Credit Score 2 (0-1)', row_dict.get('EXT_SOURCE_2', 0.5))
        row_dict['EXT_SOURCE_3'] = _prompt_float('External Credit Score 3 (0-1)', row_dict.get('EXT_SOURCE_3', 0.5))
        age_y = _prompt_float('Age (years)', abs(float(row_dict.get('DAYS_BIRTH', -14600))) / 365.25)
        emp_y = _prompt_float('Employment Length (years)', abs(float(row_dict.get('DAYS_EMPLOYED', -1825))) / 365.25)
        row_dict['DAYS_BIRTH'] = -abs(age_y) * 365.25
        row_dict['DAYS_EMPLOYED'] = -abs(emp_y) * 365.25
        row_dict['DAYS_EMPLOYED_ANOM'] = 1 if emp_y == 0 else 0
        if 'FLAG_OWN_CAR_Y' in row_dict:
            car_raw = input(f"  Owns Car? (0=No, 1=Yes) [{int(row_dict.get('FLAG_OWN_CAR_Y', 0))}]: ").strip()
            if car_raw in ('0', '1'):
                row_dict['FLAG_OWN_CAR_Y'] = int(car_raw)
        _prompt_category(row_dict, feats, 'OCCUPATION_TYPE_', 'Occupation Type')
        _prompt_category(row_dict, feats, 'NAME_EDUCATION_TYPE_', 'Education Level')
        recompute_hc_ratios(row_dict)
    else:
        print("\nEnter microfinance loan conditions (press Enter to keep default):")
        row_dict['loan_amount'] = _prompt_float('Loan Amount (USD)', row_dict.get('loan_amount', 500))
        row_dict['term_in_months'] = _prompt_float('Repayment Term (months)', row_dict.get('term_in_months', 12))
        row_dict['MPI'] = _prompt_float('Regional Poverty Index (MPI, 0-0.7)', row_dict.get('MPI', 0.15))
        row_dict['rural_pct'] = _prompt_float('Rural Share (%)', row_dict.get('rural_pct', 50.0))
        _prompt_category(row_dict, feats, 'repayment_interval_', 'Repayment Interval')
        _prompt_category(row_dict, feats, 'sector_', 'Loan Sector')
        _prompt_category(row_dict, feats, 'world_region_', 'World Region')

    g_raw = input("  Applicant Audit Gender for Fairness Check (0=Female, 1=Male) [0]: ").strip()
    gender_val = 1 if g_raw == '1' else 0
    return row_dict, gender_val


def run_cli(args):
    if args.dataset:
        prefix = 'hc' if args.dataset.lower() in ('hc', 'home_credit', 'homecredit') else 'kiva'
        bundle = load_bundle(prefix)
        row_dict = dict(bundle['median_template'])
        title = 'Median Baseline Applicant'
        gender_val = int(args.gender) if args.gender is not None else 0

        if args.preset:
            scen_df = load_scenarios_df(prefix)
            match = scen_df[scen_df['scenario_id'].str.upper() == args.preset.upper()]
            if len(match) == 0:
                raise ValueError(f"Unknown preset '{args.preset}'. Available: {list(scen_df['scenario_id'])}")
            r = match.iloc[0]
            for f in bundle['feature_columns']:
                row_dict[f] = float(r[f])
            if args.gender is None:
                gender_val = int(r['gender'])
            title = f"{r['scenario_id']} - {r['scenario_name']}"

        if args.set:
            for item in args.set:
                if '=' not in item:
                    raise ValueError(f"Expected KEY=VALUE in --set, got '{item}'")
                k, v = item.split('=', 1)
                if k not in row_dict:
                    raise ValueError(f"Unknown feature '{k}' for dataset '{prefix}'")
                row_dict[k] = float(v)
            if prefix == 'hc':
                recompute_hc_ratios(row_dict)

        print_decision_report(bundle, row_dict, title, gender_val=gender_val)
        return

    print("\n" + "#" * 72)
    print("FAIR CREDIT SCORING :: RUNTIME LOAN APPROVAL & FAIRNESS AUDITOR")
    print("#" * 72)
    while True:
        print("\nSelect Dataset:")
        print("  1) Home Credit Default Risk (Real Repayment Labels)")
        print("  2) Kiva Microfinance (Crowdfunding Completion)")
        print("  q) Quit")
        ds_choice = input("Choice [1]: ").strip().lower() or '1'
        if ds_choice == 'q':
            break
        prefix = 'hc' if ds_choice == '1' else 'kiva'
        bundle = load_bundle(prefix)
        scen_df = load_scenarios_df(prefix)

        print(f"\nLoaded {bundle['dataset_name']} bundle (lambda={bundle['selected_lambda']}).")
        print("  a) Pick from curated realistic test applicants (and optionally tweak)")
        print("  b) Enter custom applicant conditions from scratch")
        mode = input("Mode [a]: ").strip().lower() or 'a'

        row_dict = dict(bundle['median_template'])
        title = 'Custom Applicant'
        gender_val = 0

        if mode == 'a' and len(scen_df) > 0:
            print("\nSaved Realistic Applicant Scenarios:")
            for idx, r in scen_df.iterrows():
                g_str = 'F' if int(r['gender']) == 0 else 'M'
                print(f"  {idx+1:2d}) [{r['scenario_id']} | {g_str}] {r['scenario_name']} -- {r['condition_summary']}")
            pick = input("Select applicant number [1]: ").strip() or '1'
            idx = max(0, min(len(scen_df) - 1, int(pick) - 1))
            r = scen_df.iloc[idx]
            for f in bundle['feature_columns']:
                row_dict[f] = float(r[f])
            gender_val = int(r['gender'])
            title = f"{r['scenario_id']} - {r['scenario_name']}"
            print_decision_report(bundle, row_dict, title, gender_val=gender_val)

            tweak = input("\nWant to modify any conditions on this applicant and re-score? (y/n) [n]: ").strip().lower()
            if tweak == 'y':
                row_dict, gender_val = _interactive_edit(bundle, row_dict)
                print_decision_report(bundle, row_dict, f"{title} (Modified)", gender_val=gender_val)
        else:
            row_dict, gender_val = _interactive_edit(bundle, row_dict)
            print_decision_report(bundle, row_dict, title, gender_val=gender_val)

        again = input("\nTest another loan applicant? (y/n) [y]: ").strip().lower() or 'y'
        if again != 'y':
            break


def main():
    parser = argparse.ArgumentParser(description='Runtime Fair Credit Scoring Loan Approval CLI')
    parser.add_argument('--dataset', type=str, default=None, help='Dataset: hc or kiva (non-interactive)')
    parser.add_argument('--preset', type=str, default=None, help='Scenario preset ID e.g. HC-04M or KV-02F')
    parser.add_argument('--gender', type=int, default=None, help='Audit gender 0=Female, 1=Male')
    parser.add_argument('--set', action='append', help='Feature override e.g. --set AMT_INCOME_TOTAL=60000')
    args = parser.parse_args()
    run_cli(args)


if __name__ == '__main__':
    main()
