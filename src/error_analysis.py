from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


def compute_error_analysis_summary(y_test, test_probs_map, th_80_map, sensitive_test, dataset_name):
    """
    Computes confusion counts (TP, FP, TN, FN) and error rates (FPR, FNR, FDR, FOR)
    overall and split by gender (Female=0, Male=1) at each model's 80% policy threshold.
    """
    y_arr = np.asarray(y_test, dtype=int)
    s_arr = np.asarray(sensitive_test, dtype=int)
    rows = []

    for model_name, probs in test_probs_map.items():
        if model_name not in th_80_map:
            continue
        th = float(th_80_map[model_name])
        preds = (np.asarray(probs, dtype=float) >= th).astype(int)

        groups = [('Overall', np.ones(len(y_arr), dtype=bool)), ('Female (0)', s_arr == 0), ('Male (1)', s_arr == 1)]
        for grp_name, mask in groups:
            yg = y_arr[mask]
            pg = preds[mask]
            tp = int(np.sum((yg == 1) & (pg == 1)))
            fp = int(np.sum((yg == 0) & (pg == 1)))
            tn = int(np.sum((yg == 0) & (pg == 0)))
            fn = int(np.sum((yg == 1) & (pg == 0)))
            n = len(yg)
            pos = tp + fn
            neg = tn + fp
            app = tp + fp
            dec = tn + fn

            rows.append({
                'Dataset': dataset_name,
                'Model': model_name,
                'Group': grp_name,
                'Threshold': round(th, 4),
                'N': n,
                'TP': tp,
                'FP': fp,
                'TN': tn,
                'FN': fn,
                'Approval_Rate': round(app / max(n, 1), 4),
                'FPR': round(fp / max(neg, 1), 4),
                'FNR': round(fn / max(pos, 1), 4),
                'FDR': round(fp / max(app, 1), 4),
                'FOR': round(fn / max(dec, 1), 4),
                'Accuracy': round((tp + tn) / max(n, 1), 4),
            })

    return pd.DataFrame(rows)


def compute_decision_reallocation(y_test, p_plain_test, th_plain, p_fair_test, th_fair, sensitive_test, dataset_name):
    """
    Compares Plain LR vs Fair GLM + Guard (Platt) at 80% approval to quantify exactly
    which borrowers flip from Declined->Approved (FN rescued vs FP added) or Approved->Declined.
    """
    y_arr = np.asarray(y_test, dtype=int)
    s_arr = np.asarray(sensitive_test, dtype=int)
    pred_plain = (np.asarray(p_plain_test, dtype=float) >= float(th_plain)).astype(int)
    pred_fair = (np.asarray(p_fair_test, dtype=float) >= float(th_fair)).astype(int)

    rows = []
    for grp_name, mask in [('Overall', np.ones(len(y_arr), dtype=bool)), ('Female (0)', s_arr == 0), ('Male (1)', s_arr == 1)]:
        yg = y_arr[mask]
        pp = pred_plain[mask]
        pf = pred_fair[mask]

        upgraded = (pp == 0) & (pf == 1)
        downgraded = (pp == 1) & (pf == 0)
        rows.append({
            'Dataset': dataset_name,
            'Group': grp_name,
            'Total': int(mask.sum()),
            'Unchanged_Approved': int(np.sum((pp == 1) & (pf == 1))),
            'Unchanged_Declined': int(np.sum((pp == 0) & (pf == 0))),
            'Flipped_Declined_to_Approved': int(np.sum(upgraded)),
            'Rescued_Qualified_TP': int(np.sum(upgraded & (yg == 1))),
            'Added_Defaulters_FP': int(np.sum(upgraded & (yg == 0))),
            'Flipped_Approved_to_Declined': int(np.sum(downgraded)),
            'Avoided_Defaulters_TN': int(np.sum(downgraded & (yg == 0))),
            'Lost_Qualified_FN': int(np.sum(downgraded & (yg == 1))),
            'Net_Qualified_Gain': int(np.sum(upgraded & (yg == 1)) - np.sum(downgraded & (yg == 1))),
        })

    return pd.DataFrame(rows)


def compute_error_feature_profiles(X_test, y_test, probs, threshold, sensitive_test, dataset_name, prefix):
    """
    Computes mean feature profiles across TP, FP (defaulters approved), TN, FN (good borrowers rejected)
    to explain what borrower attributes drive model mistakes.
    """
    y_arr = np.asarray(y_test, dtype=int)
    s_arr = np.asarray(sensitive_test, dtype=int)
    pred = (np.asarray(probs, dtype=float) >= float(threshold)).astype(int)

    if prefix == 'hc':
        candidate_feats = [
            'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
            'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_GOODS_PRICE', 'AMT_ANNUITY',
            'CREDIT_INCOME_RATIO', 'ANNUITY_INCOME_RATIO', 'CREDIT_TERM',
            'DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_EMPLOYED_ANOM',
        ]
    else:
        candidate_feats = [
            'loan_amount', 'term_in_months', 'MPI', 'rural_pct',
            'repayment_interval_irregular', 'repayment_interval_monthly',
            'repayment_interval_bullet',
        ]

    feats = [f for f in candidate_feats if f in X_test.columns]
    outcomes = {
        'TP (Approved & Repaid)': (y_arr == 1) & (pred == 1),
        'FP (Approved Defaulter)': (y_arr == 0) & (pred == 1),
        'TN (Declined Defaulter)': (y_arr == 0) & (pred == 0),
        'FN (Declined Creditworthy)': (y_arr == 1) & (pred == 0),
    }

    rows = []
    for bucket, mask in outcomes.items():
        cnt = int(np.sum(mask))
        row = {
            'Dataset': dataset_name,
            'Outcome_Bucket': bucket,
            'Count': cnt,
            'Share_Pct': round(100.0 * cnt / max(len(y_arr), 1), 2),
            'Male_Pct': round(100.0 * float(np.mean(s_arr[mask])), 2) if cnt > 0 else 0.0,
        }
        sub = X_test.loc[mask, feats] if cnt > 0 else pd.DataFrame(columns=feats)
        for f in feats:
            row[f] = round(float(sub[f].mean()), 4) if cnt > 0 else np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def compute_proxy_shrinkage_correlation(X_train_raw, A_train_raw, coef_df, dataset_name):
    """
    Tests whether features with higher correlation to gender undergo greater coefficient
    shrinkage under Fair GLM + Guard using Spearman rank correlation.
    """
    a_arr = np.asarray(A_train_raw, dtype=float)
    a_centered = a_arr - a_arr.mean()
    a_norm = float(np.sqrt(np.sum(a_centered ** 2))) or 1.0

    corrs = []
    for feat in coef_df['Feature']:
        x_arr = np.asarray(X_train_raw[feat], dtype=float)
        x_centered = x_arr - x_arr.mean()
        x_norm = float(np.sqrt(np.sum(x_centered ** 2)))
        r = float(np.sum(x_centered * a_centered) / (x_norm * a_norm)) if x_norm > 1e-12 else 0.0
        corrs.append(abs(r))

    out = coef_df.copy()
    out['Abs_Corr_Gender'] = corrs
    out['Abs_Coef_Shrinkage'] = out['Abs_Baseline_Coef'] - out['Abs_Fair_Coef']
    out['Dataset'] = dataset_name

    rho_pct, p_pct = spearmanr(out['Abs_Corr_Gender'], out['Compression_Pct'])
    rho_abs, p_abs = spearmanr(out['Abs_Corr_Gender'], out['Abs_Coef_Shrinkage'])
    stats = {
        'Dataset': dataset_name,
        'Num_Features': len(out),
        'Spearman_Rho_Pct_Compression': round(float(0.0 if np.isnan(rho_pct) else rho_pct), 4),
        'P_Value_Pct_Compression': round(float(1.0 if np.isnan(p_pct) else p_pct), 4),
        'Spearman_Rho_Abs_Shrinkage': round(float(0.0 if np.isnan(rho_abs) else rho_abs), 4),
        'P_Value_Abs_Shrinkage': round(float(1.0 if np.isnan(p_abs) else p_abs), 4),
    }
    return out.sort_values(by='Abs_Corr_Gender', ascending=False), stats


def plot_error_analysis(err_df, realloc_df, dataset_name, out_path):
    """
    2-panel Error Analysis visualization:
      Left: False Positive Rate (FPR) & False Negative Rate (FNR) by Gender across models (@80% Approval)
      Right: Decision Reallocation from Plain LR -> Fair GLM + Guard (Platt) by Gender
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left panel: FPR and FNR gaps by gender
    models = ['Plain LR', 'Fair GLM + Guard (Platt)', 'XGBoost']
    sub = err_df[err_df['Model'].isin(models) & err_df['Group'].isin(['Female (0)', 'Male (1)'])]
    x = np.arange(len(models))
    w = 0.19

    def get_vals(grp, metric):
        return [float(sub[(sub['Model'] == m) & (sub['Group'] == grp)][metric].iloc[0]) for m in models]

    axes[0].bar(x - 1.5 * w, get_vals('Female (0)', 'FPR'), width=w, color='#fca5a5', edgecolor='black', label='FPR Female')
    axes[0].bar(x - 0.5 * w, get_vals('Male (1)', 'FPR'), width=w, color='#dc2626', edgecolor='black', label='FPR Male')
    axes[0].bar(x + 0.5 * w, get_vals('Female (0)', 'FNR'), width=w, color='#93c5fd', edgecolor='black', label='FNR Female')
    axes[0].bar(x + 1.5 * w, get_vals('Male (1)', 'FNR'), width=w, color='#1d4ed8', edgecolor='black', label='FNR Male')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(['Plain LR', 'Fair GLM + Guard\n(Platt)', 'XGBoost'], fontsize=9.5)
    axes[0].set_ylabel('Error Rate at 80% Approval Cutoff')
    axes[0].set_title(f'{dataset_name}: Type I (FPR) & Type II (FNR) Errors by Gender', fontweight='bold')
    axes[0].legend(fontsize=8.2, ncol=2)

    # Right panel: Reallocation breakdown by gender
    re_g = realloc_df[realloc_df['Group'].isin(['Female (0)', 'Male (1)'])]
    xr = np.arange(len(re_g))
    wb = 0.24
    axes[1].bar(xr - wb, re_g['Rescued_Qualified_TP'], width=wb, color='#16a34a', edgecolor='black', label='Rescued Qualified (TP Gained)')
    axes[1].bar(xr, re_g['Lost_Qualified_FN'], width=wb, color='#f97316', edgecolor='black', label='Declined Qualified (FN Added)')
    axes[1].bar(xr + wb, re_g['Avoided_Defaulters_TN'], width=wb, color='#0284c7', edgecolor='black', label='Avoided Defaulters (TN Gained)')
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(re_g['Group'].values, fontsize=10)
    axes[1].set_ylabel('Number of Test Applicants Flipped')
    axes[1].set_title(f'{dataset_name}: Plain LR -> Fair GLM Decision Reallocation', fontweight='bold')
    axes[1].legend(fontsize=8.5)
    for idx, (_, r) in enumerate(re_g.iterrows()):
        axes[1].text(idx - wb, r['Rescued_Qualified_TP'], str(int(r['Rescued_Qualified_TP'])), ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        axes[1].text(idx, r['Lost_Qualified_FN'], str(int(r['Lost_Qualified_FN'])), ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        axes[1].text(idx + wb, r['Avoided_Defaulters_TN'], str(int(r['Avoided_Defaulters_TN'])), ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
