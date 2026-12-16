import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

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
)
from src.metrics import compute_all_metrics
from src.nonlinear_models import train_xgboost

PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
TABLES_DIR = BASE_DIR / 'reports' / 'tables'
FIGURES_DIR = BASE_DIR / 'reports' / 'figures'

SEEDS = [42, 43, 44]
LAM_GRID = [0.0, 0.1, 1.0, 3.0, 10.0, 25.0]


def run_dataset_multiseed(parquet_path, dataset_name, prefix):
    print(f"\n[multi-seed:{prefix}] Loading {parquet_path.name}...")
    df = pd.read_parquet(parquet_path)
    y = df['target']
    A = df['gender']
    X = df.drop(columns=['target', 'gender'])
    strat_all = y.astype(str) + "_" + A.astype(str)

    per_seed_rows = []
    for seed in SEEDS:
        print(f"  [{prefix}] Running seed={seed}...")
        X_trval, X_test, y_trval, y_test, A_trval, A_test = train_test_split(
            X, y, A, test_size=0.20, random_state=seed, stratify=strat_all
        )
        strat_trval = y_trval.astype(str) + "_" + A_trval.astype(str)
        X_train_raw, X_val, y_train_raw, y_val, A_train_raw, A_val = train_test_split(
            X_trval, y_trval, A_trval, test_size=0.25, random_state=seed, stratify=strat_trval
        )
        X_train, y_train, A_train = undersample_training_data(
            X_train_raw, y_train_raw, A_train_raw, random_state=seed
        )

        # Plain LR
        base_plain = train_baseline(X_train, y_train, class_weight=None, max_iter=500, tol=1e-4)
        p_plain_val = predict_baseline(base_plain, X_val)
        p_plain_test = predict_baseline(base_plain, X_test)
        plain_val_auc = compute_all_metrics(y_val, p_plain_val, A_val)['ROC-AUC']

        # Validation-only lambda selection
        lam_cands = []
        for lam in LAM_GRID:
            sc_l, m_l = train_penalized_fair_glm(
                X_train, y_train, A_train, lam=lam, mu=0.0, l2_alpha=1e-3, max_iter=500
            )
            pv = predict_penalized_fair_glm(sc_l, m_l, X_val)
            th_80 = float(np.quantile(pv, 0.20))
            mv = compute_all_metrics(y_val, pv, A_val, threshold=th_80)
            mv['lambda'] = lam
            lam_cands.append(mv)
        lam_df = pd.DataFrame(lam_cands)
        valid_lams = lam_df[(lam_df['lambda'] > 0) & (lam_df['ROC-AUC'] >= 0.98 * plain_val_auc)]
        best_lam = float(valid_lams.loc[valid_lams['EOD'].idxmin(), 'lambda']) if len(valid_lams) > 0 else 10.0

        # Fair GLM & Guarded Platt
        sc_fair, m_fair = train_penalized_fair_glm(
            X_train, y_train, A_train, lam=best_lam, mu=0.0, l2_alpha=1e-3, max_iter=500
        )
        p_fair_val = predict_penalized_fair_glm(sc_fair, m_fair, X_val)
        p_fair_test = predict_penalized_fair_glm(sc_fair, m_fair, X_test)

        sc_guard, m_guard = train_penalized_fair_glm(
            X_train, y_train, A_train, lam=best_lam, mu=15.0, fpr_cap=0.25, l2_alpha=1e-3, max_iter=500
        )
        p_guard_val_raw = predict_penalized_fair_glm(sc_guard, m_guard, X_val)
        p_guard_test_raw = predict_penalized_fair_glm(sc_guard, m_guard, X_test)
        platt_cal = fit_platt_calibrator(p_guard_val_raw, y_val)
        p_guard_val_cal = apply_platt_calibrator(platt_cal, p_guard_val_raw)
        p_guard_test_cal = apply_platt_calibrator(platt_cal, p_guard_test_raw)

        # XGBoost
        xgb_model = train_xgboost(X_train, y_train, balanced=True, random_state=seed)
        p_xgb_val = xgb_model.predict_proba(X_val)[:, 1]
        p_xgb_test = xgb_model.predict_proba(X_test)[:, 1]

        models = {
            'Plain LR': (p_plain_val, p_plain_test),
            'Fair GLM (L-BFGS-B)': (p_fair_val, p_fair_test),
            'Fair GLM + Guard (Platt)': (p_guard_val_cal, p_guard_test_cal),
            'XGBoost': (p_xgb_val, p_xgb_test),
        }
        for model_name, (vp, tp) in models.items():
            th_80 = float(np.quantile(vp, 0.20))
            metrics = compute_all_metrics(y_test, tp, A_test, threshold=th_80, include_extended=True)
            metrics['Dataset'] = dataset_name
            metrics['Seed'] = seed
            metrics['Model'] = model_name
            metrics['Selected_Lambda'] = best_lam
            metrics['Threshold_80'] = round(th_80, 4)
            per_seed_rows.append(metrics)

    return pd.DataFrame(per_seed_rows)


def aggregate_multiseed(per_seed_df):
    metric_cols = ['ROC-AUC', 'PR-AUC', 'ECE', 'FPR', 'EOD', 'DPD', 'Bank Profit / 1k']
    agg_rows = []
    for (dataset, model), grp in per_seed_df.groupby(['Dataset', 'Model'], sort=False):
        row = {
            'Dataset': dataset,
            'Model': model,
            'Seeds': ','.join(str(s) for s in grp['Seed'].tolist()),
            'Lambdas': ','.join(str(int(l) if l == int(l) else l) for l in grp['Selected_Lambda'].tolist()),
        }
        for col in metric_cols:
            mu = float(grp[col].mean())
            sd = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            row[f'{col}_mean'] = round(mu, 4)
            row[f'{col}_std'] = round(sd, 4)
            row[f'{col}_fmt'] = f"{mu:.4f} +/- {sd:.4f}"
        agg_rows.append(row)
    return pd.DataFrame(agg_rows)


def plot_multiseed(agg_df, out_path):
    datasets = agg_df['Dataset'].unique().tolist()
    fig, axes = plt.subplots(1, len(datasets), figsize=(14, 5.2))
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        sub = agg_df[agg_df['Dataset'] == ds]
        y_pos = np.arange(len(sub))
        eod_m = sub['EOD_mean'].values
        eod_s = sub['EOD_std'].values
        ax.errorbar(eod_m, y_pos, xerr=eod_s, fmt='o', color='#dc2626',
                    ecolor='black', elinewidth=1.8, capsize=5, markersize=8, label='EOD (mean +/- SD)')
        ax.axvline(0.05, color='#16a34a', linestyle='--', linewidth=1.4, label='Target EOD <= 0.05')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub['Model'].values, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlabel('Equalized Odds Difference (80% Matched Approval)')
        ax.set_title(f'{ds}: 3-Seed Stability (Seeds 42, 43, 44)', fontweight='bold')
        ax.legend(fontsize=8.5)
        for i, (m, s) in enumerate(zip(eod_m, eod_s)):
            ax.text(m + s + 0.004, i, f"{m:.3f} +/- {s:.3f}", va='center', fontsize=8.5)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    kiva_seeds = run_dataset_multiseed(PROCESSED_DIR / 'kiva_clean.parquet', 'Kiva Microfinance', 'kiva')
    hc_seeds = run_dataset_multiseed(PROCESSED_DIR / 'home_credit_clean.parquet', 'Home Credit Default Risk', 'hc')

    all_seeds = pd.concat([kiva_seeds, hc_seeds], ignore_index=True)
    all_seeds.to_csv(TABLES_DIR / 'multi_seed_per_seed.csv', index=False)

    agg_df = aggregate_multiseed(all_seeds)
    agg_df.to_csv(TABLES_DIR / 'multi_seed_stability.csv', index=False)
    plot_multiseed(agg_df, FIGURES_DIR / 'multi_seed_stability.png')

    print("\n=== 3-SEED STABILITY SUMMARY (SEEDS 42, 43, 44 @ 80% APPROVAL) ===")
    print(agg_df[['Dataset', 'Model', 'Lambdas', 'ROC-AUC_fmt', 'EOD_fmt', 'ECE_fmt', 'Bank Profit / 1k_fmt']].to_string(index=False))


if __name__ == '__main__':
    main()
