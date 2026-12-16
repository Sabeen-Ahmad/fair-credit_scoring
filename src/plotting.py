import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style='whitegrid', context='notebook')


def plot_eda_bias(df, dataset_name, out_path):
    """Step 1/2: Target, Gender, and Repayment Rate Gap by Gender."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    sns.countplot(data=df, x='target', hue='target', palette='Set2', legend=False, ax=axes[0])
    axes[0].set_title(f'{dataset_name}: Target Distribution\n(0=Default/Unfunded, 1=Repaid/Funded)')
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(['Default/Unfunded (0)', 'Repaid/Funded (1)'])

    sns.countplot(data=df, x='gender', hue='gender', palette='Pastel1', legend=False, ax=axes[1])
    axes[1].set_title(f'{dataset_name}: Gender Distribution')
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(['Female (0)', 'Male (1)'])

    rates = df.groupby('gender')['target'].mean()
    gap = abs(rates.get(1, 0) - rates.get(0, 0))
    sns.barplot(x=['Female (0)', 'Male (1)'], y=[rates.get(0, 0), rates.get(1, 0)],
                hue=['Female (0)', 'Male (1)'], palette='Set1', legend=False, ax=axes[2])
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel('Positive Rate (Repayment / Funding)')
    axes[2].set_title(f'{dataset_name}: Positive Rate by Gender\n(Raw Gap = {gap:.4f})')
    for i, v in enumerate([rates.get(0, 0), rates.get(1, 0)]):
        axes[2].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_proxy_leakage(importances_df, proxy_auc, dataset_name, out_path, top_n=15):
    """Step 4: Top Proxy Features leaking gender despite dropping gender column."""
    top_df = importances_df.head(top_n).copy()
    fig, ax = plt.subplots(figsize=(10, 6.5))
    sns.barplot(data=top_df, x='Importance', y='Feature', hue='Feature', palette='magma', legend=False, ax=ax)
    ax.set_title(
        f'{dataset_name}: Proxy Leakage Audit (Reverse Model ROC-AUC = {proxy_auc:.4f})\n'
        f'Top {top_n} Non-Sensitive Features Leaking Protected Attribute (Gender)',
        fontsize=12, fontweight='bold',
    )
    ax.set_xlabel('Decision Tree Feature Importance (Gender Predictability)')
    ax.set_ylabel('Feature')
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_fpr_threshold_sweep(sweep_dict, pareto_df, dataset_name, out_path):
    """
    Step 6: 4-panel FPR control, EOD fairness, Bank Profit vs Threshold,
    and Pareto Tradeoff (ROC-AUC vs EOD & FPR).
    sweep_dict maps model_label -> DataFrame from metrics.threshold_sweep.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = {
        'Baseline GLM (Unconstrained)': '#d62728',
        'Fair GLM (Unweighted - Lenient)': '#ff7f0e',
        'Fair GLM + FPR Guard (Ours)': '#2ca02c',
    }

    # Panel A: FPR vs Threshold
    ax = axes[0, 0]
    for label, df_s in sweep_dict.items():
        ax.plot(df_s['Threshold'], df_s['FPR'], marker='o', linewidth=2.2,
                color=colors.get(label), label=label)
    ax.axhline(0.25, color='gray', linestyle='--', linewidth=1, label='FPR Risk Guard (0.25)')
    ax.set_title(f'{dataset_name}: False Positive Rate (FPR) vs Threshold', fontweight='bold')
    ax.set_xlabel('Decision Threshold')
    ax.set_ylabel('False Positive Rate (FPR)')
    ax.legend(fontsize=8.5)

    # Panel B: EOD vs Threshold
    ax = axes[0, 1]
    for label, df_s in sweep_dict.items():
        ax.plot(df_s['Threshold'], df_s['EOD'], marker='s', linewidth=2.2,
                color=colors.get(label), label=label)
    ax.axhline(0.05, color='green', linestyle='--', linewidth=1.4, label='Fairness Target (EOD <= 0.05)')
    ax.set_title(f'{dataset_name}: Equalized Odds Diff (EOD) vs Threshold', fontweight='bold')
    ax.set_xlabel('Decision Threshold')
    ax.set_ylabel('Equalized Odds Difference (EOD)')
    ax.legend(fontsize=8.5)

    # Panel C: Bank Profit / 1k vs Threshold
    ax = axes[1, 0]
    for label, df_s in sweep_dict.items():
        ax.plot(df_s['Threshold'], df_s['Bank Profit / 1k'], marker='^', linewidth=2.2,
                color=colors.get(label), label=label)
    # Mark optimal fair profit point on FPR-Guarded Fair GLM (EOD <= 0.05 and controlled FPR <= 0.45)
    guarded_key = 'Fair GLM + FPR Guard (Ours)'
    if guarded_key in sweep_dict:
        gdf = sweep_dict[guarded_key]
        fair_rows = gdf[(gdf['EOD'] <= 0.05) & (gdf['FPR'] <= 0.45) & (gdf['TPR'] >= 0.65)]
        if len(fair_rows) == 0:
            fair_rows = gdf[(gdf['EOD'] <= 0.06) & (gdf['FPR'] <= 0.45) & (gdf['TPR'] >= 0.65)]
        if len(fair_rows) == 0:
            fair_rows = gdf[gdf['EOD'] <= 0.05]
        best_row = fair_rows.loc[fair_rows['Bank Profit / 1k'].idxmax()] if len(fair_rows) > 0 else gdf.loc[gdf['Bank Profit / 1k'].idxmax()]
        ax.scatter([best_row['Threshold']], [best_row['Bank Profit / 1k']], s=150, c='gold',
                   edgecolors='black', zorder=5,
                   label=f"Optimal Fair Profit (th={best_row['Threshold']:.1f})")
    ax.set_title(f'{dataset_name}: Expected Bank Profit per 1,000 Loans vs Threshold', fontweight='bold')
    ax.set_xlabel('Decision Threshold')
    ax.set_ylabel('Bank Profit / 1k Applicants')
    ax.legend(fontsize=8.5)

    # Panel D: Pareto Epsilon Sweep (ROC-AUC vs EOD, annotated with epsilon & FPR)
    ax = axes[1, 1]
    if pareto_df is not None and len(pareto_df) > 0:
        sc = ax.scatter(pareto_df['EOD'], pareto_df['ROC-AUC'], c=pareto_df['FPR'],
                        cmap='viridis_r', s=130, edgecolors='black', zorder=4)
        ax.plot(pareto_df['EOD'], pareto_df['ROC-AUC'], linestyle='--', color='gray', alpha=0.6)
        offsets = [(8, 6), (8, -16), (-52, 8), (-66, -18), (-68, 6)]
        for idx_p, (_, r) in enumerate(pareto_df.iterrows()):
            dx, dy = offsets[idx_p % len(offsets)]
            ax.annotate(f"eps={r['epsilon']}\n(FPR={r['FPR']:.2f})",
                        (r['EOD'], r['ROC-AUC']), textcoords='offset points', xytext=(dx, dy),
                        fontsize=8, arrowprops=dict(arrowstyle='-', color='gray', lw=0.6))
        ax.axvline(0.05, color='green', linestyle='--', linewidth=1.3, label='EOD <= 0.05')
        ax.margins(x=0.18, y=0.15)
        plt.colorbar(sc, ax=ax, label='FPR')
        ax.set_title(f'{dataset_name}: Pareto Frontier (Epsilon Sweep)', fontweight='bold')
        ax.set_xlabel('Equalized Odds Difference (EOD)')
        ax.set_ylabel('ROC-AUC')
        ax.legend(fontsize=8.5, loc='lower right')

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_model_comparison(summary_df, out_path):
    """Step 8: Cross-dataset comparison of GLM, Fair GLM, XGBoost, and LightGBM."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

    sns.barplot(data=summary_df, x='Model', y='ROC-AUC', hue='Dataset', palette='Blues_d', ax=axes[0])
    axes[0].set_title('Predictive Performance (ROC-AUC)\nHigher is Better', fontweight='bold')
    axes[0].tick_params(axis='x', rotation=25)
    axes[0].set_ylim(0.5, 1.02)

    sns.barplot(data=summary_df, x='Model', y='EOD', hue='Dataset', palette='Reds_d', ax=axes[1])
    axes[1].axhline(0.05, color='green', linestyle='--', linewidth=1.5, label='Fairness Limit (0.05)')
    axes[1].set_title('Fairness Gap (Equalized Odds Diff)\nLower is Fairer (<= 0.05 Target)', fontweight='bold')
    axes[1].tick_params(axis='x', rotation=25)
    axes[1].legend()

    sns.barplot(data=summary_df, x='Model', y='FPR', hue='Dataset', palette='Oranges_d', ax=axes[2])
    axes[2].set_title('Risk Control (False Positive Rate)\nLower is Safer for Bank', fontweight='bold')
    axes[2].tick_params(axis='x', rotation=25)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_odds_ratios_and_compression(coef_df, dataset_name, out_or_path, out_comp_path, top_n=10):
    """
    Step 9:
      1) Top 10 features' Odds Ratios exp(w) from Fair GLM (for adverse-action notices).
      2) Baseline GLM vs Fair GLM coefficient comparison showing proxy de-biasing.
    """
    # 1. Top 10 Odds Ratios by |Fair_Coef|
    top_or = coef_df.sort_values(by='Abs_Fair_Coef', ascending=False).head(top_n).copy()
    top_or = top_or.sort_values(by='Fair_Odds_Ratio', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    bar_colors = ['#2ca02c' if x >= 1.0 else '#d62728' for x in top_or['Fair_Odds_Ratio']]
    ax.barh(top_or['Feature'], top_or['Fair_Odds_Ratio'], color=bar_colors, edgecolor='black', alpha=0.88)
    ax.axvline(1.0, color='black', linestyle='--', linewidth=1.3, label='Neutral Odds Ratio (OR = 1.0)')
    for idx, (_, r) in enumerate(top_or.iterrows()):
        ax.text(r['Fair_Odds_Ratio'] + max(0.03, top_or['Fair_Odds_Ratio'].max() * 0.015), idx,
                f"OR={r['Fair_Odds_Ratio']:.2f} (w={r['Fair_Coef']:+.2f})",
                va='center', fontsize=9)
    ax.set_xlim(0, top_or['Fair_Odds_Ratio'].max() * 1.28)
    ax.set_title(
        f'{dataset_name}: Top {top_n} Fair GLM Odds Ratios ($e^w$)\n'
        'Green (>1.0) Increases Approval Odds | Red (<1.0) Increases Risk / Adverse-Action Driver',
        fontweight='bold',
    )
    ax.set_xlabel('Odds Ratio exp(w) per 1-SD Feature Change')
    ax.legend(loc='lower right')
    plt.tight_layout()
    Path(out_or_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_or_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

    # 2. Baseline vs Fair GLM Coefficient Compression (Top 12 features with largest baseline magnitude or shift)
    top_comp = coef_df.sort_values(by='Abs_Baseline_Coef', ascending=False).head(12).copy()
    melted = top_comp.melt(
        id_vars='Feature',
        value_vars=['Baseline_Coef', 'Fair_Coef'],
        var_name='Model',
        value_name='Standardized Coefficient (w)',
    )
    melted['Model'] = melted['Model'].replace({
        'Baseline_Coef': 'Baseline GLM (Unconstrained)',
        'Fair_Coef': 'Fair GLM + FPR Guard (De-biased)',
    })

    fig, ax = plt.subplots(figsize=(11, 6.5))
    sns.barplot(data=melted, y='Feature', x='Standardized Coefficient (w)', hue='Model',
                palette=['#d62728', '#2ca02c'], ax=ax)
    ax.axvline(0.0, color='black', linewidth=1.0)
    ax.set_title(
        f'{dataset_name}: Weight Compression & De-biasing (Baseline vs Fair GLM)',
        fontweight='bold',
    )
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), ncol=2)
    plt.tight_layout()
    Path(out_comp_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_comp_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_matched_approval_and_lambda(matched_df, lam_df, dataset_name, out_path):
    """
    2-panel figure answering Mid-Term Feedback:
      Left: Equalized Odds Difference at matched approval rates (70%, 80%, 90%)
      Right: Penalty weight lambda sweep evaluated strictly on validation set (consistent max_iter)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    sns.barplot(data=matched_df, x='Target Approval', y='EOD', hue='Model', palette='Set2', ax=ax)
    ax.axhline(0.05, color='green', linestyle='--', linewidth=1.4, label='Target EOD <= 0.05')
    ax.set_title(f'{dataset_name}: Equalized Odds at Matched Approval Rates', fontweight='bold')
    ax.set_ylabel('Equalized Odds Difference (EOD)')
    ax.set_xlabel('Matched Portfolio Approval Rate')
    ax.legend(fontsize=8)

    ax2 = axes[1]
    ax2_r = ax2.twinx()
    l1 = ax2.plot(lam_df['lambda'].astype(str), lam_df['EOD'], marker='o', color='#d62728', linewidth=2.2, label='Validation EOD')
    ax2.axhline(0.05, color='green', linestyle='--', linewidth=1.2, label='EOD <= 0.05')
    l2 = ax2_r.plot(lam_df['lambda'].astype(str), lam_df['ROC-AUC'], marker='s', color='#1f77b4', linewidth=2.0, linestyle='-.', label='Validation ROC-AUC')
    ax2.set_title(f'{dataset_name}: Validation Penalty Sweep (Consistent L-BFGS-B)', fontweight='bold')
    ax2.set_xlabel('Fairness Penalty Weight (lambda)')
    ax2.set_ylabel('Validation EOD', color='#d62728')
    ax2_r.set_ylabel('Validation ROC-AUC', color='#1f77b4')
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc='center right', fontsize=8.5)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_bootstrap_ci(boot_df, dataset_name, out_path):
    """Plots 95% paired bootstrap confidence intervals for EOD and ROC-AUC."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df_b = boot_df.copy()

    y_pos = np.arange(len(df_b))
    for ax, metric, col_color, ref in [
        (axes[0], 'EOD', '#d62728', 0.05),
        (axes[1], 'ROC-AUC', '#1f77b4', None),
    ]:
        means = df_b[f'{metric}_mean'].values
        err_low = means - df_b[f'{metric}_ci_low'].values
        err_high = df_b[f'{metric}_ci_high'].values - means
        ax.errorbar(means, y_pos, xerr=[err_low, err_high], fmt='o', color=col_color,
                    ecolor='black', elinewidth=1.6, capsize=4, markersize=7)
        if ref is not None:
            ax.axvline(ref, color='green', linestyle='--', linewidth=1.3, label=f'Target <= {ref}')
            ax.legend()
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_b['Model'].values, fontsize=9)
        ax.set_title(f'{dataset_name}: {metric} (95% Paired Bootstrap CI)', fontweight='bold')
        ax.set_xlabel(metric)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_class_balance(y_train_raw, y_train_bal, y_val, y_test, dataset_name, out_path):
    """Plots target class distribution before vs. after train-only random undersampling."""
    splits = [
        ('Train (Before)', y_train_raw),
        ('Train (Balanced 50/50)', y_train_bal),
        ('Validation (Real)', y_val),
        ('Test (Real)', y_test),
    ]
    rows = []
    for label, y_s in splits:
        arr = np.asarray(y_s)
        n_total = len(arr)
        n_neg = int(np.sum(arr == 0))
        n_pos = int(np.sum(arr == 1))
        rows.append({
            'Split': label,
            'Target=0 (Neg)': n_neg,
            'Target=1 (Pos)': n_pos,
            'Neg %': 100.0 * n_neg / n_total,
            'Pos %': 100.0 * n_pos / n_total,
        })
    df_p = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(df_p))
    w = 0.36

    axes[0].bar(x - w / 2, df_p['Target=0 (Neg)'], width=w, color='#d62728', label='target = 0 (Default/Unfunded)', edgecolor='black')
    axes[0].bar(x + w / 2, df_p['Target=1 (Pos)'], width=w, color='#2ca02c', label='target = 1 (Repaid/Funded)', edgecolor='black')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_p['Split'], rotation=12, fontsize=9)
    axes[0].set_ylabel('Sample Count')
    axes[0].set_title(f'{dataset_name}: Sample Counts Across Splits', fontweight='bold')
    axes[0].legend(fontsize=8.5)

    axes[1].bar(x, df_p['Neg %'], color='#d62728', label='target = 0 (%)', edgecolor='black')
    axes[1].bar(x, df_p['Pos %'], bottom=df_p['Neg %'], color='#2ca02c', label='target = 1 (%)', edgecolor='black')
    axes[1].axhline(50.0, color='white', linestyle='--', linewidth=1.4, label='50/50 Balance')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_p['Split'], rotation=12, fontsize=9)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel('Class Share (%)')
    axes[1].set_title(f'{dataset_name}: Class Proportions (Train Balanced, Val/Test Real)', fontweight='bold')
    for i, r in df_p.iterrows():
        axes[1].text(i, r['Neg %'] / 2, f"{r['Neg %']:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=8.5)
        axes[1].text(i, r['Neg %'] + r['Pos %'] / 2, f"{r['Pos %']:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=8.5)
    axes[1].legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
