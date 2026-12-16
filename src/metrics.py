import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    accuracy_score,
    precision_score,
)
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference,
    MetricFrame,
    false_positive_rate,
    true_positive_rate,
)
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Calculates the Expected Calibration Error (ECE)."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.clip(np.asarray(y_prob), 0.0, 1.0 - 1e-12)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    binids = np.digitize(y_prob_arr, bins) - 1

    bin_sums = np.bincount(binids, weights=y_prob_arr, minlength=len(bins))
    bin_true = np.bincount(binids, weights=y_true_arr, minlength=len(bins))
    bin_total = np.bincount(binids, minlength=len(bins))

    nonzero = bin_total != 0
    prob_true = bin_true[nonzero] / bin_total[nonzero]
    prob_pred = bin_sums[nonzero] / bin_total[nonzero]

    ece = np.sum(np.abs(prob_true - prob_pred) * (bin_total[nonzero] / len(y_true_arr)))
    return float(ece)


def compute_bank_profit(y_true, y_pred, tp_profit=0.20, fp_loss=1.00):
    """
    Computes expected bank profit per 1,000 applicants.
    Approving a repaid loan (TP) yields +tp_profit (e.g., +0.20 net interest margin).
    Approving a defaulted loan (FP) incurs -fp_loss (e.g., -1.00 principal loss).
    Rejections (TN/FN) yield 0.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    net_profit = (tp * tp_profit) - (fp * fp_loss)
    return float(net_profit / len(y_true) * 1000.0)


def compute_all_metrics(
    y_true,
    y_pred_prob,
    sensitive_features,
    threshold=0.5,
    tp_profit=0.20,
    fp_loss=1.00,
    include_extended=False,
):
    """
    Computes core performance, calibration, and fairness metrics:
    ROC-AUC, PR-AUC, ECE, Brier Score, DPD, EOD (and optionally FPR, TPR,
    Accuracy, Precision, Approval Rate, Bank Profit/1k).
    """
    y_prob = np.clip(np.asarray(y_pred_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    results = {
        'ROC-AUC': float(roc_auc_score(y_true, y_prob)),
        'PR-AUC': float(average_precision_score(y_true, y_prob)),
        'ECE': expected_calibration_error(y_true, y_prob),
        'Brier Score': float(brier_score_loss(y_true, y_prob)),
        'DPD': float(demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive_features)),
        'EOD': float(equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive_features)),
    }

    if include_extended:
        results['FPR'] = float(fpr)
        results['TPR'] = float(tpr)
        results['Accuracy'] = float(accuracy_score(y_true, y_pred))
        results['Precision'] = float(precision_score(y_true, y_pred, zero_division=0))
        results['Approval Rate'] = float(np.mean(y_pred))
        results['Bank Profit / 1k'] = compute_bank_profit(y_true, y_pred, tp_profit=tp_profit, fp_loss=fp_loss)

        mf = MetricFrame(
            metrics={'FPR': false_positive_rate, 'TPR': true_positive_rate},
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive_features,
        )
        by_group = mf.by_group
        if 0 in by_group.index and 1 in by_group.index:
            results['FPR (Female=0)'] = float(by_group.loc[0, 'FPR'])
            results['FPR (Male=1)'] = float(by_group.loc[1, 'FPR'])
            results['TPR (Female=0)'] = float(by_group.loc[0, 'TPR'])
            results['TPR (Male=1)'] = float(by_group.loc[1, 'TPR'])

        s_arr = np.asarray(sensitive_features)
        y_arr = np.asarray(y_true)
        if np.any(s_arr == 0) and np.any(s_arr == 1):
            results['ECE (Female=0)'] = expected_calibration_error(y_arr[s_arr == 0], y_prob[s_arr == 0])
            results['ECE (Male=1)'] = expected_calibration_error(y_arr[s_arr == 1], y_prob[s_arr == 1])

    return results


def threshold_sweep(
    y_true,
    y_pred_prob,
    sensitive_features,
    thresholds=(0.3, 0.4, 0.5, 0.6, 0.7),
    tp_profit=0.20,
    fp_loss=1.00,
):
    """Evaluates extended performance, FPR, fairness, and bank profit across thresholds."""
    rows = []
    for th in thresholds:
        m = compute_all_metrics(
            y_true,
            y_pred_prob,
            sensitive_features,
            threshold=th,
            tp_profit=tp_profit,
            fp_loss=fp_loss,
            include_extended=True,
        )
        m['Threshold'] = float(th)
        rows.append(m)
    df = pd.DataFrame(rows)
    cols = ['Threshold'] + [c for c in df.columns if c != 'Threshold']
    return df[cols]


def print_metrics(metrics_dict, model_name="Model"):
    """Prints metrics in a formatted way."""
    print("=" * 48)
    print(f"   Performance & Fairness: {model_name}")
    print("=" * 48)
    for k, v in metrics_dict.items():
        if k in ['DPD', 'EOD'] and v > 0.05:
            print(f"{k:<20}: {v:.4f}  <-- (Target > 0.05, Unfair!)")
        elif k in ['DPD', 'EOD']:
            print(f"{k:<20}: {v:.4f}  (Fair!)")
        elif k == 'FPR' and v > 0.25:
            print(f"{k:<20}: {v:.4f}  <-- (High FPR Risk!)")
        elif k == 'Bank Profit / 1k':
            print(f"{k:<20}: {v:.2f}")
        else:
            print(f"{k:<20}: {v:.4f}")
    print("=" * 48)


def evaluate_matched_approval(
    y_test,
    val_probs_dict,
    test_probs_dict,
    sensitive_test,
    approval_rates=(0.70, 0.80, 0.90),
    tp_profit=0.20,
    fp_loss=1.00,
):
    """
    Sets each model's decision threshold from validation probabilities so that
    it approves the target fraction of applicants, then evaluates Test EOD, FPR,
    TPR, and Bank Profit / 1k at equal operating approval rates.
    """
    rows = []
    for rate in approval_rates:
        for model_name, val_p in val_probs_dict.items():
            test_p = np.asarray(test_probs_dict[model_name])
            th = float(np.quantile(val_p, 1.0 - rate))
            m = compute_all_metrics(
                y_test,
                test_p,
                sensitive_test,
                threshold=th,
                tp_profit=tp_profit,
                fp_loss=fp_loss,
                include_extended=True,
            )
            m['Model'] = model_name
            m['Target Approval'] = f"{int(round(rate * 100))}%"
            m['Threshold'] = th
            rows.append(m)
    return pd.DataFrame(rows)


def paired_bootstrap_ci(
    y_true,
    prob_dict,
    sensitive_features,
    threshold_dict=None,
    n_boot=300,
    seed=42,
    reference_model='Plain LR',
):
    """
    Computes paired 95% bootstrap confidence intervals across n_boot resamples
    of the test set using identical resample indices for all models.
    Also reports paired Delta_EOD = EOD(model) - EOD(reference_model).
    """
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y_true)
    s_arr = np.asarray(sensitive_features)
    n = len(y_arr)
    if threshold_dict is None:
        threshold_dict = {k: 0.5 for k in prob_dict}

    boot_store = {
        name: {'ROC-AUC': [], 'EOD': [], 'FPR': [], 'Bank Profit / 1k': []}
        for name in prob_dict
    }
    prob_arrays = {name: np.clip(np.asarray(p, dtype=float), 0.0, 1.0) for name, p in prob_dict.items()}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_arr[idx]
        s_b = s_arr[idx]
        if len(np.unique(y_b)) < 2:
            continue
        pos1 = (y_b == 1) & (s_b == 1)
        pos0 = (y_b == 1) & (s_b == 0)
        neg1 = (y_b == 0) & (s_b == 1)
        neg0 = (y_b == 0) & (s_b == 0)
        n_pos1 = max(int(np.sum(pos1)), 1)
        n_pos0 = max(int(np.sum(pos0)), 1)
        n_neg1 = max(int(np.sum(neg1)), 1)
        n_neg0 = max(int(np.sum(neg0)), 1)
        n_neg = max(int(np.sum(y_b == 0)), 1)

        for name, p_arr in prob_arrays.items():
            th = float(threshold_dict.get(name, 0.5))
            p_b = p_arr[idx]
            y_pred = p_b >= th
            fp = int(np.sum(y_pred & (y_b == 0)))
            tp = int(np.sum(y_pred & (y_b == 1)))
            fpr = fp / n_neg
            tpr1 = np.sum(y_pred & pos1) / n_pos1
            tpr0 = np.sum(y_pred & pos0) / n_pos0
            fpr1 = np.sum(y_pred & neg1) / n_neg1
            fpr0 = np.sum(y_pred & neg0) / n_neg0
            eod = float(max(abs(tpr1 - tpr0), abs(fpr1 - fpr0)))
            auc = float(roc_auc_score(y_b, p_b))
            prof = float(((tp * 0.20) - (fp * 1.00)) / n * 1000.0)
            boot_store[name]['ROC-AUC'].append(auc)
            boot_store[name]['EOD'].append(eod)
            boot_store[name]['FPR'].append(fpr)
            boot_store[name]['Bank Profit / 1k'].append(prof)

    ref_eod = np.asarray(boot_store[reference_model]['EOD']) if reference_model in boot_store else None
    rows = []
    for name, metrics in boot_store.items():
        row = {'Model': name, 'Threshold': float(threshold_dict.get(name, 0.5)), 'n_boot': len(metrics['ROC-AUC'])}
        for k, vals in metrics.items():
            arr = np.asarray(vals)
            row[f'{k}_mean'] = float(np.mean(arr))
            row[f'{k}_ci_low'] = float(np.percentile(arr, 2.5))
            row[f'{k}_ci_high'] = float(np.percentile(arr, 97.5))
        if ref_eod is not None and name != reference_model:
            diff = np.asarray(metrics['EOD']) - ref_eod
            row['Delta_EOD_vs_Ref_mean'] = float(np.mean(diff))
            row['Delta_EOD_vs_Ref_ci_low'] = float(np.percentile(diff, 2.5))
            row['Delta_EOD_vs_Ref_ci_high'] = float(np.percentile(diff, 97.5))
            row['Significant_EOD_Drop'] = bool(row['Delta_EOD_vs_Ref_ci_high'] < 0.0)
        else:
            row['Delta_EOD_vs_Ref_mean'] = 0.0
            row['Delta_EOD_vs_Ref_ci_low'] = 0.0
            row['Delta_EOD_vs_Ref_ci_high'] = 0.0
            row['Significant_EOD_Drop'] = False
        rows.append(row)
    return pd.DataFrame(rows)
