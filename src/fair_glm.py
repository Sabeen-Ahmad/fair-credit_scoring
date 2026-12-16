import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds, ErrorRate


def train_baseline(X_train, y_train, class_weight='balanced', max_iter=500, tol=1e-4):
    """
    Trains a standard Logistic Regression model (Baseline GLM)
    without any fairness constraints. Supports balanced, unweighted (None),
    or cost-matched class weights with consistent optimization settings.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(
            max_iter=max_iter,
            tol=tol,
            random_state=42,
            class_weight=class_weight,
            solver='lbfgs',
        )),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_baseline(model, X_test):
    """Returns probability of class 1 for the baseline model."""
    return model.predict_proba(X_test)[:, 1]


def _penalized_fair_loss_and_grad(
    params,
    X,
    y,
    idx_g1_pos,
    idx_g0_pos,
    idx_g1_neg,
    idx_g0_neg,
    idx_neg,
    lam,
    mu,
    fpr_cap,
    l2_alpha,
):
    """
    Exact objective and analytical gradient for:
      L = L_log + lam * ((TPR1 - TPR0)^2 + (FPR1 - FPR0)^2)
          + mu * max(0, F_bar - fpr_cap)^2 + 0.5 * l2_alpha * ||w||^2
    """
    n, d = X.shape
    w = params[:d]
    b = params[d]

    z = X @ w + b
    p = expit(np.clip(z, -30.0, 30.0))

    # Numerically stable logistic loss
    eps = 1e-12
    p_clip = np.clip(p, eps, 1.0 - eps)
    loss_log = -np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip))
    grad_z = (p - y) / n

    # Soft group TPR & FPR
    n1_pos = max(len(idx_g1_pos), 1)
    n0_pos = max(len(idx_g0_pos), 1)
    n1_neg = max(len(idx_g1_neg), 1)
    n0_neg = max(len(idx_g0_neg), 1)

    tpr1 = np.mean(p[idx_g1_pos]) if len(idx_g1_pos) > 0 else 0.0
    tpr0 = np.mean(p[idx_g0_pos]) if len(idx_g0_pos) > 0 else 0.0
    fpr1 = np.mean(p[idx_g1_neg]) if len(idx_g1_neg) > 0 else 0.0
    fpr0 = np.mean(p[idx_g0_neg]) if len(idx_g0_neg) > 0 else 0.0

    diff_tpr = tpr1 - tpr0
    diff_fpr = fpr1 - fpr0
    loss_fair = diff_tpr ** 2 + diff_fpr ** 2

    grad_p = np.zeros(n, dtype=float)
    if lam > 0.0:
        grad_p[idx_g1_pos] += lam * (2.0 * diff_tpr / n1_pos)
        grad_p[idx_g0_pos] -= lam * (2.0 * diff_tpr / n0_pos)
        grad_p[idx_g1_neg] += lam * (2.0 * diff_fpr / n1_neg)
        grad_p[idx_g0_neg] -= lam * (2.0 * diff_fpr / n0_neg)

    # One-sided soft FPR guard
    loss_guard = 0.0
    if mu > 0.0 and len(idx_neg) > 0:
        f_bar = float(np.mean(p[idx_neg]))
        excess = f_bar - fpr_cap
        if excess > 0.0:
            loss_guard = mu * (excess ** 2)
            grad_p[idx_neg] += mu * (2.0 * excess / len(idx_neg))

    grad_z += grad_p * p * (1.0 - p)

    loss_l2 = 0.5 * l2_alpha * float(np.dot(w, w))
    total_loss = float(loss_log + lam * loss_fair + loss_guard + loss_l2)

    grad_w = X.T @ grad_z + l2_alpha * w
    grad_b = float(np.sum(grad_z))
    grad = np.concatenate([grad_w, [grad_b]])
    return total_loss, grad


def train_penalized_fair_glm(
    X_train,
    y_train,
    sensitive_features_train,
    lam=10.0,
    mu=0.0,
    fpr_cap=0.25,
    l2_alpha=1e-3,
    max_iter=500,
    init_from_lr=True,
):
    """
    Trains the differentiable Fairness-Penalized GLM via SciPy L-BFGS-B:
      L = L_log + lam * ((TPR1 - TPR0)^2 + (FPR1 - FPR0)^2)
          + mu * max(0, F_bar - fpr_cap)^2 + 0.5 * l2_alpha * ||w||^2
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    y_arr = np.asarray(y_train, dtype=float)
    s_arr = np.asarray(sensitive_features_train)

    idx_g1_pos = np.where((s_arr == 1) & (y_arr == 1))[0]
    idx_g0_pos = np.where((s_arr == 0) & (y_arr == 1))[0]
    idx_g1_neg = np.where((s_arr == 1) & (y_arr == 0))[0]
    idx_g0_neg = np.where((s_arr == 0) & (y_arr == 0))[0]
    idx_neg = np.where(y_arr == 0)[0]

    d = X_scaled.shape[1]
    if init_from_lr:
        warm = LogisticRegression(
            C=1.0 / max(l2_alpha * len(y_arr), 1e-6),
            max_iter=200,
            tol=1e-3,
            random_state=42,
            solver='lbfgs',
        )
        warm.fit(X_scaled, y_arr)
        init_params = np.concatenate([warm.coef_[0], warm.intercept_])
    else:
        init_params = np.zeros(d + 1, dtype=float)

    res = minimize(
        _penalized_fair_loss_and_grad,
        init_params,
        args=(
            X_scaled,
            y_arr,
            idx_g1_pos,
            idx_g0_pos,
            idx_g1_neg,
            idx_g0_neg,
            idx_neg,
            float(lam),
            float(mu),
            float(fpr_cap),
            float(l2_alpha),
        ),
        jac=True,
        method='L-BFGS-B',
        options={'maxiter': max_iter, 'ftol': 1e-8, 'gtol': 1e-5},
    )

    model_dict = {
        'coef': res.x[:d].copy(),
        'intercept': float(res.x[d]),
        'success': bool(res.success),
        'nit': int(res.nit),
        'fun': float(res.fun),
        'lam': float(lam),
        'mu': float(mu),
        'fpr_cap': float(fpr_cap),
        'l2_alpha': float(l2_alpha),
    }
    return scaler, model_dict


def predict_penalized_fair_glm(scaler, model_dict, X_test):
    """Returns probability of class 1 for the differentiable Penalized Fair GLM."""
    X_scaled = scaler.transform(X_test)
    z = X_scaled @ model_dict['coef'] + model_dict['intercept']
    return np.clip(expit(np.clip(z, -30.0, 30.0)), 0.0, 1.0)


def fit_platt_calibrator(raw_probs_val, y_val):
    """Fits a 1D logistic (Platt) recalibrator on validation probabilities."""
    eps = 1e-6
    p = np.clip(np.asarray(raw_probs_val, dtype=float), eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    cal = LogisticRegression(solver='lbfgs', max_iter=500)
    cal.fit(logits, np.asarray(y_val))
    return cal


def apply_platt_calibrator(calibrator, raw_probs):
    """Applies fitted Platt recalibrator to raw predicted probabilities."""
    eps = 1e-6
    p = np.clip(np.asarray(raw_probs, dtype=float), eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    return np.clip(calibrator.predict_proba(logits)[:, 1], 0.0, 1.0)


def train_fair_glm(
    X_train,
    y_train,
    sensitive_features_train,
    epsilon=0.01,
    class_weight=None,
    max_iter=50,
):
    """
    Trains Fairlearn's Exponentiated Gradient wrapping Logistic Regression
    with Equalized Odds constraint (external comparison benchmark).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    base_estimator = LogisticRegression(
        max_iter=500,
        tol=1e-4,
        random_state=42,
        class_weight=class_weight,
        solver='lbfgs',
    )

    mitigator = ExponentiatedGradient(
        estimator=base_estimator,
        constraints=EqualizedOdds(difference_bound=epsilon),
        max_iter=max_iter,
    )
    mitigator.fit(X_train_scaled, y_train, sensitive_features=sensitive_features_train)

    return scaler, mitigator


def train_fpr_guarded_fair_glm(
    X_train,
    y_train,
    sensitive_features_train,
    epsilon=0.005,
    fp_penalty=8.0,
    max_iter=50,
    eta0=2.0,
):
    """
    Trains an FPR-Guarded Fairlearn EG model using cost-sensitive
    ErrorRate(costs={'fp': fp_cost, 'fn': fn_cost}) objective.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    fp_cost = float(fp_penalty) / (1.0 + float(fp_penalty))
    fn_cost = 1.0 - fp_cost

    base_estimator = LogisticRegression(
        max_iter=500,
        tol=1e-4,
        random_state=42,
        class_weight=None,
        solver='lbfgs',
    )

    mitigator = ExponentiatedGradient(
        estimator=base_estimator,
        constraints=EqualizedOdds(difference_bound=epsilon),
        objective=ErrorRate(costs={'fp': fp_cost, 'fn': fn_cost}),
        max_iter=max_iter,
        eta0=eta0,
    )
    mitigator.fit(X_train_scaled, y_train, sensitive_features=sensitive_features_train)

    return scaler, mitigator


def predict_fair_glm(scaler, mitigator, X_test, continuous_proba=True):
    """
    Returns probability of class 1 for Fairlearn ExponentiatedGradient.
    """
    X_test_scaled = scaler.transform(X_test)
    if continuous_proba and hasattr(mitigator, 'predictors_') and hasattr(mitigator, 'weights_'):
        probs = np.zeros(len(X_test_scaled), dtype=float)
        total_w = 0.0
        for w, pred in zip(mitigator.weights_, mitigator.predictors_):
            if w > 0 and hasattr(pred, 'predict_proba'):
                probs += float(w) * pred.predict_proba(X_test_scaled)[:, 1]
                total_w += float(w)
        if total_w > 0:
            return np.clip(probs / total_w, 0.0, 1.0)

    if hasattr(mitigator, '_pmf_predict'):
        return np.clip(mitigator._pmf_predict(X_test_scaled)[:, 1], 0.0, 1.0)
    if hasattr(mitigator, 'predict_proba'):
        return np.clip(mitigator.predict_proba(X_test_scaled)[:, 1], 0.0, 1.0)
    return mitigator.predict(X_test_scaled)


def extract_glm_coefficients(baseline_model, fair_scaler, fair_model, feature_names):
    """
    Extracts standardized coefficients (w) and Odds Ratios (exp(w)) for both
    the Baseline GLM and either a Penalized Fair GLM dict or Fairlearn EG mitigator.
    """
    w_base = baseline_model.named_steps['clf'].coef_[0]

    if isinstance(fair_model, dict) and 'coef' in fair_model:
        w_fair = np.asarray(fair_model['coef'], dtype=float)
    else:
        w_fair = np.zeros_like(w_base, dtype=float)
        total_w = 0.0
        for weight, predictor in zip(fair_model.weights_, fair_model.predictors_):
            if weight > 0 and hasattr(predictor, 'coef_'):
                w_fair += float(weight) * predictor.coef_[0]
                total_w += float(weight)
        if total_w > 0:
            w_fair /= total_w

    df = pd.DataFrame({
        'Feature': list(feature_names),
        'Baseline_Coef': w_base,
        'Fair_Coef': w_fair,
        'Baseline_Odds_Ratio': np.exp(np.clip(w_base, -20, 20)),
        'Fair_Odds_Ratio': np.exp(np.clip(w_fair, -20, 20)),
        'Abs_Baseline_Coef': np.abs(w_base),
        'Abs_Fair_Coef': np.abs(w_fair),
        'Coef_Change': w_fair - w_base,
        'Compression_Pct': np.where(
            np.abs(w_base) > 1e-6,
            (np.abs(w_base) - np.abs(w_fair)) / np.abs(w_base) * 100.0,
            0.0,
        ),
    })
    return df
