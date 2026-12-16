import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb


def run_proxy_leakage_audit(X, sensitive_features, max_depth=7, random_state=42):
    """
    Step 4: Reverse-engineered Proxy Leakage Audit.
    Trains a DecisionTreeClassifier to predict the protected attribute (gender)
    from non-sensitive features alone. Returns proxy ROC-AUC and feature importances.
    """
    X_tr, X_te, a_tr, a_te = train_test_split(
        X, sensitive_features, test_size=0.2, random_state=random_state, stratify=sensitive_features
    )
    audit_tree = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    audit_tree.fit(X_tr, a_tr)

    a_prob = audit_tree.predict_proba(X_te)[:, 1]
    proxy_auc = float(roc_auc_score(a_te, a_prob))

    importances = pd.DataFrame({
        'Feature': list(X.columns),
        'Importance': audit_tree.feature_importances_,
    }).sort_values(by='Importance', ascending=False).reset_index(drop=True)

    return audit_tree, proxy_auc, importances


def train_xgboost(X_train, y_train, balanced=True, n_estimators=200, max_depth=5, learning_rate=0.08, random_state=42):
    """Step 8: Trains an XGBoost classifier for non-linear baseline comparison."""
    scale_pos_weight = 1.0
    if balanced:
        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        scale_pos_weight = n_neg / max(n_pos, 1)

    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        eval_metric='logloss',
    )
    model.fit(X_train, y_train)
    return model


def train_lightgbm(X_train, y_train, balanced=True, n_estimators=200, max_depth=6, learning_rate=0.08, random_state=42):
    """Step 8: Trains a LightGBM classifier for non-linear baseline comparison."""
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight='balanced' if balanced else None,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model
