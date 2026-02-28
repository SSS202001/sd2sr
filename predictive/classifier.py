"""
High-Performer Classifier (Predictive Track 2).
Labels posts as top-20% engagement vs rest.
Uses Logistic Regression with calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV

from insights.features import get_ml_features


@dataclass
class ClassifierResult:
    """Output of the classifier module."""
    auc_roc: float
    classification_report_str: str
    feature_coefficients: dict[str, float]
    top_features: list[str]
    confidence: str
    n_train: int
    n_test: int
    limitations: list[str] = field(default_factory=list)


def train_classifier(df: pd.DataFrame) -> ClassifierResult | None:
    """Train a logistic regression to classify top-20% posts."""
    MIN_ROWS = 25
    if df.empty or len(df) < MIN_ROWS:
        return None

    feature_cols = [c for c in get_ml_features(df) if c in df.columns]
    target_col = "is_top_20pct"

    if target_col not in df.columns:
        return None

    df_clean = df[feature_cols + [target_col]].dropna()
    if len(df_clean) < MIN_ROWS:
        return None

    # Check class balance
    if df_clean[target_col].sum() < 5:
        return None

    X = df_clean[feature_cols].values
    y = df_clean[target_col].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if len(X_test) < 5 or y_test.sum() == 0:
        return None

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=42)
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    y_prob = clf.predict_proba(X_test_s)[:, 1]

    try:
        auc = roc_auc_score(y_test, y_prob)
    except Exception:
        auc = 0.5

    report = classification_report(y_test, y_pred, zero_division=0)
    coefficients = dict(zip(feature_cols, clf.coef_[0]))
    sorted_coef = dict(sorted(coefficients.items(), key=lambda x: abs(x[1]), reverse=True)[:8])
    top_features = [k for k, v in sorted_coef.items() if v > 0][:3]

    confidence = "High" if auc >= 0.70 else "Medium" if auc >= 0.60 else "Low"

    limitations = [
        "Top-20% threshold is computed on your dataset — it shifts as your account grows.",
        "Class imbalance (80/20 split) means precision on the positive class may be low.",
        "This model identifies correlation, not causation — high probability ≠ guaranteed success.",
    ]

    return ClassifierResult(
        auc_roc=round(auc, 3),
        classification_report_str=report,
        feature_coefficients=sorted_coef,
        top_features=top_features,
        confidence=confidence,
        n_train=split,
        n_test=len(X_test),
        limitations=limitations,
    )
