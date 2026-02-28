"""
Engagement Forecaster (Predictive Track 1).

Trains a Ridge Regression + optional Gradient Boosting model to predict
near-term engagement. Includes rolling time-split validation.
Never ships without baseline comparison and evaluation metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from insights.features import get_ml_features


@dataclass
class ForecastResult:
    """Output of the forecasting module."""
    next_post_prediction: float
    prediction_interval_low: float
    prediction_interval_high: float
    mae: float
    baseline_mae: float
    mae_vs_baseline: str     # "better" | "worse" | "similar"
    model_name: str
    feature_importances: dict[str, float] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    confidence: str = "Low"
    n_train: int = 0
    n_test: int = 0

    def beat_baseline(self) -> bool:
        return self.mae < self.baseline_mae


def train_forecaster(df: pd.DataFrame) -> ForecastResult | None:
    """
    Train an engagement forecasting model on the feature DataFrame.
    Uses rolling time-split validation.
    Returns None if insufficient data.
    """
    MIN_ROWS = 20
    if df.empty or len(df) < MIN_ROWS:
        return None

    feature_cols = [c for c in get_ml_features(df) if c in df.columns]
    target_col = "engagement_total"

    df_clean = df[feature_cols + [target_col]].dropna()
    if len(df_clean) < MIN_ROWS:
        return None

    X = df_clean[feature_cols].values
    y = df_clean[target_col].values

    # ── Rolling time split ────────────────────────────────────────────────────
    # Train on first 80%, test on last 20%
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if len(X_test) < 3:
        # Fallback: use last 5 as test
        X_train, X_test = X[:-5], X[-5:]
        y_train, y_test = y[:-5], y[-5:]

    # ── Baseline: rolling mean ────────────────────────────────────────────────
    baseline_pred = np.full(len(y_test), np.mean(y_train))
    baseline_mae = mean_absolute_error(y_test, baseline_pred)

    # ── Scale features ────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ── Train Ridge ───────────────────────────────────────────────────────────
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_train_s, y_train)
    ridge_pred = ridge.predict(X_test_s)
    ridge_mae = mean_absolute_error(y_test, ridge_pred)

    # ── Train GBM (only if dataset is large enough) ───────────────────────────
    use_gbm = len(X_train) >= 40
    if use_gbm:
        gbm = GradientBoostingRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            subsample=0.8, random_state=42,
        )
        gbm.fit(X_train, y_train)
        gbm_pred = gbm.predict(X_test)
        gbm_mae = mean_absolute_error(y_test, gbm_pred)

        if gbm_mae < ridge_mae:
            best_model = gbm
            best_mae = gbm_mae
            model_name = "Gradient Boosting"
            use_scaled = False
            importances = dict(zip(feature_cols, gbm.feature_importances_))
        else:
            best_model = ridge
            best_mae = ridge_mae
            model_name = "Ridge Regression"
            use_scaled = True
            importances = dict(zip(feature_cols, np.abs(ridge.coef_)))
    else:
        best_model = ridge
        best_mae = ridge_mae
        model_name = "Ridge Regression"
        use_scaled = True
        importances = dict(zip(feature_cols, np.abs(ridge.coef_)))

    # ── Prediction interval via residuals ─────────────────────────────────────
    if use_scaled:
        test_residuals = y_test - ridge.predict(X_test_s)
    else:
        test_residuals = y_test - gbm.predict(X_test)

    residual_std = np.std(test_residuals)

    # ── Predict next post ─────────────────────────────────────────────────────
    last_row = X[-1:]
    if use_scaled:
        next_pred = float(best_model.predict(scaler.transform(last_row))[0])
    else:
        next_pred = float(best_model.predict(last_row)[0])

    next_pred = max(next_pred, 0)

    # ── Build result ──────────────────────────────────────────────────────────
    mae_vs_baseline = (
        "better" if best_mae < baseline_mae * 0.95
        else "worse" if best_mae > baseline_mae * 1.05
        else "similar"
    )

    # Sort importances
    sorted_imp = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True)[:8])
    total = sum(sorted_imp.values()) or 1
    sorted_imp = {k: round(v / total, 3) for k, v in sorted_imp.items()}

    confidence = (
        "High" if mae_vs_baseline == "better" and len(X_test) >= 10
        else "Medium" if len(X_test) >= 5
        else "Low"
    )

    limitations = [
        "Forecast is based on historical patterns — external events (campaigns, viral posts) are not modelled.",
        "Engagement data must be complete; posts with 0 engagement may skew predictions.",
        f"Model trained on {split} posts — accuracy improves with more data.",
        "Prediction intervals are estimated from residuals, not from a formal Bayesian model.",
    ]

    return ForecastResult(
        next_post_prediction=round(next_pred, 1),
        prediction_interval_low=round(max(next_pred - 1.5 * residual_std, 0), 1),
        prediction_interval_high=round(next_pred + 1.5 * residual_std, 1),
        mae=round(best_mae, 2),
        baseline_mae=round(baseline_mae, 2),
        mae_vs_baseline=mae_vs_baseline,
        model_name=model_name,
        feature_importances=sorted_imp,
        limitations=limitations,
        confidence=confidence,
        n_train=split,
        n_test=len(X_test),
    )
