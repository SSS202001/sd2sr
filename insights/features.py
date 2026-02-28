"""
Feature engineering pipeline.
Takes canonical ParsedData → merged DataFrame with derived features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ingestion.schema import ParsedData


def build_feature_df(data: ParsedData) -> pd.DataFrame:
    """
    Merge posts + interactions and derive all analytical features.
    Returns a single DataFrame sorted by timestamp ascending.
    """
    if data.posts.empty:
        return pd.DataFrame()

    df = data.posts.merge(data.interactions, on="post_id", how="left")

    # Fill missing engagement with 0
    for col in ["likes", "comments", "saves", "shares", "engagement_total"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # ── Sort chronologically ──────────────────────────────────────────────────
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── Rolling engagement signals ────────────────────────────────────────────
    df["rolling_7_engagement"] = (
        df["engagement_total"].rolling(window=7, min_periods=1).mean()
    )
    df["rolling_14_engagement"] = (
        df["engagement_total"].rolling(window=14, min_periods=1).mean()
    )
    df["engagement_variance_7"] = (
        df["engagement_total"].rolling(window=7, min_periods=2).std().fillna(0)
    )

    # ── Cadence features ─────────────────────────────────────────────────────
    df["prev_timestamp"] = df["timestamp"].shift(1)
    df["cadence_gap_days"] = (df["timestamp"] - df["prev_timestamp"]).dt.total_seconds() / 86400
    df["cadence_gap_days"] = df["cadence_gap_days"].fillna(0).clip(upper=60)

    # ── Caption length buckets ────────────────────────────────────────────────
    df["caption_bucket"] = pd.cut(
        df["caption_length"],
        bins=[-1, 0, 50, 150, 300, 10000],
        labels=["empty", "short", "medium", "long", "very_long"],
    )

    # ── Media type dummies ────────────────────────────────────────────────────
    df["is_reel"] = (df["media_type"].str.lower() == "reel").astype(int)
    df["is_video"] = (df["media_type"].str.lower() == "video").astype(int)
    df["is_carousel"] = (df["media_type"].str.lower() == "carousel").astype(int)
    df["is_photo"] = (df["media_type"].str.lower() == "photo").astype(int)

    # ── Time features ─────────────────────────────────────────────────────────
    df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)

    # ── Interaction depth proxy ───────────────────────────────────────────────
    df["comment_like_ratio"] = np.where(
        df["likes"] > 0, df["comments"] / df["likes"], 0
    )
    df["save_like_ratio"] = np.where(
        df["likes"] > 0, df["saves"] / df["likes"], 0
    )

    # ── Trend index (post position as fraction of dataset) ────────────────────
    df["post_index"] = np.arange(len(df))
    df["post_index_norm"] = df["post_index"] / max(len(df) - 1, 1)

    # ── Engagement Z-score ────────────────────────────────────────────────────
    mu = df["engagement_total"].mean()
    std = df["engagement_total"].std()
    df["engagement_zscore"] = (df["engagement_total"] - mu) / std if std > 0 else 0.0
    df["is_top_20pct"] = (df["engagement_total"] >= df["engagement_total"].quantile(0.80)).astype(int)

    return df


def get_ml_features(df: pd.DataFrame) -> list[str]:
    """Return feature column names suitable for ML models."""
    return [
        "is_reel", "is_video", "is_carousel", "is_photo",
        "day_of_week_sin", "day_of_week_cos",
        "hour_sin", "hour_cos",
        "is_weekend",
        "cadence_gap_days",
        "rolling_7_engagement",
        "caption_length",
        "hashtag_count",
        "post_index_norm",
    ]
