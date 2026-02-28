"""
CSV export parser for social media data.

Handles exports from:
- Instagram Insights CSV (via Creator Studio / Meta Business Suite)
- Generic social media CSVs (auto-detects column names)
- Manual CSVs with flexible headers
"""

from __future__ import annotations

import io
import re

import pandas as pd

from ingestion.schema import (
    ParsedData,
    empty_audience,
    empty_interactions,
    empty_posts,
    enforce_dtypes,
    POSTS_COLUMNS,
    INTERACTIONS_COLUMNS,
    AUDIENCE_COLUMNS,
)
from utils.logger import IngestionLogger


# ── Column alias maps ─────────────────────────────────────────────────────────

TIMESTAMP_ALIASES = [
    "timestamp", "date", "post_date", "created_at", "published_at",
    "time", "posted", "post time", "date posted",
]
LIKES_ALIASES = ["likes", "like_count", "hearts", "reactions", "impressions_like"]
COMMENTS_ALIASES = ["comments", "comment_count", "replies"]
SAVES_ALIASES = ["saves", "save_count", "bookmarks"]
SHARES_ALIASES = ["shares", "share_count", "reposts"]
CAPTION_ALIASES = ["caption", "text", "description", "body", "content", "post_text"]
MEDIA_TYPE_ALIASES = ["media_type", "type", "post_type", "content_type", "format"]
FOLLOWERS_ALIASES = ["followers", "follower_count", "followers_count", "audience"]


def _normalize_col(col: str) -> str:
    return col.strip().lower().replace(" ", "_").replace("-", "_")


def _find_col(df_cols: list[str], aliases: list[str]) -> str | None:
    normalized = {_normalize_col(c): c for c in df_cols}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def parse_csv_export(
    content: str | bytes,
    source_file: str = "upload.csv",
    logger: IngestionLogger | None = None,
) -> ParsedData:
    """
    Parse a CSV social media export into canonical ParsedData.
    Auto-detects column names using alias maps.
    """
    log = logger or IngestionLogger()
    warnings: list[str] = []

    if isinstance(content, bytes):
        content = content.decode("utf-8", errors="replace")

    # ── Load CSV ─────────────────────────────────────────────────────────────
    try:
        df = pd.read_csv(io.StringIO(content))
        log.info(f"CSV loaded: {len(df)} rows, {len(df.columns)} columns", {"file": source_file})
    except Exception as exc:
        log.error(f"CSV parse failed: {exc}")
        return ParsedData(
            posts=empty_posts(),
            interactions=empty_interactions(),
            audience=empty_audience(),
            source_file=source_file,
            parse_warnings=[f"Could not parse CSV: {exc}"],
        )

    df.columns = [str(c) for c in df.columns]
    col_list = list(df.columns)

    # ── Detect timestamp ─────────────────────────────────────────────────────
    ts_col = _find_col(col_list, TIMESTAMP_ALIASES)
    if ts_col is None:
        warnings.append("No timestamp column detected. Cannot build time-series features.")
        log.warning("No timestamp column found")

    # ── Check for audience/follower data (separate table) ────────────────────
    follower_col = _find_col(col_list, FOLLOWERS_ALIASES)
    audience_df = empty_audience()
    if follower_col and ts_col:
        try:
            aud = df[[ts_col, follower_col]].dropna()
            aud.columns = ["date", "follower_count"]
            aud["date"] = pd.to_datetime(aud["date"], errors="coerce")
            audience_df = aud.dropna(subset=["date"])
        except Exception as exc:
            warnings.append(f"Audience extraction failed: {exc}")

    # ── Build posts DataFrame ─────────────────────────────────────────────────
    posts_rows = []
    inter_rows = []

    caption_col = _find_col(col_list, CAPTION_ALIASES)
    media_col = _find_col(col_list, MEDIA_TYPE_ALIASES)
    likes_col = _find_col(col_list, LIKES_ALIASES)
    comments_col = _find_col(col_list, COMMENTS_ALIASES)
    saves_col = _find_col(col_list, SAVES_ALIASES)
    shares_col = _find_col(col_list, SHARES_ALIASES)

    for idx, row in df.iterrows():
        try:
            # Timestamp
            ts = None
            if ts_col:
                ts = pd.to_datetime(row[ts_col], errors="coerce")
            if ts is None or pd.isna(ts):
                warnings.append(f"Row {idx}: invalid timestamp, skipping")
                continue

            # Caption
            caption = str(row[caption_col]) if caption_col else ""
            if caption == "nan":
                caption = ""
            tags = re.findall(r"#\w+", caption)

            # Media type
            media_type = str(row[media_col]).lower() if media_col else "unknown"
            if media_type == "nan":
                media_type = "unknown"

            # Post ID
            post_id = f"csv_{idx}"
            if "post_id" in [_normalize_col(c) for c in col_list]:
                raw_id = row[[c for c in col_list if _normalize_col(c) == "post_id"][0]]
                post_id = str(raw_id)

            # Engagement
            def safe_float(col):
                if col is None:
                    return 0.0
                v = row.get(col, 0)
                try:
                    return float(v) if not pd.isna(v) else 0.0
                except (ValueError, TypeError):
                    return 0.0

            likes = safe_float(likes_col)
            comments = safe_float(comments_col)
            saves = safe_float(saves_col)
            shares = safe_float(shares_col)

            posts_rows.append({
                "post_id": post_id,
                "timestamp": ts,
                "media_type": media_type,
                "caption": caption,
                "caption_length": len(caption),
                "hashtag_count": len(tags),
                "has_hashtags": len(tags) > 0,
                "day_of_week": ts.weekday(),
                "hour_of_day": ts.hour,
                "is_weekend": ts.weekday() >= 5,
            })

            inter_rows.append({
                "post_id": post_id,
                "likes": likes,
                "comments": comments,
                "saves": saves,
                "shares": shares,
                "engagement_total": likes + comments + saves + shares,
            })

        except Exception as exc:
            warnings.append(f"Row {idx}: unexpected error — {exc}")

    posts_df = pd.DataFrame(posts_rows) if posts_rows else empty_posts()
    inter_df = pd.DataFrame(inter_rows) if inter_rows else empty_interactions()

    posts_df = enforce_dtypes(posts_df, POSTS_COLUMNS)
    inter_df = enforce_dtypes(inter_df, INTERACTIONS_COLUMNS)

    log.info(
        "CSV parsing complete",
        {"posts": len(posts_df), "warnings": len(warnings)},
    )

    return ParsedData(
        posts=posts_df,
        interactions=inter_df,
        audience=audience_df,
        source_file=source_file,
        parse_warnings=warnings,
    )
