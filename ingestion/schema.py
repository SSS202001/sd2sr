"""
Canonical schema for SD2SR+ internal DataFrames.
All parsers must output DataFrames conforming to these schemas.
"""

from dataclasses import dataclass, field
import pandas as pd

# ── Column definitions ────────────────────────────────────────────────────────

POSTS_COLUMNS = {
    "post_id": "object",       # unique string identifier
    "timestamp": "datetime64[ns]",
    "media_type": "object",    # photo | video | reel | carousel | unknown
    "caption": "object",
    "caption_length": "int64",
    "hashtag_count": "int64",
    "has_hashtags": "bool",
    "day_of_week": "int64",    # 0=Mon … 6=Sun
    "hour_of_day": "int64",
    "is_weekend": "bool",
}

INTERACTIONS_COLUMNS = {
    "post_id": "object",
    "likes": "float64",
    "comments": "float64",
    "saves": "float64",
    "shares": "float64",
    "engagement_total": "float64",
}

AUDIENCE_COLUMNS = {
    "date": "datetime64[ns]",
    "follower_count": "float64",
}


@dataclass
class ParsedData:
    """Container returned by every parser."""
    posts: pd.DataFrame
    interactions: pd.DataFrame
    audience: pd.DataFrame
    source_file: str = ""
    parse_warnings: list[str] = field(default_factory=list)

    def is_valid(self) -> bool:
        return not self.posts.empty and not self.interactions.empty


def empty_posts() -> pd.DataFrame:
    return pd.DataFrame(columns=list(POSTS_COLUMNS.keys()))


def empty_interactions() -> pd.DataFrame:
    return pd.DataFrame(columns=list(INTERACTIONS_COLUMNS.keys()))


def empty_audience() -> pd.DataFrame:
    return pd.DataFrame(columns=list(AUDIENCE_COLUMNS.keys()))


def enforce_dtypes(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Cast DataFrame columns to schema dtypes where possible."""
    for col, dtype in schema.items():
        if col not in df.columns:
            continue
        try:
            if dtype == "datetime64[ns]":
                df[col] = pd.to_datetime(df[col], errors="coerce", utc=False)
            elif dtype == "bool":
                df[col] = df[col].astype(bool)
            else:
                df[col] = df[col].astype(dtype)
        except Exception:
            pass
    return df
