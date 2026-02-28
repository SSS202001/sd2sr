"""
Instagram HTML export parser.

Instagram's 'Download Your Data' HTML exports vary slightly across versions.
This parser is written defensively — it never crashes on partial data.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from ingestion.schema import (
    ParsedData,
    empty_audience,
    empty_interactions,
    empty_posts,
    enforce_dtypes,
    POSTS_COLUMNS,
    INTERACTIONS_COLUMNS,
)
from utils.logger import IngestionLogger


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_post_id(text: str, idx: int) -> str:
    return hashlib.md5(f"{text}_{idx}".encode()).hexdigest()[:12]


def _extract_caption_features(caption: str) -> tuple[int, int, bool]:
    """Return (caption_length, hashtag_count, has_hashtags)."""
    caption = caption or ""
    tags = re.findall(r"#\w+", caption)
    return len(caption), len(tags), len(tags) > 0


def _infer_media_type(tag, alt_text: str = "") -> str:
    """Best-effort media type inference from HTML structure."""
    tag_str = str(tag).lower()
    alt = alt_text.lower()
    if "reel" in alt or "reel" in tag_str:
        return "reel"
    if "<video" in tag_str:
        return "video"
    if "carousel" in tag_str or "sidecar" in alt:
        return "carousel"
    if "<img" in tag_str:
        return "photo"
    return "unknown"


def _parse_timestamp(raw: str) -> datetime | None:
    """Try multiple timestamp formats Instagram uses."""
    formats = [
        "%b %d, %Y, %I:%M %p",
        "%B %d, %Y, %I:%M %p",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%b %d, %Y %I:%M:%S %p",
    ]
    raw = raw.strip()
    for fmt in formats:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


# ── Main parser ───────────────────────────────────────────────────────────────

def parse_html_export(
    content: str | bytes,
    source_file: str = "upload.html",
    logger: IngestionLogger | None = None,
) -> ParsedData:
    """
    Parse an Instagram HTML export and return a ParsedData object.

    Supports:
    - posts_1.html / posts.html  (main post export)
    - liked_posts.html           (gracefully returns empty)
    - Any HTML with div.pam/_a6-p structure
    """
    log = logger or IngestionLogger()
    warnings: list[str] = []

    if isinstance(content, bytes):
        content = content.decode("utf-8", errors="replace")

    soup = BeautifulSoup(content, "lxml")
    log.info("HTML parsed by BeautifulSoup", {"file": source_file})

    # ── Strategy 1: IG 2023+ export format ──────────────────────────────────
    post_divs = soup.find_all("div", class_=re.compile(r"_a6-p|pam|_a6_q"))

    # ── Strategy 2: Simpler list format ─────────────────────────────────────
    if not post_divs:
        post_divs = soup.find_all("div", class_=re.compile(r"content|post|item"))

    # ── Strategy 3: Any div with a timestamp child ───────────────────────────
    if not post_divs:
        all_divs = soup.find_all("div")
        post_divs = [
            d for d in all_divs
            if d.find(string=re.compile(r"\d{4}|\w+ \d+, \d{4}"))
        ]

    log.info(f"Found {len(post_divs)} candidate post blocks")

    posts_rows = []
    interaction_rows = []

    for idx, div in enumerate(post_divs):
        try:
            # ── Timestamp ───────────────────────────────────────────────────
            ts_elem = div.find(string=re.compile(r"\w+ \d+, \d{4}|\d{4}-\d{2}-\d{2}"))
            if ts_elem is None:
                warnings.append(f"Block {idx}: no timestamp found, skipping")
                continue

            ts = _parse_timestamp(str(ts_elem))
            if ts is None:
                warnings.append(f"Block {idx}: unparseable timestamp '{ts_elem}', skipping")
                continue

            # ── Caption ─────────────────────────────────────────────────────
            caption_elem = div.find(class_=re.compile(r"caption|text|_a9zs|description"))
            caption = caption_elem.get_text(strip=True) if caption_elem else ""

            # Fallback: grab all text and strip timestamp
            if not caption:
                all_text = div.get_text(separator=" ", strip=True)
                caption = all_text.replace(str(ts_elem), "").strip()[:500]

            cap_len, tag_count, has_tags = _extract_caption_features(caption)

            # ── Media type ──────────────────────────────────────────────────
            media_type = _infer_media_type(div, caption)

            # ── Post ID ─────────────────────────────────────────────────────
            link = div.find("a", href=True)
            if link:
                post_id = link["href"].split("/")[-2] if "/" in link["href"] else _make_post_id(caption, idx)
            else:
                post_id = _make_post_id(caption, idx)

            # ── Engagement (present in some export types) ────────────────────
            likes = _extract_number(div, ["like", "heart", "_a9zt"])
            comments = _extract_number(div, ["comment", "_a9zu"])

            posts_rows.append({
                "post_id": post_id,
                "timestamp": ts,
                "media_type": media_type,
                "caption": caption,
                "caption_length": cap_len,
                "hashtag_count": tag_count,
                "has_hashtags": has_tags,
                "day_of_week": ts.weekday(),
                "hour_of_day": ts.hour,
                "is_weekend": ts.weekday() >= 5,
            })

            interaction_rows.append({
                "post_id": post_id,
                "likes": likes,
                "comments": comments,
                "saves": 0.0,
                "shares": 0.0,
                "engagement_total": likes + comments,
            })

        except Exception as exc:
            warnings.append(f"Block {idx}: unexpected error — {exc}")
            log.warning(f"Block {idx} skipped", {"error": str(exc)})

    # ── Build DataFrames ─────────────────────────────────────────────────────
    posts_df = pd.DataFrame(posts_rows) if posts_rows else empty_posts()
    inter_df = pd.DataFrame(interaction_rows) if interaction_rows else empty_interactions()

    posts_df = enforce_dtypes(posts_df, POSTS_COLUMNS)
    inter_df = enforce_dtypes(inter_df, INTERACTIONS_COLUMNS)

    # Remove duplicates
    if not posts_df.empty:
        posts_df = posts_df.drop_duplicates(subset="post_id")
        inter_df = inter_df.drop_duplicates(subset="post_id")

    log.info(
        "HTML parsing complete",
        {"posts": len(posts_df), "interactions": len(inter_df), "warnings": len(warnings)},
    )

    return ParsedData(
        posts=posts_df,
        interactions=inter_df,
        audience=empty_audience(),
        source_file=source_file,
        parse_warnings=warnings,
    )


def _extract_number(div, class_patterns: list[str]) -> float:
    """Try to extract a number from elements matching given class patterns."""
    for pattern in class_patterns:
        elem = div.find(class_=re.compile(pattern, re.I))
        if elem:
            text = elem.get_text(strip=True)
            match = re.search(r"[\d,]+", text)
            if match:
                try:
                    return float(match.group().replace(",", ""))
                except ValueError:
                    pass
    return 0.0
