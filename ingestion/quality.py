"""
Data quality checking system.
Produces a QualityReport used both in-app and in the PDF.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ingestion.schema import ParsedData
from utils.logger import IngestionLogger


@dataclass
class QualityReport:
    """Structured output of data quality analysis."""

    # Coverage
    total_posts: int = 0
    date_range_days: int = 0
    date_start: str = ""
    date_end: str = ""

    # Missingness
    missing_captions_pct: float = 0.0
    missing_engagement_pct: float = 0.0
    missing_media_type_pct: float = 0.0

    # Duplicates
    duplicate_post_ids: int = 0

    # Timestamp issues
    timestamp_gaps: list[dict] = field(default_factory=list)  # gaps > 30 days
    timezone_issues: bool = False

    # Engagement outliers
    outlier_posts: list[str] = field(default_factory=list)  # post_ids with Z > 3
    outlier_count: int = 0

    # Confidence score
    confidence: str = "Low"           # High / Medium / Low
    confidence_score: float = 0.0    # 0–100
    confidence_reasons: list[str] = field(default_factory=list)

    # Warnings for appendix
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "Total Posts": self.total_posts,
            "Date Range": f"{self.date_start} → {self.date_end}",
            "Coverage (days)": self.date_range_days,
            "Missing Captions": f"{self.missing_captions_pct:.1f}%",
            "Missing Engagement": f"{self.missing_engagement_pct:.1f}%",
            "Duplicate Posts": self.duplicate_post_ids,
            "Engagement Outliers": self.outlier_count,
            "Confidence": self.confidence,
        }


def run_quality_checks(
    data: ParsedData,
    logger: IngestionLogger | None = None,
) -> QualityReport:
    """Run all quality checks on ParsedData and return a QualityReport."""
    log = logger or IngestionLogger()
    report = QualityReport()
    report.warnings = list(data.parse_warnings)

    posts = data.posts
    inter = data.interactions

    if posts.empty:
        report.warnings.append("No posts were parsed — check your file format.")
        report.confidence = "Low"
        return report

    # ── Coverage ─────────────────────────────────────────────────────────────
    report.total_posts = len(posts)
    ts = pd.to_datetime(posts["timestamp"], errors="coerce").dropna()

    if len(ts) > 0:
        report.date_start = ts.min().strftime("%Y-%m-%d")
        report.date_end = ts.max().strftime("%Y-%m-%d")
        report.date_range_days = max((ts.max() - ts.min()).days, 1)
    else:
        report.warnings.append("No valid timestamps found.")

    # ── Missingness ───────────────────────────────────────────────────────────
    n = len(posts)

    missing_captions = posts["caption"].isna().sum() + (posts["caption"] == "").sum()
    report.missing_captions_pct = 100 * missing_captions / n

    missing_engagement = inter["engagement_total"].isna().sum() if not inter.empty else n
    report.missing_engagement_pct = 100 * missing_engagement / len(inter) if not inter.empty else 100.0

    unknown_media = (posts["media_type"] == "unknown").sum()
    report.missing_media_type_pct = 100 * unknown_media / n

    # ── Duplicates ────────────────────────────────────────────────────────────
    report.duplicate_post_ids = posts["post_id"].duplicated().sum()

    # ── Timestamp gaps ────────────────────────────────────────────────────────
    if len(ts) > 1:
        sorted_ts = ts.sort_values().reset_index(drop=True)
        gaps = sorted_ts.diff().dropna()
        big_gaps = gaps[gaps.dt.days > 30]
        for i in big_gaps.index:
            report.timestamp_gaps.append({
                "from": sorted_ts[i - 1].strftime("%Y-%m-%d"),
                "to": sorted_ts[i].strftime("%Y-%m-%d"),
                "gap_days": gaps[i].days,
            })

    # ── Outlier detection ─────────────────────────────────────────────────────
    if not inter.empty and inter["engagement_total"].notna().sum() > 5:
        eng = inter["engagement_total"].fillna(0)
        mean, std = eng.mean(), eng.std()
        if std > 0:
            z_scores = (eng - mean) / std
            outlier_mask = z_scores.abs() > 3
            report.outlier_count = int(outlier_mask.sum())
            report.outlier_posts = list(inter.loc[outlier_mask, "post_id"].values[:10])

    # ── Confidence Score ──────────────────────────────────────────────────────
    score = 100.0
    reasons = []

    if report.total_posts < 20:
        score -= 30
        reasons.append(f"Only {report.total_posts} posts — small sample reduces reliability")
    elif report.total_posts < 50:
        score -= 10
        reasons.append(f"{report.total_posts} posts — moderate sample size")

    if report.missing_engagement_pct > 50:
        score -= 25
        reasons.append(f"{report.missing_engagement_pct:.0f}% of engagement data is missing")

    if report.missing_captions_pct > 40:
        score -= 10
        reasons.append(f"{report.missing_captions_pct:.0f}% captions missing — content analysis limited")

    if report.duplicate_post_ids > 0:
        score -= 5
        reasons.append(f"{report.duplicate_post_ids} duplicate posts detected")

    if len(report.timestamp_gaps) > 0:
        score -= 5
        reasons.append(f"{len(report.timestamp_gaps)} posting gap(s) > 30 days")

    if report.missing_media_type_pct > 60:
        score -= 10
        reasons.append(f"Media type unknown for {report.missing_media_type_pct:.0f}% of posts")

    report.confidence_score = max(score, 0)
    report.confidence_reasons = reasons

    if score >= 70:
        report.confidence = "High"
    elif score >= 45:
        report.confidence = "Medium"
    else:
        report.confidence = "Low"

    log.info("Quality check complete", {
        "confidence": report.confidence,
        "score": report.confidence_score,
        "posts": report.total_posts,
    })

    return report
