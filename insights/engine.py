"""
Insight Engine — generates evidence-linked InsightObjects from feature DataFrame.
Each function returns one InsightObject or None if data is insufficient.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from insights.insight_objects import InsightObject


MIN_POSTS_PER_GROUP = 3  # minimum sample to make a claim


def _confidence_from_n(n: int, variance_ratio: float = 1.0) -> str:
    """Determine confidence label based on sample size and variance."""
    if n >= 20 and variance_ratio < 0.5:
        return "High"
    elif n >= 10:
        return "Medium"
    return "Low"


def run_all_insights(df: pd.DataFrame) -> list[InsightObject]:
    """Run all insight functions and return non-None results."""
    insight_fns = [
        best_media_type_insight,
        posting_cadence_insight,
        best_time_to_post_insight,
        caption_length_insight,
        engagement_trend_insight,
        hashtag_impact_insight,
        weekend_vs_weekday_insight,
    ]
    insights = []
    for fn in insight_fns:
        try:
            result = fn(df)
            if result is not None:
                insights.append(result)
        except Exception:
            pass  # never crash on an insight function
    return insights


# ── Individual insight functions ──────────────────────────────────────────────

def best_media_type_insight(df: pd.DataFrame) -> InsightObject | None:
    """Which media type drives the most engagement?"""
    if df.empty or "media_type" not in df.columns:
        return None

    groups = (
        df.groupby("media_type")["engagement_total"]
        .agg(["median", "mean", "count"])
        .reset_index()
    )
    groups = groups[groups["count"] >= MIN_POSTS_PER_GROUP]

    if len(groups) < 2:
        return None

    best = groups.loc[groups["median"].idxmax()]
    worst = groups.loc[groups["median"].idxmin()]
    uplift = ((best["median"] - worst["median"]) / max(worst["median"], 1)) * 100

    confidence = _confidence_from_n(int(best["count"]))

    return InsightObject(
        title="Best-Performing Content Type",
        claim=(
            f"{best['media_type'].title()} posts achieve {best['median']:.0f} median engagement — "
            f"{uplift:.0f}% above {worst['media_type'].title()} posts."
        ),
        evidence={
            "by_media_type": groups.rename(columns={
                "media_type": "Type", "median": "Median Engagement",
                "mean": "Mean Engagement", "count": "Post Count"
            }).to_dict(orient="records"),
            "best_type": best["media_type"],
            "uplift_pct": round(uplift, 1),
        },
        recommendation=(
            f"Prioritise {best['media_type'].title()} content. "
            f"Aim for at least 60% of posts to be {best['media_type'].title()} "
            f"over the next 30 days and monitor engagement weekly."
        ),
        confidence=confidence,
        section="Content Performance",
    )


def posting_cadence_insight(df: pd.DataFrame) -> InsightObject | None:
    """Is posting cadence consistent? How does it affect engagement?"""
    if df.empty or "cadence_gap_days" not in df.columns or len(df) < 10:
        return None

    gaps = df["cadence_gap_days"].dropna()
    gaps = gaps[gaps > 0]

    avg_gap = gaps.mean()
    std_gap = gaps.std()
    consistency_score = max(0, 100 - (std_gap / max(avg_gap, 1)) * 50)

    # Does posting more frequently correlate with higher engagement?
    corr = df[["cadence_gap_days", "engagement_total"]].dropna().corr()
    gap_eng_corr = corr.loc["cadence_gap_days", "engagement_total"]

    consistency_label = (
        "consistent" if consistency_score > 65
        else "somewhat inconsistent" if consistency_score > 40
        else "highly irregular"
    )

    gap_effect = (
        "Longer gaps between posts correlate with higher engagement"
        if gap_eng_corr > 0.1
        else "More frequent posting correlates with higher engagement"
        if gap_eng_corr < -0.1
        else "Posting frequency shows no strong engagement correlation"
    )

    return InsightObject(
        title="Posting Cadence Analysis",
        claim=(
            f"Average posting interval is {avg_gap:.1f} days (±{std_gap:.1f}), "
            f"which is {consistency_label}. {gap_effect}."
        ),
        evidence={
            "avg_gap_days": round(avg_gap, 1),
            "gap_std_days": round(std_gap, 1),
            "consistency_score": round(consistency_score, 1),
            "gap_engagement_correlation": round(gap_eng_corr, 3),
        },
        recommendation=(
            "Aim to post every 2–3 days with a consistent schedule. "
            "Set a posting calendar for the next 2 weeks to stabilise your cadence."
            if consistency_score < 65
            else "Your posting cadence is already consistent — maintain the current schedule."
        ),
        confidence=_confidence_from_n(len(gaps)),
        section="Audience & Engagement",
    )


def best_time_to_post_insight(df: pd.DataFrame) -> InsightObject | None:
    """What day/hour combination drives the most engagement?"""
    if df.empty or len(df) < 15:
        return None

    day_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}

    by_day = (
        df.groupby("day_of_week")["engagement_total"]
        .agg(["median", "count"])
        .reset_index()
    )
    by_day = by_day[by_day["count"] >= 2]

    by_hour = (
        df.groupby("hour_of_day")["engagement_total"]
        .agg(["median", "count"])
        .reset_index()
    )
    by_hour = by_hour[by_hour["count"] >= 2]

    if by_day.empty:
        return None

    best_day_row = by_day.loc[by_day["median"].idxmax()]
    best_day = day_map.get(int(best_day_row["day_of_week"]), "N/A")

    best_hour_row = by_hour.loc[by_hour["median"].idxmax()] if not by_hour.empty else None
    best_hour = int(best_hour_row["hour_of_day"]) if best_hour_row is not None else None
    hour_str = f"{best_hour:02d}:00" if best_hour is not None else "N/A"

    by_day["day_name"] = by_day["day_of_week"].map(day_map)

    return InsightObject(
        title="Optimal Posting Time",
        claim=(
            f"Posts on {best_day} achieve the highest median engagement "
            f"({best_day_row['median']:.0f}). "
            f"Best hour: {hour_str}."
        ),
        evidence={
            "by_day": by_day[["day_name", "median", "count"]].rename(
                columns={"day_name": "Day", "median": "Median Engagement", "count": "Posts"}
            ).to_dict(orient="records"),
            "best_day": best_day,
            "best_hour": hour_str,
        },
        recommendation=(
            f"Schedule your highest-effort content for {best_day} around {hour_str}. "
            f"Run a 2-week experiment posting at this time and compare to your baseline."
        ),
        confidence=_confidence_from_n(int(best_day_row["count"])),
        section="Content Performance",
    )


def caption_length_insight(df: pd.DataFrame) -> InsightObject | None:
    """Does caption length correlate with engagement?"""
    if df.empty or "caption_length" not in df.columns or len(df) < 15:
        return None

    by_bucket = (
        df.groupby("caption_bucket", observed=True)["engagement_total"]
        .agg(["median", "count"])
        .reset_index()
    )
    by_bucket = by_bucket[by_bucket["count"] >= MIN_POSTS_PER_GROUP]

    if len(by_bucket) < 2:
        return None

    best_bucket = by_bucket.loc[by_bucket["median"].idxmax()]

    corr, pval = stats.pearsonr(
        df["caption_length"].fillna(0),
        df["engagement_total"].fillna(0)
    )

    direction = "positively" if corr > 0 else "negatively"
    strength = "strongly" if abs(corr) > 0.3 else "weakly"

    return InsightObject(
        title="Caption Length Impact",
        claim=(
            f"'{best_bucket['caption_bucket']}' captions lead with "
            f"{best_bucket['median']:.0f} median engagement. "
            f"Caption length {strength} {direction} correlates with engagement (r={corr:.2f})."
        ),
        evidence={
            "by_bucket": by_bucket.rename(
                columns={"caption_bucket": "Caption Length", "median": "Median Engagement", "count": "Posts"}
            ).to_dict(orient="records"),
            "correlation": round(corr, 3),
            "p_value": round(pval, 4),
            "best_bucket": str(best_bucket["caption_bucket"]),
        },
        recommendation=(
            f"Favour '{best_bucket['caption_bucket']}' captions in your next 10 posts "
            f"to validate this pattern."
        ),
        confidence=_confidence_from_n(int(best_bucket["count"]), abs(corr)),
        section="Content Performance",
    )


def engagement_trend_insight(df: pd.DataFrame) -> InsightObject | None:
    """Is overall engagement trending up, down, or stable?"""
    if df.empty or len(df) < 10:
        return None

    eng = df["engagement_total"].fillna(0).values
    x = np.arange(len(eng))
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, eng)

    pct_change = (slope * len(eng)) / max(np.mean(eng[:5]), 1) * 100

    direction = (
        "upward" if slope > 0 and p_value < 0.1
        else "downward" if slope < 0 and p_value < 0.1
        else "stable"
    )

    first_half_mean = np.mean(eng[:len(eng) // 2])
    second_half_mean = np.mean(eng[len(eng) // 2:])
    half_change = ((second_half_mean - first_half_mean) / max(first_half_mean, 1)) * 100

    return InsightObject(
        title="Engagement Trend",
        claim=(
            f"Engagement is on an {direction} trajectory "
            f"(slope={slope:.2f}/post, p={p_value:.3f}). "
            f"Second-half average is {half_change:+.1f}% vs first-half."
        ),
        evidence={
            "trend_direction": direction,
            "slope_per_post": round(slope, 3),
            "p_value": round(p_value, 4),
            "r_squared": round(r_value ** 2, 3),
            "half_period_change_pct": round(half_change, 1),
            "first_half_avg": round(first_half_mean, 1),
            "second_half_avg": round(second_half_mean, 1),
        },
        recommendation=(
            "Investigate what changed mid-period — content type, posting time, or captions. Double down on the strategy used in the higher-performing half."
            if direction != "stable"
            else "Engagement is stable — focus on testing one variable at a time (e.g., content type) to find uplift levers."
        ),
        confidence=_confidence_from_n(len(eng), 1 - abs(r_value)),
        section="Audience & Engagement",
    )


def hashtag_impact_insight(df: pd.DataFrame) -> InsightObject | None:
    """Do hashtags meaningfully affect engagement?"""
    if df.empty or "has_hashtags" not in df.columns or len(df) < 15:
        return None

    with_tags = df[df["has_hashtags"]]["engagement_total"].dropna()
    without_tags = df[~df["has_hashtags"]]["engagement_total"].dropna()

    if len(with_tags) < MIN_POSTS_PER_GROUP or len(without_tags) < MIN_POSTS_PER_GROUP:
        return None

    diff = with_tags.median() - without_tags.median()
    pct = diff / max(without_tags.median(), 1) * 100

    try:
        stat, pval = stats.mannwhitneyu(with_tags, without_tags, alternative="two-sided")
    except Exception:
        pval = 1.0

    return InsightObject(
        title="Hashtag Impact",
        claim=(
            f"Posts with hashtags show {abs(pct):.0f}% {'higher' if diff > 0 else 'lower'} "
            f"median engagement than posts without (p={pval:.3f})."
        ),
        evidence={
            "with_hashtags_median": round(with_tags.median(), 1),
            "without_hashtags_median": round(without_tags.median(), 1),
            "difference_pct": round(pct, 1),
            "p_value": round(pval, 4),
            "posts_with_tags": len(with_tags),
            "posts_without_tags": len(without_tags),
        },
        recommendation=(
            f"{'Include' if diff > 0 else 'Reduce'} hashtags in posts. "
            "Test 3–5 niche hashtags vs 0 over the next 20 posts."
        ),
        confidence="High" if pval < 0.05 else "Medium" if pval < 0.15 else "Low",
        section="Content Performance",
    )


def weekend_vs_weekday_insight(df: pd.DataFrame) -> InsightObject | None:
    """Do weekend posts outperform weekday posts?"""
    if df.empty or "is_weekend" not in df.columns or len(df) < 15:
        return None

    weekend = df[df["is_weekend"]]["engagement_total"].dropna()
    weekday = df[~df["is_weekend"]]["engagement_total"].dropna()

    if len(weekend) < MIN_POSTS_PER_GROUP or len(weekday) < MIN_POSTS_PER_GROUP:
        return None

    diff_pct = ((weekend.median() - weekday.median()) / max(weekday.median(), 1)) * 100
    better = "Weekend" if diff_pct > 0 else "Weekday"

    return InsightObject(
        title="Weekend vs Weekday Performance",
        claim=(
            f"{better} posts perform {abs(diff_pct):.0f}% better in median engagement "
            f"(Weekend: {weekend.median():.0f} vs Weekday: {weekday.median():.0f})."
        ),
        evidence={
            "weekend_median": round(weekend.median(), 1),
            "weekday_median": round(weekday.median(), 1),
            "difference_pct": round(diff_pct, 1),
            "weekend_post_count": len(weekend),
            "weekday_post_count": len(weekday),
        },
        recommendation=(
            f"Prioritise posting on {better.lower()}s for your highest-value content."
        ),
        confidence=_confidence_from_n(min(len(weekend), len(weekday))),
        section="Content Performance",
    )
