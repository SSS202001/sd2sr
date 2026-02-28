"""
Synthetic data generator.
Creates realistic fake Instagram data for the public demo mode.
No real user data involved.
"""

from __future__ import annotations

import io
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ingestion.schema import ParsedData


MEDIA_TYPES = ["photo", "reel", "carousel", "video"]
MEDIA_WEIGHTS = [0.45, 0.30, 0.20, 0.05]

CAPTION_TEMPLATES = [
    "Sharing some thoughts on {topic} today. {hashtags}",
    "{emoji} New post! {topic} is something I've been thinking about. {hashtags}",
    "Behind the scenes {emoji} {topic} — let me know your thoughts! {hashtags}",
    "{topic} {hashtags}",
    "A little {topic} for your {day} {emoji} {hashtags}",
    "",  # empty caption
]

TOPICS = [
    "travel", "lifestyle", "photography", "fitness", "food",
    "fashion", "tech", "mindfulness", "creativity", "nature",
]

HASHTAG_SETS = [
    "#travel #wanderlust #explore",
    "#lifestyle #daily #inspo",
    "#photography #photooftheday #art",
    "#fitness #workout #health",
    "#food #foodie #yummy",
    "#fashion #ootd #style",
    "#tech #innovation #future",
    "#mindfulness #peace #calm",
]

EMOJIS = ["✨", "🔥", "💯", "🌟", "📸", "🎯", "💪", "🌿", ""]


# ── Engagement model ──────────────────────────────────────────────────────────

def _base_engagement(media_type: str, followers: int, day: int, hour: int) -> float:
    """Simulate a realistic engagement distribution."""
    base_rate = {
        "reel": 0.045,
        "carousel": 0.035,
        "video": 0.030,
        "photo": 0.022,
    }.get(media_type, 0.025)

    # Day of week effect (weekend boost)
    dow_mult = {0: 0.9, 1: 0.85, 2: 0.95, 3: 1.0, 4: 1.05, 5: 1.2, 6: 1.15}.get(day, 1.0)

    # Hour of day effect (peak: 11am–1pm, 7pm–9pm)
    if 11 <= hour <= 13:
        hour_mult = 1.25
    elif 19 <= hour <= 21:
        hour_mult = 1.20
    elif 8 <= hour <= 10:
        hour_mult = 1.10
    elif 0 <= hour <= 6:
        hour_mult = 0.70
    else:
        hour_mult = 1.0

    engagement = followers * base_rate * dow_mult * hour_mult
    # Add log-normal noise
    noise = np.random.lognormal(mean=0, sigma=0.4)
    return max(engagement * noise, 0)


def generate_synthetic_data(
    n_posts: int = 90,
    n_followers_start: int = 5000,
    seed: int = 42,
) -> ParsedData:
    """Generate synthetic Instagram data as ParsedData."""
    rng = random.Random(seed)
    np.random.seed(seed)

    # Follower growth over time
    follower_counts = np.linspace(n_followers_start, int(n_followers_start * 1.15), n_posts).astype(int)

    posts_rows = []
    interaction_rows = []

    start_date = datetime(2024, 6, 1)

    for i in range(n_posts):
        # Irregular posting cadence (1–4 days between posts)
        gap = rng.randint(1, 4)
        ts = start_date + timedelta(days=i * gap + rng.randint(0, 1))
        ts = ts.replace(hour=rng.choice([9, 10, 11, 12, 13, 18, 19, 20, 21]))

        media_type = rng.choices(MEDIA_TYPES, weights=MEDIA_WEIGHTS)[0]
        topic = rng.choice(TOPICS)
        emoji = rng.choice(EMOJIS)
        day_name = ts.strftime("%A")

        use_hashtags = rng.random() > 0.3
        hashtags = rng.choice(HASHTAG_SETS) if use_hashtags else ""

        caption_tmpl = rng.choice(CAPTION_TEMPLATES)
        caption = caption_tmpl.format(
            topic=topic, emoji=emoji, day=day_name, hashtags=hashtags
        ).strip()

        followers = int(follower_counts[i])
        raw_eng = _base_engagement(media_type, followers, ts.weekday(), ts.hour)
        likes = max(int(raw_eng * rng.uniform(0.7, 0.9)), 0)
        comments = max(int(raw_eng * rng.uniform(0.05, 0.15)), 0)
        saves = max(int(raw_eng * rng.uniform(0.0, 0.05)), 0)

        import re
        tags = re.findall(r"#\w+", caption)

        post_id = f"syn_{i:04d}"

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

        interaction_rows.append({
            "post_id": post_id,
            "likes": float(likes),
            "comments": float(comments),
            "saves": float(saves),
            "shares": 0.0,
            "engagement_total": float(likes + comments + saves),
        })

    posts_df = pd.DataFrame(posts_rows)
    inter_df = pd.DataFrame(interaction_rows)

    # Audience table (daily follower count)
    aud_dates = pd.date_range(start=start_date, periods=n_posts, freq="D")
    aud_df = pd.DataFrame({
        "date": aud_dates,
        "follower_count": follower_counts.astype(float),
    })

    return ParsedData(
        posts=posts_df,
        interactions=inter_df,
        audience=aud_df,
        source_file="synthetic_demo_data",
        parse_warnings=[],
    )


def generate_demo_csv() -> bytes:
    """Generate a downloadable demo CSV for users to inspect."""
    data = generate_synthetic_data()
    merged = data.posts.merge(data.interactions, on="post_id")
    return merged.to_csv(index=False).encode()
