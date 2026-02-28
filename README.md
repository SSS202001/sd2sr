# SD2SR+ — Social Data Strategy Report

> **Turn raw Instagram exports into executive-ready PDF strategy reports with predictive insights.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## What is SD2SR+?

SD2SR+ is a self-service analytics web app that ingests Instagram HTML/CSV exports and generates:

1. **An executive-ready PDF strategy report** — covering what happened, what's changing, and what to do next
2. **A predictive layer** — near-term engagement forecasting with transparent evaluation

Most social analytics tools stop at charts. SD2SR+ delivers:
- ✅ Decision-grade interpretation
- ✅ Evidence-linked insights (each finding backed by data)
- ✅ Predictive signals with guardrails (no black-box claims)
- ✅ Full data quality audit

---

## Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/sd2sr.git
cd sd2sr
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. Click **Try with Demo Data** to see it in action.

---

## Project Architecture

```
sd2sr/
├── app.py                        # Streamlit web application
│
├── ingestion/
│   ├── html_parser.py            # Instagram HTML export parser (BeautifulSoup)
│   ├── csv_parser.py             # CSV export parser (auto-detects column names)
│   ├── schema.py                 # Canonical schema: posts, interactions, audience
│   └── quality.py                # Data quality checks + QualityReport
│
├── insights/
│   ├── features.py               # Feature engineering pipeline
│   ├── engine.py                 # 7 insight functions → InsightObjects
│   └── insight_objects.py        # InsightObject dataclass
│
├── predictive/
│   ├── forecaster.py             # Ridge/GBM engagement forecaster
│   └── classifier.py             # Logistic Regression high-performer classifier
│
├── report/
│   └── generator.py              # Multi-page PDF generator (ReportLab)
│
├── demo/
│   └── synthetic_data.py         # Realistic fake data for public demo
│
└── utils/
    └── logger.py                 # Structured ingestion logger
```

---

## How the Pipeline Works

```
Upload (HTML/CSV)
      ↓
Ingestion (html_parser.py / csv_parser.py)
  → Canonical schema: posts | interactions | audience DataFrames
      ↓
Quality Checks (quality.py)
  → Missingness, duplicates, outliers, confidence score
      ↓
Feature Engineering (features.py)
  → Rolling averages, cadence gaps, media type dummies, time features
      ↓
Insight Engine (engine.py)
  → 7 InsightObjects: media type, cadence, timing, captions, trends, hashtags, weekend
      ↓
Predictive Model (forecaster.py)
  → Ridge/GBM with rolling time-split validation, prediction intervals
      ↓
PDF Generator (report/generator.py)
  → 7-section report: Cover → Exec Summary → Quality → Signals → Drivers → Forecast → Plan → Appendix
      ↓
Download
```

---

## Output: PDF Report Sections

| # | Section | Contents |
|---|---|---|
| 1 | Executive Summary | Top 5 findings in plain English |
| 2 | Data Quality & Coverage | Audit table, confidence score, gap detection |
| 3 | Audience & Engagement Signals | Trend direction, stability, cadence |
| 4 | Content Performance Drivers | By media type, day, caption length, hashtags |
| 5 | Predictive Outlook | Forecast, prediction interval, model card |
| 6 | 14-Day Action Plan | 3–6 measurable actions from insights |
| 7 | Appendix | Metric definitions, ingestion log, model card |

---

## Insight Engine

Each insight is a structured **InsightObject**:

```python
InsightObject(
    title="Best-Performing Content Type",
    claim="Reel posts achieve 320 median engagement — 68% above Photo posts.",
    evidence={"by_media_type": [...], "uplift_pct": 68.0},
    recommendation="Shift content mix to 60% Reels for 2 weeks; monitor weekly.",
    confidence="High",
    section="Content Performance",
)
```

The 7 insight functions:
1. `best_media_type_insight` — which content type drives engagement
2. `posting_cadence_insight` — consistency score, cadence effects
3. `best_time_to_post_insight` — optimal day and hour
4. `caption_length_insight` — short vs long caption performance
5. `engagement_trend_insight` — upward/downward/stable trend detection
6. `hashtag_impact_insight` — hashtag lift (Mann-Whitney U test)
7. `weekend_vs_weekday_insight` — weekend vs weekday comparison

---

## Predictive Model

**Primary track:** Engagement Forecasting

- **Features:** day-of-week (sin/cos), hour (sin/cos), media type dummies, rolling 7-post engagement, cadence gap, caption length, hashtag count
- **Models tried:** Ridge Regression, Gradient Boosting (best selected automatically)
- **Validation:** Rolling time-based train/test split (train on past, test on future — no data leakage)
- **Evaluation:** MAE vs rolling-mean baseline

The model ships only if it beats the rolling-mean baseline. Every prediction comes with:
- A 90% prediction interval (residual-based)
- A plain-English confidence rating (High / Medium / Low)
- A model card with limitations

---

## Privacy

- No data is stored beyond the browser session
- No authentication required
- Demo mode uses 100% synthetic data
- All processing happens server-side in the Streamlit session

---

## Deploying to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → set `app.py` as the entry point
4. Click Deploy

---

## Resume Bullets (Ready to Use)

```
• Built and deployed a public-facing analytics product that transforms raw social
  media HTML/CSV exports into executive-ready PDF strategy reports using Python,
  Pandas, BeautifulSoup, and ReportLab.

• Designed a robust ingestion and normalization pipeline with schema-driven parsing,
  data quality checks, and deterministic logging to ensure reproducible outputs.

• Developed an explainable insight engine that converts engagement and content signals
  into evidence-linked recommendations with statistically-grounded confidence ratings.

• Implemented and evaluated predictive models (scikit-learn Ridge/GBM) to forecast
  near-term engagement using time-aware rolling validation and baseline comparisons.

• Productized the end-to-end workflow in a Streamlit web app with demo mode,
  privacy-first handling (no persistent storage), and employer-ready documentation.
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Data processing | Pandas, NumPy |
| HTML parsing | BeautifulSoup4, lxml |
| ML models | scikit-learn |
| Statistics | SciPy |
| PDF generation | ReportLab |
| Charts | Plotly |
| Python | 3.10+ |

---

## License

MIT — free to use, modify, and share.
