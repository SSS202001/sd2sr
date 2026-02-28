"""
SD2SR+ — Social Data Strategy Report
Streamlit web application entry point.

Flow: Upload / Demo → Ingest → Quality → Insights → Predict → PDF → Download
"""

import io
import sys
import os

# Ensure local packages are importable when running from repo root
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from demo.synthetic_data import generate_synthetic_data, generate_demo_csv
from ingestion.csv_parser import parse_csv_export
from ingestion.html_parser import parse_html_export
from ingestion.quality import run_quality_checks
from insights.engine import run_all_insights
from insights.features import build_feature_df
from predictive.forecaster import train_forecaster
from predictive.classifier import train_classifier
from report.generator import generate_pdf
from utils.logger import IngestionLogger


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SD2SR+ · Social Strategy Report",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title { font-size: 2.4rem; font-weight: 800; color: #1a1a2e; margin-bottom: 0; }
    .sub-title { font-size: 1rem; color: #7f8c8d; margin-top: 0; }
    .metric-card {
        background: #f8f9fa; border-radius: 12px; padding: 1.2rem;
        border-left: 4px solid #0f3460; margin-bottom: 0.5rem;
    }
    .insight-card {
        background: #fff; border: 1px solid #e0e0e0; border-radius: 10px;
        padding: 1rem 1.2rem; margin-bottom: 1rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .confidence-high { color: #2ecc71; font-weight: 700; }
    .confidence-medium { color: #f39c12; font-weight: 700; }
    .confidence-low { color: #e74c3c; font-weight: 700; }
    .stProgress > div > div > div { background-color: #0f3460; }
    div[data-testid="stExpander"] { border: 1px solid #e0e0e0; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 SD2SR+")
    st.markdown("*Social Data Strategy Report*")
    st.divider()

    st.markdown("**🔒 Privacy**")
    st.info("Your data is processed entirely in this session and is never stored or transmitted.")

    st.divider()
    st.markdown("**📁 Upload Your Data**")
    uploaded_file = st.file_uploader(
        "Instagram HTML or CSV export",
        type=["html", "htm", "csv"],
        help="Export your data from Instagram Settings → Your activity → Download your information",
    )

    st.markdown("**or**")
    use_demo = st.button("🎯 Try with Demo Data", use_container_width=True)

    st.divider()
    account_name = st.text_input("Account name (for report)", value="My Account")

    st.divider()
    st.markdown("**⚙️ Options**")
    run_classifier = st.checkbox("Run High-Performer Classifier", value=False)
    st.markdown("""
    <small>
    <b>How to export from Instagram:</b><br>
    Settings → Your activity → Download your information → Select JSON or HTML → Request download
    </small>
    """, unsafe_allow_html=True)


# ── Main content ──────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">📊 SD2SR+</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Social Data Strategy Report — Turn raw exports into executive-ready insights</p>', unsafe_allow_html=True)
st.divider()

# ── State management ──────────────────────────────────────────────────────────
if "parsed_data" not in st.session_state:
    st.session_state.parsed_data = None
if "feature_df" not in st.session_state:
    st.session_state.feature_df = None
if "quality_report" not in st.session_state:
    st.session_state.quality_report = None
if "insights" not in st.session_state:
    st.session_state.insights = []
if "forecast" not in st.session_state:
    st.session_state.forecast = None
if "logger" not in st.session_state:
    st.session_state.logger = IngestionLogger()


# ── Trigger analysis ──────────────────────────────────────────────────────────
trigger = uploaded_file is not None or use_demo

if trigger:
    logger = IngestionLogger()
    st.session_state.logger = logger

    with st.status("⚙️ Processing your data...", expanded=True) as status:

        # ── Step 1: Parse ─────────────────────────────────────────────────────
        st.write("📥 Parsing data file...")
        if use_demo:
            parsed = generate_synthetic_data()
            logger.info("Demo data loaded", {"posts": len(parsed.posts)})
        else:
            content = uploaded_file.read()
            fname = uploaded_file.name.lower()
            if fname.endswith(".csv"):
                parsed = parse_csv_export(content, source_file=uploaded_file.name, logger=logger)
            else:
                parsed = parse_html_export(content, source_file=uploaded_file.name, logger=logger)

        st.session_state.parsed_data = parsed

        if not parsed.is_valid():
            status.update(label="⚠️ Could not parse data", state="error")
            st.error(
                "We couldn't extract posts from your file. "
                "This usually means the file format isn't recognised. "
                "Try a different export or use Demo Data."
            )
            if parsed.parse_warnings:
                with st.expander("Parse warnings"):
                    for w in parsed.parse_warnings:
                        st.text(w)
            st.stop()

        # ── Step 2: Quality Check ─────────────────────────────────────────────
        st.write("🔍 Running data quality checks...")
        quality = run_quality_checks(parsed, logger=logger)
        st.session_state.quality_report = quality

        # ── Step 3: Feature Engineering ───────────────────────────────────────
        st.write("🔧 Engineering features...")
        feature_df = build_feature_df(parsed)
        st.session_state.feature_df = feature_df

        # ── Step 4: Insights ──────────────────────────────────────────────────
        st.write("💡 Generating insights...")
        insights = run_all_insights(feature_df)
        st.session_state.insights = insights

        # ── Step 5: Predictive Models ─────────────────────────────────────────
        st.write("🤖 Training predictive model...")
        forecast = train_forecaster(feature_df)
        st.session_state.forecast = forecast

        status.update(label="✅ Analysis complete!", state="complete")


# ── Display results ───────────────────────────────────────────────────────────
if st.session_state.parsed_data is not None and st.session_state.parsed_data.is_valid():
    quality = st.session_state.quality_report
    insights = st.session_state.insights
    forecast = st.session_state.forecast
    feature_df = st.session_state.feature_df
    parsed = st.session_state.parsed_data

    is_demo = parsed.source_file == "synthetic_demo_data"

    if is_demo:
        st.info("🎯 **Demo Mode** — Showing analysis of synthetic data. Upload your own export to get personal insights.")

    # ── Top metrics ──────────────────────────────────────────────────────────
    st.subheader("📈 At a Glance")
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Total Posts", quality.total_posts)
    with col2:
        st.metric("Days Covered", quality.date_range_days)
    with col3:
        avg_eng = feature_df["engagement_total"].mean() if not feature_df.empty else 0
        st.metric("Avg Engagement", f"{avg_eng:.0f}")
    with col4:
        st.metric("Data Confidence", quality.confidence)
    with col5:
        if forecast:
            st.metric("Next Post Forecast", f"{forecast.next_post_prediction:.0f}")
        else:
            st.metric("Forecast", "Insufficient data")

    st.divider()

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💡 Insights", "📊 Charts", "🔍 Data Quality", "🤖 Predictions", "📄 Download Report"
    ])

    # ════════════════════════════════════════════════════════
    # TAB 1: INSIGHTS
    # ════════════════════════════════════════════════════════
    with tab1:
        if not insights:
            st.warning("Not enough data to generate insights. You need at least 15 posts.")
        else:
            for ins in insights:
                conf_class = f"confidence-{ins.confidence.lower()}"
                with st.container():
                    st.markdown(f"""
                    <div class="insight-card">
                        <b>{ins.title}</b> &nbsp;
                        <span class="{conf_class}">● {ins.confidence} confidence</span>
                        <p style="margin: 0.5rem 0;">{ins.claim}</p>
                        <p style="color: #0f3460; font-style: italic; margin: 0;">
                            → {ins.recommendation}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Show evidence table if available
                    for key, val in ins.evidence.items():
                        if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
                            with st.expander(f"Evidence: {key}"):
                                st.dataframe(pd.DataFrame(val), use_container_width=True)

    # ════════════════════════════════════════════════════════
    # TAB 2: CHARTS
    # ════════════════════════════════════════════════════════
    with tab2:
        if feature_df.empty:
            st.warning("No data to chart.")
        else:
            col_a, col_b = st.columns(2)

            # Chart 1: Engagement over time
            with col_a:
                st.markdown("**Engagement Over Time**")
                fig = px.scatter(
                    feature_df,
                    x="timestamp", y="engagement_total",
                    color="media_type",
                    trendline="lowess",
                    labels={"engagement_total": "Engagement", "timestamp": "Date"},
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=300)
                st.plotly_chart(fig, use_container_width=True)

            # Chart 2: By media type
            with col_b:
                st.markdown("**Engagement by Media Type**")
                by_type = (
                    feature_df.groupby("media_type")["engagement_total"]
                    .median()
                    .reset_index()
                    .sort_values("engagement_total", ascending=False)
                )
                fig2 = px.bar(
                    by_type,
                    x="media_type", y="engagement_total",
                    color="media_type",
                    labels={"media_type": "Type", "engagement_total": "Median Engagement"},
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig2.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=300, showlegend=False)
                st.plotly_chart(fig2, use_container_width=True)

            col_c, col_d = st.columns(2)

            # Chart 3: Day of week heatmap
            with col_c:
                st.markdown("**Engagement by Day of Week**")
                day_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
                by_day = (
                    feature_df.groupby("day_of_week")["engagement_total"]
                    .median()
                    .reset_index()
                )
                by_day["day_name"] = by_day["day_of_week"].map(day_map)
                fig3 = px.bar(
                    by_day, x="day_name", y="engagement_total",
                    labels={"day_name": "Day", "engagement_total": "Median Engagement"},
                    color="engagement_total",
                    color_continuous_scale="Blues",
                )
                fig3.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=300, showlegend=False)
                st.plotly_chart(fig3, use_container_width=True)

            # Chart 4: Rolling engagement trend
            with col_d:
                st.markdown("**Rolling Engagement Trend (7-post window)**")
                fig4 = go.Figure()
                fig4.add_trace(go.Scatter(
                    x=feature_df["timestamp"],
                    y=feature_df["engagement_total"],
                    mode="markers",
                    name="Posts",
                    marker=dict(color="rgba(0,120,200,0.3)", size=5),
                ))
                fig4.add_trace(go.Scatter(
                    x=feature_df["timestamp"],
                    y=feature_df["rolling_7_engagement"],
                    mode="lines",
                    name="7-Post Rolling Avg",
                    line=dict(color="#e94560", width=2),
                ))
                fig4.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=300)
                st.plotly_chart(fig4, use_container_width=True)

            # Chart 5: Hour heatmap
            st.markdown("**Best Hour to Post**")
            by_hour = (
                feature_df.groupby("hour_of_day")["engagement_total"]
                .median()
                .reset_index()
            )
            fig5 = px.bar(
                by_hour, x="hour_of_day", y="engagement_total",
                labels={"hour_of_day": "Hour of Day", "engagement_total": "Median Engagement"},
                color="engagement_total",
                color_continuous_scale="Teal",
            )
            fig5.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=250)
            st.plotly_chart(fig5, use_container_width=True)

    # ════════════════════════════════════════════════════════
    # TAB 3: DATA QUALITY
    # ════════════════════════════════════════════════════════
    with tab3:
        st.subheader("Data Quality Report")
        col1, col2 = st.columns(2)
        with col1:
            qd = quality.to_dict()
            st.dataframe(
                pd.DataFrame(qd.items(), columns=["Metric", "Value"]),
                use_container_width=True,
                hide_index=True,
            )
        with col2:
            # Confidence score gauge
            score = quality.confidence_score
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Data Confidence Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#0f3460"},
                    "steps": [
                        {"range": [0, 45], "color": "#ffcccc"},
                        {"range": [45, 70], "color": "#fff3cc"},
                        {"range": [70, 100], "color": "#ccffcc"},
                    ],
                    "threshold": {
                        "line": {"color": "#e94560", "width": 3},
                        "thickness": 0.75, "value": score,
                    },
                },
            ))
            fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        if quality.confidence_reasons:
            st.subheader("Confidence Factors")
            for r in quality.confidence_reasons:
                st.warning(r)

        if quality.timestamp_gaps:
            st.subheader("Posting Gaps > 30 Days")
            st.dataframe(pd.DataFrame(quality.timestamp_gaps), use_container_width=True)

        if parsed.parse_warnings:
            with st.expander(f"Parse warnings ({len(parsed.parse_warnings)})"):
                for w in parsed.parse_warnings:
                    st.text(w)

    # ════════════════════════════════════════════════════════
    # TAB 4: PREDICTIONS
    # ════════════════════════════════════════════════════════
    with tab4:
        st.subheader("Predictive Outlook")

        if forecast is None:
            st.info(
                "Predictive modelling requires at least 20 posts with engagement data. "
                f"You have {quality.total_posts} posts. "
                "Keep posting and re-run the analysis!"
            )
        else:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Next Post Forecast",
                    f"{forecast.next_post_prediction:.0f}",
                    help="Predicted engagement for your next post based on recent patterns",
                )
            with col2:
                st.metric(
                    "Prediction Range",
                    f"{forecast.prediction_interval_low:.0f} – {forecast.prediction_interval_high:.0f}",
                )
            with col3:
                st.metric(
                    "Confidence",
                    forecast.confidence,
                    delta=f"MAE {forecast.mae:.1f} vs baseline {forecast.baseline_mae:.1f}",
                    delta_color="normal" if forecast.beat_baseline() else "inverse",
                )

            st.markdown(f"**Model:** {forecast.model_name} | **vs Baseline:** {forecast.mae_vs_baseline.upper()}")

            if forecast.feature_importances:
                st.subheader("Top Engagement Drivers")
                imp_df = pd.DataFrame(
                    {"Feature": list(forecast.feature_importances.keys()),
                     "Importance": list(forecast.feature_importances.values())}
                )
                fig_imp = px.bar(
                    imp_df, x="Importance", y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Blues",
                )
                fig_imp.update_layout(height=300, margin=dict(l=0, r=0, t=20, b=0))
                st.plotly_chart(fig_imp, use_container_width=True)

            with st.expander("Model Limitations"):
                for lim in forecast.limitations:
                    st.write(f"• {lim}")

        # Classifier (optional)
        if run_classifier and not feature_df.empty:
            st.subheader("High-Performer Classifier")
            from predictive.classifier import train_classifier
            clf_result = train_classifier(feature_df)
            if clf_result:
                st.metric("ROC-AUC", f"{clf_result.auc_roc:.3f}")
                st.markdown(f"**Confidence:** {clf_result.confidence}")
                if clf_result.top_features:
                    st.write("**Top predictors of high-performing posts:**")
                    for feat in clf_result.top_features:
                        st.write(f"• {feat.replace('_', ' ').title()}")
                with st.expander("Classification Report"):
                    st.code(clf_result.classification_report_str)
            else:
                st.info("Insufficient data for classifier (needs 25+ posts).")

    # ════════════════════════════════════════════════════════
    # TAB 5: DOWNLOAD REPORT
    # ════════════════════════════════════════════════════════
    with tab5:
        st.subheader("Generate & Download PDF Report")
        st.markdown(
            "The PDF includes an executive summary, data quality audit, all insights, "
            "the predictive outlook, a 14-day action plan, and a technical appendix."
        )

        if st.button("📄 Generate PDF Report", type="primary", use_container_width=True):
            with st.spinner("Generating PDF..."):
                try:
                    pdf_bytes = generate_pdf(
                        quality_report=quality,
                        insights=insights,
                        forecast=forecast if (forecast and forecast.confidence != "Low") else None,
                        log_summary=st.session_state.logger.get_summary_text(),
                        account_name=account_name,
                    )

                    st.success("✅ PDF generated successfully!")
                    st.download_button(
                        label="⬇️ Download Report (PDF)",
                        data=pdf_bytes,
                        file_name=f"sd2sr_report_{account_name.replace(' ', '_')}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(f"PDF generation failed: {exc}")
                    st.exception(exc)

        st.divider()
        st.subheader("Download Demo CSV")
        st.markdown("Download the synthetic demo dataset to explore the expected CSV format.")
        demo_csv = generate_demo_csv()
        st.download_button(
            label="⬇️ Download Demo CSV",
            data=demo_csv,
            file_name="sd2sr_demo_data.csv",
            mime="text/csv",
        )


# ── Landing state (no data yet) ────────────────────────────────────────────────
else:
    st.markdown("""
    ### How it works

    1. **Upload** your Instagram data export (HTML or CSV) from the sidebar
    2. **Analyze** — we parse, clean, and validate your data automatically
    3. **Explore** insights about your best content, timing, and trends
    4. **Download** a professional PDF strategy report you can share

    #### Supported file types
    - **Instagram HTML export** (from *Download Your Information*)
    - **CSV exports** from Meta Business Suite / Creator Studio
    - **Generic social media CSVs** with timestamps and engagement columns

    #### No account needed
    No login. No storage. Data stays in your browser session only.

    ---
    👈 **Use the sidebar to upload a file or try the demo data.**
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **📊 What you get**
        - 7 evidence-linked insights
        - Optimal posting time analysis
        - Content type comparison
        - Engagement trend detection
        """)
    with col2:
        st.markdown("""
        **🤖 Predictive features**
        - Next-post engagement forecast
        - Prediction confidence intervals
        - Feature importance rankings
        - Baseline-vs-model comparison
        """)
    with col3:
        st.markdown("""
        **📄 The report includes**
        - Executive summary
        - Data quality audit
        - 14-day action plan
        - Model card + appendix
        """)
