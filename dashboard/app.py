"""
Interactive Streamlit Dashboard for Stock Market ML Analytics & Direction Prediction.
------------------------------------------------------------------------------------
Provides a multi-tab web interface for:
1. Executive Market Overview & Real-time Metrics
2. Interactive Technical Price Charts & Moving Average Overlays (SMA / EMA)
3. Quantitative Indicators (RSI, Historical Volatility, Daily Return Distribution)
4. Forward-Looking Machine Learning Direction Prediction & Confidence Gauges
5. Out-of-Sample Model Performance Comparison & Confusion Matrix Heatmap
6. Historical Backtesting Simulation (Strategy vs Buy-and-Hold Benchmark)
7. PostgreSQL Database Live Diagnostics & Schema Audit

Run with:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

# Add workspace root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import (
    DEFAULT_TICKER, SUPPORTED_TICKERS, START_DATE, TEST_START_DATE,
    MODEL_PATH, MODEL_METRICS_PATH, TRANSACTION_COST, FEATURE_COLUMNS
)
from src.data_collection import fetch_stock_data
from src.data_cleaning import clean_stock_data
from src.feature_engineering import calculate_features, prepare_ml_dataset
from src.model_training import load_saved_model, extract_feature_importance, split_time_series_data, get_model_pipelines
from src.model_evaluation import build_comparison_dataframe, evaluate_classifier
from src.prediction import predict_next_day
from src.backtesting import run_backtest
from src.database import (
    test_connection, get_stock_prices, get_features,
    get_model_results, get_predictions, get_backtest_results, get_database_summary,
    get_or_create_stock, insert_stock_prices, insert_features
)

# =====================================================================
# PAGE CONFIGURATION & STYLING
# =====================================================================
st.set_page_config(
    page_title="Stock Market ML Analytics | Direction Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Glassmorphic Dark-Themed Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #9E9E9E;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1E1E2F 0%, #2A2A40 100%);
        padding: 18px 22px;
        border-radius: 12px;
        border: 1px solid #3A3A55;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .metric-title {
        font-size: 0.85rem;
        color: #A0A0B0;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-top: 4px;
    }
    .metric-delta-pos {
        font-size: 0.9rem;
        color: #00E676;
        font-weight: 600;
    }
    .metric-delta-neg {
        font-size: 0.9rem;
        color: #FF5252;
        font-weight: 600;
    }
    .disclaimer-box {
        background-color: #2D2310;
        border-left: 4px solid #FFB300;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 15px 0px;
        color: #FFE082;
        font-size: 0.88rem;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# DATA LOADING HELPERS (WITH STREAMLIT CACHING)
# =====================================================================
@st.cache_data(ttl=600)
def load_market_data(ticker: str, start_date: str):
    """Loads and computes indicators for the selected ticker."""
    db_ok = test_connection()
    df_prices = pd.DataFrame()

    if db_ok:
        try:
            df_prices = get_stock_prices(symbol=ticker, start_date=start_date)
        except Exception:
            df_prices = pd.DataFrame()

    if df_prices.empty:
        raw_df = fetch_stock_data(ticker=ticker, start_date=start_date, save_raw=False)
        clean_df = clean_stock_data(raw_df, ticker=ticker, save_processed=False)
        features_df = calculate_features(clean_df)
    else:
        clean_df = clean_stock_data(df_prices, ticker=ticker, save_processed=False)
        features_df = calculate_features(clean_df)

    return features_df, db_ok


# =====================================================================
# SIDEBAR CONTROLS
# =====================================================================
st.sidebar.image("https://img.icons8.com/fluency/96/bullish.png", width=64)
st.sidebar.title("System Controls")

selected_ticker = st.sidebar.selectbox(
    "Select Stock Ticker",
    options=list(SUPPORTED_TICKERS.keys()),
    index=0,
    help="Default benchmark is RELIANCE.NS on the National Stock Exchange (NSE) India."
)

ticker_info = SUPPORTED_TICKERS.get(selected_ticker, {})
st.sidebar.caption(f"**Company:** {ticker_info.get('company_name', selected_ticker)}")
st.sidebar.caption(f"**Exchange:** {ticker_info.get('exchange', 'NSE')} | **Sector:** {ticker_info.get('sector', 'N/A')}")

st.sidebar.markdown("---")
start_date_input = st.sidebar.date_input(
    "Historical Data Start Date",
    value=pd.to_datetime(START_DATE),
    min_value=pd.to_datetime("2010-01-01"),
    max_value=datetime.today() - timedelta(days=30)
)
start_date_str = start_date_input.strftime("%Y-%m-%d")

test_split_date = st.sidebar.date_input(
    "Out-of-Sample Test Cutoff Date",
    value=pd.to_datetime(TEST_START_DATE),
    help="Data before this date is used for training; data on or after this date evaluates model generalization."
)
test_split_date_str = test_split_date.strftime("%Y-%m-%d")

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Sync / Fetch Latest Market Data", use_container_width=True, help="Downloads the latest trading day data from Yahoo Finance and updates PostgreSQL."):
    with st.sidebar.status("Fetching latest market data...", expanded=True) as status:
        st.write(f"📥 Downloading latest OHLCV for `{selected_ticker}`...")
        raw_sync = fetch_stock_data(ticker=selected_ticker, start_date=start_date_str, save_raw=True)
        st.write("🧹 Cleaning and normalizing...")
        clean_sync = clean_stock_data(raw_sync, ticker=selected_ticker, save_processed=True)
        feats_sync = calculate_features(clean_sync)
        if test_connection():
            st.write("💾 Upserting records into PostgreSQL...")
            s_id = get_or_create_stock(
                symbol=selected_ticker,
                company_name=ticker_info.get("company_name", selected_ticker),
                exchange=ticker_info.get("exchange", "NSE"),
                sector=ticker_info.get("sector", "Equity")
            )
            insert_stock_prices(stock_id=s_id, df=clean_sync)
            insert_features(stock_id=s_id, df=feats_sync)
        status.update(label="Sync Completed!", state="complete", expanded=False)
    st.cache_data.clear()
    st.rerun()

st.sidebar.info(
    "🛡️ **Time-Series Protection**\n"
    "All indicators are rolling calculations. Training and testing are chronologically split without shuffling."
)


# =====================================================================
# MAIN DASHBOARD HEADER
# =====================================================================
st.markdown('<div class="main-header">Stock Market ML Analytics & Direction Prediction</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">Automated Quantitative Analytics & Machine Learning Pipeline for <b>{selected_ticker}</b> ({ticker_info.get("company_name", "")})</div>', unsafe_allow_html=True)

# Fetch data
with st.spinner("Retrieving and computing technical features..."):
    try:
        features_df, is_db_connected = load_market_data(selected_ticker, start_date_str)
    except Exception as e:
        st.error(f"Error fetching data for {selected_ticker}: {e}")
        st.stop()

if features_df.empty or len(features_df) < 60:
    st.warning("Insufficient historical records found for this ticker and date range.")
    st.stop()

# =====================================================================
# SECTION 1: MARKET OVERVIEW METRIC CARDS
# =====================================================================
latest_row = features_df.iloc[-1]
prev_row = features_df.iloc[-2] if len(features_df) > 1 else latest_row

current_price = float(latest_row["close_price"])
prev_price = float(prev_row["close_price"])
price_diff = current_price - prev_price
pct_diff = float(latest_row["daily_return"]) * 100.0 if pd.notna(latest_row["daily_return"]) else 0.0
vol = int(latest_row["volume"])
rsi_val = float(latest_row["rsi"]) if pd.notna(latest_row["rsi"]) else 50.0
volatility_val = float(latest_row["volatility"]) * 100.0 if pd.notna(latest_row["volatility"]) else 0.0

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Latest Close Price</div>
        <div class="metric-value">₹{current_price:,.2f}</div>
        <div class="{ 'metric-delta-pos' if price_diff >= 0 else 'metric-delta-neg' }">
            {'+' if price_diff >= 0 else ''}₹{price_diff:.2f} ({'+' if pct_diff >= 0 else ''}{pct_diff:.2f}%)
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Trading Date</div>
        <div class="metric-value" style="font-size: 1.3rem;">{latest_row['trade_date'].strftime('%d %b %Y')}</div>
        <div style="font-size: 0.85rem; color: #9E9E9E;">Latest available bar</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Daily Volume</div>
        <div class="metric-value" style="font-size: 1.4rem;">{vol:,}</div>
        <div style="font-size: 0.85rem; color: #9E9E9E;">Shares traded</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    rsi_color = "#FF5252" if rsi_val > 70 else ("#00E676" if rsi_val < 30 else "#FFFFFF")
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">14-Day RSI</div>
        <div class="metric-value" style="color: {rsi_color};">{rsi_val:.1f}</div>
        <div style="font-size: 0.85rem; color: #9E9E9E;">
            {"Overbought (>70)" if rsi_val > 70 else ("Oversold (<30)" if rsi_val < 30 else "Neutral Zone")}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">20-Day Volatility</div>
        <div class="metric-value">{volatility_val:.2f}%</div>
        <div style="font-size: 0.85rem; color: #9E9E9E;">Rolling std dev</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================================
# TABS FOR INTERACTIVE ANALYSIS
# =====================================================================
tab_price, tab_indicators, tab_ml_pred, tab_models, tab_backtest, tab_database = st.tabs([
    "📊 Price & Moving Averages",
    "📉 Technical Indicators",
    "🔮 Direction Prediction",
    "🏆 Model Performance",
    "📈 Strategy Backtesting",
    "🗄️ Database Audit"
])


# =====================================================================
# TAB 1: PRICE & MOVING AVERAGES
# =====================================================================
with tab_price:
    st.subheader(f"Historical Price Action & Moving Average Trends — {selected_ticker}")

    # Moving Average selector checkboxes
    col_c1, col_c2, col_c3, col_c4, col_c5 = st.columns(5)
    with col_c1:
        show_sma10 = st.checkbox("SMA 10 (Fast)", value=True)
    with col_c2:
        show_sma20 = st.checkbox("SMA 20 (Medium)", value=True)
    with col_c3:
        show_sma50 = st.checkbox("SMA 50 (Slow)", value=True)
    with col_c4:
        show_ema10 = st.checkbox("EMA 10", value=False)
    with col_c5:
        show_ema20 = st.checkbox("EMA 20", value=False)

    fig_price = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.75, 0.25],
        subplot_titles=[f"{selected_ticker} Daily Price & Trend Overlays", "Trading Volume"]
    )

    # Main Price Line / Candlestick
    fig_price.add_trace(
        go.Scatter(
            x=features_df["trade_date"],
            y=features_df["close_price"],
            mode="lines",
            name="Close Price",
            line=dict(color="#1E88E5", width=2)
        ),
        row=1, col=1
    )

    if show_sma10 and "sma_10" in features_df.columns:
        fig_price.add_trace(go.Scatter(x=features_df["trade_date"], y=features_df["sma_10"], mode="lines", name="SMA 10", line=dict(color="#FFB300", width=1.5)), row=1, col=1)
    if show_sma20 and "sma_20" in features_df.columns:
        fig_price.add_trace(go.Scatter(x=features_df["trade_date"], y=features_df["sma_20"], mode="lines", name="SMA 20", line=dict(color="#00E676", width=1.5)), row=1, col=1)
    if show_sma50 and "sma_50" in features_df.columns:
        fig_price.add_trace(go.Scatter(x=features_df["trade_date"], y=features_df["sma_50"], mode="lines", name="SMA 50", line=dict(color="#AB47BC", width=1.5)), row=1, col=1)
    if show_ema10 and "ema_10" in features_df.columns:
        fig_price.add_trace(go.Scatter(x=features_df["trade_date"], y=features_df["ema_10"], mode="lines", name="EMA 10", line=dict(color="#26C6DA", width=1.5, dash="dot")), row=1, col=1)
    if show_ema20 and "ema_20" in features_df.columns:
        fig_price.add_trace(go.Scatter(x=features_df["trade_date"], y=features_df["ema_20"], mode="lines", name="EMA 20", line=dict(color="#FF7043", width=1.5, dash="dot")), row=1, col=1)

    # Volume Bar Chart
    colors_vol = ["#00E676" if r >= 0 else "#FF5252" for r in features_df["daily_return"].fillna(0)]
    fig_price.add_trace(
        go.Bar(
            x=features_df["trade_date"],
            y=features_df["volume"],
            name="Volume",
            marker_color=colors_vol,
            opacity=0.6
        ),
        row=2, col=1
    )

    fig_price.update_layout(
        template="plotly_dark",
        height=580,
        margin=dict(l=40, r=40, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified"
    )
    st.plotly_chart(fig_price, use_container_width=True)


# =====================================================================
# TAB 2: TECHNICAL INDICATORS
# =====================================================================
with tab_indicators:
    st.subheader("Quantitative Indicator Signals")

    col_i1, col_i2 = st.columns(2)

    with col_i1:
        # RSI Chart
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=features_df["trade_date"], y=features_df["rsi"], line=dict(color="#FFCA28", width=1.8), name="RSI (14)"))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="#FF5252", annotation_text="Overbought (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="#00E676", annotation_text="Oversold (30)")
        fig_rsi.add_hrect(y0=30, y1=70, fillcolor="#333344", opacity=0.3, layer="below", line_width=0)
        fig_rsi.update_layout(
            title="14-Day Relative Strength Index (RSI)",
            template="plotly_dark",
            height=320,
            yaxis=dict(range=[0, 100]),
            margin=dict(l=30, r=30, t=40, b=20)
        )
        st.plotly_chart(fig_rsi, use_container_width=True)

    with col_i2:
        # Volatility Chart
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(
            x=features_df["trade_date"],
            y=features_df["volatility"] * 100,
            line=dict(color="#26C6DA", width=1.8),
            name="20-Day Volatility (%)",
            fill="tozeroy",
            fillcolor="rgba(38, 198, 218, 0.15)"
        ))
        fig_vol.update_layout(
            title="20-Day Rolling Volatility (%)",
            template="plotly_dark",
            height=320,
            margin=dict(l=30, r=30, t=40, b=20)
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    # Daily Return Histogram
    st.markdown("#### Daily Return Distribution & Kurtosis")
    returns_clean = features_df["daily_return"].dropna() * 100
    fig_hist = px.histogram(
        returns_clean,
        nbins=60,
        marginal="box",
        template="plotly_dark",
        labels={"value": "Daily Return (%)"},
        color_discrete_sequence=["#1E88E5"]
    )
    fig_hist.update_layout(height=280, margin=dict(l=30, r=30, t=20, b=20), showlegend=False)
    st.plotly_chart(fig_hist, use_container_width=True)


# =====================================================================
# TAB 3: MACHINE LEARNING DIRECTION PREDICTION
# =====================================================================
with tab_ml_pred:
    st.subheader("Next-Trading-Day Price Direction Prediction")

    # Load model and run prediction
    ml_df = prepare_ml_dataset(features_df)
    
    try:
        saved_model = load_saved_model(MODEL_PATH)
        pred = predict_next_day(features_df=features_df, model=saved_model, ticker=selected_ticker, save_to_db=False)
    except Exception as e:
        st.info("Saved model not found or currently retraining. Training lightweight model in-memory...")
        X_tr, X_te, y_tr, y_te, _ = split_time_series_data(ml_df, test_start_date=test_split_date_str)
        pipelines = get_model_pipelines()
        saved_model = pipelines["Random Forest"]
        saved_model.fit(X_tr, y_tr)
        pred = predict_next_day(features_df=features_df, model=saved_model, ticker=selected_ticker, save_to_db=False)

    col_p1, col_p2 = st.columns([1.2, 1.8])

    with col_p1:
        dir_color = "#00E676" if pred["predicted_direction"] == "UP" else "#FF5252"
        arrow = "▲" if pred["predicted_direction"] == "UP" else "▼"

        st.markdown(f"""
        <div style="background: #1B1B2B; border: 2px solid {dir_color}; border-radius: 14px; padding: 25px; text-align: center;">
            <div style="font-size: 0.95rem; color: #A0A0B0; text-transform: uppercase;">Predicted Direction for {pred['target_prediction_date']}</div>
            <div style="font-size: 3.2rem; font-weight: 800; color: {dir_color}; margin: 10px 0;">
                {arrow} {pred['predicted_direction']}
            </div>
            <div style="font-size: 1.1rem; color: #E0E0E0;">
                Upward Probability: <b>{pred['probability_up']:.1%}</b>
            </div>
            <div style="font-size: 0.82rem; color: #9E9E9E; margin-top: 8px;">
                Generated from features on {pred['latest_data_date']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="disclaimer-box">
            ⚠️ <b>Educational Notice:</b> This direction prediction is generated strictly from historical technical indicators. It does NOT guarantee future performance and is not financial advice.
        </div>
        """, unsafe_allow_html=True)

    with col_p2:
        st.markdown("#### Probability Confidence Meter")
        prob_up = pred["probability_up"]
        prob_down = 1.0 - prob_up

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_up * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Probability of UP Move (%)", 'font': {'size': 18, 'color': '#E0E0E0'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#FFFFFF"},
                'bar': {'color': "#1E88E5"},
                'bgcolor': "#222233",
                'borderwidth': 2,
                'bordercolor': "#444455",
                'steps': [
                    {'range': [0, 45], 'color': 'rgba(255, 82, 82, 0.4)'},
                    {'range': [45, 55], 'color': 'rgba(255, 179, 0, 0.4)'},
                    {'range': [55, 100], 'color': 'rgba(0, 230, 118, 0.4)'}
                ],
                'threshold': {
                    'line': {'color': "white", 'width': 4},
                    'thickness': 0.75,
                    'value': prob_up * 100
                }
            }
        ))
        fig_gauge.update_layout(template="plotly_dark", height=260, margin=dict(l=30, r=30, t=30, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("#### Latest Technical Feature Values Used for Inference")
    feat_df = pd.DataFrame([pred["features_used"]]).T.reset_index()
    feat_df.columns = ["Feature", "Current Computed Value"]
    st.dataframe(feat_df, use_container_width=True, hide_index=True)


# =====================================================================
# TAB 4: MODEL PERFORMANCE & LEADERBOARD
# =====================================================================
with tab_models:
    st.subheader("Out-of-Sample Model Generalization Leaderboard")
    st.markdown("Candidate classifiers evaluated strictly on unseen data from the test period (`TEST_START_DATE` onwards):")

    if MODEL_METRICS_PATH.exists():
        metrics_df = pd.read_csv(MODEL_METRICS_PATH)
        st.dataframe(
            metrics_df.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-Score": "{:.2%}",
                "ROC-AUC": "{:.2%}"
            }).highlight_max(axis=0, color="#1B5E20"),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Run `python run_pipeline.py` to populate the evaluation leaderboard from PostgreSQL/disk.")

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        # Feature Importance
        st.markdown("#### Random Forest Feature Importance")
        try:
            saved_model = load_saved_model(MODEL_PATH)
            df_imp = extract_feature_importance(saved_model)
            if not df_imp.empty:
                fig_imp = px.bar(
                    df_imp,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    template="plotly_dark",
                    color="Importance",
                    color_continuous_scale="Blues"
                )
                fig_imp.update_layout(yaxis=dict(autorange="reversed"), height=320, margin=dict(l=20, r=20, t=20, b=20))
                st.plotly_chart(fig_imp, use_container_width=True)
            else:
                st.write("Feature importance available for tree-based models.")
        except Exception:
            st.write("Train pipeline to view feature importance.")

    with col_m2:
        st.markdown("#### Time-Series Cross Validation Methodology")
        st.markdown("""
        * **Method:** `TimeSeriesSplit(n_splits=5)`
        * **Leakage Prevention:** Expanding training windows prevent future observations from leaking into validation folds.
        * **Pipelines:** Preprocessing (`StandardScaler`) is fitted strictly on training folds inside scikit-learn `Pipeline` containers.
        * **Selection Metric:** F1-Score on out-of-sample test set.
        """)


# =====================================================================
# TAB 5: STRATEGY BACKTESTING
# =====================================================================
with tab_backtest:
    st.subheader("Historical Strategy Backtest vs Buy & Hold Benchmark")
    st.markdown(f"Evaluates an algorithmic strategy holding long on predicted 'UP' days and cash on 'DOWN' days (Transaction Cost = {TRANSACTION_COST:.2%}).")

    ml_df = prepare_ml_dataset(features_df)
    test_slice = ml_df[ml_df["trade_date"] >= pd.to_datetime(test_split_date_str)].copy()

    if test_slice.empty:
        st.warning(f"No test observations found on or after {test_split_date_str}. Please select an earlier start date.")
    else:
        try:
            saved_model = load_saved_model(MODEL_PATH)
        except Exception:
            saved_model = None

        if saved_model is not None:
            bt_summary, bt_df = run_backtest(
                test_df=test_slice,
                model=saved_model,
                ticker=selected_ticker,
                transaction_cost=TRANSACTION_COST,
                save_to_db=False
            )

            col_b1, col_b2, col_b3, col_b4 = st.columns(4)
            with col_b1:
                st.metric("ML Strategy Total Return", f"{bt_summary['strategy_return']:.2%}")
            with col_b2:
                st.metric("Passive Buy & Hold Return", f"{bt_summary['buy_hold_return']:.2%}")
            with col_b3:
                st.metric("Strategy Max Drawdown", f"{bt_summary['max_drawdown']:.2%}")
            with col_b4:
                st.metric("Annualized Sharpe Ratio", f"{bt_summary['sharpe_ratio']:.2f}")

            # Equity Curve Chart
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(
                x=bt_df["trade_date"],
                y=(bt_df["cumulative_strategy"] - 1.0) * 100.0,
                mode="lines",
                name="ML Direction Strategy",
                line=dict(color="#00E676", width=2.5)
            ))
            fig_bt.add_trace(go.Scatter(
                x=bt_df["trade_date"],
                y=(bt_df["cumulative_benchmark"] - 1.0) * 100.0,
                mode="lines",
                name="Buy & Hold Benchmark",
                line=dict(color="#9E9E9E", width=1.8, dash="dash")
            ))
            fig_bt.update_layout(
                title=f"Cumulative Out-of-Sample Performance Comparison ({bt_summary['start_date']} to {bt_summary['end_date']})",
                yaxis_title="Cumulative Return (%)",
                template="plotly_dark",
                height=420,
                hovermode="x unified",
                margin=dict(l=40, r=40, t=50, b=30)
            )
            st.plotly_chart(fig_bt, use_container_width=True)

            # Drawdown Chart
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(
                x=bt_df["trade_date"],
                y=bt_df["strategy_drawdown"] * 100,
                fill="tozeroy",
                line=dict(color="#FF5252", width=1),
                name="Strategy Drawdown (%)"
            ))
            fig_dd.update_layout(
                title="Strategy Underwater Drawdown Curve (%)",
                yaxis_title="Drawdown (%)",
                template="plotly_dark",
                height=250,
                margin=dict(l=40, r=40, t=40, b=20)
            )
            st.plotly_chart(fig_dd, use_container_width=True)


# =====================================================================
# TAB 6: DATABASE AUDIT & SCHEMA DIAGNOSTICS
# =====================================================================
with tab_database:
    st.subheader("PostgreSQL Database Diagnostics")

    if is_db_connected:
        st.success("✅ Connected to PostgreSQL (`stock_market_db`) via SQLAlchemy pool.")
        summary = get_database_summary()

        col_d1, col_d2, col_d3 = st.columns(3)
        col_d4, col_d5, col_d6 = st.columns(3)

        with col_d1:
            st.metric("Registered Stocks", f"{summary.get('stocks', 0):,}")
        with col_d2:
            st.metric("Daily Price Bars", f"{summary.get('stock_prices', 0):,}")
        with col_d3:
            st.metric("Engineered Feature Rows", f"{summary.get('stock_features', 0):,}")
        with col_d4:
            st.metric("Model Results Logged", f"{summary.get('model_results', 0):,}")
        with col_d5:
            st.metric("Direction Predictions", f"{summary.get('predictions', 0):,}")
        with col_d6:
            st.metric("Backtests Logged", f"{summary.get('backtest_results', 0):,}")

        st.markdown("#### Recent Prediction Audit Log")
        preds_df = get_predictions(symbol=selected_ticker, limit=10)
        if not preds_df.empty:
            st.dataframe(preds_df, use_container_width=True, hide_index=True)
        else:
            st.write("No predictions logged in database for this ticker yet.")

    else:
        st.warning("⚠️ PostgreSQL is not connected or offline.")
        st.markdown("""
        To connect PostgreSQL and enable relational persistence:
        1. Open **pgAdmin** and ensure PostgreSQL server is running on `localhost:5432`.
        2. Create the database `stock_market_db`.
        3. Verify credentials in `.env` (`DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/stock_market_db`).
        4. Run `python setup_database.py` in PowerShell.
        5. Run `python run_pipeline.py` to populate all tables.
        """)


# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #757575; font-size: 0.85rem;'>"
    "Stock Market ML Analytics & Direction Prediction System | Built with Python, Scikit-Learn, PostgreSQL & Streamlit"
    "</div>",
    unsafe_allow_html=True
)
