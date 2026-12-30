
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb

st.set_page_config(page_title="MAGIC-N50 | Market Intelligence", page_icon="📈", layout="wide")

TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "BAJFINANCE.NS",
    "HCLTECH.NS", "SUNPHARMA.NS", "TITAN.NS", "ULTRACEMCO.NS", "WIPRO.NS",
    "NESTLEIND.NS", "ONGC.NS", "NTPC.NS", "POWERGRID.NS", "M&M.NS",
    "TATAMOTORS.NS", "TATASTEEL.NS", "ADANIENT.NS", "JSWSTEEL.NS", "COALINDIA.NS"
]
COMPANY_MAP = {
    "RELIANCE.NS":"Reliance Industries", "TCS.NS":"Tata Consultancy Services",
    "HDFCBANK.NS":"HDFC Bank", "INFY.NS":"Infosys", "ICICIBANK.NS":"ICICI Bank",
    "HINDUNILVR.NS":"Hindustan Unilever", "SBIN.NS":"State Bank of India",
    "BHARTIARTL.NS":"Bharti Airtel", "ITC.NS":"ITC Limited",
    "KOTAKBANK.NS":"Kotak Mahindra Bank", "LT.NS":"Larsen & Toubro",
    "AXISBANK.NS":"Axis Bank", "ASIANPAINT.NS":"Asian Paints",
    "MARUTI.NS":"Maruti Suzuki", "BAJFINANCE.NS":"Bajaj Finance",
    "HCLTECH.NS":"HCL Technologies", "SUNPHARMA.NS":"Sun Pharma",
    "TITAN.NS":"Titan Company", "ULTRACEMCO.NS":"UltraTech Cement",
    "WIPRO.NS":"Wipro", "NESTLEIND.NS":"Nestle India", "ONGC.NS":"ONGC",
    "NTPC.NS":"NTPC", "POWERGRID.NS":"Power Grid",
    "M&M.NS":"Mahindra & Mahindra", "TATAMOTORS.NS":"Tata Motors",
    "TATASTEEL.NS":"Tata Steel", "ADANIENT.NS":"Adani Enterprises",
    "JSWSTEEL.NS":"JSW Steel", "COALINDIA.NS":"Coal India"
}
MACRO_TICKERS = {
    "USDINR":"USDINR=X", "CRUDE":"CL=F", "GOLD":"GC=F",
    "INDIA_VIX":"^INDIAVIX", "SP500":"^GSPC"
}
TECH_PREFIXES = ("ret_", "sma_", "ma_ratio", "rsi", "volatility", "vol_ratio", "macd")
MACRO_FEATURES = ["USDINR", "CRUDE", "GOLD", "INDIA_VIX", "SP500"]

st.markdown("""
<style>
.main {background:#f5f7fb}
.block-container {padding-top:1.5rem; max-width:1500px}
.hero {padding:1.35rem 1.6rem;border-radius:18px;background:linear-gradient(120deg,#10243a,#174b68);color:white;margin-bottom:1rem}
.hero h1 {color:white;margin:0;font-size:2rem}.hero p {color:#d7e7f2;margin:.35rem 0 0}
[data-testid="stMetric"] {background:white;padding:14px;border:1px solid #e7ebf1;border-radius:12px}
</style>
<div class="hero"><h1>MAGIC-N50</h1><p>Multimodal Indian equity intelligence · technicals · macroeconomics · FinBERT news · leakage-audited evaluation</p></div>
""", unsafe_allow_html=True)

@st.cache_data(ttl=3600, show_spinner=False)
def download_history(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    data = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=False, threads=False)
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        # yfinance may return (field, ticker) or (ticker, field)
        if symbol in data.columns.get_level_values(-1):
            data = data.xs(symbol, axis=1, level=-1)
        elif symbol in data.columns.get_level_values(0):
            data = data.xs(symbol, axis=1, level=0)
        else:
            data.columns = data.columns.get_level_values(0)
    data.index = pd.to_datetime(data.index).tz_localize(None)
    return data

@st.cache_data(ttl=3600, show_spinner=False)
def load_market_data(selected: Tuple[str, ...], start: datetime, end: datetime):
    prices = {}
    errors = []
    for symbol in selected:
        try:
            df = download_history(symbol, start, end)
            if not df.empty and len(df) > 200 and "Close" in df:
                prices[symbol] = df
            else:
                errors.append(f"{symbol}: insufficient/empty price history")
        except Exception as exc:
            errors.append(f"{symbol}: {exc}")
    nifty = download_history("^NSEI", start, end)
    macro_frames = {}
    for name, symbol in MACRO_TICKERS.items():
        try:
            df = download_history(symbol, start, end)
            if not df.empty and "Close" in df:
                macro_frames[name] = pd.to_numeric(df["Close"], errors="coerce").rename(name)
            else:
                errors.append(f"{name}: no data returned")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    macro = pd.concat(macro_frames.values(), axis=1).sort_index().ffill() if macro_frames else pd.DataFrame()
    if not macro.empty:
        if {"CRUDE","USDINR"}.issubset(macro.columns):
            macro["CRUDE_INR_BARREL"] = macro["CRUDE"] * macro["USDINR"]
        if {"GOLD","USDINR"}.issubset(macro.columns):
            macro["GOLD_INR_OUNCE"] = macro["GOLD"] * macro["USDINR"]
        macro.index.name = "date"
    return prices, nifty, macro, errors

@st.cache_resource(show_spinner="Loading FinBERT sentiment model (first run may take a few minutes)...")
def get_sentiment_pipeline():
    from transformers import pipeline
    return pipeline("sentiment-analysis", model="ProsusAI/finbert", truncation=True, max_length=512)

@st.cache_data(ttl=1800, show_spinner=False)
def get_news(ticker: str, company: str, max_results: int):
    from easynews import EasyNews
    client = EasyNews(language="en", country="IN", max_results=max_results)
    model = get_sentiment_pipeline()
    rows = []
    for article in client.search(f"{company} NSE stock"):
        published = pd.to_datetime(article.get("published", ""), utc=True, errors="coerce")
        title = str(article.get("title", "")).strip()
        if pd.isna(published) or not title:
            continue
        try:
            result = model(title)[0]
            rows.append({
                "published": published, "title": title,
                "source": article.get("source", "Unknown"),
                "link": article.get("link", ""),
                "sentiment_label": result["label"].lower(),
                "sentiment_score": float(result["score"])
            })
        except Exception:
            continue
    return pd.DataFrame(rows)

def close_series(df: pd.DataFrame, field: str) -> pd.Series:
    value = df[field]
    if isinstance(value, pd.DataFrame):
        value = value.iloc[:, 0]
    return pd.to_numeric(value, errors="coerce")

def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """All predictors lagged one day; target is next-day direction."""
    close, volume = close_series(df, "Close"), close_series(df, "Volume")
    feat = pd.DataFrame(index=df.index)
    feat["ret_1d"] = close.pct_change(1).shift(1)
    feat["ret_5d"] = close.pct_change(5).shift(1)
    feat["ret_20d"] = close.pct_change(20).shift(1)
    feat["sma_10"] = close.rolling(10).mean().shift(1)
    feat["sma_50"] = close.rolling(50).mean().shift(1)
    feat["ma_ratio"] = feat["sma_10"] / feat["sma_50"]
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    feat["rsi"] = (100 - 100 / (1 + gain / (loss + 1e-10))).shift(1)
    feat["volatility_20d"] = close.pct_change().rolling(20).std().shift(1)
    feat["vol_ratio"] = (volume / volume.rolling(20).mean()).shift(1)
    ema12, ema26 = close.ewm(span=12).mean(), close.ewm(span=26).mean()
    feat["macd"] = (ema12 - ema26).shift(1)
    feat["macd_signal"] = feat["macd"].ewm(span=9).mean()
    feat["target"] = (close.pct_change().shift(-1) > 0).astype(int)
    return feat

def aggregate_news_daily(news_df: pd.DataFrame) -> pd.DataFrame:
    if news_df.empty:
        return pd.DataFrame()
    frame = news_df.copy()
    frame["date"] = pd.to_datetime(frame["published"], utc=True).dt.tz_convert(None).dt.normalize()
    daily = frame.groupby("date").agg(
        news_sent_mean=("sentiment_score", "mean"),
        news_count=("sentiment_score", "count"),
        news_pos_ratio=("sentiment_label", lambda x: (x == "positive").mean())
    )
    daily.index = pd.to_datetime(daily.index)
    return daily

def build_ticker_features(price_df, macro_df, news_df):
    feat = compute_technical_features(price_df)
    if not macro_df.empty:
        feat = feat.join(macro_df.shift(1), how="left")
    if not news_df.empty:
        feat = feat.join(aggregate_news_daily(news_df).shift(1), how="left")
    else:
        feat["news_sent_mean"] = np.nan
        feat["news_count"] = 0
        feat["news_pos_ratio"] = np.nan
    # Keep rows with available model features; retain 0/1 target only.
    feat = feat.replace([np.inf, -np.inf], np.nan).dropna()
    return feat

def walk_forward_splits(n: int, train_size=10, test_size=3, step=None, embargo=1):
    """Chronological expanding-window splits with a gap (embargo) before test."""
    step = test_size if step is None else step
    start_test = train_size + embargo
    while start_test < n:
        train_end = start_test - embargo
        train_idx = np.arange(max(0, train_end - train_size), train_end)
        test_idx = np.arange(start_test, min(start_test + test_size, n))
        if len(train_idx) and len(test_idx):
            yield train_idx, test_idx
        start_test += step

def purge_overlap(train_idx, test_idx):
    # Samples are one-day-ahead labels; embargoed chronological windows do not overlap.
    if len(test_idx) == 0:
        return np.asarray(train_idx, dtype=int)
    return np.asarray([i for i in train_idx if i + 1 < test_idx[0]], dtype=int)

def walk_forward_evaluate(feat_df, model_fn, feature_cols, train_size=10, test_size=3, embargo=1, min_train_size=8):
    results, preds, truth = [], [], []
    X, y = feat_df[feature_cols], feat_df["target"]
    for train_idx, test_idx in walk_forward_splits(len(feat_df), train_size, test_size, embargo=embargo):
        train_idx = purge_overlap(train_idx, test_idx)
        if len(train_idx) < min_train_size or y.iloc[train_idx].nunique() < 2:
            continue
        model = model_fn()
        try:
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = model.predict(X.iloc[test_idx])
            results.append({"fold":len(results), "n_train":len(train_idx), "n_test":len(test_idx),
                            "accuracy":accuracy_score(y.iloc[test_idx], pred)})
            preds.extend(pred); truth.extend(y.iloc[test_idx].values)
        except Exception:
            continue
    return pd.DataFrame(results), np.asarray(preds), np.asarray(truth)

class ConfidenceFusionGate:
    """Confidence-aware late fusion weighted by validation accuracy."""
    def __init__(self, alpha=1.0, beta=2.0):
        self.alpha, self.beta, self.modality_val_acc_ = alpha, beta, {}
    def fit_gate(self, names, val_preds, y_val):
        for name in names:
            self.modality_val_acc_[name] = accuracy_score(y_val, val_preds[name])
        return self
    def combine(self, names, proba_dict):
        weights = []
        for name in names:
            confidence = proba_dict[name].max(axis=1)
            accuracy = self.modality_val_acc_.get(name, .5)
            weights.append(np.exp(self.alpha * confidence + self.beta * accuracy))
        matrix = np.vstack(weights).T
        matrix /= matrix.sum(axis=1, keepdims=True)
        return sum(matrix[:, i:i+1] * proba_dict[name] for i, name in enumerate(names))

def run_magic_n50(feat_df, feature_cols, train_size=10, test_size=3, embargo=1):
    X, y = feat_df[feature_cols], feat_df["target"]
    tech = [c for c in feature_cols if c.startswith(TECH_PREFIXES)]
    sent = [c for c in feature_cols if c.startswith("news_")]
    macro = [c for c in feature_cols if c in MACRO_FEATURES]
    groups = {"tech":tech, "sent":sent, "macro":macro}
    # Do not silently substitute unrelated features for absent modalities.
    if not tech or not sent or not macro:
        return pd.DataFrame(), "MAGIC-N50 needs technical, news-sentiment and macro features. One or more modalities are unavailable."
    output = []
    for train_idx, test_idx in walk_forward_splits(len(feat_df), train_size, test_size, embargo=embargo):
        train_idx = purge_overlap(train_idx, test_idx)
        if len(train_idx) < 8:
            continue
        cut = max(1, int(len(train_idx) * .8))
        tr, va = train_idx[:cut], train_idx[cut:]
        if not len(tr) or not len(va) or y.iloc[tr].nunique() < 2 or y.iloc[va].nunique() < 2:
            continue
        models = {
            "tech":Pipeline([("scaler",StandardScaler()),("clf",RandomForestClassifier(n_estimators=100,max_depth=4,random_state=42))]),
            "sent":Pipeline([("scaler",StandardScaler()),("clf",LogisticRegression(C=1.0,max_iter=1000))]),
            "macro":Pipeline([("scaler",StandardScaler()),("clf",LogisticRegression(C=.5,max_iter=1000))])
        }
        try:
            for name, cols in groups.items():
                models[name].fit(X.iloc[tr][cols], y.iloc[tr])
            names = list(groups)
            val_preds = {n:models[n].predict(X.iloc[va][groups[n]]) for n in names}
            gate = ConfidenceFusionGate().fit_gate(names, val_preds, y.iloc[va])
            probabilities = {}
            for name in names:
                raw = models[name].predict_proba(X.iloc[test_idx][groups[name]])
                classes = list(models[name].named_steps["clf"].classes_)
                aligned = np.zeros((len(test_idx), 2))
                for j, cls in enumerate(classes):
                    aligned[:, int(cls)] = raw[:, j]
                probabilities[name] = aligned
            pred = gate.combine(names, probabilities).argmax(axis=1)
            output.append({"fold":len(output),"magic_n50_acc":accuracy_score(y.iloc[test_idx],pred)})
        except Exception:
            continue
    return pd.DataFrame(output), None

def make_model(name):
    if name == "LogisticRegression":
        return Pipeline([("scaler",StandardScaler()),("clf",LogisticRegression(max_iter=1000))])
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=200,max_depth=8,random_state=42)
    if name == "XGBoost":
        return xgb.XGBClassifier(n_estimators=200,max_depth=5,learning_rate=.05,
                                 eval_metric="logloss",random_state=42,n_jobs=2)
    return Pipeline([("scaler",StandardScaler()),("clf",MLPClassifier(hidden_layer_sizes=(64,32),max_iter=500,random_state=42))])

def section(title, subtitle=None):
    st.markdown(f"## {title}")
    if subtitle: st.caption(subtitle)

with st.sidebar:
    st.markdown("## ⚙️ Analysis controls")
    selected = st.multiselect("NIFTY 50 constituents", TICKERS, default=TICKERS[:15])
    lookback = st.slider("Historical window (days)", 365, 1500, 900, 30)
    news_limit = st.slider("Maximum news articles per company", 5, 50, 30, 5)
    run_news = st.checkbox("Fetch Google News + FinBERT sentiment", value=True)
    run_models = st.checkbox("Run walk-forward model evaluation", value=True)
    run_shap = st.checkbox("Enable SHAP explanations (slower)", value=False)
    st.caption("Market/news values are retrieved live when the analysis runs. External feeds may be delayed or unavailable.")
    run = st.button("🚀 Run analysis", type="primary", use_container_width=True)

if "analysis" not in st.session_state:
    st.session_state.analysis = None
if run:
    if not selected:
        st.error("Select at least one ticker.")
    else:
        end = datetime.now()
        start = end - timedelta(days=lookback)
        with st.spinner("Downloading Yahoo Finance prices and macro indicators..."):
            prices, nifty, macro, errors = load_market_data(tuple(selected), start, end)
        news = {}
        if run_news and prices:
            progress = st.progress(0, text="Fetching news and running FinBERT...")
            for i, ticker in enumerate(prices):
                try:
                    news[ticker] = get_news(ticker, COMPANY_MAP.get(ticker,ticker), news_limit)
                except Exception as exc:
                    errors.append(f"{ticker} news: {exc}")
                progress.progress((i+1)/len(prices), text=f"News: {ticker}")
            progress.empty()
        features = {}
        for ticker, price in prices.items():
            try:
                features[ticker] = build_ticker_features(price, macro, news.get(ticker,pd.DataFrame()))
            except Exception as exc:
                errors.append(f"{ticker} features: {exc}")
        primary = next((t for t in prices if t in features and not features[t].empty), None)
        st.session_state.analysis = dict(prices=prices,nifty=nifty,macro=macro,news=news,
                                         features=features,primary=primary,errors=errors,
                                         run_models=run_models,run_shap=run_shap)
        st.session_state.pop("evaluation",None)
        st.session_state.pop("magic",None)

data = st.session_state.analysis
if data is None:
    st.info("Choose the market universe and options in the sidebar, then select **Run analysis**. The dashboard retains the notebook's real Yahoo Finance, Google News RSS and FinBERT workflow.")
    st.markdown("### Included notebook workflow")
    st.markdown("- NIFTY 50 constituent prices and NIFTY 50 index history\n- USD/INR, crude oil, gold, India VIX and S&P 500 macro indicators\n- Estimated INR crude-per-barrel and gold-per-troy-ounce calculations\n- Google News RSS articles with publication timestamps and ProsusAI/FinBERT sentiment\n- Strictly lagged technical features and next-day direction target\n- Purged/embargoed walk-forward evaluation, MAGIC-N50 confidence-weighted fusion and four baselines\n- Nine exploratory charts, SHAP global/local explanations, timestamped news and macro tables")
    st.stop()

prices, nifty, macro = data["prices"], data["nifty"], data["macro"]
news, features, primary = data["news"], data["features"], data["primary"]
if data["errors"]:
    with st.expander(f"Data retrieval notes ({len(data['errors'])})"):
        for item in data["errors"]: st.warning(item)

if not prices:
    st.error("No selected constituent returned sufficient Yahoo Finance history. Check connectivity, symbol availability or expand the date range.")
    st.stop()
if primary is None:
    st.error("No feature table could be constructed. News sentiment or macro inputs may be unavailable; review the retrieval notes.")
    st.stop()

ticker = st.selectbox("Active company", list(prices.keys()), index=list(prices.keys()).index(primary) if primary in prices else 0)
price = prices[ticker]
feat_df = features.get(ticker,pd.DataFrame())
ticker_news = news.get(ticker,pd.DataFrame())
if feat_df.empty:
    st.error(f"Not enough complete feature rows for {ticker}. Choose another company or a longer history.")
    st.stop()

section("Market overview", "Live Yahoo Finance history · NIFTY 50 constituents")
latest_close = close_series(price,"Close").dropna()
c1,c2,c3,c4 = st.columns(4)
c1.metric("Latest close", f"₹{latest_close.iloc[-1]:,.2f}" if len(latest_close) else "—")
c2.metric("Price history", f"{len(price):,} sessions")
c3.metric("Feature rows", f"{len(feat_df):,}")
c4.metric("News articles", f"{len(ticker_news):,}")
tab_market, tab_macro, tab_news, tab_models, tab_explain = st.tabs(["📈 Equity & charts","🌐 Macro indicators","📰 News sentiment","🧠 Model evaluation","🔍 Explainability"])

with tab_market:
    section(f"{ticker} · Close price history")
    chart = go.Figure(go.Scatter(x=latest_close.index,y=latest_close.values,mode="lines",name="Close"))
    chart.update_layout(height=380,margin=dict(l=10,r=10,t=25,b=10),yaxis_title="Price")
    st.plotly_chart(chart,use_container_width=True)
    section("Nine notebook visualizations")
    cols = st.columns(2)
    if not nifty.empty and "Close" in nifty:
        s=close_series(nifty,"Close").dropna()
        cols[0].plotly_chart(px.line(x=s.index,y=s.values,labels={"x":"Date","y":"Price"},title="1. NIFTY 50 Index Close Price"),use_container_width=True)
    if "INDIA_VIX" in macro:
        cols[1].plotly_chart(px.line(macro,x=macro.index,y="INDIA_VIX",title="2. India VIX (Market Volatility)"),use_container_width=True)
    if "USDINR" in macro:
        cols[0].plotly_chart(px.line(macro,x=macro.index,y="USDINR",title="3. USD to INR Exchange Rate"),use_container_width=True)
    if ticker_news.empty:
        cols[1].info("No news sentiment available for this ticker.")
    else:
        cols[1].plotly_chart(px.histogram(ticker_news,x="sentiment_score",nbins=30,title="4. FinBERT Sentiment Distribution"),use_container_width=True)
    st.caption("Model comparison and MAGIC-N50 fold charts are shown in the Model evaluation tab.")
    if len(feat_df.columns)>1:
        corr_cols=[c for c in feat_df.columns if c!="target"][:12]
        st.plotly_chart(px.imshow(feat_df[corr_cols].corr(),text_auto=".2f",aspect="auto",title="7. Feature Correlation Matrix"),use_container_width=True)
    if "news_sent_mean" in feat_df:
        valid=feat_df[["news_sent_mean","ret_1d"]].dropna()
        st.plotly_chart(px.scatter(valid,x="news_sent_mean",y="ret_1d",title="8. Sentiment Score vs Previous-Day Return"),use_container_width=True)
    counts=feat_df["target"].value_counts().reindex([0,1],fill_value=0)
    st.plotly_chart(px.bar(x=["Down (0)","Up (1)"],y=counts.values,title="9. Target Class Distribution",labels={"x":"Direction","y":"Frequency (days)"}),use_container_width=True)
    st.download_button("Download feature table (CSV)",feat_df.to_csv().encode("utf-8"),file_name=f"{ticker.replace('.','_')}_features.csv",mime="text/csv")

with tab_macro:
    section("Global and Indian macro indicators","Yahoo Finance source series, forward-filled to daily index as in the notebook.")
    if macro.empty:
        st.warning("Macro data was unavailable.")
    else:
        for col in ["USDINR","INDIA_VIX","SP500","CRUDE_INR_BARREL","GOLD_INR_OUNCE"]:
            if col in macro:
                st.plotly_chart(px.line(macro,x=macro.index,y=col,title=col.replace("_"," ")),use_container_width=True)
        latest=macro.dropna(how="all").tail(1)
        if not latest.empty:
            st.markdown("**Latest macro indicator values**")
            st.dataframe(latest.T.rename(columns={latest.index[0]:"Latest value"}),use_container_width=True)
            if {"CRUDE_INR_BARREL","GOLD_INR_OUNCE"}.issubset(macro.columns):
                st.caption(f"Estimated crude: ₹{macro['CRUDE_INR_BARREL'].dropna().iloc[-1]:,.2f}/barrel · Gold: ₹{macro['GOLD_INR_OUNCE'].dropna().iloc[-1]:,.2f}/troy ounce (approx. ₹{macro['GOLD_INR_OUNCE'].dropna().iloc[-1]/31.1035*10:,.2f}/10 grams).")

with tab_news:
    section(f"Real news with timestamps · {ticker}","Google News RSS via easynews; sentiment generated by ProsusAI/finbert.")
    if ticker_news.empty:
        st.info("No news articles were returned for this company. Confirm that news fetching was enabled and rerun.")
    else:
        display=ticker_news[["published","source","title","sentiment_label","sentiment_score","link"]].sort_values("published",ascending=False)
        st.dataframe(display,use_container_width=True,hide_index=True,
                     column_config={"link":st.column_config.LinkColumn("Article link")})
        st.download_button("Download news (CSV)",display.to_csv(index=False).encode(),file_name=f"{ticker.replace('.','_')}_news.csv",mime="text/csv")
    st.markdown("**News coverage across selected companies**")
    summary=pd.DataFrame([{"Ticker":k,"Articles":len(v)} for k,v in news.items()])
    if not summary.empty: st.dataframe(summary,use_container_width=True,hide_index=True)

with tab_models:
    section("Leakage-audited walk-forward evaluation","Chronological training/test windows, one-session embargo and purging of overlapping next-day labels.")
    feature_cols=[c for c in feat_df.columns if c!="target"]
    st.caption(f"Features ({len(feature_cols)}): {', '.join(feature_cols)}")
    if run_models:
        if st.button("Run / refresh model evaluation",key="eval_btn"):
            with st.spinner("Training baseline models and MAGIC-N50..."):
                baseline={}
                for name in ["LogisticRegression","RandomForest","XGBoost","MLP"]:
                    res,_,_=walk_forward_evaluate(feat_df,lambda n=name:make_model(n),feature_cols,
                                                  train_size=10,test_size=3,embargo=1,min_train_size=8)
                    if not res.empty: baseline[name]=res["accuracy"].mean()
                magic,magic_note=run_magic_n50(feat_df,feature_cols,train_size=10,test_size=3,embargo=1)
                st.session_state.evaluation=baseline
                st.session_state.magic=magic
                st.session_state.magic_note=magic_note
        baseline=st.session_state.get("evaluation")
        magic=st.session_state.get("magic")
        if baseline is None:
            st.info("Select **Run / refresh model evaluation** to train the notebook's four baselines and MAGIC-N50.")
        else:
            if magic is not None and not magic.empty: baseline["MAGIC-N50"]=magic["magic_n50_acc"].mean()
            if baseline:
                scores=pd.DataFrame({"Model":list(baseline),"Mean accuracy":list(baseline.values())})
                st.plotly_chart(px.bar(scores,x="Mean accuracy",y="Model",orientation="h",range_x=[0,1],title="5. Walk-Forward Model Comparison"),use_container_width=True)
                st.dataframe(scores,use_container_width=True,hide_index=True)
            else: st.warning("No baseline folds could be evaluated. More complete rows and both target classes are required.")
            if magic is not None and not magic.empty:
                st.plotly_chart(px.line(magic,x="fold",y="magic_n50_acc",markers=True,title="6. MAGIC-N50 Fold-wise Accuracy"),use_container_width=True)
                st.metric("MAGIC-N50 mean accuracy",f"{magic['magic_n50_acc'].mean():.3f}")
            elif st.session_state.get("magic_note"):
                st.warning(st.session_state.magic_note)
            elif magic is not None: st.warning("No valid MAGIC-N50 folds. The validation split must contain both target classes in each modality.")
    else:
        st.info("Model evaluation was disabled in the sidebar. Rerun with the option enabled to evaluate models.")

with tab_explain:
    section("SHAP · Global and local explanations","Explanations are fit on the complete feature table, matching the notebook's explanation-only step; these are not out-of-sample estimates.")
    if not data["run_shap"]:
        st.info("Enable SHAP explanations in the sidebar and rerun analysis.")
    elif st.button("Generate SHAP explanations",type="primary"):
        try:
            import shap
            X=feat_df[feature_cols]; y=feat_df["target"]
            if y.nunique()<2: st.warning("SHAP model requires both target classes.")
            else:
                with st.spinner("Fitting XGBoost and calculating SHAP values..."):
                    model=xgb.XGBClassifier(n_estimators=200,max_depth=5,learning_rate=.05,eval_metric="logloss",random_state=42,n_jobs=2)
                    model.fit(X,y)
                    explainer=shap.TreeExplainer(model)
                    values=explainer.shap_values(X)
                    if isinstance(values,list): values=values[-1]
                    importance=np.abs(np.asarray(values)).mean(axis=0)
                    imp=pd.DataFrame({"Feature":feature_cols,"Mean |SHAP|":importance}).sort_values("Mean |SHAP|",ascending=False).head(15)
                    st.plotly_chart(px.bar(imp,x="Mean |SHAP|",y="Feature",orientation="h",title="SHAP Feature Importance (Global)"),use_container_width=True)
                    sample=0
                    local=pd.DataFrame({"Feature":feature_cols,"SHAP value":np.asarray(values)[sample],"Feature value":X.iloc[sample].values})
                    local["Magnitude"]=local["SHAP value"].abs()
                    st.dataframe(local.sort_values("Magnitude",ascending=False).drop(columns="Magnitude"),use_container_width=True,hide_index=True)
        except Exception as exc:
            st.error(f"SHAP could not be generated: {exc}")
    st.caption("SHAP and model evaluation can be computationally intensive; install all requirements before use.")

with st.expander("Data, methodology and interpretation notes"):
    st.markdown("""
- **Price universe:** the original 30 NIFTY 50 symbols are retained; the initial default is the notebook's first 15 constituents. The notebook uses about 900 calendar days and retains tickers with more than 200 observations.
- **Macro series:** USDINR=X, CL=F, GC=F, ^INDIAVIX and ^GSPC. Crude and gold INR values are the notebook's simple global-price × USD/INR estimates, not domestic exchange quotes.
- **News:** EasyNews Google News RSS search terms retain the original company-name + “NSE stock” pattern. FinBERT sentiment is computed from article titles.
- **Features:** technical predictors are lagged by one day; macro and daily news aggregates are shifted by one day; target is next-day positive/negative direction.
- **Evaluation:** walk-forward windows use train_size=10, test_size=3 and embargo=1, matching the notebook's MAGIC-N50/baseline calls. A local chronological split/purge implementation replaces the notebook's external `wfvkit` helper to make the application self-contained.
- **Caution:** model accuracy on small or changing samples is not a guarantee of future performance and is not investment advice.
""")
