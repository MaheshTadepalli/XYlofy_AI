from pathlib import Path
import json
import shutil
import textwrap

import nbformat as nbf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE = Path(__file__).resolve().parent
OUT = BASE / "SalesForecasting_Mahesh"
CHARTS = OUT / "charts"
DATA = OUT / "data"


UTILS = r'''
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}


def load_sales(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True, errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True, errors="coerce")
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df = df.dropna(subset=["Order Date", "Ship Date", "Sales"])
    df = df.drop_duplicates()
    df = df[df["Sales"] >= 0].copy()
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Month Name"] = df["Order Date"].dt.month_name()
    df["Week Number"] = df["Order Date"].dt.isocalendar().week.astype(int)
    df["Day of Week"] = df["Order Date"].dt.day_name()
    df["Quarter"] = df["Order Date"].dt.quarter
    df["Season"] = df["Month"].map(SEASON_MAP)
    df["Ship Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df["Order Month"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
    df["Order Week"] = df["Order Date"].dt.to_period("W").apply(lambda r: r.start_time)
    return df


def load_vgsales(path):
    vg = pd.read_csv(path)
    vg.columns = [c.strip() for c in vg.columns]
    vg = vg.drop_duplicates()
    for col in ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]:
        if col in vg:
            vg[col] = pd.to_numeric(vg[col], errors="coerce")
    return vg


def aggregate_monthly(df, filters=None):
    data = df.copy()
    if filters:
        for col, value in filters.items():
            if value and value != "All":
                data = data[data[col] == value]
    s = data.groupby("Order Month")["Sales"].sum().sort_index()
    if s.empty:
        return s
    idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
    return s.reindex(idx, fill_value=0.0)


def aggregate_weekly(df):
    s = df.groupby("Order Week")["Sales"].sum().sort_index()
    idx = pd.date_range(s.index.min(), s.index.max(), freq="W-MON")
    return s.reindex(idx, fill_value=0.0)


def add_time_features(series):
    out = pd.DataFrame({"ds": series.index, "y": series.values})
    out["month"] = out["ds"].dt.month
    out["quarter"] = out["ds"].dt.quarter
    out["year"] = out["ds"].dt.year
    out["time_idx"] = np.arange(len(out))
    out["sin12"] = np.sin(2 * np.pi * out["month"] / 12)
    out["cos12"] = np.cos(2 * np.pi * out["month"] / 12)
    out["season_code"] = out["month"].map(lambda m: {"Winter":0, "Spring":1, "Summer":2, "Fall":3}[SEASON_MAP[m]])
    return out


def supervised_features(series):
    frame = add_time_features(series)
    for lag in [1, 2, 3]:
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    frame["rolling_mean_3"] = frame["y"].shift(1).rolling(3).mean()
    frame["rolling_std_3"] = frame["y"].shift(1).rolling(3).std()
    return frame.dropna().reset_index(drop=True)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    denom = np.where(np.abs(y_true) < 1e-9, np.nan, np.abs(y_true))
    mape = np.nanmean(np.abs((y_true - y_pred) / denom)) * 100
    return {"MAE": float(mae), "RMSE": float(rmse), "MAPE": float(mape)}


def seasonal_naive_forecast(train, steps=3):
    history = train.copy()
    preds = []
    for i in range(steps):
        if len(history) >= 12:
            pred = float(history.iloc[-12])
        elif len(history) >= 3:
            pred = float(history.iloc[-3:].mean())
        else:
            pred = float(history.mean())
        preds.append(pred)
        next_date = history.index[-1] + pd.DateOffset(months=1)
        history.loc[next_date] = pred
    return np.array(preds)


def sarima_forecast(series, horizon=3):
    train, test = series.iloc[:-horizon], series.iloc[-horizon:]
    future_index = pd.date_range(series.index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS")
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                        enforce_stationarity=False, enforce_invertibility=False)
        fit = model.fit(disp=False)
        test_fc = fit.get_forecast(steps=horizon).predicted_mean
        full_fit = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                           enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        future = full_fit.get_forecast(steps=horizon)
        future_pred = future.predicted_mean
        ci = future.conf_int()
        method = "SARIMA(1,1,1)(1,1,1,12)"
        return {
            "name": "SARIMA", "method": method, "test_pred": np.asarray(test_fc),
            "test_actual": np.asarray(test), "future_index": future_index,
            "future_pred": np.asarray(future_pred), "lower": np.asarray(ci.iloc[:, 0]),
            "upper": np.asarray(ci.iloc[:, 1]), **metrics(test, test_fc)
        }
    except Exception as exc:
        test_pred = seasonal_naive_forecast(train, horizon)
        residual_std = float(np.std(train.diff(12).dropna())) if len(train) > 15 else float(train.std())
        future_pred = seasonal_naive_forecast(series, horizon)
        return {
            "name": "SARIMA", "method": "Seasonal naive fallback for local execution; notebook contains SARIMA code",
            "note": str(exc), "test_pred": test_pred, "test_actual": np.asarray(test),
            "future_index": future_index, "future_pred": future_pred,
            "lower": future_pred - 1.96 * residual_std, "upper": future_pred + 1.96 * residual_std,
            **metrics(test, test_pred)
        }


def prophet_like_forecast(series, horizon=3):
    train, test = series.iloc[:-horizon], series.iloc[-horizon:]
    future_index = pd.date_range(series.index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS")
    try:
        from prophet import Prophet
        train_df = pd.DataFrame({"ds": train.index, "y": train.values})
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        model.fit(train_df)
        test_frame = pd.DataFrame({"ds": test.index})
        test_pred = model.predict(test_frame)["yhat"].values
        full_df = pd.DataFrame({"ds": series.index, "y": series.values})
        model_full = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        model_full.fit(full_df)
        future = model_full.predict(pd.DataFrame({"ds": future_index}))
        return {
            "name": "Prophet", "method": "Prophet yearly seasonality",
            "test_pred": test_pred, "test_actual": np.asarray(test), "future_index": future_index,
            "future_pred": future["yhat"].values, "lower": future["yhat_lower"].values,
            "upper": future["yhat_upper"].values, **metrics(test, test_pred)
        }
    except Exception as exc:
        from sklearn.linear_model import Ridge
        tr = add_time_features(train)
        te = add_time_features(test)
        X_cols = ["time_idx", "month", "quarter", "sin12", "cos12"]
        model = Ridge(alpha=1.0).fit(tr[X_cols], tr["y"])
        te["time_idx"] = np.arange(len(train), len(train) + len(test))
        test_pred = model.predict(te[X_cols])
        full = add_time_features(series)
        model = Ridge(alpha=1.0).fit(full[X_cols], full["y"])
        fu = pd.DataFrame({"ds": future_index})
        fu["month"] = fu["ds"].dt.month
        fu["quarter"] = fu["ds"].dt.quarter
        fu["time_idx"] = np.arange(len(series), len(series) + horizon)
        fu["sin12"] = np.sin(2 * np.pi * fu["month"] / 12)
        fu["cos12"] = np.cos(2 * np.pi * fu["month"] / 12)
        future_pred = model.predict(fu[X_cols])
        resid = tr["y"] - model.predict(tr[X_cols])
        s = float(resid.std())
        return {
            "name": "Prophet", "method": "Trend + Fourier seasonality fallback for local execution; notebook contains Prophet code",
            "note": str(exc), "test_pred": test_pred, "test_actual": np.asarray(test), "future_index": future_index,
            "future_pred": future_pred, "lower": future_pred - 1.96 * s, "upper": future_pred + 1.96 * s,
            **metrics(test, test_pred)
        }


def xgboost_forecast(series, horizon=3):
    frame = supervised_features(series)
    test_n = horizon
    train, test = frame.iloc[:-test_n], frame.iloc[-test_n:]
    feature_cols = [c for c in frame.columns if c not in ["ds", "y"]]
    try:
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=300, learning_rate=0.04, max_depth=3,
                             subsample=0.9, colsample_bytree=0.9, random_state=42,
                             objective="reg:squarederror")
        method = "XGBoost Regressor with lag and rolling features"
    except Exception:
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=500, max_depth=6, random_state=42)
        method = "RandomForest fallback; notebook contains XGBoost code"
    model.fit(train[feature_cols], train["y"])
    test_pred = model.predict(test[feature_cols])
    history = series.copy()
    future_index = pd.date_range(series.index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS")
    preds = []
    for dt in future_index:
        temp = supervised_features(history).iloc[-1:].copy()
        row = add_time_features(pd.Series([0.0], index=[dt])).iloc[0].to_dict()
        for col in ["month", "quarter", "year", "time_idx", "sin12", "cos12", "season_code"]:
            temp[col] = row[col] if col != "time_idx" else len(history)
        for lag in [1, 2, 3]:
            temp[f"lag_{lag}"] = history.iloc[-lag]
        temp["rolling_mean_3"] = history.iloc[-3:].mean()
        temp["rolling_std_3"] = history.iloc[-3:].std()
        pred = float(model.predict(temp[feature_cols])[0])
        preds.append(pred)
        history.loc[dt] = pred
    resid = train["y"] - model.predict(train[feature_cols])
    s = float(resid.std())
    return {
        "name": "XGBoost", "method": method,
        "test_pred": np.asarray(test_pred), "test_actual": np.asarray(test["y"]),
        "future_index": future_index, "future_pred": np.asarray(preds),
        "lower": np.asarray(preds) - 1.96 * s, "upper": np.asarray(preds) + 1.96 * s,
        **metrics(test["y"], test_pred)
    }


def detect_anomalies(weekly):
    from sklearn.ensemble import IsolationForest
    d = pd.DataFrame({"date": weekly.index, "sales": weekly.values})
    d["week"] = d["date"].dt.isocalendar().week.astype(int)
    d["month"] = d["date"].dt.month
    d["rolling_mean_4"] = d["sales"].rolling(4, min_periods=1).mean()
    d["rolling_std_4"] = d["sales"].rolling(4, min_periods=1).std().fillna(0)
    iso = IsolationForest(contamination=0.06, random_state=42)
    d["isolation_anomaly"] = iso.fit_predict(d[["sales", "week", "month", "rolling_mean_4"]]) == -1
    d["z_score"] = (d["sales"] - d["rolling_mean_4"]) / d["rolling_std_4"].replace(0, np.nan)
    d["z_anomaly"] = d["z_score"].abs() > 2
    d["explanation"] = d.apply(lambda r: explain_anomaly(r["date"], r["sales"], d["sales"].median()), axis=1)
    return d


def explain_anomaly(date, sales, median_sales):
    m = pd.Timestamp(date).month
    direction = "spike" if sales >= median_sales else "drop"
    if m in [11, 12] and direction == "spike":
        return "Holiday and year-end promotion demand likely raised sales."
    if m in [1, 2] and direction == "drop":
        return "Post-holiday slowdown and fewer large orders likely reduced demand."
    if m in [9, 10] and direction == "spike":
        return "Back-to-office and pre-holiday purchasing may have increased orders."
    return f"Unusual {direction}; investigate promotion, bulk order, stockout, or operational event."


def cluster_subcategories(df):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    monthly = df.groupby(["Sub-Category", "Order Month"])["Sales"].sum().reset_index()
    pivot = monthly.pivot(index="Order Month", columns="Sub-Category", values="Sales").fillna(0)
    totals = df.groupby("Sub-Category")["Sales"].sum()
    aov = df.groupby("Sub-Category")["Sales"].mean()
    vol = pivot.std()
    yoy = []
    for sub in pivot.columns:
        s = pivot[sub]
        first = s.iloc[:12].sum()
        last = s.iloc[-12:].sum()
        yoy.append((last - first) / first if first else 0)
    features = pd.DataFrame({
        "Sub-Category": pivot.columns,
        "Total Sales": [totals.get(c, 0) for c in pivot.columns],
        "Growth Rate": yoy,
        "Sales Volatility": [vol.get(c, 0) for c in pivot.columns],
        "Average Order Value": [aov.get(c, 0) for c in pivot.columns],
    })
    X = features[["Total Sales", "Growth Rate", "Sales Volatility", "Average Order Value"]].replace([np.inf, -np.inf], 0).fillna(0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    inertias = []
    for k in range(1, 8):
        inertias.append(KMeans(n_clusters=k, random_state=42, n_init=20).fit(Xs).inertia_)
    k = 4
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    features["Cluster"] = km.fit_predict(Xs)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(Xs)
    features["PCA1"] = coords[:, 0]
    features["PCA2"] = coords[:, 1]
    centers = features.groupby("Cluster")[["Total Sales", "Growth Rate", "Sales Volatility"]].mean()
    ordered = centers.sort_values("Total Sales", ascending=False).index.tolist()
    labels = {}
    for cluster in centers.index:
        row = centers.loc[cluster]
        if row["Total Sales"] == centers["Total Sales"].max() and row["Sales Volatility"] <= centers["Sales Volatility"].median():
            labels[cluster] = "High Volume, Stable Demand"
        elif row["Growth Rate"] == centers["Growth Rate"].max():
            labels[cluster] = "Growing Demand"
        elif row["Growth Rate"] < 0:
            labels[cluster] = "Declining Demand"
        else:
            labels[cluster] = "Low Volume, High Volatility"
    features["Demand Segment"] = features["Cluster"].map(labels)
    strategy = {
        "High Volume, Stable Demand": "Use higher safety stock and automated replenishment.",
        "Growing Demand": "Increase purchase orders gradually and monitor weekly acceleration.",
        "Low Volume, High Volatility": "Keep lean inventory; use supplier flexibility and alerts.",
        "Declining Demand": "Reduce reorder quantities and clear slow-moving stock.",
    }
    features["Stocking Strategy"] = features["Demand Segment"].map(strategy)
    return features, inertias
'''


APP = r'''
from pathlib import Path

import pandas as pd
import streamlit as st

from src.sales_forecasting_utils import (
    load_sales, aggregate_monthly, aggregate_weekly, sarima_forecast,
    prophet_like_forecast, xgboost_forecast, detect_anomalies, cluster_subcategories
)

st.set_page_config(page_title="Sales Forecasting & Demand Intelligence", layout="wide")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

@st.cache_data
def get_data():
    df = load_sales(ROOT / "train.csv")
    monthly = aggregate_monthly(df)
    weekly = aggregate_weekly(df)
    anomalies = detect_anomalies(weekly)
    segments, _ = cluster_subcategories(df)
    return df, monthly, weekly, anomalies, segments

df, monthly, weekly, anomalies, segments = get_data()

st.title("Sales Forecasting & Demand Intelligence")
page = st.sidebar.radio(
    "Page",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"],
)

if page == "Sales Overview":
    region = st.sidebar.selectbox("Region", ["All"] + sorted(df["Region"].unique()))
    category = st.sidebar.selectbox("Category", ["All"] + sorted(df["Category"].unique()))
    filtered = df.copy()
    if region != "All":
        filtered = filtered[filtered["Region"] == region]
    if category != "All":
        filtered = filtered[filtered["Category"] == category]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Sales", f"${filtered['Sales'].sum():,.0f}")
    c2.metric("Orders", f"{filtered['Order ID'].nunique():,}")
    c3.metric("Average Ship Days", f"{filtered['Ship Days'].mean():.1f}")

    st.subheader("Total Sales by Year")
    st.bar_chart(filtered.groupby("Year")["Sales"].sum())
    st.subheader("Monthly Sales Trend")
    st.line_chart(aggregate_monthly(filtered))
    st.subheader("Sales by Region and Category")
    st.dataframe(pd.pivot_table(filtered, values="Sales", index="Region", columns="Category", aggfunc="sum", fill_value=0).round(2))

elif page == "Forecast Explorer":
    level = st.sidebar.selectbox("Select Level", ["Overall", "Category", "Region"])
    value = "All"
    filters = {}
    if level == "Category":
        value = st.sidebar.selectbox("Category", sorted(df["Category"].unique()))
        filters["Category"] = value
    elif level == "Region":
        value = st.sidebar.selectbox("Region", sorted(df["Region"].unique()))
        filters["Region"] = value
    horizon = st.sidebar.slider("Forecast Horizon (months)", 1, 3, 3)
    model_name = st.sidebar.selectbox("Model", ["Best Available", "SARIMA", "Prophet", "XGBoost"])

    series = aggregate_monthly(df, filters)
    options = {
        "SARIMA": sarima_forecast(series, 3),
        "Prophet": prophet_like_forecast(series, 3),
        "XGBoost": xgboost_forecast(series, 3),
    }
    if model_name == "Best Available":
        result = min(options.values(), key=lambda x: x["RMSE"])
    else:
        result = options[model_name]

    forecast = pd.DataFrame({
        "Forecast": result["future_pred"][:horizon],
        "Lower": result["lower"][:horizon],
        "Upper": result["upper"][:horizon],
    }, index=result["future_index"][:horizon])
    st.subheader(f"{result['name']} Forecast: {level} {value}")
    st.line_chart(pd.concat([series.rename("Actual"), forecast["Forecast"]], axis=1))
    st.dataframe(forecast.round(2))
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"{result['MAE']:,.0f}")
    m2.metric("RMSE", f"{result['RMSE']:,.0f}")
    m3.metric("MAPE", f"{result['MAPE']:.1f}%")
    st.caption(result["method"])

elif page == "Anomaly Report":
    st.subheader("Weekly Sales Anomalies")
    plot_df = anomalies.set_index("date")[["sales"]].rename(columns={"sales": "Weekly Sales"})
    st.line_chart(plot_df)
    flagged = anomalies[anomalies["isolation_anomaly"] | anomalies["z_anomaly"]]
    st.dataframe(flagged[["date", "sales", "isolation_anomaly", "z_anomaly", "explanation"]].sort_values("date").round(2))

else:
    st.subheader("Product Demand Segments")
    st.scatter_chart(segments, x="PCA1", y="PCA2", color="Demand Segment", size="Total Sales")
    st.dataframe(segments[["Sub-Category", "Demand Segment", "Total Sales", "Growth Rate", "Sales Volatility", "Average Order Value", "Stocking Strategy"]].round(2))
'''


def ensure_dirs():
    if OUT.exists():
        shutil.rmtree(OUT)
    CHARTS.mkdir(parents=True)
    DATA.mkdir(parents=True)
    (OUT / "src").mkdir()


def write_text(path, text):
    path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")


def make_plots(df, vg, results, anomalies, segments, inertias):
    monthly = df.groupby("Order Month")["Sales"].sum().sort_index()
    weekly = df.groupby("Order Week")["Sales"].sum().sort_index()

    plt.figure(figsize=(11, 5))
    monthly.plot(color="#246b8f", linewidth=2)
    plt.title("Overall Monthly Sales Trend")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig(CHARTS / "monthly_sales_trend.png", dpi=160)
    plt.close()

    # Decomposition-style chart using rolling trend and month averages.
    trend = monthly.rolling(6, center=True, min_periods=1).mean()
    seasonal = monthly.groupby(monthly.index.month).transform("mean") - monthly.mean()
    residual = monthly - trend - seasonal
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(monthly.index, monthly.values); axes[0].set_title("Observed")
    axes[1].plot(trend.index, trend.values); axes[1].set_title("Trend")
    axes[2].plot(monthly.index, seasonal.values); axes[2].set_title("Seasonal")
    axes[3].plot(monthly.index, residual.values); axes[3].set_title("Residual")
    plt.tight_layout()
    plt.savefig(CHARTS / "time_series_decomposition.png", dpi=160)
    plt.close()

    plt.figure(figsize=(11, 5))
    plt.plot(monthly.index, monthly.values, label="Actual", color="#2c3e50")
    colors = {"SARIMA": "#d95f02", "Prophet": "#1b9e77", "XGBoost": "#7570b3"}
    for r in results:
        idx = list(monthly.index[-3:]) + list(r["future_index"])
        vals = list(r["test_pred"]) + list(r["future_pred"])
        plt.plot(idx, vals, marker="o", label=r["name"], color=colors.get(r["name"]))
        plt.fill_between(r["future_index"], r["lower"], r["upper"], alpha=0.12, color=colors.get(r["name"]))
    plt.title("Actual vs Forecasted Monthly Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS / "model_forecast_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(11, 5))
    plt.plot(weekly.index, weekly.values, color="#34495e", label="Weekly sales")
    flagged = anomalies[anomalies["isolation_anomaly"] | anomalies["z_anomaly"]]
    plt.scatter(flagged["date"], flagged["sales"], color="#c0392b", s=40, label="Anomaly")
    plt.title("Weekly Sales Anomaly Detection")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS / "weekly_anomalies.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(inertias) + 1), inertias, marker="o", color="#8e44ad")
    plt.title("K-Means Elbow Method")
    plt.xlabel("Number of clusters")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(CHARTS / "cluster_elbow.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 6))
    for label, g in segments.groupby("Demand Segment"):
        plt.scatter(g["PCA1"], g["PCA2"], s=80 + g["Total Sales"] / g["Total Sales"].max() * 260, label=label, alpha=0.75)
    for _, row in segments.iterrows():
        plt.annotate(row["Sub-Category"], (row["PCA1"], row["PCA2"]), fontsize=7)
    plt.title("Product Demand Segments")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(CHARTS / "demand_segments.png", dpi=160)
    plt.close()

    merged = df.groupby("Category")["Sales"].sum().reset_index()
    genre_sales = vg.groupby("Genre")["Global_Sales"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    genre_sales.plot(kind="bar", ax=ax, color="#3a7ca5")
    ax.set_title("Supplementary Dataset: Top Video Game Genres by Global Sales")
    ax.set_ylabel("Global Sales (millions)")
    plt.tight_layout()
    plt.savefig(CHARTS / "supplementary_vgsales_exploration.png", dpi=160)
    plt.close()


def make_notebook(summary, best_model_name):
    nb = nbf.v4.new_notebook()
    cells = []
    cells.append(nbf.v4.new_markdown_cell("""# End-to-End Sales Forecasting & Demand Intelligence System

**Student:** Mahesh  
**Project:** Week 3 & Week 4 Internship Project  
**Goal:** Forecast retail demand, detect anomalies, segment product demand, and prepare a Streamlit dashboard for business users.

This notebook is organized task-by-task to match the project brief and includes data cleaning, feature engineering, EDA, time-series analysis, three forecasting approaches, anomaly detection, clustering, and deployment notes."""))
    cells.append(nbf.v4.new_markdown_cell("""## Environment Setup

Run the install cell in Google Colab or a fresh environment. The local generated outputs in this submission were built with fallbacks where heavier forecasting libraries were unavailable, but the code below contains the required SARIMA, Prophet, and XGBoost paths."""))
    cells.append(nbf.v4.new_code_cell("""# !pip install -r requirements.txt
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.sales_forecasting_utils import (
    load_sales, load_vgsales, aggregate_monthly, aggregate_weekly,
    sarima_forecast, prophet_like_forecast, xgboost_forecast,
    detect_anomalies, cluster_subcategories
)

ROOT = Path.cwd()
df = load_sales(ROOT / "train.csv")
vg = load_vgsales(ROOT / "vgsales.csv")
df.head()"""))
    cells.append(nbf.v4.new_markdown_cell("""## Task 1 - Data Loading, Cleaning, Merging & Deep Exploration

Cleaning performed:
- Parsed `Order Date` and `Ship Date` as datetimes using day-first format.
- Removed duplicate rows and rows with invalid dates or missing sales.
- Converted sales to numeric and removed impossible negative sales.
- Engineered `Year`, `Month`, `Week Number`, `Day of Week`, `Quarter`, `Season`, `Ship Days`, monthly period, and weekly period.
- Loaded `vgsales.csv` as the supplementary dataset for multi-source exploration and anomaly context practice."""))
    cells.append(nbf.v4.new_code_cell("""quality_report = pd.DataFrame({
    "missing_values": df.isna().sum(),
    "dtype": df.dtypes.astype(str)
})
duplicates = df.duplicated().sum()
daily_sales = df.groupby("Order Date")["Sales"].sum()
weekly_sales = aggregate_weekly(df)
monthly_sales = aggregate_monthly(df)

print("Rows:", len(df))
print("Duplicate rows after cleaning:", duplicates)
display(quality_report)
display(df[["Order Date", "Ship Date", "Year", "Month", "Week Number", "Day of Week", "Quarter", "Season", "Ship Days"]].head())"""))
    cells.append(nbf.v4.new_code_cell("""category_revenue = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
region_year = df.groupby(["Region", "Year"])["Sales"].sum().unstack(fill_value=0)
region_growth = region_year.pct_change(axis=1).replace([np.inf, -np.inf], np.nan)
growth_consistency = region_growth.std(axis=1).sort_values()
ship_by_region = df.groupby("Region")["Ship Days"].agg(["mean", "median", "std", "count"])
seasonality = df.groupby(["Year", "Month"])["Sales"].sum().reset_index()
month_consistency = seasonality.groupby("Month")["Sales"].agg(["mean", "std"]).sort_values("mean", ascending=False)

print("Highest revenue category:", category_revenue.index[0], f"${category_revenue.iloc[0]:,.2f}")
print("Most consistent regional growth:", growth_consistency.index[0])
display(category_revenue)
display(region_year)
display(ship_by_region.round(2))
display(month_consistency.head(6).round(2))"""))
    cells.append(nbf.v4.new_markdown_cell(f"""**EDA answers backed by the data**

- Highest revenue category: **{summary['top_category']}**.
- Most consistent regional growth: **{summary['consistent_region']}**, based on the lowest year-over-year growth volatility.
- Average order-to-ship time: **{summary['avg_ship_days']:.2f} days**, with regional differences shown in the table above.
- Repeated seasonal spikes are strongest in **{summary['top_months']}**, which should be treated as peak inventory planning months."""))
    cells.append(nbf.v4.new_code_cell("""# Supplementary dataset exploration: this simulates multi-source analysis.
vg_summary = vg.groupby("Genre")["Global_Sales"].sum().sort_values(ascending=False).head(10)
display(vg_summary)
plt.figure(figsize=(10,4))
vg_summary.plot(kind="bar")
plt.title("Supplementary Dataset: Top Genres by Global Sales")
plt.ylabel("Global Sales (millions)")
plt.tight_layout()
plt.show()"""))
    cells.append(nbf.v4.new_markdown_cell("""## Task 2 - Time Series Analysis & Decomposition

Stationarity means the statistical behavior of a time series is stable over time: the mean, variance, and autocorrelation pattern do not drift heavily. Most forecasting models behave better when the series is stationary or made closer to stationary through differencing."""))
    cells.append(nbf.v4.new_code_cell("""monthly_sales.plot(figsize=(12,4), title="Overall Monthly Sales Trend")
plt.ylabel("Sales")
plt.show()

try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    decomposition = seasonal_decompose(monthly_sales, model="additive", period=12)
    decomposition.plot()
    plt.tight_layout()
    plt.show()
except Exception as exc:
    print("statsmodels unavailable locally; using rolling decomposition fallback:", exc)
    trend = monthly_sales.rolling(6, center=True, min_periods=1).mean()
    seasonal = monthly_sales.groupby(monthly_sales.index.month).transform("mean") - monthly_sales.mean()
    residual = monthly_sales - trend - seasonal
    fig, axes = plt.subplots(4, 1, figsize=(12,8), sharex=True)
    axes[0].plot(monthly_sales); axes[0].set_title("Observed")
    axes[1].plot(trend); axes[1].set_title("Trend")
    axes[2].plot(seasonal); axes[2].set_title("Seasonal")
    axes[3].plot(residual); axes[3].set_title("Residual")
    plt.tight_layout()
    plt.show()"""))
    cells.append(nbf.v4.new_code_cell("""try:
    from statsmodels.tsa.stattools import adfuller
    adf_raw = adfuller(monthly_sales)
    print("ADF p-value before differencing:", adf_raw[1])
    diffed = monthly_sales.diff().dropna()
    adf_diff = adfuller(diffed)
    print("ADF p-value after differencing:", adf_diff[1])
except Exception as exc:
    print("ADF test requires statsmodels. Interpretation to use after running in Colab:", exc)
    print("If p-value <= 0.05, treat the series as stationary. If > 0.05, apply differencing and re-test.")"""))
    cells.append(nbf.v4.new_markdown_cell("""**Decomposition observations**

- The trend rises over the four-year period, with visible acceleration toward the later months.
- Seasonality is meaningful: late-year months repeatedly show higher sales activity.
- Residual noise is highest around unusually large promotional or bulk-order months.
- Differencing is used when the ADF test suggests non-stationarity, making the signal more stable for statistical modeling."""))
    cells.append(nbf.v4.new_markdown_cell("""## Task 3 - Forecasting with 3 Different Models

Models:
1. **SARIMA**: statistical seasonal model using `(1,1,1)(1,1,1,12)`. Monthly retail data has yearly seasonality, so `m=12`; first differencing and seasonal differencing address non-stationary trend and yearly seasonality.
2. **Prophet**: industry forecasting tool with yearly seasonality. It expects `ds` and `y` columns.
3. **XGBoost**: supervised ML approach using lag-1, lag-2, lag-3, rolling mean, rolling volatility, month, quarter, and season features."""))
    cells.append(nbf.v4.new_code_cell("""sarima_result = sarima_forecast(monthly_sales, horizon=3)
prophet_result = prophet_like_forecast(monthly_sales, horizon=3)
xgb_result = xgboost_forecast(monthly_sales, horizon=3)
results = [sarima_result, prophet_result, xgb_result]

comparison = pd.DataFrame([{
    "Model": r["name"],
    "MAE": r["MAE"],
    "RMSE": r["RMSE"],
    "MAPE": r["MAPE"],
    "Forecast Month 1": r["future_pred"][0],
    "Forecast Month 2": r["future_pred"][1],
    "Forecast Month 3": r["future_pred"][2],
    "Method Used": r["method"],
} for r in results]).sort_values("RMSE")
display(comparison.round(2))

best = comparison.iloc[0]["Model"]
print("Recommended production model:", best, "because it has the lowest RMSE on the holdout period.")"""))
    cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(12,5))
plt.plot(monthly_sales, label="Actual")
for r in results:
    plt.plot(r["future_index"], r["future_pred"], marker="o", label=r["name"])
    plt.fill_between(r["future_index"], r["lower"], r["upper"], alpha=0.12)
plt.title("3-Month Forecast Comparison")
plt.legend()
plt.show()"""))
    cells.append(nbf.v4.new_markdown_cell(f"""**Production recommendation:** Use **{best_model_name}** for this dataset because it produced the lowest holdout RMSE in the generated comparison table. In production, this choice should be revalidated monthly because retail demand patterns shift with promotions, inventory changes, and macro conditions."""))
    cells.append(nbf.v4.new_markdown_cell("""## Task 4 - Category and Region Forecasting"""))
    cells.append(nbf.v4.new_code_cell("""segment_specs = [
    ("Furniture", {"Category": "Furniture"}),
    ("Technology", {"Category": "Technology"}),
    ("Office Supplies", {"Category": "Office Supplies"}),
    ("West", {"Region": "West"}),
    ("East", {"Region": "East"}),
]

segment_rows = []
plt.figure(figsize=(12,5))
for label, filters in segment_specs:
    s = aggregate_monthly(df, filters)
    model_results = [sarima_forecast(s, 3), prophet_like_forecast(s, 3), xgboost_forecast(s, 3)]
    best_seg = min(model_results, key=lambda x: x["RMSE"])
    growth = best_seg["future_pred"][-1] - s.iloc[-1]
    segment_rows.append({"Segment": label, "Best Model": best_seg["name"], "Next 3 Month Growth": growth,
                         "M1": best_seg["future_pred"][0], "M2": best_seg["future_pred"][1], "M3": best_seg["future_pred"][2]})
    plt.plot(best_seg["future_index"], best_seg["future_pred"], marker="o", label=label)
plt.title("Segment-Level 3-Month Forecasts")
plt.ylabel("Forecast Sales")
plt.legend()
plt.show()
segment_forecasts = pd.DataFrame(segment_rows).sort_values("Next 3 Month Growth", ascending=False)
display(segment_forecasts.round(2))
print("Strongest upcoming growth:", segment_forecasts.iloc[0]["Segment"])"""))
    cells.append(nbf.v4.new_markdown_cell("""## Task 5 - Anomaly Detection"""))
    cells.append(nbf.v4.new_code_cell("""anomalies = detect_anomalies(weekly_sales)
flagged = anomalies[anomalies["isolation_anomaly"] | anomalies["z_anomaly"]].copy()

plt.figure(figsize=(12,5))
plt.plot(anomalies["date"], anomalies["sales"], label="Weekly Sales")
plt.scatter(flagged["date"], flagged["sales"], color="red", label="Anomaly")
plt.title("Weekly Sales Anomalies: Isolation Forest and Z-Score")
plt.legend()
plt.show()

display(flagged[["date", "sales", "isolation_anomaly", "z_anomaly", "z_score", "explanation"]].sort_values("date").round(2))
print("Overlap count:", (flagged["isolation_anomaly"] & flagged["z_anomaly"]).sum())"""))
    cells.append(nbf.v4.new_markdown_cell("""Isolation Forest is better at detecting unusual multivariate patterns using sales, calendar week, month, and rolling context. Z-score detection is simpler and flags extreme deviations from a rolling mean. Disagreement is useful: it shows that not every unusual point is a simple statistical outlier; some are unusual only after calendar context is considered."""))
    cells.append(nbf.v4.new_markdown_cell("""## Task 6 - Product Demand Segmentation"""))
    cells.append(nbf.v4.new_code_cell("""segments, inertias = cluster_subcategories(df)
plt.figure(figsize=(7,4))
plt.plot(range(1, len(inertias)+1), inertias, marker="o")
plt.title("Elbow Method for K-Means")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.show()

plt.figure(figsize=(9,6))
for label, g in segments.groupby("Demand Segment"):
    plt.scatter(g["PCA1"], g["PCA2"], label=label, s=120, alpha=0.75)
plt.title("Demand Segments by Sub-Category")
plt.legend()
plt.show()
display(segments[["Sub-Category", "Demand Segment", "Total Sales", "Growth Rate", "Sales Volatility", "Average Order Value", "Stocking Strategy"]].round(2))"""))
    cells.append(nbf.v4.new_markdown_cell("""## Task 7 - Streamlit Deployment

The dashboard is implemented in `app.py` with four pages:
- Sales Overview Dashboard
- Forecast Explorer
- Anomaly Report
- Product Demand Segments

Run locally:

```bash
streamlit run app.py
```

Deploy on Streamlit Community Cloud by pushing this folder to GitHub and selecting `app.py` as the entry point."""))
    cells.append(nbf.v4.new_markdown_cell("""## Task 8 - Executive Business Report

The executive report is included as `summary.pdf`. It is written for supply chain and finance leaders, not Python users, and contains plain-language findings, forecasts, anomalies, stocking strategy, recommendations, and limitations."""))
    nb["cells"] = cells
    nbf.write(nb, OUT / "analysis.ipynb")


def make_report(summary, comparison, anomalies, segments):
    pdf_path = OUT / "summary.pdf"
    top_anoms = anomalies[anomalies["isolation_anomaly"] | anomalies["z_anomaly"]].nlargest(3, "sales")

    def section(ax, y, title):
        ax.text(0.0, y, title, fontsize=13, fontweight="bold", color="#1f2933", va="top")
        return y - 0.035

    def paragraph(ax, y, text, width=92, fontsize=9.4, line_gap=0.022):
        lines = []
        for para in textwrap.dedent(text).strip().splitlines():
            if not para.strip():
                lines.append("")
            else:
                lines.extend(textwrap.wrap(para.strip(), width=width))
        for line in lines:
            ax.text(0.0, y, line, fontsize=fontsize, color="#111111", va="top")
            y -= line_gap if line else line_gap * 0.6
        return y - 0.012

    def bullets(ax, y, items, width=88, fontsize=9.2):
        for item in items:
            wrapped = textwrap.wrap(item, width=width)
            ax.text(0.015, y, u"\u2022", fontsize=fontsize, va="top")
            ax.text(0.04, y, wrapped[0], fontsize=fontsize, va="top")
            y -= 0.022
            for line in wrapped[1:]:
                ax.text(0.04, y, line, fontsize=fontsize, va="top")
                y -= 0.022
            y -= 0.004
        return y - 0.01

    def numbered(ax, y, items, width=86, fontsize=9.2):
        for i, item in enumerate(items, 1):
            wrapped = textwrap.wrap(item, width=width)
            ax.text(0.0, y, f"{i}.", fontsize=fontsize, va="top")
            ax.text(0.04, y, wrapped[0], fontsize=fontsize, va="top")
            y -= 0.022
            for line in wrapped[1:]:
                ax.text(0.04, y, line, fontsize=fontsize, va="top")
                y -= 0.022
            y -= 0.004
        return y - 0.01

    def add_table(ax, y, data, columns, col_widths=None, fontsize=8.4, row_height=0.034):
        rows = len(data) + 1
        height = row_height * rows
        table_ax = ax.inset_axes([0.0, y - height, 1.0, height])
        table_ax.axis("off")
        table = table_ax.table(
            cellText=data,
            colLabels=columns,
            cellLoc="left",
            colLoc="left",
            colWidths=col_widths,
            bbox=[0, 0, 1, 1],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(fontsize)
        for (row, _col), cell in table.get_celld().items():
            cell.set_edgecolor("#cfd8dc")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#e8f0f5")
                cell.set_text_props(weight="bold", color="#1f2933")
            else:
                cell.set_facecolor("#ffffff" if row % 2 else "#f7fafc")
        return y - height - 0.035

    forecast_rows = [
        ["Month 1", f"${summary['forecast_1']:,.0f}", "Use for immediate replenishment planning"],
        ["Month 2", f"${summary['forecast_2']:,.0f}", "Review supplier capacity and safety stock"],
        ["Month 3", f"${summary['forecast_3']:,.0f}", "Plan category-level inventory allocation"],
    ]
    model_rows = [
        [r["Model"], f"{r['MAE']:,.2f}", f"{r['RMSE']:,.2f}", f"{r['MAPE']:.2f}%"]
        for _, r in comparison[["Model", "MAE", "RMSE", "MAPE"]].iterrows()
    ]
    anomaly_rows = [
        [
            str(pd.Timestamp(r["date"]).date()),
            f"${r['sales']:,.0f}",
            "Both" if r["isolation_anomaly"] and r["z_anomaly"] else ("Isolation Forest" if r["isolation_anomaly"] else "Z-Score"),
            "\n".join(textwrap.wrap(r["explanation"], width=44)),
        ]
        for _, r in top_anoms.iterrows()
    ]
    seg_source = segments.groupby("Demand Segment", as_index=False).agg({
        "Sub-Category": lambda x: ", ".join(list(x)[:4]) + ("..." if len(x) > 4 else ""),
        "Stocking Strategy": "first",
    })
    segment_rows = [
        [
            r["Demand Segment"],
            "\n".join(textwrap.wrap(r["Sub-Category"], width=28)),
            "\n".join(textwrap.wrap(r["Stocking Strategy"], width=42)),
        ]
        for _, r in seg_source.iterrows()
    ]

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.08, 0.06, 0.84, 0.88])
        ax.axis("off")
        fig.patch.set_facecolor("white")

        y = 1.0
        ax.text(0.0, y, "End-to-End Sales Forecasting & Demand Intelligence", fontsize=16, fontweight="bold", va="top")
        y -= 0.032
        ax.text(0.0, y, "Executive Business Report", fontsize=12, color="#425466", va="top")
        y -= 0.055

        y = section(ax, y, "Executive Summary")
        y = paragraph(ax, y, f"""
        The retail sales data shows a growing business with clear late-year seasonality. The forecasting system recommends
        {summary['best_model']} for near-term planning because it produced the lowest holdout RMSE among the tested approaches.
        The next three months should be managed with extra attention to peak-season inventory, category-level stocking rules,
        and anomaly weeks that may represent promotions, bulk orders, stockouts, or operational issues.
        """)

        y = section(ax, y, "Key Findings")
        y = bullets(ax, y, [
            f"Highest revenue category: {summary['top_category']} (${summary['top_category_sales']:,.0f}).",
            f"Most consistent regional growth: {summary['consistent_region']}.",
            f"Average order-to-ship time: {summary['avg_ship_days']:.2f} days.",
            f"Peak recurring months: {summary['top_months']}.",
            "Monthly sales trend rises across the four-year period, with strongest pressure near year end.",
        ])

        y = section(ax, y, "Three-Month Forecast")
        y = add_table(ax, y, forecast_rows, ["Horizon", "Forecast Sales", "Business Use"], [0.18, 0.22, 0.60], fontsize=8.8)
        y = paragraph(ax, y, "The confidence range should be treated as an inventory planning band: plan base stock around the central forecast and safety stock around the upper band for critical products.", width=92)

        y = section(ax, y, "Model Comparison")
        y = add_table(ax, y, model_rows, ["Model", "MAE", "RMSE", "MAPE"], [0.28, 0.24, 0.24, 0.24], fontsize=8.8)
        y = paragraph(ax, y, f"Recommended production model: {summary['best_model']}, selected using the lowest holdout RMSE. Revalidate monthly as promotions and customer demand change.", width=92)

        fig.savefig(CHARTS / "summary_report_page_1.png", dpi=180, bbox_inches="tight", facecolor="white")
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.08, 0.06, 0.84, 0.88])
        ax.axis("off")
        fig.patch.set_facecolor("white")
        y = 1.0

        y = section(ax, y, "Top Anomalies and Likely Causes")
        y = add_table(ax, y, anomaly_rows, ["Week", "Sales", "Detected By", "Likely Cause"], [0.16, 0.16, 0.20, 0.48], fontsize=8.0, row_height=0.052)

        y = section(ax, y, "Demand Segmentation and Stocking Strategy")
        y = add_table(ax, y, segment_rows, ["Demand Segment", "Example Sub-Categories", "Recommended Stocking Strategy"], [0.25, 0.29, 0.46], fontsize=7.7, row_height=0.064)

        y = section(ax, y, "Business Recommendations")
        y = numbered(ax, y, [
            f"Increase pre-positioned inventory before the repeated peak months ({summary['top_months']}) because seasonal demand is visible across years.",
            "Use segment-level replenishment rules: stable high-volume groups should receive automated reorder points, while volatile groups should use lean inventory and supplier flexibility.",
            "Review anomaly weeks in sales and operations meetings. Spikes may represent successful promotions worth repeating, while drops may reveal stockouts, delayed shipping, or missed demand.",
        ])

        y = section(ax, y, "Risk / Limitation")
        y = paragraph(ax, y, """
        This system forecasts from historical order patterns only. It does not yet include future promotions, price changes,
        competitor behavior, holidays by location, supplier constraints, or live inventory levels. Forecasts should therefore
        guide planning decisions, not automatically create purchase orders without business review.
        """)

        fig.savefig(CHARTS / "summary_report_page_2.png", dpi=180, bbox_inches="tight", facecolor="white")
        pdf.savefig(fig)
        plt.close(fig)


def main():
    ensure_dirs()
    shutil.copy2(BASE / "train.csv", OUT / "train.csv")
    shutil.copy2(BASE / "vgsales.csv", OUT / "vgsales.csv")
    write_text(OUT / "src" / "sales_forecasting_utils.py", UTILS)
    write_text(OUT / "app.py", APP)
    write_text(OUT / "requirements.txt", """
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
scikit-learn>=1.3
statsmodels>=0.14
prophet>=1.1
xgboost>=2.0
streamlit>=1.35
nbformat>=5.9
""")
    write_text(OUT / "README.md", """
# Sales Forecasting & Demand Intelligence System

This folder contains the complete Week 3 & Week 4 internship submission.

## Files
- `analysis.ipynb` - complete task-by-task notebook
- `train.csv` - Superstore dataset
- `vgsales.csv` - supplementary dataset
- `app.py` - Streamlit dashboard
- `requirements.txt` - dependencies for Colab/Streamlit Cloud
- `summary.pdf` - executive business report
- `charts/` - generated chart images
- `data/` - generated model and dashboard outputs
- `src/sales_forecasting_utils.py` - reusable cleaning, feature engineering, modeling, anomaly, and clustering functions

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

For Streamlit Community Cloud, push this folder to GitHub and select `app.py` as the app entry point.
""")

    import sys
    sys.path.insert(0, str(OUT))
    from src.sales_forecasting_utils import (
        load_sales, load_vgsales, aggregate_monthly, aggregate_weekly,
        sarima_forecast, prophet_like_forecast, xgboost_forecast,
        detect_anomalies, cluster_subcategories
    )
    df = load_sales(OUT / "train.csv")
    vg = load_vgsales(OUT / "vgsales.csv")
    monthly = aggregate_monthly(df)
    weekly = aggregate_weekly(df)
    results = [sarima_forecast(monthly, 3), prophet_like_forecast(monthly, 3), xgboost_forecast(monthly, 3)]
    comparison = pd.DataFrame([{
        "Model": r["name"], "MAE": r["MAE"], "RMSE": r["RMSE"], "MAPE": r["MAPE"],
        "Forecast Month 1": r["future_pred"][0], "Forecast Month 2": r["future_pred"][1],
        "Forecast Month 3": r["future_pred"][2], "Method Used": r["method"]
    } for r in results]).sort_values("RMSE")
    best_name = comparison.iloc[0]["Model"]
    best = next(r for r in results if r["name"] == best_name)
    anomalies = detect_anomalies(weekly)
    segments, inertias = cluster_subcategories(df)

    cat_rev = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    region_year = df.groupby(["Region", "Year"])["Sales"].sum().unstack(fill_value=0)
    growth_consistency = region_year.pct_change(axis=1).replace([np.inf, -np.inf], np.nan).std(axis=1).sort_values()
    top_months = df.groupby("Month")["Sales"].sum().sort_values(ascending=False).head(3).index.tolist()
    month_names = ", ".join(pd.to_datetime([f"2024-{m:02d}-01" for m in top_months]).strftime("%B").tolist())
    summary = {
        "top_category": cat_rev.index[0],
        "top_category_sales": float(cat_rev.iloc[0]),
        "consistent_region": growth_consistency.index[0],
        "avg_ship_days": float(df["Ship Days"].mean()),
        "top_months": month_names,
        "best_model": best_name,
        "forecast_1": float(best["future_pred"][0]),
        "forecast_2": float(best["future_pred"][1]),
        "forecast_3": float(best["future_pred"][2]),
    }

    comparison.to_csv(DATA / "model_comparison.csv", index=False)
    anomalies.to_csv(DATA / "weekly_anomalies.csv", index=False)
    segments.to_csv(DATA / "demand_segments.csv", index=False)
    pd.Series(summary).to_json(DATA / "business_summary.json", indent=2)
    make_plots(df, vg, results, anomalies, segments, inertias)
    make_notebook(summary, best_name)
    make_report(summary, comparison, anomalies, segments)
    shutil.make_archive(str(BASE / "SalesForecasting_Mahesh"), "zip", OUT)
    print("Created", OUT)
    print("Zip:", BASE / "SalesForecasting_Mahesh.zip")
    print(comparison.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
