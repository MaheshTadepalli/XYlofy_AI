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
