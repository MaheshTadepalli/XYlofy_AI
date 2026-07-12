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
