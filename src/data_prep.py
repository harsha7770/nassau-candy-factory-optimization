"""Data preparation, geocoding, date-anomaly recovery, outlier filtering,
feature engineering, and preprocessing pipeline for Nassau Candy Distributor.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FACTORIES,
    FREIGHT_COST_PER_UNIT_1000KM,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    PRODUCT_FACTORY_MAP,
    STATE_CENTROIDS,
    haversine_km,
    slugify_factory,
)


def load_and_prepare_data(
    data_path: Path = DATA_PATH,
    geocache_path: Path = PROCESSED_DIR / "geocache.csv",
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, Dict]:
    """Load raw shipments, recover true lead times, geocode destinations,
    compute distances to all candidate factories, remove extreme outliers,
    and engineer modeling & financial features.
    """
    raw_df = pd.read_csv(data_path)
    raw_rows = len(raw_df)

    df = raw_df.copy()
    df["Postal Code Str"] = df["Postal Code"].astype(str).str.strip()

    # 1. Date parsing and recovery of true Order Date & Ship Date
    df["Order Date Raw"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y")
    df["Ship Date Raw"] = pd.to_datetime(df["Ship Date"], format="%d-%m-%Y")
    df["Order ID Year"] = df["Order ID"].str.split("-").str[1].astype(int)
    df["raw_date_diff_days"] = (df["Ship Date Raw"] - df["Order Date Raw"]).dt.days

    # Recover original dates: Order Date year was compressed into 2024-2025,
    # while Ship Date was shifted +2000 days from the original Order ID year.
    def _restore_year(dt: pd.Timestamp, yr: int) -> pd.Timestamp:
        try:
            return dt.replace(year=yr)
        except ValueError:
            return dt.replace(year=yr, day=28)

    df["Order Date Orig"] = [
        _restore_year(dt, yr) for dt, yr in zip(df["Order Date Raw"], df["Order ID Year"])
    ]
    df["Ship Date Orig"] = df["Ship Date Raw"] - pd.Timedelta(days=2000)
    df["lead_time_days"] = (df["Ship Date Orig"] - df["Order Date Orig"]).dt.days

    # Temporal features
    df["order_year"] = df["Order Date Orig"].dt.year
    df["order_month"] = df["Order Date Orig"].dt.month
    df["order_quarter"] = df["Order Date Orig"].dt.quarter
    df["order_dayofweek"] = df["Order Date Orig"].dt.day_of_week

    # 2. Product -> Origin Factory mapping
    df["Origin Factory"] = df["Product Name"].map(lambda p: PRODUCT_FACTORY_MAP[p]["factory"])
    df["Factory Lat"] = df["Origin Factory"].map(lambda f: FACTORIES[f]["lat"])
    df["Factory Lon"] = df["Origin Factory"].map(lambda f: FACTORIES[f]["lon"])

    # 3. Geocode customer locations from offline geocache + state centroid fallback
    if geocache_path.exists():
        geo = pd.read_csv(geocache_path, dtype={"Postal Code": str})
        geo["Postal Code"] = geo["Postal Code"].astype(str).str.strip()
        df = df.merge(
            geo[["Country/Region", "Postal Code", "State/Province", "lat", "lon", "geo_source"]],
            left_on=["Country/Region", "Postal Code Str", "State/Province"],
            right_on=["Country/Region", "Postal Code", "State/Province"],
            how="left",
            suffixes=("", "_geo"),
        )
        if "Postal Code_geo" in df.columns:
            df = df.drop(columns=["Postal Code_geo"])
    else:
        df["lat"] = np.nan
        df["lon"] = np.nan
        df["geo_source"] = "state_fallback"

    missing_geo = df["lat"].isna()
    if missing_geo.any():
        df.loc[missing_geo, "lat"] = df.loc[missing_geo, "State/Province"].map(
            lambda s: STATE_CENTROIDS.get(s, (39.8283, -98.5795))[0]
        )
        df.loc[missing_geo, "lon"] = df.loc[missing_geo, "State/Province"].map(
            lambda s: STATE_CENTROIDS.get(s, (39.8283, -98.5795))[1]
        )
        df.loc[missing_geo, "geo_source"] = "state_fallback"

    df = df.rename(columns={"lat": "cust_lat", "lon": "cust_lon"})

    # 4. Compute Haversine distance from Origin Factory and all 5 candidate factories
    df["distance_km"] = haversine_km(
        df["Factory Lat"].to_numpy(),
        df["Factory Lon"].to_numpy(),
        df["cust_lat"].to_numpy(),
        df["cust_lon"].to_numpy(),
    )

    factory_names = list(FACTORIES.keys())
    dist_cols = {}
    for fname in factory_names:
        col = f"dist_{slugify_factory(fname)}_km"
        f_lat = np.full(len(df), FACTORIES[fname]["lat"])
        f_lon = np.full(len(df), FACTORIES[fname]["lon"])
        df[col] = haversine_km(f_lat, f_lon, df["cust_lat"].to_numpy(), df["cust_lon"].to_numpy())
        dist_cols[fname] = col

    dist_matrix = df[list(dist_cols.values())].to_numpy()
    nearest_idx = np.argmin(dist_matrix, axis=1)
    df["nearest_factory"] = [factory_names[i] for i in nearest_idx]
    df["nearest_factory_dist_km"] = dist_matrix[np.arange(len(df)), nearest_idx]
    df["excess_distance_km"] = np.maximum(0.0, df["distance_km"] - df["nearest_factory_dist_km"])
    df["is_nearest_factory"] = df["Origin Factory"] == df["nearest_factory"]

    # 5. Financial & logistics unit economics
    df["unit_price"] = df["Sales"] / df["Units"]
    df["unit_cost"] = df["Cost"] / df["Units"]
    df["unit_profit"] = df["Gross Profit"] / df["Units"]
    df["gross_margin_pct"] = (df["Gross Profit"] / df["Sales"]) * 100.0
    df["freight_rate_per_unit_1000km"] = df["Ship Mode"].map(FREIGHT_COST_PER_UNIT_1000KM)
    df["freight_est_usd"] = df["Units"] * (df["distance_km"] / 1000.0) * df["freight_rate_per_unit_1000km"]
    df["net_profit_est_usd"] = df["Gross Profit"] - df["freight_est_usd"]

    # 6. Extreme outlier removal (IQR on lead_time_days + validity checks)
    q1_lt = float(df["lead_time_days"].quantile(0.25))
    q3_lt = float(df["lead_time_days"].quantile(0.75))
    iqr_lt = q3_lt - q1_lt
    upper_lt = q3_lt + 1.5 * iqr_lt  # 5 + 1.5 * 2 = 8.0 days

    valid_mask = (
        (df["lead_time_days"] >= 0)
        & (df["lead_time_days"] <= upper_lt)
        & (df["Sales"] > 0)
        & (df["Units"] > 0)
        & (df["Cost"] >= 0)
    )
    outliers_removed = int((~valid_mask).sum())
    df_clean = df.loc[valid_mask].copy().reset_index(drop=True)

    summary = {
        "raw_rows": raw_rows,
        "clean_rows": len(df_clean),
        "outliers_removed": outliers_removed,
        "lead_time_q1": q1_lt,
        "lead_time_q3": q3_lt,
        "lead_time_iqr": iqr_lt,
        "lead_time_upper_fence": upper_lt,
        "raw_diff_min_days": int(df["raw_date_diff_days"].min()),
        "raw_diff_max_days": int(df["raw_date_diff_days"].max()),
        "clean_lead_time_mean": round(float(df_clean["lead_time_days"].mean()), 4),
        "clean_lead_time_std": round(float(df_clean["lead_time_days"].std()), 4),
        "mean_distance_km": round(float(df_clean["distance_km"].mean()), 2),
        "mean_nearest_distance_km": round(float(df_clean["nearest_factory_dist_km"].mean()), 2),
        "mean_excess_distance_km": round(float(df_clean["excess_distance_km"].mean()), 2),
        "pct_non_nearest_factory": round(float((~df_clean["is_nearest_factory"]).mean() * 100.0), 2),
        "total_sales_usd": round(float(df_clean["Sales"].sum()), 2),
        "total_gross_profit_usd": round(float(df_clean["Gross Profit"].sum()), 2),
        "total_freight_est_usd": round(float(df_clean["freight_est_usd"].sum()), 2),
    }

    if save_outputs:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(PROCESSED_DIR / "cleaned_shipments.csv", index=False)
        with open(PROCESSED_DIR / "prep_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return df_clean, summary


def build_feature_preprocessor():
    """Create the scikit-learn ColumnTransformer that normalizes numerical
    features and one-hot encodes categorical variables.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


if __name__ == "__main__":
    import joblib

    clean_df, prep_summary = load_and_prepare_data(save_outputs=True)
    preprocessor = build_feature_preprocessor()
    X_matrix = preprocessor.fit_transform(clean_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")
    print("Data prep summary:", json.dumps(prep_summary, indent=2))
    print("Training-ready feature matrix shape:", X_matrix.shape)
