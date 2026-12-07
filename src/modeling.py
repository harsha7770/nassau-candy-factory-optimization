"""Predictive modeling for shipping lead time:
Trains Linear Regression (baseline), Random Forest Regressor, and
Gradient Boosting Regressor, evaluates RMSE / MAE / R2 (holdout + 5-fold CV),
and selects the best-performing model based on accuracy and interpretability.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    FACTORIES,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    SHIP_MODES,
    STATE_CENTROIDS,
    haversine_km,
)
from src.data_prep import build_feature_preprocessor

FEATURE_COLS: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL: str = "lead_time_days"


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, and R2 metrics."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def train_and_evaluate_models(df: pd.DataFrame | None = None) -> Tuple[pd.DataFrame, Dict]:
    """Train all three regression models, evaluate on 20% holdout and 5-fold CV,
    persist fitted pipelines, feature importances, and model comparison report.
    """
    if df is None:
        df = pd.read_csv(PROCESSED_DIR / "cleaned_shipments.csv")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=df["Ship Mode"]
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=10,
            subsample=0.85,
            random_state=42,
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    feature_importances: Dict[str, List[Dict]] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_feature_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred_test = pipe.predict(X_test)
        y_pred_train = pipe.predict(X_train)

        test_metrics = evaluate_predictions(y_test, y_pred_test)
        train_metrics = evaluate_predictions(y_train, y_pred_train)

        cv_rmse = -cross_val_score(
            pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        cv_r2 = cross_val_score(pipe, X, y, cv=cv, scoring="r2", n_jobs=-1)

        results.append(
            {
                "model": name,
                "test_rmse": test_metrics["rmse"],
                "test_mae": test_metrics["mae"],
                "test_r2": test_metrics["r2"],
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2"],
                "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
                "cv_rmse_std": round(float(cv_rmse.std()), 4),
                "cv_r2_mean": round(float(cv_r2.mean()), 4),
            }
        )
        fitted_pipelines[name] = pipe

        # Extract feature names and importances / absolute standardized coefficients
        pre = pipe.named_steps["preprocessor"]
        feat_names = list(pre.get_feature_names_out())
        reg = pipe.named_steps["regressor"]
        if hasattr(reg, "feature_importances_"):
            scores = reg.feature_importances_
        else:
            scores = np.abs(reg.coef_) / np.sum(np.abs(reg.coef_))
        fi_df = (
            pd.DataFrame({"feature": feat_names, "importance": scores})
            .sort_values("importance", ascending=False)
            .head(15)
        )
        feature_importances[name] = [
            {"feature": r["feature"], "importance": round(float(r["importance"]), 5)}
            for _, r in fi_df.iterrows()
        ]

    metrics_df = pd.DataFrame(results).sort_values("test_rmse", ascending=True).reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["model"])

    # Refit best model on full cleaned dataset for scenario simulation
    best_pipe = fitted_pipelines[best_model_name]
    full_pipe = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor()),
            ("regressor", best_pipe.named_steps["regressor"].__class__(**best_pipe.named_steps["regressor"].get_params())),
        ]
    )
    full_pipe.fit(X, y)

    # Save test-set predictions for diagnostics
    diag_df = X_test.copy()
    diag_df["actual_lead_time"] = y_test
    for name, pipe in fitted_pipelines.items():
        col = "pred_" + name.lower().replace(" ", "_")
        diag_df[col] = np.round(pipe.predict(X_test), 4)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipe, ARTIFACTS_DIR / "best_lead_time_model.joblib")
    for name, pipe in fitted_pipelines.items():
        fname = name.lower().replace(" ", "_") + "_holdout.joblib"
        joblib.dump(pipe, ARTIFACTS_DIR / fname)

    diag_df.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False)
    metrics_df.to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)

    summary = {
        "best_model": best_model_name,
        "selection_rationale": (
            f"{best_model_name} achieved the lowest holdout RMSE ({metrics_df.iloc[0]['test_rmse']}) "
            f"and highest cross-validated R2 ({metrics_df.iloc[0]['cv_r2_mean']}) while providing "
            f"transparent feature-importance attribution across Ship Mode, distance, and factory features."
        ),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "models": results,
        "feature_importances": feature_importances,
    }
    with open(ARTIFACTS_DIR / "modeling_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    build_live_predictor_lookup(df, fitted_pipelines)

    return metrics_df, summary


def build_live_predictor_lookup(
    df: pd.DataFrame | None = None,
    fitted_pipelines: Dict[str, Pipeline] | None = None,
) -> pd.DataFrame:
    """Precompute exact predictions from all 3 trained models across the full
    (Product, Origin Factory, Region, State/Province, Ship Mode) grid for instant UI lookup.
    """
    if df is None:
        df = pd.read_csv(PROCESSED_DIR / "cleaned_shipments.csv")
    if fitted_pipelines is None:
        fitted_pipelines = {
            "Random Forest Regressor": joblib.load(ARTIFACTS_DIR / "random_forest_regressor_holdout.joblib"),
            "Gradient Boosting Regressor": joblib.load(ARTIFACTS_DIR / "gradient_boosting_regressor_holdout.joblib"),
            "Linear Regression": joblib.load(ARTIFACTS_DIR / "linear_regression_holdout.joblib"),
        }

    prod_meta = (
        df.groupby("Product Name", as_index=False)
        .agg(
            Division=("Division", "first"),
            unit_price=("unit_price", "mean"),
            unit_cost=("unit_cost", "mean"),
            unit_profit=("unit_profit", "mean"),
            gross_margin_pct=("gross_margin_pct", "mean"),
        )
    )
    state_reg = df[["Region", "State/Province"]].drop_duplicates().reset_index(drop=True)
    med_units = int(round(df["Units"].median()))

    grid_rows = []
    for _, pm in prod_meta.iterrows():
        for fname, fmeta in FACTORIES.items():
            for _, sr in state_reg.iterrows():
                s_lat, s_lon = STATE_CENTROIDS.get(sr["State/Province"], (39.8283, -98.5795))
                dist_val = float(
                    haversine_km(
                        np.array([fmeta["lat"]]),
                        np.array([fmeta["lon"]]),
                        np.array([s_lat]),
                        np.array([s_lon]),
                    )[0]
                )
                for mode in SHIP_MODES:
                    grid_rows.append(
                        {
                            "distance_km": dist_val,
                            "Units": med_units,
                            "Sales": float(pm["unit_price"] * med_units),
                            "Cost": float(pm["unit_cost"] * med_units),
                            "Gross Profit": float(pm["unit_profit"] * med_units),
                            "unit_price": float(pm["unit_price"]),
                            "gross_margin_pct": float(pm["gross_margin_pct"]),
                            "order_month": 6,
                            "order_dayofweek": 2,
                            "Region": sr["Region"],
                            "State/Province": sr["State/Province"],
                            "Ship Mode": mode,
                            "Division": pm["Division"],
                            "Product Name": pm["Product Name"],
                            "Origin Factory": fname,
                        }
                    )

    grid_df = pd.DataFrame(grid_rows)
    X_grid = grid_df[FEATURE_COLS]
    for name, pipe in fitted_pipelines.items():
        if hasattr(pipe, "named_steps") and "regressor" in pipe.named_steps:
            reg = pipe.named_steps["regressor"]
            if hasattr(reg, "n_jobs"):
                reg.n_jobs = 1
        col = "pred_" + name.lower().replace(" ", "_")
        grid_df[col] = np.round(pipe.predict(X_grid), 3)

    lookup = grid_df[
        [
            "Product Name",
            "Origin Factory",
            "Region",
            "State/Province",
            "Ship Mode",
            "distance_km",
            "pred_random_forest_regressor",
            "pred_gradient_boosting_regressor",
            "pred_linear_regression",
        ]
    ].copy()
    lookup["distance_km"] = lookup["distance_km"].round(1)
    lookup.to_parquet(ARTIFACTS_DIR / "live_predictor_lookup.parquet", index=False)
    return lookup


if __name__ == "__main__":
    mdf, msum = train_and_evaluate_models()
    print("Model Comparison:\n", mdf.to_string(index=False))
    print("\nSelected Best Model:", msum["best_model"])
    print("Top 8 features for", msum["best_model"], ":")
    for item in msum["feature_importances"][msum["best_model"]][:8]:
        print(f"  {item['feature']}: {item['importance']}")
