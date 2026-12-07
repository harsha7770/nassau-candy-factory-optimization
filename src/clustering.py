"""Route and Region-Product Performance Clustering for Nassau Candy Distributor.
Identifies consistently slow shipping routes and congested region-product combinations
using K-Means clustering with Silhouette-guided cluster count selection.
"""

from __future__ import annotations

import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACTS_DIR, PROCESSED_DIR


def _select_best_k(X_scaled: np.ndarray, k_min: int = 3, k_max: int = 5) -> Tuple[int, Dict[int, float]]:
    """Select cluster count k maximizing Silhouette Score."""
    scores: Dict[int, float] = {}
    best_k = k_min
    best_score = -1.0
    max_k = min(k_max, len(X_scaled) - 1)
    for k in range(k_min, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(X_scaled)
        score = float(silhouette_score(X_scaled, labels))
        scores[k] = round(score, 4)
        if score > best_score:
            best_score = score
            best_k = k
    return best_k, scores


def _assign_cluster_labels(summary_df: pd.DataFrame) -> Dict[int, str]:
    """Assign human-readable labels to clusters based on margin, distance, delay, and speed."""
    df = summary_df.copy()
    mapping: Dict[int, str] = {}
    low_margin_rows = df[df["avg_margin_pct"] < 25.0]
    for cid in low_margin_rows["cluster_id"].tolist():
        mapping[cid] = "Low-Margin Vulnerable Routes"

    rem = df[~df["cluster_id"].isin(mapping.keys())].copy()
    rem["severity"] = (
        rem["avg_lead_time"].rank(pct=True)
        + rem["slow_order_pct"].rank(pct=True)
        + rem["avg_excess_distance_km"].rank(pct=True)
    )
    ordered = rem.sort_values("severity", ascending=False)["cluster_id"].tolist()
    labels_pool = [
        "Congested Long-Haul Slow Routes",
        "Suboptimal High-Excess-Distance Corridors",
        "Moderate Regional Transition Routes",
        "Fast Proximity-Aligned Routes",
    ]
    for idx, cid in enumerate(ordered):
        mapping[cid] = labels_pool[idx] if idx < len(labels_pool) else f"Cluster {cid}"
    return mapping


def run_clustering_analysis(df: pd.DataFrame | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Cluster (1) Factory -> State routes and (2) Region x Product combinations."""
    if df is None:
        df = pd.read_csv(PROCESSED_DIR / "cleaned_shipments.csv")

    df = df.copy()
    df["is_slow_shipment"] = (df["lead_time_days"] >= 5).astype(int)
    df["is_std_class"] = (df["Ship Mode"] == "Standard Class").astype(int)

    # 1. Factory -> State/Region Route Clustering (filter >= 5 orders for stable stats)
    route_agg = (
        df.groupby(["Origin Factory", "Region", "State/Province"], as_index=False)
        .agg(
            order_count=("Row ID", "count"),
            total_units=("Units", "sum"),
            total_sales=("Sales", "sum"),
            total_gross_profit=("Gross Profit", "sum"),
            avg_lead_time=("lead_time_days", "mean"),
            std_lead_time=("lead_time_days", "std"),
            avg_distance_km=("distance_km", "mean"),
            avg_excess_distance_km=("excess_distance_km", "mean"),
            slow_order_pct=("is_slow_shipment", "mean"),
            std_class_pct=("is_std_class", "mean"),
            avg_margin_pct=("gross_margin_pct", "mean"),
        )
    )
    route_agg["std_lead_time"] = route_agg["std_lead_time"].fillna(0.0)
    route_agg["slow_order_pct"] *= 100.0
    route_agg["std_class_pct"] *= 100.0
    route_agg["route_label"] = route_agg["Origin Factory"] + " -> " + route_agg["State/Province"]

    routes_clustered = route_agg[route_agg["order_count"] >= 5].copy().reset_index(drop=True)
    cluster_features = [
        "avg_lead_time",
        "std_lead_time",
        "avg_distance_km",
        "avg_excess_distance_km",
        "slow_order_pct",
        "avg_margin_pct",
    ]
    scaler = StandardScaler()
    X_route = scaler.fit_transform(routes_clustered[cluster_features])
    best_k, sil_scores = _select_best_k(X_route, k_min=3, k_max=5)
    km = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    routes_clustered["cluster_id"] = km.fit_predict(X_route)

    c_summary = (
        routes_clustered.groupby("cluster_id", as_index=False)
        .agg(
            n_routes=("route_label", "count"),
            total_orders=("order_count", "sum"),
            avg_lead_time=("avg_lead_time", "mean"),
            avg_distance_km=("avg_distance_km", "mean"),
            avg_excess_distance_km=("avg_excess_distance_km", "mean"),
            slow_order_pct=("slow_order_pct", "mean"),
            avg_margin_pct=("avg_margin_pct", "mean"),
        )
    )
    name_map = _assign_cluster_labels(c_summary)
    routes_clustered["cluster_name"] = routes_clustered["cluster_id"].map(name_map)
    c_summary["cluster_name"] = c_summary["cluster_id"].map(name_map)

    # 2. Region x Product Congestion Clustering
    rp_agg = (
        df.groupby(["Region", "Division", "Product Name", "Origin Factory"], as_index=False)
        .agg(
            order_count=("Row ID", "count"),
            total_units=("Units", "sum"),
            total_sales=("Sales", "sum"),
            total_gross_profit=("Gross Profit", "sum"),
            total_freight_est=("freight_est_usd", "sum"),
            avg_lead_time=("lead_time_days", "mean"),
            std_lead_time=("lead_time_days", "std"),
            avg_distance_km=("distance_km", "mean"),
            avg_excess_distance_km=("excess_distance_km", "mean"),
            slow_order_pct=("is_slow_shipment", "mean"),
            avg_margin_pct=("gross_margin_pct", "mean"),
            pct_non_nearest=("is_nearest_factory", lambda s: (1.0 - s.mean()) * 100.0),
        )
    )
    rp_agg["std_lead_time"] = rp_agg["std_lead_time"].fillna(0.0)
    rp_agg["slow_order_pct"] *= 100.0

    rp_features = [
        "avg_lead_time",
        "avg_distance_km",
        "avg_excess_distance_km",
        "slow_order_pct",
        "order_count",
        "avg_margin_pct",
    ]
    X_rp = StandardScaler().fit_transform(rp_agg[rp_features])
    rp_k, rp_sil = _select_best_k(X_rp, k_min=3, k_max=4)
    rp_km = KMeans(n_clusters=rp_k, random_state=42, n_init=20)
    rp_agg["cluster_id"] = rp_km.fit_predict(X_rp)

    rp_summary = (
        rp_agg.groupby("cluster_id", as_index=False)
        .agg(
            n_combos=("Product Name", "count"),
            total_orders=("order_count", "sum"),
            avg_lead_time=("avg_lead_time", "mean"),
            avg_distance_km=("avg_distance_km", "mean"),
            avg_excess_distance_km=("avg_excess_distance_km", "mean"),
            slow_order_pct=("slow_order_pct", "mean"),
            avg_margin_pct=("avg_margin_pct", "mean"),
        )
    )
    rp_name_map = _assign_cluster_labels(rp_summary)
    rp_agg["cluster_name"] = rp_agg["cluster_id"].map(rp_name_map)
    rp_summary["cluster_name"] = rp_summary["cluster_id"].map(rp_name_map)

    # Congestion Score (0-100) for ranking slowest / most congested lanes
    rp_agg["congestion_score"] = (
        0.35 * rp_agg["avg_excess_distance_km"].rank(pct=True)
        + 0.30 * rp_agg["avg_lead_time"].rank(pct=True)
        + 0.20 * rp_agg["slow_order_pct"].rank(pct=True)
        + 0.15 * rp_agg["order_count"].rank(pct=True)
    ) * 100.0

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    routes_clustered.to_csv(ARTIFACTS_DIR / "route_clusters.csv", index=False)
    rp_agg.to_csv(ARTIFACTS_DIR / "region_product_clusters.csv", index=False)

    summary = {
        "route_clustering": {
            "n_routes_clustered": int(len(routes_clustered)),
            "optimal_k": int(best_k),
            "silhouette_scores": sil_scores,
            "clusters": c_summary.round(3).to_dict(orient="records"),
            "top_slow_routes": (
                routes_clustered.sort_values(["avg_lead_time", "avg_excess_distance_km"], ascending=False)
                .head(10)[["route_label", "Region", "order_count", "avg_lead_time", "avg_distance_km", "avg_excess_distance_km", "slow_order_pct", "cluster_name"]]
                .round(2)
                .to_dict(orient="records")
            ),
        },
        "region_product_clustering": {
            "n_combinations": int(len(rp_agg)),
            "optimal_k": int(rp_k),
            "silhouette_scores": rp_sil,
            "clusters": rp_summary.round(3).to_dict(orient="records"),
            "top_congested_combos": (
                rp_agg.sort_values("congestion_score", ascending=False)
                .head(10)[["Region", "Product Name", "Origin Factory", "order_count", "avg_lead_time", "avg_distance_km", "avg_excess_distance_km", "congestion_score", "cluster_name"]]
                .round(2)
                .to_dict(orient="records")
            ),
        },
    }
    with open(ARTIFACTS_DIR / "clustering_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return routes_clustered, rp_agg, summary


if __name__ == "__main__":
    rc, rpc, csum = run_clustering_analysis()
    print("Route Clusters (k=", csum["route_clustering"]["optimal_k"], "):", csum["route_clustering"]["silhouette_scores"])
    print(pd.DataFrame(csum["route_clustering"]["clusters"]).to_string(index=False))
    print("\nTop 8 Congested Region-Product Combinations:")
    print(pd.DataFrame(csum["region_product_clustering"]["top_congested_combos"][:8]).to_string(index=False))
