"""Generate publication-grade figures for the Nassau Candy Distributor
Research Paper and Government Stakeholder Executive Summary.
"""

from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ARTIFACTS_DIR, FIGURES_DIR, PROCESSED_DIR

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)
PALETTE_PRIMARY = "#4b2354"
PALETTE_TEAL = "#1b7f79"
PALETTE_AMBER = "#d9822b"


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_DIR / "cleaned_shipments.csv")
    model_comp = pd.read_csv(ARTIFACTS_DIR / "model_comparison.csv")
    route_clusters = pd.read_csv(ARTIFACTS_DIR / "route_clusters.csv")
    rp_recs = pd.read_csv(ARTIFACTS_DIR / "region_product_recommendations.csv")
    with open(ARTIFACTS_DIR / "modeling_summary.json", encoding="utf-8") as f:
        model_sum = json.load(f)

    # ------------------------------------------------------------------
    # Figure 1: Factory Order Volume vs Mean & Excess Shipping Distance
    # ------------------------------------------------------------------
    fac_stats = (
        df.groupby("Origin Factory", as_index=False)
        .agg(
            orders=("Row ID", "count"),
            mean_dist=("distance_km", "mean"),
            mean_nearest=("nearest_factory_dist_km", "mean"),
            mean_excess=("excess_distance_km", "mean"),
        )
        .sort_values("orders", ascending=False)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.barplot(data=fac_stats, x="orders", y="Origin Factory", ax=axes[0], color=PALETTE_PRIMARY)
    axes[0].set_title("A. Order Volume by Origin Factory (n = 10,192)")
    axes[0].set_xlabel("Order Count")
    axes[0].set_ylabel("")
    for i, v in enumerate(fac_stats["orders"]):
        axes[0].text(v + 90, i, f"{v:,} ({v/len(df)*100:.1f}%)", va="center", fontsize=9.5)
    axes[0].set_xlim(0, fac_stats["orders"].max() * 1.32)

    y_pos = np.arange(len(fac_stats))
    axes[1].barh(y_pos, fac_stats["mean_nearest"], color=PALETTE_TEAL, label="Nearest-Factory Baseline (km)")
    axes[1].barh(
        y_pos,
        fac_stats["mean_excess"],
        left=fac_stats["mean_nearest"],
        color=PALETTE_AMBER,
        label="Excess Haul Distance (km)",
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(fac_stats["Origin Factory"])
    axes[1].invert_yaxis()
    axes[1].set_title("B. Actual vs. Nearest-Factory Distance Decomposition")
    axes[1].set_xlabel("Average Haversine Distance (km)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)
    for i, total in enumerate(fac_stats["mean_dist"]):
        axes[1].text(total + 35, i, f"{total:,.0f} km", va="center", fontsize=9.5)
    axes[1].set_xlim(0, fac_stats["mean_dist"].max() * 1.24)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_eda_factory_distance_orders.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Recovered Lead Time by Ship Mode & Region
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    mode_order = ["Same Day", "First Class", "Second Class", "Standard Class"]
    sns.boxplot(data=df, x="Ship Mode", y="lead_time_days", order=mode_order, ax=axes[0], color="#7c3658")
    axes[0].set_title("A. Recovered Lead Time by Ship Mode (0–8 Days)")
    axes[0].set_xlabel("Ship Mode")
    axes[0].set_ylabel("Lead Time (Days)")

    reg_mode = df.groupby(["Region", "Ship Mode"], as_index=False)["lead_time_days"].mean()
    sns.barplot(data=reg_mode, x="Region", y="lead_time_days", hue="Ship Mode", hue_order=mode_order, ax=axes[1])
    axes[1].set_title("B. Mean Lead Time Across Regions & Ship Modes")
    axes[1].set_ylabel("Mean Lead Time (Days)")
    axes[1].set_ylim(0, 5.8)
    axes[1].legend(title="Ship Mode", loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_lead_time_by_mode_and_region.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Model Comparison & Feature Importances
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    mc_melt = model_comp.melt(id_vars="model", value_vars=["test_rmse", "test_mae", "test_r2"], var_name="Metric", value_name="Score")
    mc_melt["Metric"] = mc_melt["Metric"].map({"test_rmse": "Holdout RMSE (d)", "test_mae": "Holdout MAE (d)", "test_r2": "Holdout R²"})
    sns.barplot(data=mc_melt, x="Metric", y="Score", hue="model", ax=axes[0])
    axes[0].set_title("A. Predictive Model Performance Benchmark")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Metric Value")
    axes[0].set_ylim(0, 1.18)
    axes[0].legend(title="Model", loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)

    best_fi = pd.DataFrame(model_sum["feature_importances"][model_sum["best_model"]]).head(8)
    best_fi["feature"] = best_fi["feature"].str.replace("cat__", "").str.replace("num__", "")
    sns.barplot(data=best_fi, x="importance", y="feature", ax=axes[1], color=PALETTE_PRIMARY)
    axes[1].set_title(f"B. Top 8 Feature Importances ({model_sum['best_model']})")
    axes[1].set_xlabel("Relative Importance")
    axes[1].set_ylabel("")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_model_comparison_feature_importance.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Route Clustering & Region-Product Lead Time Savings Heatmap
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))
    sns.scatterplot(
        data=route_clusters,
        x="avg_distance_km",
        y="avg_lead_time",
        hue="cluster_name",
        size="order_count",
        sizes=(40, 420),
        alpha=0.82,
        ax=axes[0],
    )
    axes[0].set_title("A. K-Means Route Clusters (k = 4, Silhouette = 0.324)")
    axes[0].set_xlabel("Average Route Distance (km)")
    axes[0].set_ylabel("Average Lead Time (Days)")
    axes[0].legend(title="Cluster & Volume", loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8)

    piv = rp_recs.pivot(index="Product Name", columns="Region", values="Lead Time Reduction (%)").fillna(0.0)
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "LT Reduction (%)"})
    axes[1].set_title("B. Simulated Lead-Time Reduction (%) by Product × Region")
    axes[1].set_xlabel("Destination Region")
    axes[1].set_ylabel("")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_route_clusters_and_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Top Reallocation Freight Savings & Regional Improvement
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    reg_df = (
        rp_recs.groupby("Region", as_index=False)
        .apply(
            lambda g: pd.Series(
                {
                    "Current Distance (km)": np.average(g["Curr Dist (km)"], weights=g["Orders"]),
                    "Recommended Distance (km)": np.average(g["Rec Dist (km)"], weights=g["Orders"]),
                }
            ),
            include_groups=False,
        )
        .melt(id_vars="Region", var_name="Scenario", value_name="Distance (km)")
    )
    sns.barplot(
        data=reg_df,
        x="Region",
        y="Distance (km)",
        hue="Scenario",
        palette=[PALETTE_AMBER, PALETTE_TEAL],
        ax=axes[0],
    )
    axes[0].set_title("A. Regional Shipping Distance: Baseline vs. Recommended")
    axes[0].set_ylabel("Weighted Avg Distance (km)")
    axes[0].set_ylim(0, 2750)
    axes[0].legend(title="Scenario", loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    top10 = rp_recs[rp_recs["Reallocate"]].head(10).copy()
    top10["Lane"] = (
        top10["Region"]
        + " | "
        + top10["Product Name"].str.replace("Wonka Bar - ", "WB: ").str.replace("Wonka Bar -", "WB: ")
    )
    top10 = top10.sort_values("Freight Savings ($)", ascending=True)
    axes[1].barh(top10["Lane"], top10["Freight Savings ($)"], color=PALETTE_PRIMARY)
    axes[1].set_title("B. Top 10 Reallocation Lanes by Freight Savings ($)")
    axes[1].set_xlabel("Estimated Freight Savings ($)")
    for i, v in enumerate(top10["Freight Savings ($)"]):
        axes[1].text(v + 45, i, f"${v:,.0f}", va="center", fontsize=8.5)
    axes[1].set_xlim(0, top10["Freight Savings ($)"].max() * 1.2)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_reallocation_impact.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("Regenerated 5 clean figures to:", FIGURES_DIR)


if __name__ == "__main__":
    main()
